"""Unit tests for CLI, MBOM, SARIF 2.1.0, Markdown, baselines, --changed-since, and MCP server."""

from __future__ import annotations

import io
import json
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from remmap_model_scan.cli import main as cli_main
from remmap_model_scan.mcp_server import handle_request
from remmap_model_scan.rules import RULES


def _benign_safetensors_bytes() -> bytes:
    header = json.dumps({"w": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}}).encode("utf-8")
    return struct.pack("<Q", len(header)) + header + b"\x00" * 8


def _evil_pickle_bytes() -> bytes:
    return b"\x80\x04\x8c\x02os\x8c\x06system\x93\x8c\x02id\x85R."


class TestCLIAndReports(unittest.TestCase):
    def _run_cli(self, argv: list[str]) -> tuple[int, str, str]:
        out_buf = io.StringIO()
        err_buf = io.StringIO()
        with patch("sys.stdout", out_buf), patch("sys.stderr", err_buf):
            rc = cli_main(argv)
        return rc, out_buf.getvalue(), err_buf.getvalue()

    def test_list_rules_text_and_json(self) -> None:
        rc, out, _ = self._run_cli(["list-rules"])
        self.assertEqual(rc, 0)
        self.assertIn("MS001", out)
        self.assertIn("MS028", out)

        rc2, out2, _ = self._run_cli(["list-rules", "--format", "json"])
        self.assertEqual(rc2, 0)
        parsed = json.loads(out2)
        self.assertEqual(len(parsed), len(RULES))

    def test_scan_text_json_markdown_sarif_and_fail_on(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p_good = Path(td) / "good.safetensors"
            p_evil = Path(td) / "evil.pkl"
            p_good.write_bytes(_benign_safetensors_bytes())
            p_evil.write_bytes(_evil_pickle_bytes())

            # Clean file passes
            rc, out, _ = self._run_cli(["scan", str(p_good), "--mbom"])
            self.assertEqual(rc, 0)
            self.assertIn("No security findings detected", out)
            self.assertIn("Model Bill of Materials", out)

            # Malicious file fails with --fail-on high
            rc_fail, out_json, _ = self._run_cli(["scan", td, "--format", "json", "--fail-on", "high"])
            self.assertEqual(rc_fail, 1)
            data = json.loads(out_json)
            self.assertEqual(data["summary"]["files_scanned"], 2)
            self.assertGreaterEqual(data["summary"]["total_findings"], 1)
            self.assertEqual(len(data["mbom"]), 2)

            # Markdown output
            rc_md, out_md, _ = self._run_cli(["scan", td, "--format", "markdown", "--fail-on", "none"])
            self.assertEqual(rc_md, 0)
            self.assertIn("# RemMap Model Scan Report", out_md)
            self.assertIn("Model Bill of Materials", out_md)

            # SARIF 2.1.0 output
            sarif_file = Path(td) / "out.sarif"
            rc_s, _, _ = self._run_cli(["scan", td, "--format", "sarif", "--fail-on", "none", "--output", str(sarif_file)])
            self.assertEqual(rc_s, 0)
            sarif = json.loads(sarif_file.read_text(encoding="utf-8"))
            self.assertEqual(sarif["version"], "2.1.0")
            self.assertEqual(sarif["runs"][0]["tool"]["driver"]["name"], "remmap-model-scan")
            self.assertGreaterEqual(len(sarif["runs"][0]["results"]), 1)
            self.assertEqual(sarif["runs"][0]["results"][0]["ruleId"], "MS001")

    def test_baseline_write_and_suppress(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p_evil = Path(td) / "evil.pkl"
            p_evil.write_bytes(_evil_pickle_bytes())
            baseline_file = Path(td) / "baseline.json"

            rc1, _, _ = self._run_cli(
                ["scan", str(p_evil), "--write-baseline", str(baseline_file), "--fail-on", "none"]
            )
            self.assertEqual(rc1, 0)
            self.assertTrue(baseline_file.is_file())

            # With baseline applied, finding is suppressed and exit code is 0
            rc2, out2, _ = self._run_cli(
                ["scan", str(p_evil), "--baseline", str(baseline_file), "--fail-on", "critical", "--format", "json"]
            )
            self.assertEqual(rc2, 0)
            self.assertEqual(json.loads(out2)["summary"]["total_findings"], 0)

    def test_ignore_rule_flag(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p_evil = Path(td) / "evil.pkl"
            p_evil.write_bytes(_evil_pickle_bytes())
            rc, out, _ = self._run_cli(["scan", str(p_evil), "--ignore", "MS001", "--format", "json"])
            self.assertEqual(rc, 0)
            self.assertEqual(json.loads(out)["summary"]["total_findings"], 0)

    def test_mbom_subcommand_formats(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "clean.safetensors"
            p.write_bytes(_benign_safetensors_bytes())

            rc_j, out_j, _ = self._run_cli(["mbom", str(p), "--format", "json"])
            self.assertEqual(rc_j, 0)
            parsed = json.loads(out_j)
            self.assertEqual(parsed["schema"], "remmap-mbom/v1")
            self.assertEqual(len(parsed["models"]), 1)
            self.assertEqual(len(parsed["models"][0]["sha256"]), 64)

            rc_m, out_m, _ = self._run_cli(["mbom", str(p), "--format", "markdown"])
            self.assertEqual(rc_m, 0)
            self.assertIn("# Model Bill of Materials (MBOM)", out_m)

            rc_t, out_t, _ = self._run_cli(["mbom", str(p), "--format", "text"])
            self.assertEqual(rc_t, 0)
            self.assertIn("sha256=", out_t)

    def test_changed_since_filters_unmodified_models(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
            subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo, check=True, capture_output=True)
            subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True, capture_output=True)

            old_evil = repo / "old_evil.pkl"
            old_evil.write_bytes(_evil_pickle_bytes())
            subprocess.run(["git", "add", "."], cwd=repo, check=True, capture_output=True)
            subprocess.run(["git", "commit", "-m", "initial"], cwd=repo, check=True, capture_output=True)

            new_good = repo / "new_good.safetensors"
            new_good.write_bytes(_benign_safetensors_bytes())

            with patch("pathlib.Path.cwd", return_value=repo):
                rc, out, _ = self._run_cli(
                    ["scan", str(repo), "--changed-since", "HEAD", "--format", "json", "--fail-on", "high"]
                )
            self.assertEqual(rc, 0)
            data = json.loads(out)
            self.assertEqual(data["summary"]["files_scanned"], 1)
            self.assertEqual(data["summary"]["total_findings"], 0)


class TestMCPServer(unittest.TestCase):
    def test_mcp_initialize_ping_and_list_tools(self) -> None:
        init_resp = handle_request({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
        self.assertEqual(init_resp["result"]["serverInfo"]["name"], "remmap-model-scan")

        ping_resp = handle_request({"jsonrpc": "2.0", "id": 2, "method": "ping"})
        self.assertEqual(ping_resp["result"], {})

        tools_resp = handle_request({"jsonrpc": "2.0", "id": 3, "method": "tools/list"})
        tool_names = {t["name"] for t in tools_resp["result"]["tools"]}
        self.assertEqual(tool_names, {"scan_model_file", "scan_model_directory", "generate_mbom", "list_rules"})

    def test_mcp_scan_file_directory_mbom_and_rules(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "evil.pkl"
            p.write_bytes(_evil_pickle_bytes())

            r_file = handle_request({
                "jsonrpc": "2.0",
                "id": 10,
                "method": "tools/call",
                "params": {"name": "scan_model_file", "arguments": {"path": str(p)}},
            })
            self.assertFalse(r_file["result"]["isError"])
            payload = json.loads(r_file["result"]["content"][0]["text"])
            self.assertEqual(payload["findings"][0]["rule_id"], "MS001")

            r_dir = handle_request({
                "jsonrpc": "2.0",
                "id": 11,
                "method": "tools/call",
                "params": {"name": "scan_model_directory", "arguments": {"path": td}},
            })
            self.assertFalse(r_dir["result"]["isError"])
            dir_payload = json.loads(r_dir["result"]["content"][0]["text"])
            self.assertEqual(dir_payload["summary"]["files_scanned"], 1)

            r_mbom = handle_request({
                "jsonrpc": "2.0",
                "id": 12,
                "method": "tools/call",
                "params": {"name": "generate_mbom", "arguments": {"path": str(p)}},
            })
            self.assertFalse(r_mbom["result"]["isError"])
            mbom_payload = json.loads(r_mbom["result"]["content"][0]["text"])
            self.assertEqual(mbom_payload["schema"], "remmap-mbom/v1")

            r_rules = handle_request({
                "jsonrpc": "2.0",
                "id": 13,
                "method": "tools/call",
                "params": {"name": "list_rules", "arguments": {}},
            })
            self.assertFalse(r_rules["result"]["isError"])
            rules_payload = json.loads(r_rules["result"]["content"][0]["text"])
            self.assertEqual(len(rules_payload["rules"]), len(RULES))

    def test_mcp_unknown_method_and_missing_file_error(self) -> None:
        r_unk = handle_request({"jsonrpc": "2.0", "id": 20, "method": "unknown/method"})
        self.assertIn("error", r_unk)

        r_err = handle_request({
            "jsonrpc": "2.0",
            "id": 21,
            "method": "tools/call",
            "params": {"name": "scan_model_file", "arguments": {"path": "/nonexistent/model.pkl"}},
        })
        self.assertTrue(r_err["result"]["isError"])


if __name__ == "__main__":
    unittest.main()
