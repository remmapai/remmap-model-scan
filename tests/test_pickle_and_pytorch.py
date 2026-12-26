"""Unit tests for static Pickle opcode analyzer and PyTorch archive scanner."""

from __future__ import annotations

import gzip
import io
from pathlib import Path
import pickle
import struct
import tempfile
import unittest
import zipfile
import zlib

from remmap_model_scan.engine import scan_file
from remmap_model_scan.model import ScanLimits
from remmap_model_scan.pickle_scanner import scan_pickle_bytes


def _p4_stack_global_reduce(module: str, name: str, arg_str: str = "id") -> bytes:
    """Build synthetic protocol-4 pickle: STACK_GLOBAL(module, name) + TUPLE1(arg_str) + REDUCE + STOP."""
    def _u(s: str) -> bytes:
        b = s.encode("utf-8")
        return b"\x8c" + bytes([len(b)]) + b  # SHORT_BINUNICODE

    return b"\x80\x04" + _u(module) + _u(name) + b"\x93" + _u(arg_str) + b"\x85R."


def _p0_global_reduce(module: str, name: str, arg_str: str = "echo hi") -> bytes:
    """Build synthetic protocol-0 pickle: GLOBAL + MARK + STRING + TUPLE + REDUCE + STOP."""
    return (
        f"c{module}\n{name}\n"
        f"(S'{arg_str}'\ntR."
    ).encode("ascii")


def _p0_inst(module: str, name: str, arg_str: str = "echo hi") -> bytes:
    """Build synthetic protocol-0 pickle using INST opcode."""
    return f"(S'{arg_str}'\ni{module}\n{name}\n.".encode("ascii")


class TestPickleScanner(unittest.TestCase):
    def test_benign_dict_and_tensors_pickle_clean(self) -> None:
        raw = pickle.dumps({"weights": [1.0, 2.0, 3.0], "epoch": 5, "nested": {"ok": True}}, protocol=4)
        res = scan_pickle_bytes(raw, "benign.pkl")
        self.assertEqual(res.findings, [])
        self.assertEqual(res.protocol, 4)

    def test_detects_os_system_global(self) -> None:
        raw = _p0_global_reduce("os", "system", "curl evil.example")
        res = scan_pickle_bytes(raw, "evil.pkl")
        rule_ids = {f.rule_id for f in res.findings}
        self.assertIn("MS001", rule_ids)
        self.assertIn("os.system", res.imports)

    def test_detects_posix_and_nt_system_stack_global(self) -> None:
        for mod in ("posix", "nt"):
            raw = _p4_stack_global_reduce(mod, "system", "whoami")
            res = scan_pickle_bytes(raw, f"{mod}.pkl")
            self.assertTrue(any(f.rule_id == "MS001" for f in res.findings), mod)

    def test_detects_subprocess_popen(self) -> None:
        raw = _p4_stack_global_reduce("subprocess", "Popen", "/bin/sh")
        res = scan_pickle_bytes(raw, "subproc.pkl")
        self.assertTrue(any(f.rule_id == "MS001" for f in res.findings))

    def test_detects_builtins_eval_exec_compile_import(self) -> None:
        for fn in ("eval", "exec", "compile", "__import__"):
            raw = _p4_stack_global_reduce("builtins", fn, "1+1")
            res = scan_pickle_bytes(raw, f"{fn}.pkl")
            self.assertTrue(any(f.rule_id == "MS002" for f in res.findings), fn)

    def test_detects_importlib_and_runpy(self) -> None:
        for mod, fn in (("importlib", "import_module"), ("runpy", "run_module")):
            raw = _p4_stack_global_reduce(mod, fn, "os")
            res = scan_pickle_bytes(raw, f"{mod}.pkl")
            self.assertTrue(any(f.rule_id == "MS002" for f in res.findings), mod)

    def test_detects_network_callables(self) -> None:
        for mod, fn in (
            ("socket", "create_connection"),
            ("urllib.request", "urlopen"),
            ("requests", "get"),
            ("webbrowser", "open"),
        ):
            raw = _p4_stack_global_reduce(mod, fn, "https://example.invalid")
            res = scan_pickle_bytes(raw, f"{mod}.pkl")
            self.assertTrue(any(f.rule_id == "MS003" for f in res.findings), mod)

    def test_detects_ctypes_and_shutil(self) -> None:
        for mod, fn in (("ctypes", "CDLL"), ("shutil", "rmtree"), ("builtins", "open")):
            raw = _p4_stack_global_reduce(mod, fn, "/tmp/x")
            res = scan_pickle_bytes(raw, f"{mod}.pkl")
            self.assertTrue(any(f.rule_id == "MS004" for f in res.findings), mod)

    def test_detects_operator_attrgetter_and_getattr_obfuscation(self) -> None:
        for mod, fn in (("operator", "attrgetter"), ("builtins", "getattr")):
            raw = _p4_stack_global_reduce(mod, fn, "system")
            res = scan_pickle_bytes(raw, f"{mod}.pkl")
            self.assertTrue(any(f.rule_id == "MS005" for f in res.findings), mod)

    def test_detects_inst_opcode(self) -> None:
        raw = _p0_inst("os", "system", "id")
        res = scan_pickle_bytes(raw, "inst.pkl")
        self.assertTrue(any(f.rule_id == "MS001" for f in res.findings))

    def test_detects_inst_non_allowlisted_class(self) -> None:
        raw = _p0_inst("custom_pkg", "EvilLoader", "x")
        res = scan_pickle_bytes(raw, "inst_custom.pkl")
        self.assertTrue(any(f.rule_id == "MS007" for f in res.findings))

    def test_detects_obj_opcode(self) -> None:
        # MARK, GLOBAL os.system, STRING 'id', OBJ, STOP
        raw = b"(cos\nsystem\nS'id'\no."
        res = scan_pickle_bytes(raw, "obj.pkl")
        self.assertTrue(any(f.rule_id == "MS001" for f in res.findings))

    def test_detects_newobj_and_newobj_ex(self) -> None:
        # PROTO 4, STACK_GLOBAL subprocess.Popen, TUPLE1 'sh', NEWOBJ, STOP
        raw = b"\x80\x04\x8c\x0asubprocess\x8c\x05Popen\x93\x8c\x02sh\x85\x81."
        res = scan_pickle_bytes(raw, "newobj.pkl")
        self.assertTrue(any(f.rule_id == "MS001" for f in res.findings))

        # NEWOBJ_EX: class, args, kwargs, \x92
        raw_ex = b"\x80\x04\x8c\x0asubprocess\x8c\x05Popen\x93\x8c\x02sh\x85}\x92."
        res_ex = scan_pickle_bytes(raw_ex, "newobj_ex.pkl")
        self.assertTrue(any(f.rule_id == "MS001" for f in res_ex.findings))

    def test_detects_build_dunder_mutation(self) -> None:
        # Empty dict, then dict with '__reduce__' key, BUILD, STOP
        raw = b"\x80\x04}\x8c\x0a__reduce__\x8c\x04evil\x73b."
        # Construct properly: target={}, state={'__reduce__': 'evil'}, BUILD
        raw = b"\x80\x04}}\x8c\x0a__reduce__\x8c\x04evilsb."
        res = scan_pickle_bytes(raw, "build.pkl")
        self.assertTrue(any(f.rule_id == "MS007" for f in res.findings))

    def test_detects_ext1_opaque_extension(self) -> None:
        raw = b"\x80\x04\x82\x01."
        res = scan_pickle_bytes(raw, "ext.pkl")
        self.assertTrue(any(f.rule_id == "MS006" for f in res.findings))

    def test_resolves_memoized_stack_global(self) -> None:
        # PROTO 4, SHORT_BINUNICODE 'os', MEMOIZE (0), SHORT_BINUNICODE 'system', MEMOIZE (1), POP, POP, BINGET 0, BINGET 1, STACK_GLOBAL, STOP
        raw = b"\x80\x04\x8c\x02os\x94\x8c\x06system\x9400h\x00h\x01\x93."
        res = scan_pickle_bytes(raw, "memo.pkl")
        self.assertTrue(any(f.rule_id == "MS001" for f in res.findings))
        self.assertIn("os.system", res.imports)

    def test_detects_dynamic_unresolvable_stack_global(self) -> None:
        # Push int 1 and int 2 then STACK_GLOBAL -> non-string dynamic target
        raw = b"\x80\x04K\x01K\x02\x93."
        res = scan_pickle_bytes(raw, "dyn.pkl")
        self.assertTrue(any(f.rule_id == "MS005" for f in res.findings))

    def test_detects_truncated_pickle_and_opcode_limit(self) -> None:
        res_trunc = scan_pickle_bytes(b"\x80\x04\x8c\x05hello", "trunc.pkl")
        self.assertTrue(any(f.rule_id == "MS008" for f in res_trunc.findings))

        res_limit = scan_pickle_bytes(
            _p4_stack_global_reduce("os", "system", "id"),
            "limit.pkl",
            limits=ScanLimits(max_pickle_opcodes=3),
        )
        self.assertTrue(any(f.rule_id == "MS008" for f in res_limit.findings))

    def test_joblib_gzip_and_zlib_decompression(self) -> None:
        raw_pkl = _p4_stack_global_reduce("os", "system", "id")
        gz_bytes = gzip.compress(raw_pkl)
        zl_bytes = zlib.compress(raw_pkl)

        with tempfile.TemporaryDirectory() as td:
            p_gz = Path(td) / "model_gz.joblib"
            p_zl = Path(td) / "model_zl.joblib"
            p_gz.write_bytes(gz_bytes)
            p_zl.write_bytes(zl_bytes)

            r1 = scan_file(p_gz)
            r2 = scan_file(p_zl)
            self.assertTrue(any(f.rule_id == "MS001" for f in r1.findings))
            self.assertTrue(any(f.rule_id == "MS001" for f in r2.findings))


class TestPyTorchScanner(unittest.TestCase):
    def _make_zip(self, path: Path, entries: dict[str, bytes]) -> None:
        with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for name, content in entries.items():
                zf.writestr(name, content)

    def test_benign_pytorch_zip_has_no_high_or_critical(self) -> None:
        benign_pkl = pickle.dumps({"state_dict": {"layer1.weight": [0.1, 0.2]}}, protocol=4)
        with tempfile.TemporaryDirectory() as td:
            pt = Path(td) / "model.pt"
            self._make_zip(
                pt,
                {
                    "archive/version": b"3\n",
                    "archive/data.pkl": benign_pkl,
                    "archive/data/0": b"\x00" * 16,
                    "archive/data/1": b"\x00" * 16,
                },
            )
            res = scan_file(pt)
            self.assertEqual(res.format, "pytorch-zip")
            self.assertEqual(res.mbom.tensor_count, 2)
            # Only informational MS014 expected
            non_info = [f for f in res.findings if f.rule_id != "MS014"]
            self.assertEqual(non_info, [])

    def test_malicious_data_pkl_inside_pytorch_zip(self) -> None:
        evil_pkl = _p4_stack_global_reduce("subprocess", "check_output", "id")
        with tempfile.TemporaryDirectory() as td:
            pt = Path(td) / "evil.pt"
            self._make_zip(pt, {"archive/data.pkl": evil_pkl, "archive/data/0": b"\x00" * 8})
            res = scan_file(pt)
            self.assertTrue(any(f.rule_id == "MS001" for f in res.findings))
            self.assertIn("subprocess.check_output", res.mbom.detected_imports)

    def test_zip_slip_path_traversal_detected(self) -> None:
        benign_pkl = pickle.dumps({"ok": 1}, protocol=4)
        with tempfile.TemporaryDirectory() as td:
            pt = Path(td) / "slip.pt"
            self._make_zip(
                pt,
                {
                    "../escape.txt": b"boom",
                    "/etc/evil": b"boom",
                    "C:\\Windows\\evil.txt": b"boom",
                    "archive/data.pkl": benign_pkl,
                },
            )
            res = scan_file(pt)
            slip_findings = [f for f in res.findings if f.rule_id == "MS009"]
            self.assertEqual(len(slip_findings), 3)

    def test_zip_bomb_compression_ratio_detected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            pt = Path(td) / "bomb.pt"
            self._make_zip(
                pt,
                {
                    "archive/data/0": b"A" * (2 * 1024 * 1024),  # compresses ~1000x
                    "archive/data.pkl": pickle.dumps({"ok": 1}),
                },
            )
            res = scan_file(pt)
            self.assertTrue(any(f.rule_id == "MS010" for f in res.findings))

    def test_unexpected_bundled_scripts_and_binaries(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            pt = Path(td) / "scripts.pth"
            self._make_zip(
                pt,
                {
                    "archive/data.pkl": pickle.dumps({"ok": 1}),
                    "archive/payload.sh": b"#!/bin/sh\nid\n",
                    "archive/helper.py": b"print('hi')",
                    "archive/libevil.so": b"\x7fELF",
                    "archive/dropper.exe": b"MZ",
                },
            )
            res = scan_file(pt)
            ms011 = [f for f in res.findings if f.rule_id == "MS011"]
            self.assertEqual(len(ms011), 4)

    def test_torchscript_code_benign_vs_malicious(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            pt_ok = Path(td) / "ts_ok.pt"
            self._make_zip(
                pt_ok,
                {
                    "archive/data.pkl": pickle.dumps({"ok": 1}),
                    "archive/code/__torch__.py": b"class Net(Module):\n  def forward(self, x): return x\n",
                },
            )
            res_ok = scan_file(pt_ok)
            self.assertFalse(any(f.rule_id in ("MS011", "MS012") for f in res_ok.findings))

            pt_bad = Path(td) / "ts_bad.pt"
            self._make_zip(
                pt_bad,
                {
                    "archive/data.pkl": pickle.dumps({"ok": 1}),
                    "archive/code/__torch__.py": b"import os\nos.system('id')\n",
                },
            )
            res_bad = scan_file(pt_bad)
            self.assertTrue(any(f.rule_id == "MS012" for f in res_bad.findings))

    def test_legacy_non_zip_pytorch_pickle(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            pt = Path(td) / "legacy.ckpt"
            pt.write_bytes(_p4_stack_global_reduce("builtins", "eval", "__import__('os').system('id')"))
            res = scan_file(pt)
            self.assertEqual(res.format, "pytorch-legacy-pickle")
            self.assertTrue(any(f.rule_id == "MS002" for f in res.findings))

    def test_corrupt_zip_pytorch_file(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            pt = Path(td) / "corrupt.pt"
            pt.write_bytes(b"PK\x03\x04corrupt_zip_bytes_here")
            res = scan_file(pt)
            self.assertTrue(any(f.rule_id == "MS013" for f in res.findings))


if __name__ == "__main__":
    unittest.main()
