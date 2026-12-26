"""Offline stdio MCP server (JSON-RPC 2.0, newline-delimited) for remmap-model-scan."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

from . import __version__
from .engine import scan_directory, scan_file, scan_paths
from .report import summarize_results
from .rules import RULES

PROTOCOL_VERSION = "2024-11-05"

TOOLS: list[dict[str, Any]] = [
    {
        "name": "scan_model_file",
        "description": (
            "Statically scan a local AI/ML model file (Pickle, PyTorch, Keras .keras/.h5, Safetensors, GGUF) "
            "without executing code or unpickling, returning security findings and a Model Bill of Materials (MBOM)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path to a local model file"},
            },
            "required": ["path"],
        },
    },
    {
        "name": "scan_model_directory",
        "description": (
            "Statically scan all supported AI/ML model files in a local directory, returning summary counts, findings, and MBOMs."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path to a local directory containing model files"},
            },
            "required": ["path"],
        },
    },
    {
        "name": "generate_mbom",
        "description": (
            "Generate a Model Bill of Materials (MBOM) with SHA-256 hash, format, tensor count, architecture, quantization, and detected imports/layers."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path to a local model file or directory"},
            },
            "required": ["path"],
        },
    },
    {
        "name": "list_rules",
        "description": "List all static security rules supported by remmap-model-scan.",
        "inputSchema": {"type": "object", "properties": {}},
    },
]


def _call_tool(name: str, args: dict[str, Any]) -> dict[str, Any]:
    if name == "scan_model_file":
        p = Path(str(args.get("path", "")))
        res = scan_file(p)
        return res.to_dict()
    if name == "scan_model_directory":
        p = Path(str(args.get("path", "")))
        if not p.is_dir():
            raise ValueError(f"Directory not found: {p}")
        results = scan_directory(p)
        findings = [f for r in results for f in r.findings]
        return {
            "summary": summarize_results(results, findings),
            "findings": [f.to_dict() for f in findings],
            "mbom": [r.mbom.to_dict() for r in results if r.mbom is not None],
        }
    if name == "generate_mbom":
        p = Path(str(args.get("path", "")))
        results = scan_paths([p])
        return {
            "schema": "remmap-mbom/v1",
            "models": [r.mbom.to_dict() for r in results if r.mbom is not None],
        }
    if name == "list_rules":
        return {"rules": [r.to_dict() for r in RULES.values()]}
    raise ValueError(f"Unknown tool: {name}")


def handle_request(req: dict[str, Any]) -> dict[str, Any] | None:
    req_id = req.get("id")
    method = req.get("method")
    params = req.get("params") or {}

    if method == "notifications/initialized":
        return None
    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "remmap-model-scan", "version": __version__},
            },
        }
    if method == "ping":
        return {"jsonrpc": "2.0", "id": req_id, "result": {}}
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}}
    if method == "tools/call":
        tool_name = str(params.get("name", ""))
        tool_args = params.get("arguments") or {}
        try:
            data = _call_tool(tool_name, tool_args)
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(data, indent=2)}],
                    "isError": False,
                },
            }
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": f"error: {exc}"}],
                    "isError": True,
                },
            }
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def serve_stdio() -> int:
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError as exc:
            resp = {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32700, "message": f"Parse error: {exc}"},
            }
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()
            continue

        resp = handle_request(req)
        if resp is not None:
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()
    return 0


def main() -> int:
    return serve_stdio()
