"""Command-line interface for remmap-model-scan."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from . import __version__
from .baseline import filter_baseline, git_changed_files, load_baseline, write_baseline
from .engine import scan_paths
from .mcp_server import serve_stdio
from .model import Finding, Severity
from .report import format_json, format_markdown, format_mbom, format_sarif, format_text
from .rules import RULES


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="remmap-model-scan",
        description="Static security scanner and Model Bill of Materials (MBOM) generator for AI/ML model files.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("--mcp", action="store_true", help="Start offline stdio MCP server")

    sub = parser.add_subparsers(dest="command")

    scan_p = sub.add_parser("scan", help="Scan model file(s) or directories")
    scan_p.add_argument("paths", nargs="+", help="Model file(s) or directory paths to scan")
    scan_p.add_argument(
        "--format",
        dest="fmt",
        choices=["text", "json", "markdown", "sarif"],
        default="text",
        help="Output format (default: text)",
    )
    scan_p.add_argument("--mbom", action="store_true", help="Include Model Bill of Materials in text output (always included in json/markdown)")
    scan_p.add_argument("--output", "-o", help="Write report to file instead of stdout")
    scan_p.add_argument("--baseline", help="Path to baseline JSON file of accepted finding fingerprints")
    scan_p.add_argument("--write-baseline", help="Write current finding fingerprints to a baseline JSON file")
    scan_p.add_argument(
        "--fail-on",
        choices=["critical", "high", "medium", "low", "info", "none"],
        default="high",
        help="Minimum severity to exit non-zero (default: high)",
    )
    scan_p.add_argument("--changed-since", help="Scan only files changed since git ref")
    scan_p.add_argument("--ignore", action="append", default=[], help="Rule ID to ignore (repeatable)")

    mbom_p = sub.add_parser("mbom", help="Generate Model Bill of Materials (MBOM) for model file(s)")
    mbom_p.add_argument("paths", nargs="+", help="Model file(s) or directories")
    mbom_p.add_argument("--format", dest="fmt", choices=["json", "markdown", "text"], default="json")
    mbom_p.add_argument("--output", "-o", help="Write MBOM to file instead of stdout")

    rules_p = sub.add_parser("list-rules", help="List all static model security rules")
    rules_p.add_argument("--format", dest="fmt", choices=["text", "json"], default="text")

    sub.add_parser("mcp-server", help="Start offline stdio MCP server (JSON-RPC 2.0)")
    return parser


def _should_fail(findings: list[Finding], fail_on: str) -> bool:
    if fail_on == "none":
        return False
    threshold = Severity.from_str(fail_on).rank
    return any(f.severity.rank >= threshold for f in findings)


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.mcp or args.command == "mcp-server":
        return serve_stdio()

    if args.command == "list-rules":
        if args.fmt == "json":
            sys.stdout.write(json.dumps([r.to_dict() for r in RULES.values()], indent=2) + "\n")
        else:
            for r in RULES.values():
                sys.stdout.write(f"{r.id} [{r.severity.value.upper():8s}] ({r.category}) {r.title}\n")
        return 0

    if args.command == "mbom":
        try:
            results = scan_paths(args.paths)
        except (FileNotFoundError, OSError, ValueError) as exc:
            sys.stderr.write(f"error: {exc}\n")
            return 2
        mboms = [r.mbom for r in results if r.mbom is not None]
        out = format_mbom(mboms, args.fmt)
        if args.output:
            Path(args.output).write_text(out, encoding="utf-8")
        else:
            sys.stdout.write(out)
        return 0

    if args.command == "scan":
        baseline_fps: set[str] | None = None
        changed_set: set[Path] | None = None
        ignored = {x.upper() for x in args.ignore}

        try:
            if args.baseline:
                baseline_fps = load_baseline(Path(args.baseline))
            if args.changed_since:
                changed_set = git_changed_files(args.changed_since)
            results = scan_paths(args.paths, changed_set=changed_set)
        except (FileNotFoundError, OSError, ValueError, RuntimeError) as exc:
            sys.stderr.write(f"error: {exc}\n")
            return 2

        all_findings: list[Finding] = []
        for res in results:
            filtered = [f for f in res.findings if f.rule_id.upper() not in ignored]
            filtered = filter_baseline(filtered, baseline_fps)
            res.findings = filtered
            all_findings.extend(filtered)

        if args.write_baseline:
            count = write_baseline(Path(args.write_baseline), all_findings)
            sys.stderr.write(f"Wrote {count} finding fingerprint(s) to {args.write_baseline}\n")

        if args.fmt == "json":
            out = format_json(results, all_findings)
        elif args.fmt == "markdown":
            out = format_markdown(results, all_findings, include_mbom=True)
        elif args.fmt == "sarif":
            out = format_sarif(results, all_findings)
        else:
            out = format_text(results, all_findings, include_mbom=args.mbom)

        if args.output:
            Path(args.output).write_text(out, encoding="utf-8")
        else:
            sys.stdout.write(out)

        return 1 if _should_fail(all_findings, args.fail_on) else 0

    parser.print_help()
    return 0
