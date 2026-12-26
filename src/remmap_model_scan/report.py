"""Report formatters (text, json, markdown, sarif 2.1.0, and MBOM) for remmap-model-scan."""

from __future__ import annotations

import json
from typing import Any

from . import __version__
from .model import FileScanResult, Finding, ModelBOM, Severity
from .rules import RULES

SARIF_SCHEMA = "https://json.schemastore.org/sarif-2.1.0.json"


def summarize_results(results: list[FileScanResult], findings: list[Finding]) -> dict[str, Any]:
    counts: dict[str, int] = {s.value: 0 for s in Severity}
    for f in findings:
        counts[f.severity.value] += 1
    return {
        "files_scanned": len(results),
        "total_findings": len(findings),
        "severity_counts": counts,
    }


def format_text(results: list[FileScanResult], findings: list[Finding], include_mbom: bool = False) -> str:
    summary = summarize_results(results, findings)
    lines: list[str] = [
        f"remmap-model-scan v{__version__}",
        f"Files scanned: {summary['files_scanned']} | Findings: {summary['total_findings']} "
        f"(critical={summary['severity_counts']['critical']}, high={summary['severity_counts']['high']}, "
        f"medium={summary['severity_counts']['medium']}, low={summary['severity_counts']['low']}, "
        f"info={summary['severity_counts']['info']})",
    ]
    if not findings:
        lines.append("No security findings detected.")
    else:
        lines.append("")
        for f in findings:
            loc = f" [{f.location}]" if f.location else ""
            lines.append(f"[{f.severity.value.upper()}] {f.rule_id} {f.file_path}{loc}")
            lines.append(f"  {f.message}")
            if f.evidence:
                lines.append(f"  Evidence: {f.evidence}")
            if f.remediation:
                lines.append(f"  Remediation: {f.remediation}")

    if include_mbom:
        lines.append("")
        lines.append("Model Bill of Materials (MBOM):")
        for res in results:
            if not res.mbom:
                continue
            b = res.mbom
            extra: list[str] = []
            if b.architecture:
                extra.append(f"arch={b.architecture}")
            if b.quantization:
                extra.append(f"quant={b.quantization}")
            if b.tensor_count is not None:
                extra.append(f"tensors={b.tensor_count}")
            extra_str = f" ({', '.join(extra)})" if extra else ""
            lines.append(
                f"  - {b.file_path} | format={b.format} | size={b.file_size_bytes}B | sha256={b.sha256[:16]}...{extra_str}"
            )
    return "\n".join(lines) + "\n"


def format_json(results: list[FileScanResult], findings: list[Finding]) -> str:
    payload = {
        "tool": "remmap-model-scan",
        "version": __version__,
        "summary": summarize_results(results, findings),
        "findings": [f.to_dict() for f in findings],
        "mbom": [r.mbom.to_dict() for r in results if r.mbom is not None],
    }
    return json.dumps(payload, indent=2) + "\n"


def format_markdown(results: list[FileScanResult], findings: list[Finding], include_mbom: bool = True) -> str:
    summary = summarize_results(results, findings)
    counts = summary["severity_counts"]
    lines: list[str] = [
        "# RemMap Model Scan Report",
        "",
        f"- **Tool:** `remmap-model-scan` v{__version__}",
        f"- **Files scanned:** {summary['files_scanned']}",
        f"- **Total findings:** {summary['total_findings']} "
        f"(Critical: {counts['critical']}, High: {counts['high']}, Medium: {counts['medium']}, Low: {counts['low']}, Info: {counts['info']})",
        "",
    ]

    if findings:
        lines.extend([
            "## Findings",
            "",
            "| Severity | Rule | File | Location | Message |",
            "| --- | --- | --- | --- | --- |",
        ])
        for f in findings:
            msg = f.message.replace("|", "\\|").replace("\n", " ")
            loc = f.location.replace("|", "\\|")
            lines.append(f"| **{f.severity.value.upper()}** | `{f.rule_id}` | `{f.file_path}` | `{loc}` | {msg} |")
        lines.append("")
    else:
        lines.extend(["## Findings", "", "No security findings detected.", ""])

    if include_mbom and any(r.mbom for r in results):
        lines.extend([
            "## Model Bill of Materials (MBOM)",
            "",
            "| File | Format | Size (bytes) | Tensors | Architecture | Quantization | SHA-256 (prefix) | Status |",
            "| --- | --- | ---: | ---: | --- | --- | --- | --- |",
        ])
        for r in results:
            b = r.mbom
            if not b:
                continue
            status = str(b.risk_summary.get("status", "unknown"))
            tensors = str(b.tensor_count) if b.tensor_count is not None else "-"
            arch = b.architecture or "-"
            quant = b.quantization or "-"
            lines.append(
                f"| `{b.file_path}` | {b.format} | {b.file_size_bytes} | {tensors} | {arch} | {quant} | `{b.sha256[:16]}` | {status} |"
            )
        lines.append("")

    return "\n".join(lines) + "\n"


def format_sarif(results: list[FileScanResult], findings: list[Finding]) -> str:
    """Render findings in SARIF 2.1.0 format."""
    used_rules = {f.rule_id for f in findings}
    rule_entries = []
    for rule_id in sorted(used_rules or set(RULES.keys())):
        rule = RULES.get(rule_id)
        if not rule:
            continue
        rule_entries.append({
            "id": rule.id,
            "name": rule.title,
            "shortDescription": {"text": rule.title},
            "fullDescription": {"text": rule.description},
            "help": {"text": rule.remediation},
            "defaultConfiguration": {"level": rule.severity.sarif_level},
            "properties": {
                "category": rule.category,
                "severity": rule.severity.value,
                "tags": ["security", "ai-ml", "model-scan", rule.category, rule.cwe],
            },
        })

    sarif_results = []
    for f in findings:
        sarif_results.append({
            "ruleId": f.rule_id,
            "level": f.severity.sarif_level,
            "message": {"text": f.message},
            "locations": [
                {
                    "physicalLocation": {
                        "artifactLocation": {"uri": f.file_path},
                    },
                    "logicalLocations": [
                        {"fullyQualifiedName": f.location or f.file_path}
                    ],
                }
            ],
            "partialFingerprints": {"primaryLocationLineHash": f.fingerprint},
            "properties": {
                "severity": f.severity.value,
                "evidence": f.evidence,
                "remediation": f.remediation,
                "cwe": f.cwe,
            },
        })

    sarif = {
        "$schema": SARIF_SCHEMA,
        "version": "2.1.0",
        "runs": [
            {
                "tool": {
                    "driver": {
                        "name": "remmap-model-scan",
                        "version": __version__,
                        "informationUri": "https://github.com/remmapai/remmap-model-scan",
                        "rules": rule_entries,
                    }
                },
                "results": sarif_results,
            }
        ],
    }
    return json.dumps(sarif, indent=2) + "\n"


def format_mbom(mboms: list[ModelBOM], fmt: str = "json") -> str:
    if fmt == "json":
        payload = {
            "schema": "remmap-mbom/v1",
            "tool": "remmap-model-scan",
            "version": __version__,
            "models": [m.to_dict() for m in mboms],
        }
        return json.dumps(payload, indent=2) + "\n"
    if fmt == "markdown":
        lines = [
            "# Model Bill of Materials (MBOM)",
            "",
            "| File | Format | Size (bytes) | Tensors | Architecture | Quantization | SHA-256 |",
            "| --- | --- | ---: | ---: | --- | --- | --- |",
        ]
        for b in mboms:
            lines.append(
                f"| `{b.file_path}` | {b.format} | {b.file_size_bytes} | "
                f"{b.tensor_count if b.tensor_count is not None else '-'} | "
                f"{b.architecture or '-'} | {b.quantization or '-'} | `{b.sha256}` |"
            )
        return "\n".join(lines) + "\n"
    lines = [f"Model Bill of Materials ({len(mboms)} artifact(s)):"]
    for b in mboms:
        lines.append(
            f"- {b.file_path} | format={b.format} | size={b.file_size_bytes}B | sha256={b.sha256} | "
            f"tensors={b.tensor_count} | arch={b.architecture} | quant={b.quantization}"
        )
    return "\n".join(lines) + "\n"
