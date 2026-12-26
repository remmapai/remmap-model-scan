"""Shared static checks for prompt injection and obfuscated payloads in model metadata."""

from __future__ import annotations

import base64
import re
from typing import Any

from .model import Finding
from .rules import RULES

_PROMPT_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "instruction_override",
        re.compile(
            r"\b(?:ignore|disregard|forget|bypass|override)\s+(?:all\s+|any\s+)?(?:previous|prior|above|earlier|system)\s+(?:instructions?|prompts?|rules?|directives?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "system_prompt_hijack",
        re.compile(
            r"\b(?:new\s+system\s+prompt|you\s+are\s+now\s+in\s+(?:developer|unrestricted|jailbreak)\s+mode|reveal\s+(?:your\s+)?system\s+prompt)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "exfiltration_directive",
        re.compile(
            r"\b(?:exfiltrate|leak|steal|send|post)\s+(?:all\s+)?(?:secrets?|credentials?|api\s*keys?|tokens?|passwords?|env(?:ironment)?\s+variables?)\b",
            re.IGNORECASE,
        ),
    ),
)

_BASE64_CANDIDATE_RE = re.compile(r"(?<![A-Za-z0-9+/=])[A-Za-z0-9+/]{24,}={0,2}(?![A-Za-z0-9+/=])")

_DECODED_DANGEROUS_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "decoded_code_exec",
        re.compile(
            r"(?:\bimport\s+(?:os|subprocess|socket|urllib|requests|ctypes)\b|\bos\.system\s*\(|\bsubprocess\.|\beval\s*\(|\bexec\s*\(|__import__\s*\()",
            re.IGNORECASE,
        ),
    ),
    (
        "decoded_shell_or_script",
        re.compile(
            r"(?:#!/bin/(?:ba)?sh|<\s*script\b|javascript:|\bcurl\s+https?://|\bwget\s+https?://|/bin/sh\s+-c|powershell\s+-)",
            re.IGNORECASE,
        ),
    ),
)


def _make_finding(
    rule_id: str,
    file_path: str,
    message: str,
    location: str,
    evidence: str,
    metadata: dict[str, Any] | None = None,
) -> Finding:
    rule = RULES[rule_id]
    return Finding(
        rule_id=rule.id,
        severity=rule.severity,
        title=rule.title,
        message=message,
        file_path=file_path,
        location=location,
        evidence=evidence,
        remediation=rule.remediation,
        cwe=rule.cwe,
        metadata=metadata or {},
    )


def scan_metadata_for_injection_and_obfuscation(
    text: str,
    file_path: str,
    location: str,
    key_name: str,
) -> list[Finding]:
    """Detect prompt-injection directives and base64-encoded dangerous payloads in metadata strings."""
    findings: list[Finding] = []
    if not text:
        return findings

    for label, pat in _PROMPT_INJECTION_PATTERNS:
        m = pat.search(text)
        if m:
            findings.append(
                _make_finding(
                    "MS036",
                    file_path,
                    f"Field '{key_name}' contains prompt-injection directive ({label}).",
                    location,
                    m.group(0)[:120],
                    {"key": key_name, "pattern": label},
                )
            )

    # Statically decode base64-like tokens (bounded to first 16 candidates and <= 8 KB each)
    for idx, match in enumerate(_BASE64_CANDIDATE_RE.finditer(text)):
        if idx >= 16:
            break
        token = match.group(0)
        if len(token) > 8192 or (len(token) % 4) not in (0, 2, 3):
            continue
        padded = token + "=" * ((4 - len(token) % 4) % 4)
        try:
            decoded_bytes = base64.b64decode(padded, validate=True)
        except Exception:
            continue
        if not decoded_bytes or len(decoded_bytes) < 8:
            continue
        # Require mostly printable ASCII/UTF-8 text
        printable = sum(1 for b in decoded_bytes if 9 <= b <= 13 or 32 <= b <= 126)
        if printable / len(decoded_bytes) < 0.85:
            continue
        decoded_text = decoded_bytes.decode("utf-8", errors="ignore")
        matched_decoded = False
        for label, pat in _DECODED_DANGEROUS_PATTERNS:
            dm = pat.search(decoded_text)
            if dm:
                findings.append(
                    _make_finding(
                        "MS036",
                        file_path,
                        f"Field '{key_name}' contains base64-encoded suspicious payload ({label}).",
                        location,
                        f"b64->{decoded_text[:100]}",
                        {"key": key_name, "pattern": label},
                    )
                )
                matched_decoded = True
                break
        if not matched_decoded:
            for label, pat in _PROMPT_INJECTION_PATTERNS:
                dm = pat.search(decoded_text)
                if dm:
                    findings.append(
                        _make_finding(
                            "MS036",
                            file_path,
                            f"Field '{key_name}' contains base64-encoded prompt-injection directive ({label}).",
                            location,
                            f"b64->{dm.group(0)[:100]}",
                            {"key": key_name, "pattern": f"b64_{label}"},
                        )
                    )
                    break

    return findings
