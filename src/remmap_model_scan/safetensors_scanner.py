"""Safe static Safetensors (.safetensors) binary header parser and validator."""

from __future__ import annotations

import json
import math
from pathlib import Path
import re
import struct
from typing import Any

from .metadata_checks import scan_metadata_for_injection_and_obfuscation
from .model import Finding, ModelBOM, ScanLimits
from .rules import RULES

# Standard Safetensors dtype sizes in bytes (bit-level types handled via byte ceiling or exact bytes)
_DTYPE_BYTES: dict[str, int] = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E5M2": 1,
    "F8_E4M3": 1,
    "I16": 2,
    "U16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "U32": 4,
    "F32": 4,
    "F64": 8,
    "I64": 8,
    "U64": 8,
    "C64": 8,
}

_SUSPICIOUS_META_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("url", re.compile(r"https?://[^\s\"'<>]+", re.IGNORECASE)),
    ("script_tag", re.compile(r"<\s*script\b|javascript:", re.IGNORECASE)),
    ("shell_or_exec", re.compile(r"(?:#!/|os\.system|subprocess\.|\beval\s*\(|\bexec\s*\(|\bcurl\s+https?://|\bwget\s+https?://)", re.IGNORECASE)),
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


def scan_safetensors_file(
    path: Path,
    sha256: str,
    file_size: int,
    limits: ScanLimits | None = None,
) -> tuple[list[Finding], ModelBOM]:
    """Parse and validate a Safetensors binary header without loading tensor weights."""
    limits = limits or ScanLimits()
    file_str = str(path)
    findings: list[Finding] = []
    metadata: dict[str, Any] = {}
    tensor_count: int | None = None

    if file_size < 8:
        findings.append(
            _make_finding(
                "MS021",
                file_str,
                f"Safetensors file is truncated ({file_size} bytes < 8-byte header length prefix).",
                "safetensors:header_len",
                f"size={file_size}",
            )
        )
        return findings, ModelBOM(file_path=file_str, sha256=sha256, format="safetensors", file_size_bytes=file_size)

    with path.open("rb") as fh:
        raw_len = fh.read(8)
        (header_len,) = struct.unpack("<Q", raw_len)

        if header_len == 0 or header_len > limits.max_safetensors_header_bytes or (8 + header_len) > file_size:
            findings.append(
                _make_finding(
                    "MS021",
                    file_str,
                    f"Invalid Safetensors header length ({header_len} bytes; file size={file_size}, limit={limits.max_safetensors_header_bytes}).",
                    "safetensors:header_len",
                    f"header_len={header_len}",
                )
            )
            return findings, ModelBOM(file_path=file_str, sha256=sha256, format="safetensors", file_size_bytes=file_size)

        header_bytes = fh.read(header_len)

    try:
        header = json.loads(header_bytes.decode("utf-8"))
        if not isinstance(header, dict):
            raise ValueError("Header JSON must be an object")
    except Exception as exc:
        findings.append(
            _make_finding(
                "MS021",
                file_str,
                f"Safetensors JSON header could not be parsed: {exc}",
                "safetensors:header_json",
                str(exc)[:120],
            )
        )
        return findings, ModelBOM(file_path=file_str, sha256=sha256, format="safetensors", file_size_bytes=file_size)

    data_section_size = file_size - 8 - header_len
    intervals: list[tuple[int, int, str]] = []
    dtypes_seen: set[str] = set()
    total_params = 0
    t_count = 0

    for key, val in header.items():
        if key == "__metadata__":
            if isinstance(val, dict):
                metadata["__metadata__"] = val
                for mk, mv in val.items():
                    mv_str = str(mv)
                    for label, pat in _SUSPICIOUS_META_PATTERNS:
                        m = pat.search(mv_str)
                        if m:
                            findings.append(
                                _make_finding(
                                    "MS024",
                                    file_str,
                                    f"Safetensors __metadata__['{mk}'] contains suspicious {label} pattern.",
                                    f"safetensors:__metadata__.{mk}",
                                    m.group(0)[:120],
                                )
                            )
                    findings.extend(
                        scan_metadata_for_injection_and_obfuscation(
                            mv_str,
                            file_str,
                            f"safetensors:__metadata__.{mk}",
                            f"__metadata__.{mk}",
                        )
                    )
            continue

        t_count += 1
        if not isinstance(val, dict):
            findings.append(
                _make_finding(
                    "MS022",
                    file_str,
                    f"Tensor entry '{key}' is not a valid JSON object.",
                    f"safetensors:tensor:{key}",
                    str(type(val).__name__),
                )
            )
            continue

        dtype = val.get("dtype")
        shape = val.get("shape")
        offsets = val.get("data_offsets")

        if isinstance(dtype, str):
            dtypes_seen.add(dtype)

        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or not all(isinstance(x, int) and not isinstance(x, bool) for x in offsets)
        ):
            findings.append(
                _make_finding(
                    "MS022",
                    file_str,
                    f"Tensor '{key}' has invalid data_offsets format: {offsets!r}.",
                    f"safetensors:tensor:{key}",
                    repr(offsets)[:80],
                )
            )
            continue

        start, end = offsets
        if start < 0 or end < start or end > data_section_size:
            findings.append(
                _make_finding(
                    "MS022",
                    file_str,
                    f"Tensor '{key}' data_offsets [{start}, {end}] are out of bounds for data section size {data_section_size}.",
                    f"safetensors:tensor:{key}",
                    f"offsets=[{start},{end}] data_size={data_section_size}",
                )
            )
        else:
            intervals.append((start, end, key))

        # Validate shape * dtype size == (end - start)
        if isinstance(shape, list) and all(isinstance(d, int) and not isinstance(d, bool) and d >= 0 for d in shape):
            elems = math.prod(shape) if shape else 1
            total_params += elems
            if isinstance(dtype, str) and dtype in _DTYPE_BYTES:
                expected_bytes = elems * _DTYPE_BYTES[dtype]
                actual_bytes = end - start
                if actual_bytes != expected_bytes:
                    findings.append(
                        _make_finding(
                            "MS022",
                            file_str,
                            f"Tensor '{key}' byte span ({actual_bytes}) does not match shape {shape} * dtype {dtype} ({expected_bytes} bytes).",
                            f"safetensors:tensor:{key}",
                            f"actual={actual_bytes} expected={expected_bytes}",
                        )
                    )

    # Overlap check on sorted intervals
    intervals.sort(key=lambda item: (item[0], item[1]))
    for i in range(1, len(intervals)):
        prev_start, prev_end, prev_name = intervals[i - 1]
        curr_start, curr_end, curr_name = intervals[i]
        if curr_start < prev_end and (curr_end > curr_start) and (prev_end > prev_start):
            findings.append(
                _make_finding(
                    "MS023",
                    file_str,
                    f"Tensors '{prev_name}' [{prev_start}, {prev_end}] and '{curr_name}' [{curr_start}, {curr_end}] have overlapping byte ranges.",
                    f"safetensors:overlap:{curr_name}",
                    f"{prev_name} overlaps {curr_name}",
                )
            )

    tensor_count = t_count
    metadata["dtypes"] = sorted(dtypes_seen)
    metadata["total_parameters"] = total_params
    metadata["header_size_bytes"] = header_len

    mbom = ModelBOM(
        file_path=file_str,
        sha256=sha256,
        format="safetensors",
        file_size_bytes=file_size,
        tensor_count=tensor_count,
        metadata=metadata,
    )
    return findings, mbom
