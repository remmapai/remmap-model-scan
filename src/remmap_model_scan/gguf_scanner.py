"""Safe static GGUF (.gguf) binary header and KV metadata parser."""

from __future__ import annotations

import io
from pathlib import Path
import re
import struct
from typing import Any

from .metadata_checks import scan_metadata_for_injection_and_obfuscation
from .model import Finding, ModelBOM, ScanLimits
from .rules import RULES

GGUF_MAGIC = b"GGUF"

# GGUF metadata value types (spec v2/v3)
_GGUF_TYPE_UINT8 = 0
_GGUF_TYPE_INT8 = 1
_GGUF_TYPE_UINT16 = 2
_GGUF_TYPE_INT16 = 3
_GGUF_TYPE_UINT32 = 4
_GGUF_TYPE_INT32 = 5
_GGUF_TYPE_FLOAT32 = 6
_GGUF_TYPE_BOOL = 7
_GGUF_TYPE_STRING = 8
_GGUF_TYPE_ARRAY = 9
_GGUF_TYPE_UINT64 = 10
_GGUF_TYPE_INT64 = 11
_GGUF_TYPE_FLOAT64 = 12

_SCALAR_STRUCT: dict[int, tuple[str, int]] = {
    _GGUF_TYPE_UINT8: ("<B", 1),
    _GGUF_TYPE_INT8: ("<b", 1),
    _GGUF_TYPE_UINT16: ("<H", 2),
    _GGUF_TYPE_INT16: ("<h", 2),
    _GGUF_TYPE_UINT32: ("<I", 4),
    _GGUF_TYPE_INT32: ("<i", 4),
    _GGUF_TYPE_FLOAT32: ("<f", 4),
    _GGUF_TYPE_BOOL: ("<?", 1),
    _GGUF_TYPE_UINT64: ("<Q", 8),
    _GGUF_TYPE_INT64: ("<q", 8),
    _GGUF_TYPE_FLOAT64: ("<d", 8),
}

_GGUF_FILE_TYPES: dict[int, str] = {
    0: "ALL_F32",
    1: "MOSTLY_F16",
    2: "MOSTLY_Q4_0",
    3: "MOSTLY_Q4_1",
    7: "MOSTLY_Q8_0",
    8: "MOSTLY_Q5_0",
    9: "MOSTLY_Q5_1",
    10: "MOSTLY_Q2_K",
    11: "MOSTLY_Q3_K_S",
    12: "MOSTLY_Q3_K_M",
    13: "MOSTLY_Q3_K_L",
    14: "MOSTLY_Q4_K_S",
    15: "MOSTLY_Q4_K_M",
    16: "MOSTLY_Q5_K_S",
    17: "MOSTLY_Q5_K_M",
    18: "MOSTLY_Q6_K",
    19: "MOSTLY_IQ2_XXS",
    20: "MOSTLY_IQ2_XS",
    21: "MOSTLY_Q2_K_S",
    22: "MOSTLY_IQ3_XS",
    23: "MOSTLY_IQ3_XXS",
    24: "MOSTLY_IQ1_S",
    25: "MOSTLY_IQ4_NL",
    26: "MOSTLY_IQ3_S",
    27: "MOSTLY_IQ3_M",
    28: "MOSTLY_IQ2_S",
    29: "MOSTLY_IQ2_M",
    30: "MOSTLY_IQ4_XS",
    31: "MOSTLY_IQ1_M",
    32: "MOSTLY_BF16",
}

_KNOWN_VOCAB_ARRAY_KEYS: set[str] = {
    "tokenizer.ggml.tokens",
    "tokenizer.ggml.merges",
    "tokenizer.ggml.added_tokens",
}

_STRING_ARRAY_INSPECT_LIMIT = 256

_JINJA_SSTI_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("dunder_introspection", re.compile(r"__(?:class|mro|base|bases|subclasses|globals|builtins|import|init|dict|code)__")),
    ("jinja_gadget", re.compile(r"\b(?:cycler|joiner|namespace|lipsum)\s*\.\s*__(?:init|globals)__")),
    ("attr_filter_dunder", re.compile(r"\|\s*attr\s*\(\s*['\"]__")),
    ("python_exec", re.compile(r"\b(?:os\.popen|os\.system|subprocess\.|eval\s*\(|exec\s*\(|__import__\s*\(|popen\s*\()")),
)

_META_SUSPICIOUS_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("shell_or_script", re.compile(r"(?:<\s*script\b|javascript:|os\.system|subprocess\.|\bcurl\s+https?://|\bwget\s+https?://)", re.IGNORECASE)),
)


class _GGUFParseError(Exception):
    pass


class _GGUFLimitError(Exception):
    pass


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


def _read_exact(fh: io.BufferedReader, n: int) -> bytes:
    buf = fh.read(n)
    if len(buf) != n:
        raise _GGUFParseError(f"Unexpected EOF: needed {n} bytes, got {len(buf)}")
    return buf


def _read_string(fh: io.BufferedReader, limits: ScanLimits) -> str:
    (length,) = struct.unpack("<Q", _read_exact(fh, 8))
    if length > limits.max_gguf_string_bytes:
        raise _GGUFLimitError(f"GGUF string length {length} exceeds limit {limits.max_gguf_string_bytes}")
    raw = _read_exact(fh, length)
    return raw.decode("utf-8", errors="replace")


def _read_value(
    fh: io.BufferedReader,
    vtype: int,
    limits: ScanLimits,
    key: str = "",
    oversized_string_arrays: list[tuple[str, int]] | None = None,
    depth: int = 0,
) -> Any:
    if depth > 4:
        raise _GGUFLimitError("GGUF nested array depth exceeded safety limit")
    if vtype in _SCALAR_STRUCT:
        fmt, size = _SCALAR_STRUCT[vtype]
        return struct.unpack(fmt, _read_exact(fh, size))[0]
    if vtype == _GGUF_TYPE_STRING:
        return _read_string(fh, limits)
    if vtype == _GGUF_TYPE_ARRAY:
        elem_type, count = struct.unpack("<IQ", _read_exact(fh, 12))
        if count > limits.max_gguf_array_len:
            raise _GGUFLimitError(f"GGUF array length {count} exceeds limit {limits.max_gguf_array_len}")
        # Fast-skip large scalar arrays without allocating millions of Python objects
        if elem_type in _SCALAR_STRUCT and count > _STRING_ARRAY_INSPECT_LIMIT:
            _, size = _SCALAR_STRUCT[elem_type]
            skip_bytes = count * size
            fh.seek(skip_bytes, io.SEEK_CUR)
            return f"<array[{count}] type={elem_type}>"
        if elem_type == _GGUF_TYPE_STRING and count > _STRING_ARRAY_INSPECT_LIMIT:
            if key in _KNOWN_VOCAB_ARRAY_KEYS:
                for _ in range(count):
                    (slen,) = struct.unpack("<Q", _read_exact(fh, 8))
                    if slen > limits.max_gguf_string_bytes:
                        raise _GGUFLimitError(f"GGUF array string length {slen} exceeds limit")
                    fh.seek(slen, io.SEEK_CUR)
                return f"<vocab_array[{count}]>"
            # Non-vocab oversized string array: flag it and still inspect the first 256 entries
            if oversized_string_arrays is not None:
                oversized_string_arrays.append((key, count))
            sampled: list[str] = []
            for idx in range(count):
                if idx < _STRING_ARRAY_INSPECT_LIMIT:
                    sampled.append(_read_string(fh, limits))
                else:
                    (slen,) = struct.unpack("<Q", _read_exact(fh, 8))
                    if slen > limits.max_gguf_string_bytes:
                        raise _GGUFLimitError(f"GGUF array string length {slen} exceeds limit")
                    fh.seek(slen, io.SEEK_CUR)
            return sampled
        return [
            _read_value(fh, elem_type, limits, key=key, oversized_string_arrays=oversized_string_arrays, depth=depth + 1)
            for _ in range(count)
        ]
    raise _GGUFParseError(f"Unknown GGUF metadata value type: {vtype}")


def _iter_strings(val: Any) -> list[str]:
    """Flatten a string or nested list of strings for inspection."""
    if isinstance(val, str):
        return [val]
    if isinstance(val, list):
        out: list[str] = []
        for item in val:
            out.extend(_iter_strings(item))
        return out
    return []


def scan_gguf_file(
    path: Path,
    sha256: str,
    file_size: int,
    limits: ScanLimits | None = None,
) -> tuple[list[Finding], ModelBOM]:
    """Parse GGUF binary header and KV metadata statically."""
    limits = limits or ScanLimits()
    file_str = str(path)
    findings: list[Finding] = []
    metadata: dict[str, Any] = {}
    tensor_count: int | None = None
    architecture: str | None = None
    quantization: str | None = None

    with path.open("rb") as fh:
        try:
            magic = _read_exact(fh, 4)
            if magic != GGUF_MAGIC:
                findings.append(
                    _make_finding(
                        "MS027",
                        file_str,
                        f"Invalid GGUF magic bytes (expected b'GGUF', got {magic!r}).",
                        "gguf:header",
                        magic.hex(),
                    )
                )
                return findings, ModelBOM(file_path=file_str, sha256=sha256, format="gguf", file_size_bytes=file_size)

            (version,) = struct.unpack("<I", _read_exact(fh, 4))
            metadata["gguf_version"] = version
            if version not in (2, 3):
                findings.append(
                    _make_finding(
                        "MS027",
                        file_str,
                        f"Unsupported GGUF version {version} (expected 2 or 3).",
                        "gguf:version",
                        f"version={version}",
                    )
                )

            tensor_count, kv_count = struct.unpack("<QQ", _read_exact(fh, 16))
            metadata["metadata_kv_count"] = kv_count

            if kv_count > limits.max_gguf_kv_count:
                findings.append(
                    _make_finding(
                        "MS028",
                        file_str,
                        f"GGUF metadata KV count ({kv_count}) exceeds safety limit ({limits.max_gguf_kv_count}).",
                        "gguf:kv_count",
                        f"kv_count={kv_count}",
                    )
                )
                return findings, ModelBOM(
                    file_path=file_str,
                    sha256=sha256,
                    format="gguf",
                    file_size_bytes=file_size,
                    tensor_count=tensor_count,
                    metadata=metadata,
                )

            oversized_string_arrays: list[tuple[str, int]] = []

            for _idx in range(kv_count):
                key = _read_string(fh, limits)
                (vtype,) = struct.unpack("<I", _read_exact(fh, 4))
                val = _read_value(
                    fh,
                    vtype,
                    limits,
                    key=key,
                    oversized_string_arrays=oversized_string_arrays,
                )

                if key == "general.architecture" and isinstance(val, str):
                    architecture = val
                elif key == "general.name" and isinstance(val, str):
                    metadata["model_name"] = val
                elif key == "general.file_type" and isinstance(val, int):
                    quantization = _GGUF_FILE_TYPES.get(val, f"FILE_TYPE_{val}")
                    metadata["file_type_id"] = val
                elif key == "general.quantization_version":
                    metadata["quantization_version"] = val

                str_values = _iter_strings(val)
                if not str_values:
                    continue

                if "chat_template" in key.lower():
                    metadata["has_chat_template"] = True
                    for s_idx, text in enumerate(str_values):
                        loc = f"gguf:kv:{key}" if len(str_values) == 1 else f"gguf:kv:{key}[{s_idx}]"
                        for label, pat in _JINJA_SSTI_PATTERNS:
                            m = pat.search(text)
                            if m:
                                findings.append(
                                    _make_finding(
                                        "MS025",
                                        file_str,
                                        f"GGUF key '{key}' contains Jinja2 SSTI / code execution pattern ({label}).",
                                        loc,
                                        m.group(0)[:120],
                                        {"key": key, "pattern": label},
                                    )
                                )
                        findings.extend(
                            scan_metadata_for_injection_and_obfuscation(text, file_str, loc, key)
                        )
                elif key not in _KNOWN_VOCAB_ARRAY_KEYS:
                    for s_idx, text in enumerate(str_values):
                        loc = f"gguf:kv:{key}" if len(str_values) == 1 else f"gguf:kv:{key}[{s_idx}]"
                        for label, pat in _META_SUSPICIOUS_PATTERNS:
                            m = pat.search(text)
                            if m:
                                findings.append(
                                    _make_finding(
                                        "MS026",
                                        file_str,
                                        f"GGUF metadata key '{key}' contains suspicious {label} pattern.",
                                        loc,
                                        m.group(0)[:120],
                                        {"key": key, "pattern": label},
                                    )
                                )
                        findings.extend(
                            scan_metadata_for_injection_and_obfuscation(text, file_str, loc, key)
                        )

            for arr_key, arr_count in oversized_string_arrays:
                findings.append(
                    _make_finding(
                        "MS028",
                        file_str,
                        f"GGUF string array '{arr_key}' has {arr_count} entries (> {_STRING_ARRAY_INSPECT_LIMIT}); only the first {_STRING_ARRAY_INSPECT_LIMIT} entries were inspected.",
                        f"gguf:kv:{arr_key}",
                        f"array_len={arr_count}",
                        {"key": arr_key, "array_len": arr_count},
                    )
                )
        except _GGUFLimitError as exc:
            findings.append(
                _make_finding(
                    "MS028",
                    file_str,
                    str(exc),
                    "gguf:kv",
                    str(exc)[:120],
                )
            )
        except (_GGUFParseError, struct.error, OSError) as exc:
            findings.append(
                _make_finding(
                    "MS027",
                    file_str,
                    f"Malformed or truncated GGUF binary header/KV section: {exc}",
                    "gguf:header",
                    str(exc)[:120],
                )
            )

    mbom = ModelBOM(
        file_path=file_str,
        sha256=sha256,
        format="gguf",
        file_size_bytes=file_size,
        tensor_count=tensor_count,
        architecture=architecture,
        quantization=quantization,
        metadata=metadata,
    )
    return findings, mbom
