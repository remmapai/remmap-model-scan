"""Safe static ONNX (.onnx) protobuf wire scanner (pure Python stdlib)."""

from __future__ import annotations

from pathlib import Path
import posixpath
import re
from typing import Any, Iterator

from .metadata_checks import scan_metadata_for_injection_and_obfuscation
from .model import Finding, ModelBOM, ScanLimits
from .rules import RULES

_STANDARD_ONNX_DOMAINS: set[str] = {
    "",
    "ai.onnx",
    "ai.onnx.ml",
    "ai.onnx.training",
    "ai.onnx.preview.training",
    "ai.onnx.converters",
    "ai.onnx.contrib",
}

_SUSPICIOUS_ONNX_META_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("url", re.compile(r'https?://[^\s"\'<>]+', re.IGNORECASE)),
    (
        "shell_or_script",
        re.compile(
            r"(?:<\s*script\b|javascript:|os\.system|subprocess\.|\beval\s*\(|\bexec\s*\(|\bcurl\s+https?://|\bwget\s+https?://)",
            re.IGNORECASE,
        ),
    ),
)

_URI_SCHEME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*://")


class _ProtobufError(Exception):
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


def _read_varint(buf: memoryview, pos: int, end: int) -> tuple[int, int]:
    result = 0
    shift = 0
    while pos < end:
        byte = buf[pos]
        pos += 1
        result |= (byte & 0x7F) << shift
        if not (byte & 0x80):
            return result, pos
        shift += 7
        if shift > 70:
            raise _ProtobufError("Varint exceeds 10 bytes")
    raise _ProtobufError("Truncated varint in protobuf stream")


def _iter_fields(buf: memoryview, start: int = 0, end: int | None = None) -> Iterator[tuple[int, int, Any]]:
    """Yield (field_number, wire_type, value) from a protobuf message slice."""
    if end is None:
        end = len(buf)
    pos = start
    while pos < end:
        tag, pos = _read_varint(buf, pos, end)
        field_num = tag >> 3
        wire_type = tag & 0x07
        if field_num == 0:
            raise _ProtobufError("Invalid protobuf field number 0")
        if wire_type == 0:  # varint
            val, pos = _read_varint(buf, pos, end)
            yield field_num, wire_type, val
        elif wire_type == 1:  # 64-bit
            if pos + 8 > end:
                raise _ProtobufError("Truncated 64-bit protobuf field")
            yield field_num, wire_type, buf[pos : pos + 8]
            pos += 8
        elif wire_type == 2:  # length-delimited
            length, pos = _read_varint(buf, pos, end)
            if length < 0 or pos + length > end:
                raise _ProtobufError(f"Truncated length-delimited field (need {length} bytes)")
            yield field_num, wire_type, buf[pos : pos + length]
            pos += length
        elif wire_type == 5:  # 32-bit
            if pos + 4 > end:
                raise _ProtobufError("Truncated 32-bit protobuf field")
            yield field_num, wire_type, buf[pos : pos + 4]
            pos += 4
        else:
            raise _ProtobufError(f"Unsupported protobuf wire type {wire_type}")


def _decode_str(mv: memoryview) -> str:
    return bytes(mv).decode("utf-8", errors="replace")


def _is_unsafe_external_location(loc: str) -> str | None:
    """Return a reason string if an ONNX external_data location is unsafe, else None."""
    if not loc:
        return None
    if "\x00" in loc:
        return "null byte in external_data location"
    if _URI_SCHEME_RE.match(loc):
        return f"URI scheme in external_data location ({loc[:60]})"
    if loc.startswith("\\\\") or loc.startswith("//"):
        return "UNC or network path in external_data location"
    normalized = loc.replace("\\", "/")
    if normalized.startswith("/") or normalized.startswith("~"):
        return "absolute or home-relative path in external_data location"
    if len(normalized) >= 2 and normalized[1] == ":" and normalized[0].isalpha():
        return "Windows drive-letter absolute path in external_data location"
    parts = [p for p in normalized.split("/") if p]
    if ".." in parts:
        return "path traversal ('..') in external_data location"
    cleaned = posixpath.normpath(normalized)
    if cleaned.startswith("..") or cleaned.startswith("/"):
        return "normalized path escapes model directory"
    return None


def _parse_kv_entry(mv: memoryview) -> tuple[str, str]:
    key = ""
    val = ""
    for fnum, wtype, fval in _iter_fields(mv):
        if fnum == 1 and wtype == 2:
            key = _decode_str(fval)
        elif fnum == 2 and wtype == 2:
            val = _decode_str(fval)
    return key, val


def scan_onnx_file(
    path: Path,
    sha256: str,
    file_size: int,
    limits: ScanLimits | None = None,
) -> tuple[list[Finding], ModelBOM]:
    """Statically inspect an ONNX protobuf model without loading weights or external files."""
    limits = limits or ScanLimits()
    file_str = str(path)
    findings: list[Finding] = []
    metadata: dict[str, Any] = {}
    op_types: set[str] = set()
    opset_imports: list[dict[str, Any]] = []
    custom_domains_seen: set[str] = set()
    tensor_count = 0

    def _flag_custom_domain(domain: str, location: str) -> None:
        d = domain.strip()
        if not d or d in _STANDARD_ONNX_DOMAINS:
            return
        key = f"{location}:{d}"
        if key in custom_domains_seen:
            return
        custom_domains_seen.add(key)
        findings.append(
            _make_finding(
                "MS034",
                file_str,
                f"ONNX model references custom or non-standard operator domain '{d}'.",
                location,
                d,
                {"domain": d},
            )
        )

    def _check_meta_text(key: str, text: str, location: str) -> None:
        if not text:
            return
        for label, pat in _SUSPICIOUS_ONNX_META_PATTERNS:
            m = pat.search(text)
            if m:
                findings.append(
                    _make_finding(
                        "MS035",
                        file_str,
                        f"ONNX metadata '{key}' contains suspicious {label} pattern.",
                        location,
                        m.group(0)[:120],
                        {"key": key, "pattern": label},
                    )
                )
        findings.extend(scan_metadata_for_injection_and_obfuscation(text, file_str, location, key))

    def _scan_tensor(mv: memoryview, location_prefix: str) -> None:
        nonlocal tensor_count
        tensor_count += 1
        t_name = ""
        ext_entries: list[tuple[str, str]] = []
        data_location = 0
        for fnum, wtype, fval in _iter_fields(mv):
            if fnum == 8 and wtype == 2:
                t_name = _decode_str(fval)
            elif fnum == 13 and wtype == 2:
                ext_entries.append(_parse_kv_entry(fval))
            elif fnum == 14 and wtype == 0:
                data_location = int(fval)
        loc = f"{location_prefix}:{t_name or 'tensor'}"
        for k, v in ext_entries:
            if k.lower() == "location":
                reason = _is_unsafe_external_location(v)
                if reason:
                    findings.append(
                        _make_finding(
                            "MS033",
                            file_str,
                            f"ONNX tensor '{t_name or 'unnamed'}' external_data location '{v}' is unsafe ({reason}).",
                            f"{loc}:external_data",
                            v[:120],
                            {"tensor": t_name, "location": v, "reason": reason},
                        )
                    )
        if data_location == 1 and not any(k.lower() == "location" for k, _ in ext_entries):
            findings.append(
                _make_finding(
                    "MS035",
                    file_str,
                    f"ONNX tensor '{t_name or 'unnamed'}' sets data_location=EXTERNAL without a location entry.",
                    f"{loc}:data_location",
                    "data_location=1",
                )
            )

    def _scan_graph(mv: memoryview, location_prefix: str, depth: int) -> None:
        if depth > limits.max_onnx_protobuf_depth:
            findings.append(
                _make_finding(
                    "MS035",
                    file_str,
                    f"ONNX graph nesting depth exceeded safety limit ({limits.max_onnx_protobuf_depth}).",
                    location_prefix,
                    f"depth>{limits.max_onnx_protobuf_depth}",
                )
            )
            return
        for fnum, wtype, fval in _iter_fields(mv):
            if fnum == 1 and wtype == 2:  # NodeProto
                node_name = ""
                op_type = ""
                node_domain = ""
                attrs: list[memoryview] = []
                for nf, nw, nv in _iter_fields(fval):
                    if nf == 3 and nw == 2:
                        node_name = _decode_str(nv)
                    elif nf == 4 and nw == 2:
                        op_type = _decode_str(nv)
                    elif nf == 7 and nw == 2:
                        node_domain = _decode_str(nv)
                    elif nf == 5 and nw == 2:
                        attrs.append(nv)
                if op_type:
                    op_types.add(op_type)
                if node_domain:
                    _flag_custom_domain(node_domain, f"{location_prefix}:node:{node_name or op_type}")
                for attr_mv in attrs:
                    for af, aw, av in _iter_fields(attr_mv):
                        if af == 5 and aw == 2:  # AttributeProto.t (TensorProto)
                            _scan_tensor(av, f"{location_prefix}:node:{node_name or op_type}:attr_t")
                        elif af == 9 and aw == 2:  # AttributeProto.tensors
                            _scan_tensor(av, f"{location_prefix}:node:{node_name or op_type}:attr_tensors")
                        elif af == 10 and aw == 2:  # AttributeProto.g (subgraph)
                            _scan_graph(av, f"{location_prefix}:subgraph", depth + 1)
                        elif af == 11 and aw == 2:  # AttributeProto.graphs
                            _scan_graph(av, f"{location_prefix}:subgraphs", depth + 1)
            elif fnum == 5 and wtype == 2:  # initializer (TensorProto)
                _scan_tensor(fval, f"{location_prefix}:initializer")
            elif fnum == 10 and wtype == 2:  # doc_string
                _check_meta_text("graph.doc_string", _decode_str(fval), f"{location_prefix}:doc_string")
            elif fnum == 15 and wtype == 2:  # sparse_initializer (SparseTensorProto)
                for sf, sw, sv in _iter_fields(fval):
                    if sf in (1, 2) and sw == 2:
                        _scan_tensor(sv, f"{location_prefix}:sparse_initializer")

    raw = path.read_bytes()[: limits.max_onnx_bytes + 1]
    truncated = len(raw) > limits.max_onnx_bytes
    if truncated:
        findings.append(
            _make_finding(
                "MS035",
                file_str,
                f"ONNX file size ({file_size} bytes) exceeds static scan limit ({limits.max_onnx_bytes} bytes); partial inspection performed.",
                "onnx:size",
                f"size={file_size}",
            )
        )
        raw = raw[: limits.max_onnx_bytes]

    mv = memoryview(raw)
    saw_onnx_field = False
    try:
        for fnum, wtype, fval in _iter_fields(mv):
            if fnum == 1 and wtype == 0:  # ir_version
                metadata["ir_version"] = int(fval)
                saw_onnx_field = True
            elif fnum == 2 and wtype == 2:  # producer_name
                prod = _decode_str(fval)
                metadata["producer_name"] = prod
                _check_meta_text("producer_name", prod, "onnx:producer_name")
                saw_onnx_field = True
            elif fnum == 3 and wtype == 2:  # producer_version
                metadata["producer_version"] = _decode_str(fval)
                saw_onnx_field = True
            elif fnum == 4 and wtype == 2:  # domain
                dom = _decode_str(fval)
                metadata["domain"] = dom
                _flag_custom_domain(dom, "onnx:model_domain")
                saw_onnx_field = True
            elif fnum == 5 and wtype == 0:  # model_version
                metadata["model_version"] = int(fval)
                saw_onnx_field = True
            elif fnum == 6 and wtype == 2:  # doc_string
                doc = _decode_str(fval)
                _check_meta_text("doc_string", doc, "onnx:doc_string")
                saw_onnx_field = True
            elif fnum == 7 and wtype == 2:  # graph (GraphProto)
                _scan_graph(fval, "onnx:graph", depth=1)
                saw_onnx_field = True
            elif fnum == 8 and wtype == 2:  # opset_import
                op_dom = ""
                op_ver = 0
                for of, ow, ov in _iter_fields(fval):
                    if of == 1 and ow == 2:
                        op_dom = _decode_str(ov)
                    elif of == 2 and ow == 0:
                        op_ver = int(ov)
                opset_imports.append({"domain": op_dom or "ai.onnx", "version": op_ver})
                _flag_custom_domain(op_dom, "onnx:opset_import")
                saw_onnx_field = True
            elif fnum == 14 and wtype == 2:  # metadata_props
                mk, mv_val = _parse_kv_entry(fval)
                _check_meta_text(mk or "metadata_props", mv_val, f"onnx:metadata:{mk}")
                saw_onnx_field = True
    except _ProtobufError as exc:
        findings.append(
            _make_finding(
                "MS035",
                file_str,
                f"Malformed or truncated ONNX protobuf stream: {exc}",
                "onnx:protobuf",
                str(exc)[:120],
            )
        )

    if not saw_onnx_field and not any(f.rule_id == "MS035" for f in findings):
        findings.append(
            _make_finding(
                "MS035",
                file_str,
                "ONNX file contains no recognized ModelProto fields.",
                "onnx:header",
                "no ModelProto fields",
            )
        )

    if opset_imports:
        metadata["opset_imports"] = opset_imports

    mbom = ModelBOM(
        file_path=file_str,
        sha256=sha256,
        format="onnx",
        file_size_bytes=file_size,
        tensor_count=tensor_count,
        metadata=metadata,
        detected_layers=sorted(op_types),
    )
    return findings, mbom
