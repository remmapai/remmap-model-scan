"""Safe static NumPy (.npy / .npz) binary header and embedded-pickle scanner."""

from __future__ import annotations

import ast
import io
from pathlib import Path
import struct
from typing import Any
import zipfile

from .model import Finding, ModelBOM, ScanLimits
from .pickle_scanner import (
    is_compressed_stream,
    looks_like_pickle,
    safe_decompress_stream,
    scan_pickle_bytes,
)
from .pytorch_scanner import inspect_zip_safety
from .rules import RULES

NPY_MAGIC = b"\x93NUMPY"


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


def _descr_has_object_dtype(descr: Any) -> bool:
    """Recursively check whether a NumPy header descr contains an object ('O') dtype."""
    if isinstance(descr, str):
        stripped = descr.strip()
        # Standard NumPy object dtype descriptors: '|O', 'O', '<O', '>O', 'object', '|O8'
        if stripped in ("O", "object") or (len(stripped) >= 2 and stripped[0] in "|<>=!" and stripped[1] == "O"):
            return True
        return False
    if isinstance(descr, (list, tuple)):
        for item in descr:
            if isinstance(item, (list, tuple)) and len(item) >= 2:
                if _descr_has_object_dtype(item[1]):
                    return True
            elif _descr_has_object_dtype(item):
                return True
    return False


def scan_npy_bytes(
    data: bytes,
    file_path: str,
    location_prefix: str = "",
    limits: ScanLimits | None = None,
) -> tuple[list[Finding], dict[str, Any], list[str]]:
    """Statically parse a .npy buffer (v1/v2/v3) and scan embedded pickle if dtype is object."""
    limits = limits or ScanLimits()
    findings: list[Finding] = []
    meta: dict[str, Any] = {}
    imports: list[str] = []

    def _loc(suffix: str) -> str:
        return f"{location_prefix}:{suffix}" if location_prefix else suffix

    if len(data) < 10 or not data.startswith(NPY_MAGIC):
        findings.append(
            _make_finding(
                "MS008",
                file_path,
                "Invalid or truncated NumPy .npy magic header.",
                _loc("npy:header"),
                data[:8].hex(),
            )
        )
        return findings, meta, imports

    major = data[6]
    minor = data[7]
    meta["npy_version"] = f"{major}.{minor}"

    if major == 1:
        if len(data) < 10:
            findings.append(
                _make_finding("MS008", file_path, "Truncated NumPy v1 header.", _loc("npy:header"), "eof")
            )
            return findings, meta, imports
        (header_len,) = struct.unpack("<H", data[8:10])
        header_start = 10
        encoding = "latin1"
    elif major in (2, 3):
        if len(data) < 12:
            findings.append(
                _make_finding("MS008", file_path, f"Truncated NumPy v{major} header.", _loc("npy:header"), "eof")
            )
            return findings, meta, imports
        (header_len,) = struct.unpack("<I", data[8:12])
        header_start = 12
        encoding = "utf-8" if major == 3 else "latin1"
    else:
        findings.append(
            _make_finding(
                "MS008",
                file_path,
                f"Unsupported NumPy .npy format version {major}.{minor}.",
                _loc("npy:version"),
                f"{major}.{minor}",
            )
        )
        return findings, meta, imports

    if header_len > 1024 * 1024 or (header_start + header_len) > len(data):
        findings.append(
            _make_finding(
                "MS008",
                file_path,
                f"NumPy .npy header length ({header_len} bytes) exceeds buffer bounds or safety limit.",
                _loc("npy:header_len"),
                f"header_len={header_len}",
            )
        )
        return findings, meta, imports

    payload_offset = header_start + header_len
    header_raw = data[header_start:payload_offset].decode(encoding, errors="replace").strip()

    try:
        header_dict = ast.literal_eval(header_raw)
        if not isinstance(header_dict, dict):
            raise ValueError("Header literal is not a dict")
    except Exception as exc:
        findings.append(
            _make_finding(
                "MS008",
                file_path,
                f"Malformed NumPy .npy header dictionary: {exc}",
                _loc("npy:header_dict"),
                str(exc)[:120],
            )
        )
        return findings, meta, imports

    descr = header_dict.get("descr")
    shape = header_dict.get("shape")
    meta["numpy_dtype"] = str(descr)
    if shape is not None:
        meta["numpy_shape"] = list(shape) if isinstance(shape, (list, tuple)) else shape

    if _descr_has_object_dtype(descr):
        findings.append(
            _make_finding(
                "MS032",
                file_path,
                f"NumPy array declares object dtype ({descr!r}), which embeds pickle bytecode and requires allow_pickle=True.",
                _loc("npy:dtype"),
                f"descr={descr!r}",
                {"descr": str(descr), "payload_offset": payload_offset},
            )
        )
        payload = data[payload_offset : payload_offset + limits.max_pickle_bytes + 1]
        if payload:
            pkl_res = scan_pickle_bytes(
                payload,
                file_path=file_path,
                location_prefix=_loc("npy:pickle"),
                limits=limits,
            )
            findings.extend(pkl_res.findings)
            imports.extend(pkl_res.imports)

    return findings, meta, imports


def scan_npy_file(
    path: Path,
    sha256: str,
    file_size: int,
    limits: ScanLimits | None = None,
) -> tuple[list[Finding], ModelBOM]:
    """Statically scan a standalone NumPy .npy file."""
    limits = limits or ScanLimits()
    file_str = str(path)
    max_read = limits.max_pickle_bytes + 1024 * 1024 + 64
    raw = path.read_bytes()[:max_read]
    findings, meta, imports = scan_npy_bytes(raw, file_path=file_str, limits=limits)
    mbom = ModelBOM(
        file_path=file_str,
        sha256=sha256,
        format="numpy-npy",
        file_size_bytes=file_size,
        tensor_count=1,
        metadata=meta,
        detected_imports=sorted(set(imports)),
    )
    return findings, mbom


def scan_npz_file(
    path: Path,
    sha256: str,
    file_size: int,
    limits: ScanLimits | None = None,
) -> tuple[list[Finding], ModelBOM]:
    """Statically scan a NumPy .npz archive (zip of .npy arrays and any hidden members)."""
    limits = limits or ScanLimits()
    file_str = str(path)
    findings: list[Finding] = []
    detected_imports: list[str] = []
    metadata: dict[str, Any] = {}
    tensor_count = 0
    archive_entries: int | None = None

    try:
        with zipfile.ZipFile(path, "r") as zf:
            zip_findings, infos = inspect_zip_safety(zf, file_str, limits, allow_torchscript_code=False)
            findings.extend(zip_findings)
            archive_entries = len(infos)
            array_names: list[str] = []

            for info in infos:
                if info.is_dir():
                    continue
                name = info.filename
                with zf.open(info, "r") as fh:
                    member_bytes = fh.read(limits.max_pickle_bytes + 1024 * 1024 + 1)

                if member_bytes.startswith(NPY_MAGIC) or name.lower().endswith(".npy"):
                    tensor_count += 1
                    array_names.append(name)
                    npy_findings, _npy_meta, npy_imports = scan_npy_bytes(
                        member_bytes,
                        file_path=file_str,
                        location_prefix=f"npz:{name}",
                        limits=limits,
                    )
                    findings.extend(npy_findings)
                    detected_imports.extend(npy_imports)
                elif member_bytes.startswith((b"PK\x03\x04", b"PK\x05\x06", b"PK\x07\x08")):
                    # Nested zip inside .npz
                    from .pytorch_scanner import scan_zip_bytes_recursive

                    nested_findings, nested_imports = scan_zip_bytes_recursive(
                        member_bytes,
                        file_path=file_str,
                        location_prefix=f"npz:{name}",
                        limits=limits,
                        depth=1,
                    )
                    findings.extend(nested_findings)
                    detected_imports.extend(nested_imports)
                elif (
                    name.lower().endswith((".pkl", ".pickle"))
                    or looks_like_pickle(member_bytes)
                    or is_compressed_stream(member_bytes)
                ):
                    candidate = member_bytes
                    if is_compressed_stream(candidate):
                        try:
                            dec = safe_decompress_stream(candidate, limits)
                            if dec is not None and looks_like_pickle(dec):
                                candidate = dec
                            elif dec is not None and dec.startswith(NPY_MAGIC):
                                tensor_count += 1
                                npy_findings, _npy_meta, npy_imports = scan_npy_bytes(
                                    dec,
                                    file_path=file_str,
                                    location_prefix=f"npz:{name}",
                                    limits=limits,
                                )
                                findings.extend(npy_findings)
                                detected_imports.extend(npy_imports)
                                continue
                            else:
                                continue
                        except Exception:
                            pass
                    if name.lower().endswith((".pkl", ".pickle")) or looks_like_pickle(candidate):
                        res = scan_pickle_bytes(
                            candidate,
                            file_path=file_str,
                            location_prefix=f"npz:{name}",
                            limits=limits,
                        )
                        findings.extend(res.findings)
                        detected_imports.extend(res.imports)

            metadata["arrays"] = array_names[:100]
    except zipfile.BadZipFile as exc:
        findings.append(
            _make_finding(
                "MS013",
                file_path=file_str,
                message=f"NumPy .npz archive is corrupt or unreadable: {exc}",
                location="npz:header",
                evidence=str(exc),
            )
        )

    mbom = ModelBOM(
        file_path=file_str,
        sha256=sha256,
        format="numpy-npz",
        file_size_bytes=file_size,
        tensor_count=tensor_count,
        metadata=metadata,
        detected_imports=sorted(set(detected_imports)),
        archive_entries=archive_entries,
    )
    return findings, mbom
