"""Orchestration engine for remmap-model-scan."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Iterable

from .gguf_scanner import GGUF_MAGIC, scan_gguf_file
from .keras_scanner import HDF5_MAGIC, scan_hdf5_file, scan_keras_zip_file
from .model import FileScanResult, Finding, ModelBOM, ScanLimits, Severity
from .numpy_scanner import NPY_MAGIC, scan_npy_file, scan_npz_file
from .onnx_scanner import scan_onnx_file
from .pickle_scanner import (
    is_compressed_stream,
    looks_like_pickle,
    safe_decompress_stream,
    scan_pickle_bytes,
)
from .pytorch_scanner import is_tar_archive, scan_pytorch_file
from .rules import RULES
from .safetensors_scanner import scan_safetensors_file

MODEL_EXTENSIONS: set[str] = {
    ".pkl",
    ".pickle",
    ".joblib",
    ".pt",
    ".pth",
    ".bin",
    ".ckpt",
    ".keras",
    ".h5",
    ".hdf5",
    ".safetensors",
    ".gguf",
    ".npy",
    ".npz",
    ".onnx",
}

_PICKLE_EXTS = {".pkl", ".pickle", ".joblib"}
_PYTORCH_EXTS = {".pt", ".pth", ".bin", ".ckpt"}
_KERAS_ZIP_EXTS = {".keras"}
_HDF5_EXTS = {".h5", ".hdf5"}
_SAFETENSORS_EXTS = {".safetensors"}
_GGUF_EXTS = {".gguf"}
_NPY_EXTS = {".npy"}
_NPZ_EXTS = {".npz"}
_ONNX_EXTS = {".onnx"}

_ZIP_MAGICS = (b"PK\x03\x04", b"PK\x05\x06", b"PK\x07\x08")


def _make_engine_finding(
    rule_id: str,
    file_path: str,
    message: str,
    location: str,
    evidence: str,
    metadata: dict[str, object] | None = None,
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
        metadata=dict(metadata or {}),
    )


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _extension_expected_format(ext: str) -> str | None:
    if ext in _SAFETENSORS_EXTS:
        return "safetensors"
    if ext in _GGUF_EXTS:
        return "gguf"
    if ext in _KERAS_ZIP_EXTS:
        return "keras-zip"
    if ext in _HDF5_EXTS:
        return "keras-hdf5"
    if ext in _PYTORCH_EXTS:
        return "pytorch"
    if ext in _PICKLE_EXTS:
        return "joblib" if ext == ".joblib" else "pickle"
    if ext in _NPY_EXTS:
        return "numpy-npy"
    if ext in _NPZ_EXTS:
        return "numpy-npz"
    if ext in _ONNX_EXTS:
        return "onnx"
    return None


def _sniff_magic_format(path: Path, ext: str, limits: ScanLimits) -> str | None:
    """Identify concrete model format from magic bytes before trusting the filename extension."""
    try:
        with path.open("rb") as fh:
            head = fh.read(4096)
    except OSError:
        return None

    if not head:
        return None

    if head.startswith(NPY_MAGIC):
        return "numpy-npy"
    if head.startswith(GGUF_MAGIC):
        return "gguf"
    if head.startswith(HDF5_MAGIC):
        return "keras-hdf5"
    if head.startswith(_ZIP_MAGICS):
        if ext in _NPZ_EXTS:
            return "numpy-npz"
        if ext in _KERAS_ZIP_EXTS:
            return "keras-zip"
        return "pytorch"
    if len(head) >= 265 and head[257:262] == b"ustar":
        return "pytorch"

    # Compressed stream (gzip, bzip2, xz/lzma, zlib)
    if is_compressed_stream(head):
        if is_tar_archive(path):
            return "pytorch"
        try:
            raw = path.read_bytes()[: limits.max_pickle_bytes + 1]
            dec = safe_decompress_stream(raw, limits)
        except Exception:
            dec = None
        if dec is not None:
            if dec.startswith(NPY_MAGIC):
                return "numpy-npy"
            if dec.startswith(_ZIP_MAGICS):
                return "pytorch"
            if looks_like_pickle(dec):
                if ext in _PYTORCH_EXTS:
                    return "pytorch"
                return "joblib" if ext == ".joblib" else "pickle"

    # Raw pickle protocol 0..5
    if looks_like_pickle(head):
        if ext in _PYTORCH_EXTS:
            return "pytorch"
        return "joblib" if ext == ".joblib" else "pickle"

    return None


def _is_format_mismatch(ext_fmt: str | None, magic_fmt: str | None) -> bool:
    """Return True when file extension claims one format while magic bytes prove another."""
    if not ext_fmt or not magic_fmt or ext_fmt == magic_fmt:
        return False
    # Compatible pairs
    if {ext_fmt, magic_fmt} <= {"pickle", "joblib"}:
        return False
    if ext_fmt == "pytorch" and magic_fmt in ("pickle", "joblib", "pytorch"):
        return False
    return True


def detect_format_with_mismatch(
    path: Path,
    limits: ScanLimits | None = None,
) -> tuple[str, str | None]:
    """Return (detected_format, mismatch_description_or_None) using magic-byte-first sniffing."""
    limits = limits or ScanLimits()
    ext = path.suffix.lower()
    ext_fmt = _extension_expected_format(ext)
    magic_fmt = _sniff_magic_format(path, ext, limits)

    if magic_fmt is not None:
        if _is_format_mismatch(ext_fmt, magic_fmt):
            return (
                magic_fmt,
                f"File extension '{ext}' claims '{ext_fmt}' format, but magic bytes indicate '{magic_fmt}'.",
            )
        return magic_fmt, None

    if ext_fmt is not None:
        return ext_fmt, None

    return "unknown", None


def detect_format(path: Path) -> str:
    fmt, _mismatch = detect_format_with_mismatch(path)
    return fmt


def _build_risk_summary(findings: list[Finding]) -> dict[str, object]:
    counts: dict[str, int] = {s.value: 0 for s in Severity}
    highest: Severity | None = None
    for f in findings:
        counts[f.severity.value] += 1
        if highest is None or f.severity.rank > highest.rank:
            highest = f.severity
    status = "clean"
    if highest in (Severity.CRITICAL, Severity.HIGH):
        status = "high-risk"
    elif highest == Severity.MEDIUM:
        status = "review"
    elif highest in (Severity.LOW, Severity.INFO):
        status = "low-risk"
    return {
        "total_findings": len(findings),
        "highest_severity": highest.value if highest else "none",
        "severity_counts": counts,
        "status": status,
    }


def scan_file(
    path: Path | str,
    limits: ScanLimits | None = None,
) -> FileScanResult:
    """Statically scan a single AI/ML model file and produce findings + MBOM."""
    limits = limits or ScanLimits()
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Model file not found: {p}")

    file_size = p.stat().st_size
    sha256 = compute_sha256(p)
    fmt, mismatch_msg = detect_format_with_mismatch(p, limits=limits)

    findings: list[Finding] = []
    if mismatch_msg is not None:
        findings.append(
            _make_engine_finding(
                "MS030",
                str(p),
                mismatch_msg,
                "file:magic",
                f"ext={p.suffix.lower()} detected={fmt}",
                {"extension": p.suffix.lower(), "detected_format": fmt},
            )
        )

    mbom: ModelBOM

    if fmt in ("pickle", "joblib"):
        raw = p.read_bytes()[: limits.max_pickle_bytes + 1]
        res = scan_pickle_bytes(
            raw,
            file_path=str(p),
            limits=limits,
            allow_joblib_decompress=True,
        )
        findings.extend(res.findings)
        meta: dict[str, object] = {"opcode_count": res.opcode_count}
        if res.protocol is not None:
            meta["pickle_protocol"] = res.protocol
        mbom = ModelBOM(
            file_path=str(p),
            sha256=sha256,
            format=fmt,
            file_size_bytes=file_size,
            metadata=meta,
            detected_imports=res.imports,
        )
    elif fmt == "pytorch":
        pt_findings, mbom = scan_pytorch_file(p, sha256, file_size, limits=limits)
        findings.extend(pt_findings)
    elif fmt == "keras-zip":
        k_findings, mbom = scan_keras_zip_file(p, sha256, file_size, limits=limits)
        findings.extend(k_findings)
    elif fmt == "keras-hdf5":
        h_findings, mbom = scan_hdf5_file(p, sha256, file_size, limits=limits)
        findings.extend(h_findings)
    elif fmt == "safetensors":
        st_findings, mbom = scan_safetensors_file(p, sha256, file_size, limits=limits)
        findings.extend(st_findings)
    elif fmt == "gguf":
        g_findings, mbom = scan_gguf_file(p, sha256, file_size, limits=limits)
        findings.extend(g_findings)
    elif fmt == "numpy-npy":
        n_findings, mbom = scan_npy_file(p, sha256, file_size, limits=limits)
        findings.extend(n_findings)
    elif fmt == "numpy-npz":
        nz_findings, mbom = scan_npz_file(p, sha256, file_size, limits=limits)
        findings.extend(nz_findings)
    elif fmt == "onnx":
        o_findings, mbom = scan_onnx_file(p, sha256, file_size, limits=limits)
        findings.extend(o_findings)
    else:
        findings.append(
            _make_engine_finding(
                "MS029",
                str(p),
                f"File '{p.name}' has an unrecognized or unsupported model format and was not statically inspected.",
                "file:format",
                p.suffix.lower() or "<no-extension>",
            )
        )
        mbom = ModelBOM(
            file_path=str(p),
            sha256=sha256,
            format="unknown",
            file_size_bytes=file_size,
        )

    mbom.risk_summary = _build_risk_summary(findings)
    return FileScanResult(file_path=str(p), format=mbom.format, findings=findings, mbom=mbom)


def collect_model_files(
    paths: Iterable[Path | str],
    changed_set: set[Path] | None = None,
) -> list[Path]:
    """Expand files and directories into a sorted, deduplicated list of model files."""
    found: list[Path] = []
    seen: set[Path] = set()

    for raw in paths:
        p = Path(raw)
        if not p.exists():
            raise FileNotFoundError(f"Path not found: {p}")
        if p.is_file():
            resolved = p.resolve()
            if changed_set is not None and resolved not in changed_set:
                continue
            if resolved not in seen:
                seen.add(resolved)
                found.append(p)
        elif p.is_dir():
            for candidate in sorted(p.rglob("*")):
                if not candidate.is_file():
                    continue
                if candidate.suffix.lower() not in MODEL_EXTENSIONS:
                    continue
                resolved = candidate.resolve()
                if changed_set is not None and resolved not in changed_set:
                    continue
                if resolved not in seen:
                    seen.add(resolved)
                    found.append(candidate)
    return found


def scan_directory(
    directory: Path | str,
    limits: ScanLimits | None = None,
    changed_set: set[Path] | None = None,
) -> list[FileScanResult]:
    files = collect_model_files([directory], changed_set=changed_set)
    return [scan_file(f, limits=limits) for f in files]


def scan_paths(
    paths: Iterable[Path | str],
    limits: ScanLimits | None = None,
    changed_set: set[Path] | None = None,
) -> list[FileScanResult]:
    files = collect_model_files(paths, changed_set=changed_set)
    return [scan_file(f, limits=limits) for f in files]
