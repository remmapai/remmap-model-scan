"""Orchestration engine for remmap-model-scan."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Iterable

from .gguf_scanner import GGUF_MAGIC, scan_gguf_file
from .keras_scanner import HDF5_MAGIC, scan_hdf5_file, scan_keras_zip_file
from .model import FileScanResult, Finding, ModelBOM, ScanLimits, Severity
from .pickle_scanner import scan_pickle_bytes
from .pytorch_scanner import scan_pytorch_file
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
}

_PICKLE_EXTS = {".pkl", ".pickle", ".joblib"}
_PYTORCH_EXTS = {".pt", ".pth", ".bin", ".ckpt"}
_KERAS_ZIP_EXTS = {".keras"}
_HDF5_EXTS = {".h5", ".hdf5"}
_SAFETENSORS_EXTS = {".safetensors"}
_GGUF_EXTS = {".gguf"}


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def detect_format(path: Path) -> str:
    ext = path.suffix.lower()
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

    # Magic-byte fallback for extensionless or non-standard filenames
    with path.open("rb") as fh:
        magic = fh.read(8)
    if magic.startswith(GGUF_MAGIC):
        return "gguf"
    if magic == HDF5_MAGIC:
        return "keras-hdf5"
    if magic.startswith(b"PK\x03\x04"):
        return "pytorch"
    if magic.startswith(b"\x80"):
        return "pickle"
    return "unknown"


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
    fmt = detect_format(p)

    findings: list[Finding] = []
    mbom: ModelBOM

    if fmt in ("pickle", "joblib"):
        raw = p.read_bytes()[: limits.max_pickle_bytes + 1]
        res = scan_pickle_bytes(
            raw,
            file_path=str(p),
            limits=limits,
            allow_joblib_decompress=(fmt == "joblib"),
        )
        findings = res.findings
        meta = {"opcode_count": res.opcode_count}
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
        findings, mbom = scan_pytorch_file(p, sha256, file_size, limits=limits)
    elif fmt == "keras-zip":
        findings, mbom = scan_keras_zip_file(p, sha256, file_size, limits=limits)
    elif fmt == "keras-hdf5":
        findings, mbom = scan_hdf5_file(p, sha256, file_size, limits=limits)
    elif fmt == "safetensors":
        findings, mbom = scan_safetensors_file(p, sha256, file_size, limits=limits)
    elif fmt == "gguf":
        findings, mbom = scan_gguf_file(p, sha256, file_size, limits=limits)
    else:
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
