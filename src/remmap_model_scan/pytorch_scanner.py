"""Safe static PyTorch archive and checkpoint scanner (never extracts zip or calls torch.load)."""

from __future__ import annotations

import io
from pathlib import Path
import posixpath
import re
from typing import Any
import zipfile

from .model import Finding, ModelBOM, ScanLimits
from .pickle_scanner import scan_pickle_bytes
from .rules import RULES

_UNEXPECTED_EXEC_EXTS = {
    ".sh",
    ".bash",
    ".zsh",
    ".bat",
    ".cmd",
    ".ps1",
    ".exe",
    ".dll",
    ".so",
    ".dylib",
    ".com",
    ".msi",
    ".vbs",
    ".js",
    ".jar",
    ".pyc",
    ".pyo",
}

_TORCHSCRIPT_DANGEROUS_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("os.system/popen", re.compile(r"\b(?:os|posix|nt)\.(?:system|popen|exec\w*|spawn\w*)\b")),
    ("subprocess", re.compile(r"\bsubprocess\.(?:Popen|run|call|check_output|check_call)\b")),
    ("eval/exec", re.compile(r"\b(?:eval|exec|compile|__import__)\s*\(")),
    ("network", re.compile(r"\b(?:socket|urllib|requests|http\.client|webbrowser)\b")),
    ("ctypes", re.compile(r"\bctypes\b")),
    ("import os/subprocess", re.compile(r"^\s*(?:import|from)\s+(?:os|subprocess|socket|urllib|requests|ctypes|shutil)\b", re.MULTILINE)),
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


def is_zip_slip_path(member_name: str) -> bool:
    """Return True if a zip entry name attempts path traversal or absolute path writes."""
    normalized = member_name.replace("\\", "/")
    if normalized.startswith("/") or normalized.startswith("~"):
        return True
    if len(normalized) >= 2 and normalized[1] == ":" and normalized[0].isalpha():
        return True
    parts = [p for p in normalized.split("/") if p]
    if ".." in parts:
        return True
    cleaned = posixpath.normpath(normalized)
    if cleaned.startswith("..") or cleaned.startswith("/"):
        return True
    return False


def inspect_zip_safety(
    zf: zipfile.ZipFile,
    file_path: str,
    limits: ScanLimits,
    allow_torchscript_code: bool = False,
) -> tuple[list[Finding], list[zipfile.ZipInfo]]:
    """Inspect zip directory entries for zip-slip, zip-bombs, and unexpected executables."""
    findings: list[Finding] = []
    infos = zf.infolist()

    if len(infos) > limits.max_zip_entries:
        findings.append(
            _make_finding(
                "MS010",
                file_path,
                f"Zip archive contains {len(infos)} entries, exceeding safety limit ({limits.max_zip_entries}).",
                "zip:directory",
                f"entries={len(infos)}",
            )
        )

    total_uncompressed = 0
    for info in infos:
        name = info.filename
        if is_zip_slip_path(name):
            findings.append(
                _make_finding(
                    "MS009",
                    file_path,
                    f"Archive entry '{name}' contains path traversal or absolute path.",
                    f"zip:{name}",
                    name,
                )
            )

        total_uncompressed += info.file_size
        if info.file_size >= limits.zip_ratio_min_uncompressed_bytes:
            comp = max(info.compress_size, 1)
            ratio = info.file_size / comp
            if ratio > limits.max_zip_compression_ratio:
                findings.append(
                    _make_finding(
                        "MS010",
                        file_path,
                        f"Archive entry '{name}' has extreme compression ratio ({ratio:.1f}x; {info.compress_size} -> {info.file_size} bytes).",
                        f"zip:{name}",
                        f"ratio={ratio:.1f}x",
                    )
                )

        lower = name.lower()
        ext = Path(lower).suffix
        if ext in _UNEXPECTED_EXEC_EXTS:
            findings.append(
                _make_finding(
                    "MS011",
                    file_path,
                    f"Unexpected executable, script, or native binary '{name}' bundled inside model archive.",
                    f"zip:{name}",
                    name,
                )
            )
        elif ext == ".py":
            normalized = name.replace("\\", "/")
            is_torchscript = allow_torchscript_code and ("/code/" in f"/{normalized}")
            if not is_torchscript:
                findings.append(
                    _make_finding(
                        "MS011",
                        file_path,
                        f"Unexpected Python script '{name}' bundled inside model archive.",
                        f"zip:{name}",
                        name,
                    )
                )

    if total_uncompressed > limits.max_zip_uncompressed_bytes:
        findings.append(
            _make_finding(
                "MS010",
                file_path,
                f"Total uncompressed archive size ({total_uncompressed} bytes) exceeds safety limit ({limits.max_zip_uncompressed_bytes} bytes).",
                "zip:total_size",
                f"uncompressed={total_uncompressed}",
            )
        )

    return findings, infos


def _read_zip_member_bounded(zf: zipfile.ZipFile, info: zipfile.ZipInfo, max_bytes: int) -> bytes:
    with zf.open(info, "r") as handle:
        return handle.read(max_bytes + 1)


def scan_pytorch_file(
    path: Path,
    sha256: str,
    file_size: int,
    limits: ScanLimits | None = None,
) -> tuple[list[Finding], ModelBOM]:
    """Scan a PyTorch checkpoint (.pt, .pth, .bin, .ckpt) statically."""
    limits = limits or ScanLimits()
    file_str = str(path)
    findings: list[Finding] = []
    detected_imports: list[str] = []
    metadata: dict[str, Any] = {}
    tensor_count: int | None = None
    archive_entries: int | None = None
    fmt = "pytorch"

    with path.open("rb") as fh:
        magic = fh.read(4)

    if magic.startswith(b"PK\x03\x04") or magic.startswith(b"PK\x05\x06") or magic.startswith(b"PK\x07\x08"):
        fmt = "pytorch-zip"
        try:
            with zipfile.ZipFile(path, "r") as zf:
                zip_findings, infos = inspect_zip_safety(zf, file_str, limits, allow_torchscript_code=True)
                findings.extend(zip_findings)
                archive_entries = len(infos)

                tensor_data_entries = 0
                pickle_members: list[str] = []

                for info in infos:
                    if info.is_dir():
                        continue
                    name = info.filename
                    norm = name.replace("\\", "/")
                    lower = norm.lower()

                    if "/data/" in f"/{norm}" and not lower.endswith(".pkl"):
                        tensor_data_entries += 1

                    if lower.endswith(".pkl") or lower.endswith(".pickle") or Path(lower).name == "data.pkl":
                        pickle_members.append(name)
                        raw = _read_zip_member_bounded(zf, info, limits.max_pickle_bytes)
                        res = scan_pickle_bytes(
                            raw,
                            file_path=file_str,
                            location_prefix=f"zip:{name}",
                            limits=limits,
                        )
                        findings.extend(res.findings)
                        detected_imports.extend(res.imports)
                    elif lower.endswith(".py") and "/code/" in f"/{norm}":
                        raw_code = _read_zip_member_bounded(zf, info, 2 * 1024 * 1024)
                        code_text = raw_code.decode("utf-8", errors="replace")
                        for label, pat in _TORCHSCRIPT_DANGEROUS_PATTERNS:
                            m = pat.search(code_text)
                            if m:
                                findings.append(
                                    _make_finding(
                                        "MS012",
                                        file_str,
                                        f"TorchScript source '{name}' contains suspicious pattern ({label}).",
                                        f"zip:{name}",
                                        m.group(0)[:100],
                                    )
                                )
                    elif Path(lower).name == "version":
                        ver_bytes = _read_zip_member_bounded(zf, info, 128)
                        metadata["pytorch_archive_version"] = ver_bytes.decode("utf-8", errors="replace").strip()

                tensor_count = tensor_data_entries
                metadata["pickle_members"] = pickle_members
                if pickle_members:
                    findings.append(
                        _make_finding(
                            "MS014",
                            file_str,
                            f"PyTorch archive uses pickle serialization ({', '.join(pickle_members[:3])}); prefer Safetensors or torch.load(..., weights_only=True).",
                            f"zip:{pickle_members[0]}",
                            pickle_members[0],
                        )
                    )
        except zipfile.BadZipFile as exc:
            findings.append(
                _make_finding(
                    "MS013",
                    file_str,
                    f"PyTorch zip archive is corrupt or unreadable: {exc}",
                    "zip:header",
                    str(exc),
                )
            )
    else:
        # Legacy non-zip PyTorch checkpoint (raw pickle stream)
        fmt = "pytorch-legacy-pickle"
        raw = path.read_bytes()[: limits.max_pickle_bytes + 1]
        res = scan_pickle_bytes(raw, file_path=file_str, limits=limits)
        findings.extend(res.findings)
        detected_imports.extend(res.imports)
        if res.protocol is not None:
            metadata["pickle_protocol"] = res.protocol
        findings.append(
            _make_finding(
                "MS014",
                file_str,
                "Legacy raw pickle PyTorch checkpoint detected; migrate to Safetensors.",
                "stream",
                fmt,
            )
        )

    mbom = ModelBOM(
        file_path=file_str,
        sha256=sha256,
        format=fmt,
        file_size_bytes=file_size,
        tensor_count=tensor_count,
        metadata=metadata,
        detected_imports=sorted(set(detected_imports)),
        archive_entries=archive_entries,
    )
    return findings, mbom
