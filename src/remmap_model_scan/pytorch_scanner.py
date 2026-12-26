"""Safe static PyTorch archive and checkpoint scanner (never extracts zip/tar or calls torch.load)."""

from __future__ import annotations

import io
from pathlib import Path
import posixpath
import re
import tarfile
from typing import Any
import zipfile

from .model import Finding, ModelBOM, ScanLimits
from .pickle_scanner import (
    is_compressed_stream,
    looks_like_pickle,
    safe_decompress_stream,
    scan_pickle_bytes,
)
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
    ("dynamic_getattr_dunder", re.compile(r"\b(?:getattr\s*\(|importlib\.|__builtins__|__subclasses__|__globals__)\b")),
    ("network", re.compile(r"\b(?:socket|urllib|requests|http\.client|webbrowser)\b")),
    ("ctypes", re.compile(r"\bctypes\b")),
    ("import os/subprocess", re.compile(r"^\s*(?:import|from)\s+(?:os|subprocess|socket|urllib|requests|ctypes|shutil|importlib)\b", re.MULTILINE)),
)

_ZIP_MAGICS = (b"PK\x03\x04", b"PK\x05\x06", b"PK\x07\x08")
_NPY_MAGIC = b"\x93NUMPY"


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
    """Return True if an archive entry name attempts path traversal or absolute path writes."""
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
    location_prefix: str = "zip",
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
                f"{location_prefix}:directory",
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
                    f"{location_prefix}:{name}",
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
                        f"{location_prefix}:{name}",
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
                    f"{location_prefix}:{name}",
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
                        f"{location_prefix}:{name}",
                        name,
                    )
                )

    if total_uncompressed > limits.max_zip_uncompressed_bytes:
        findings.append(
            _make_finding(
                "MS010",
                file_path,
                f"Total uncompressed archive size ({total_uncompressed} bytes) exceeds safety limit ({limits.max_zip_uncompressed_bytes} bytes).",
                f"{location_prefix}:total_size",
                f"uncompressed={total_uncompressed}",
            )
        )

    return findings, infos


def _read_zip_member_bounded(zf: zipfile.ZipFile, info: zipfile.ZipInfo, max_bytes: int) -> bytes:
    with zf.open(info, "r") as handle:
        return handle.read(max_bytes + 1)


def _scan_member_bytes(
    raw: bytes,
    member_name: str,
    file_str: str,
    location_prefix: str,
    limits: ScanLimits,
    depth: int,
    findings: list[Finding],
    detected_imports: list[str],
    pickle_members: list[str],
    allow_torchscript_code: bool = True,
) -> None:
    """Inspect an archive member's bytes by magic bytes (pickle, numpy, nested zip, torchscript)."""
    norm = member_name.replace("\\", "/")
    lower = norm.lower()
    loc = f"{location_prefix}:{member_name}"

    # 1. Nested zip archive
    if raw.startswith(_ZIP_MAGICS):
        nested_findings, nested_imports = scan_zip_bytes_recursive(
            raw,
            file_path=file_str,
            location_prefix=loc,
            limits=limits,
            depth=depth + 1,
        )
        findings.extend(nested_findings)
        detected_imports.extend(nested_imports)
        return

    # 2. Embedded NumPy .npy member
    if raw.startswith(_NPY_MAGIC) or lower.endswith(".npy"):
        from .numpy_scanner import scan_npy_bytes

        npy_findings, _meta, npy_imports = scan_npy_bytes(
            raw,
            file_path=file_str,
            location_prefix=loc,
            limits=limits,
        )
        findings.extend(npy_findings)
        detected_imports.extend(npy_imports)
        return

    # 3. TorchScript Python source under /code/
    if allow_torchscript_code and lower.endswith(".py") and "/code/" in f"/{norm}":
        code_text = raw[: 2 * 1024 * 1024].decode("utf-8", errors="replace")
        for label, pat in _TORCHSCRIPT_DANGEROUS_PATTERNS:
            m = pat.search(code_text)
            if m:
                findings.append(
                    _make_finding(
                        "MS012",
                        file_str,
                        f"TorchScript source '{member_name}' contains suspicious pattern ({label}).",
                        loc,
                        m.group(0)[:100],
                    )
                )
        return

    # 4. Explicit pickle filename OR magic-byte pickle / compressed pickle detection
    is_explicit_pkl = lower.endswith(".pkl") or lower.endswith(".pickle") or Path(lower).name == "data.pkl"
    if is_explicit_pkl:
        pickle_members.append(member_name)
        res = scan_pickle_bytes(raw, file_path=file_str, location_prefix=loc, limits=limits)
        findings.extend(res.findings)
        detected_imports.extend(res.imports)
        return

    # Magic-byte check for disguised / non-.pkl pickle streams (e.g. archive/data)
    if looks_like_pickle(raw):
        pickle_members.append(member_name)
        res = scan_pickle_bytes(raw, file_path=file_str, location_prefix=loc, limits=limits)
        findings.extend(res.findings)
        detected_imports.extend(res.imports)
        return

    if is_compressed_stream(raw):
        try:
            dec = safe_decompress_stream(raw, limits)
        except Exception:
            dec = None
        if dec is not None:
            if dec.startswith(_ZIP_MAGICS):
                nested_findings, nested_imports = scan_zip_bytes_recursive(
                    dec,
                    file_path=file_str,
                    location_prefix=loc,
                    limits=limits,
                    depth=depth + 1,
                )
                findings.extend(nested_findings)
                detected_imports.extend(nested_imports)
            elif dec.startswith(_NPY_MAGIC):
                from .numpy_scanner import scan_npy_bytes

                npy_findings, _meta, npy_imports = scan_npy_bytes(
                    dec,
                    file_path=file_str,
                    location_prefix=loc,
                    limits=limits,
                )
                findings.extend(npy_findings)
                detected_imports.extend(npy_imports)
            elif looks_like_pickle(dec):
                pickle_members.append(member_name)
                res = scan_pickle_bytes(
                    dec,
                    file_path=file_str,
                    location_prefix=loc,
                    limits=limits,
                    allow_joblib_decompress=False,
                )
                findings.extend(res.findings)
                detected_imports.extend(res.imports)


def scan_zip_bytes_recursive(
    data: bytes,
    file_path: str,
    location_prefix: str,
    limits: ScanLimits,
    depth: int = 1,
) -> tuple[list[Finding], list[str]]:
    """Safely inspect a nested zip archive in-memory with strict depth and size bounds."""
    findings: list[Finding] = []
    detected_imports: list[str] = []

    if depth > limits.max_nested_archive_depth:
        findings.append(
            _make_finding(
                "MS010",
                file_path,
                f"Nested archive depth ({depth}) exceeded safety limit ({limits.max_nested_archive_depth}).",
                location_prefix,
                f"depth={depth}",
            )
        )
        return findings, detected_imports

    if len(data) > limits.max_nested_archive_bytes:
        findings.append(
            _make_finding(
                "MS010",
                file_path,
                f"Nested archive size ({len(data)} bytes) exceeds safety limit ({limits.max_nested_archive_bytes} bytes).",
                location_prefix,
                f"size={len(data)}",
            )
        )
        return findings, detected_imports

    try:
        with zipfile.ZipFile(io.BytesIO(data), "r") as zf:
            zip_findings, infos = inspect_zip_safety(
                zf,
                file_path,
                limits,
                allow_torchscript_code=True,
                location_prefix=location_prefix,
            )
            findings.extend(zip_findings)
            pickle_members: list[str] = []
            for info in infos:
                if info.is_dir():
                    continue
                if info.file_size > limits.max_nested_archive_bytes:
                    findings.append(
                        _make_finding(
                            "MS010",
                            file_path,
                            f"Nested archive entry '{info.filename}' uncompressed size ({info.file_size} bytes) exceeds safety limit.",
                            f"{location_prefix}:{info.filename}",
                            f"size={info.file_size}",
                        )
                    )
                    continue
                raw = _read_zip_member_bounded(zf, info, limits.max_pickle_bytes)
                _scan_member_bytes(
                    raw=raw,
                    member_name=info.filename,
                    file_str=file_path,
                    location_prefix=location_prefix,
                    limits=limits,
                    depth=depth,
                    findings=findings,
                    detected_imports=detected_imports,
                    pickle_members=pickle_members,
                    allow_torchscript_code=True,
                )
    except zipfile.BadZipFile as exc:
        findings.append(
            _make_finding(
                "MS013",
                file_path,
                f"Nested zip archive at '{location_prefix}' is corrupt or unreadable: {exc}",
                location_prefix,
                str(exc)[:120],
            )
        )

    return findings, detected_imports


def is_tar_archive(path: Path) -> bool:
    """Return True if path looks like a tar archive (uncompressed ustar or tarfile-readable)."""
    try:
        with path.open("rb") as fh:
            hdr = fh.read(512)
        if len(hdr) >= 265 and hdr[257:262] == b"ustar":
            return True
        if hdr.startswith((b"\x1f\x8b", b"BZh", b"\xfd7zXZ\x00")):
            return tarfile.is_tarfile(path)
    except Exception:
        return False
    return False


def _scan_tar_checkpoint(
    path: Path,
    file_str: str,
    sha256: str,
    file_size: int,
    limits: ScanLimits,
) -> tuple[list[Finding], ModelBOM]:
    """Statically inspect a legacy tar-format PyTorch checkpoint without extracting."""
    findings: list[Finding] = []
    detected_imports: list[str] = []
    metadata: dict[str, Any] = {}
    pickle_members: list[str] = []
    archive_entries = 0

    try:
        with tarfile.open(path, "r:*") as tf:
            members = tf.getmembers()
            archive_entries = len(members)
            if archive_entries > limits.max_zip_entries:
                findings.append(
                    _make_finding(
                        "MS010",
                        file_str,
                        f"Tar archive contains {archive_entries} entries, exceeding safety limit ({limits.max_zip_entries}).",
                        "tar:directory",
                        f"entries={archive_entries}",
                    )
                )

            total_size = 0
            for member in members:
                name = member.name
                if is_zip_slip_path(name):
                    findings.append(
                        _make_finding(
                            "MS009",
                            file_str,
                            f"Tar entry '{name}' contains path traversal or absolute path.",
                            f"tar:{name}",
                            name,
                        )
                    )
                if (member.issym() or member.islnk()) and is_zip_slip_path(member.linkname):
                    findings.append(
                        _make_finding(
                            "MS009",
                            file_str,
                            f"Tar link '{name}' -> '{member.linkname}' escapes archive root.",
                            f"tar:{name}",
                            member.linkname,
                        )
                    )

                total_size += max(member.size, 0)
                lower = name.lower()
                ext = Path(lower).suffix
                if ext in _UNEXPECTED_EXEC_EXTS:
                    findings.append(
                        _make_finding(
                            "MS011",
                            file_str,
                            f"Unexpected executable, script, or native binary '{name}' bundled inside tar model archive.",
                            f"tar:{name}",
                            name,
                        )
                    )
                elif ext == ".py":
                    norm = name.replace("\\", "/")
                    if "/code/" not in f"/{norm}":
                        findings.append(
                            _make_finding(
                                "MS011",
                                file_str,
                                f"Unexpected Python script '{name}' bundled inside tar model archive.",
                                f"tar:{name}",
                                name,
                            )
                        )

                if member.isfile():
                    extracted = tf.extractfile(member)
                    if extracted is not None:
                        raw = extracted.read(limits.max_pickle_bytes + 1)
                        _scan_member_bytes(
                            raw=raw,
                            member_name=name,
                            file_str=file_str,
                            location_prefix="tar",
                            limits=limits,
                            depth=0,
                            findings=findings,
                            detected_imports=detected_imports,
                            pickle_members=pickle_members,
                            allow_torchscript_code=True,
                        )

            if total_size > limits.max_zip_uncompressed_bytes:
                findings.append(
                    _make_finding(
                        "MS010",
                        file_str,
                        f"Total tar archive size ({total_size} bytes) exceeds safety limit ({limits.max_zip_uncompressed_bytes} bytes).",
                        "tar:total_size",
                        f"size={total_size}",
                    )
                )

            metadata["pickle_members"] = pickle_members
            if pickle_members:
                findings.append(
                    _make_finding(
                        "MS014",
                        file_str,
                        f"Legacy tar PyTorch checkpoint uses pickle serialization ({', '.join(pickle_members[:3])}); migrate to Safetensors.",
                        f"tar:{pickle_members[0]}",
                        pickle_members[0],
                    )
                )
    except (tarfile.TarError, OSError) as exc:
        findings.append(
            _make_finding(
                "MS013",
                file_str,
                f"Legacy tar PyTorch archive is corrupt or unreadable: {exc}",
                "tar:header",
                str(exc)[:120],
            )
        )

    mbom = ModelBOM(
        file_path=file_str,
        sha256=sha256,
        format="pytorch-tar",
        file_size_bytes=file_size,
        metadata=metadata,
        detected_imports=sorted(set(detected_imports)),
        archive_entries=archive_entries,
    )
    return findings, mbom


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

    if magic.startswith(_ZIP_MAGICS):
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

                    if Path(lower).name == "version":
                        ver_bytes = _read_zip_member_bounded(zf, info, 128)
                        metadata["pytorch_archive_version"] = ver_bytes.decode("utf-8", errors="replace").strip()
                        continue

                    # Fast header peek so large raw tensor blobs are not read into memory unless magic matches
                    with zf.open(info, "r") as fh_peek:
                        head = fh_peek.read(64)

                    is_explicit = (
                        lower.endswith((".pkl", ".pickle", ".npy", ".zip"))
                        or Path(lower).name == "data.pkl"
                        or (lower.endswith(".py") and "/code/" in f"/{norm}")
                    )
                    magic_interesting = (
                        head.startswith(_ZIP_MAGICS)
                        or head.startswith(_NPY_MAGIC)
                        or is_compressed_stream(head)
                        or (len(head) >= 2 and head[0] == 0x80 and head[1] in (2, 3, 4, 5))
                        or (len(head) >= 2 and head[0:1] in (b"c", b"(", b"}", b"]", b"P"))
                    )
                    if not is_explicit and not magic_interesting:
                        continue

                    raw = _read_zip_member_bounded(zf, info, limits.max_pickle_bytes)
                    _scan_member_bytes(
                        raw=raw,
                        member_name=name,
                        file_str=file_str,
                        location_prefix="zip",
                        limits=limits,
                        depth=0,
                        findings=findings,
                        detected_imports=detected_imports,
                        pickle_members=pickle_members,
                        allow_torchscript_code=True,
                    )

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
    elif is_tar_archive(path):
        return _scan_tar_checkpoint(path, file_str, sha256, file_size, limits)
    else:
        # Legacy non-zip PyTorch checkpoint (raw or compressed pickle stream)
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
