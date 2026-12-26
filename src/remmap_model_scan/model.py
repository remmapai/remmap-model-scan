"""Core data models for remmap-model-scan."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import hashlib
from typing import Any


class Severity(str, Enum):
    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    INFO = "info"

    @property
    def rank(self) -> int:
        return _SEVERITY_RANK[self]

    @property
    def sarif_level(self) -> str:
        if self in (Severity.CRITICAL, Severity.HIGH):
            return "error"
        if self == Severity.MEDIUM:
            return "warning"
        return "note"

    @classmethod
    def from_str(cls, value: str) -> "Severity":
        normalized = value.strip().lower()
        for member in cls:
            if member.value == normalized:
                return member
        raise ValueError(f"Unknown severity: {value!r}")


_SEVERITY_RANK: dict[Severity, int] = {
    Severity.INFO: 0,
    Severity.LOW: 1,
    Severity.MEDIUM: 2,
    Severity.HIGH: 3,
    Severity.CRITICAL: 4,
}


@dataclass(frozen=True)
class ScanLimits:
    """Safety bounds enforced across all static parsers."""

    max_pickle_bytes: int = 64 * 1024 * 1024
    max_pickle_opcodes: int = 500_000
    max_zip_entries: int = 10_000
    max_zip_uncompressed_bytes: int = 20 * 1024 * 1024 * 1024
    max_zip_compression_ratio: float = 100.0
    zip_ratio_min_uncompressed_bytes: int = 1 * 1024 * 1024
    max_safetensors_header_bytes: int = 100 * 1024 * 1024
    max_gguf_kv_count: int = 50_000
    max_gguf_string_bytes: int = 4 * 1024 * 1024
    max_gguf_array_len: int = 2_000_000
    max_hdf5_scan_bytes: int = 32 * 1024 * 1024
    max_joblib_decompressed_bytes: int = 64 * 1024 * 1024
    max_nested_archive_depth: int = 3
    max_nested_archive_bytes: int = 64 * 1024 * 1024
    max_onnx_bytes: int = 64 * 1024 * 1024
    max_onnx_protobuf_depth: int = 16


@dataclass
class Finding:
    rule_id: str
    severity: Severity
    title: str
    message: str
    file_path: str
    location: str = ""
    evidence: str = ""
    remediation: str = ""
    cwe: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def fingerprint(self) -> str:
        raw = f"{self.rule_id}|{self.file_path}|{self.location}|{self.evidence}"
        return hashlib.sha256(raw.encode("utf-8", errors="replace")).hexdigest()[:16]

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "severity": self.severity.value,
            "title": self.title,
            "message": self.message,
            "file_path": self.file_path,
            "location": self.location,
            "evidence": self.evidence,
            "remediation": self.remediation,
            "cwe": self.cwe,
            "fingerprint": self.fingerprint,
            "metadata": self.metadata,
        }


@dataclass
class ModelBOM:
    """Model Bill of Materials (MBOM) for a scanned model artifact."""

    file_path: str
    sha256: str
    format: str
    file_size_bytes: int
    tensor_count: int | None = None
    architecture: str | None = None
    quantization: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    detected_imports: list[str] = field(default_factory=list)
    detected_layers: list[str] = field(default_factory=list)
    archive_entries: int | None = None
    risk_summary: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "file_path": self.file_path,
            "sha256": self.sha256,
            "format": self.format,
            "file_size_bytes": self.file_size_bytes,
            "tensor_count": self.tensor_count,
            "architecture": self.architecture,
            "quantization": self.quantization,
            "metadata": self.metadata,
            "detected_imports": sorted(set(self.detected_imports)),
            "detected_layers": sorted(set(self.detected_layers)),
            "archive_entries": self.archive_entries,
            "risk_summary": self.risk_summary,
        }


@dataclass
class FileScanResult:
    file_path: str
    format: str
    findings: list[Finding] = field(default_factory=list)
    mbom: ModelBOM | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "file_path": self.file_path,
            "format": self.format,
            "findings": [f.to_dict() for f in self.findings],
            "mbom": self.mbom.to_dict() if self.mbom else None,
            "error": self.error,
        }
