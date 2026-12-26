"""remmap-model-scan: Static security scanner and MBOM generator for AI/ML model files."""

from __future__ import annotations

__version__ = "0.1.0"

from .engine import scan_directory, scan_file, scan_paths
from .model import FileScanResult, Finding, ModelBOM, ScanLimits, Severity
from .rules import RULES, Rule

__all__ = [
    "__version__",
    "FileScanResult",
    "Finding",
    "ModelBOM",
    "Rule",
    "RULES",
    "ScanLimits",
    "Severity",
    "scan_directory",
    "scan_file",
    "scan_paths",
]
