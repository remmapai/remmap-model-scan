"""Safe static Keras (.keras zip) and HDF5 (.h5/.hdf5) model scanner (zero dependencies, no h5py)."""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any
import zipfile

from .model import Finding, ModelBOM, ScanLimits
from .pickle_scanner import scan_pickle_bytes
from .pytorch_scanner import inspect_zip_safety
from .rules import RULES

HDF5_MAGIC = b"\x89HDF\r\n\x1a\n"

_URL_PATTERN = re.compile(r"(?:https?|ftp|s3|gs)://[^\s\"'<>]+", re.IGNORECASE)

_STANDARD_KERAS_MODULE_PREFIXES = (
    "keras",
    "keras.",
    "tf_keras",
    "tf_keras.",
    "tensorflow.keras",
    "tensorflow.python.keras",
    "builtins",
)

_STANDARD_KERAS_CLASSES = {
    "Sequential",
    "Functional",
    "Model",
    "InputLayer",
    "Dense",
    "Dropout",
    "Activation",
    "Flatten",
    "Reshape",
    "Permute",
    "RepeatVector",
    "Conv1D",
    "Conv2D",
    "Conv3D",
    "DepthwiseConv2D",
    "SeparableConv2D",
    "Conv2DTranspose",
    "MaxPooling1D",
    "MaxPooling2D",
    "MaxPooling3D",
    "AveragePooling1D",
    "AveragePooling2D",
    "AveragePooling3D",
    "GlobalMaxPooling1D",
    "GlobalMaxPooling2D",
    "GlobalAveragePooling1D",
    "GlobalAveragePooling2D",
    "BatchNormalization",
    "LayerNormalization",
    "GroupNormalization",
    "Embedding",
    "LSTM",
    "GRU",
    "SimpleRNN",
    "Bidirectional",
    "MultiHeadAttention",
    "Attention",
    "AdditiveAttention",
    "Add",
    "Subtract",
    "Multiply",
    "Average",
    "Maximum",
    "Minimum",
    "Concatenate",
    "Dot",
    "ReLU",
    "LeakyReLU",
    "PReLU",
    "ELU",
    "Softmax",
    "Rescaling",
    "Normalization",
    "TextVectorization",
    "ZeroPadding2D",
    "UpSampling2D",
    "Cropping2D",
    "SpatialDropout2D",
    "GaussianNoise",
    "GlorotUniform",
    "GlorotNormal",
    "HeNormal",
    "HeUniform",
    "Zeros",
    "Ones",
    "Constant",
    "RandomNormal",
    "RandomUniform",
    "TruncatedNormal",
    "Orthogonal",
    "L1",
    "L2",
    "L1L2",
    "Adam",
    "AdamW",
    "SGD",
    "RMSprop",
    "Adagrad",
    "Adadelta",
    "Nadam",
    "LossScaleOptimizer",
    "CategoricalCrossentropy",
    "SparseCategoricalCrossentropy",
    "BinaryCrossentropy",
    "MeanSquaredError",
    "MeanAbsoluteError",
    "DTypePolicy",
    "Policy",
}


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


def _is_standard_module(module: str) -> bool:
    mod = module.strip()
    if not mod:
        return True
    return any(mod == p.rstrip(".") or mod.startswith(p) for p in _STANDARD_KERAS_MODULE_PREFIXES)


def _analyze_keras_config(
    obj: Any,
    file_path: str,
    location: str,
    findings: list[Finding],
    detected_layers: list[str],
    seen: set[tuple[str, str, str]],
) -> None:
    """Recursively inspect a parsed Keras config object for Lambda layers, custom objects, and URLs."""

    def _add(rule_id: str, message: str, loc: str, evidence: str, metadata: dict[str, Any] | None = None) -> None:
        key = (rule_id, loc, evidence)
        if key not in seen:
            seen.add(key)
            findings.append(_make_finding(rule_id, file_path, message, loc, evidence, metadata))

    def _walk(node: Any, path_ctx: str) -> None:
        if isinstance(node, dict):
            class_name = node.get("class_name")
            module = node.get("module")
            reg_name = node.get("registered_name")
            cfg = node.get("config")

            if isinstance(class_name, str):
                detected_layers.append(class_name)
                layer_name = cfg.get("name", class_name) if isinstance(cfg, dict) else class_name

                if class_name == "Lambda" or (isinstance(reg_name, str) and "lambda" in reg_name.lower()):
                    func_info = ""
                    if isinstance(cfg, dict) and "function" in cfg:
                        fn = cfg["function"]
                        func_info = f" (function={str(fn)[:80]})"
                    _add(
                        "MS015",
                        f"Keras Lambda layer '{layer_name}' embeds executable Python code/bytecode{func_info}.",
                        f"{location}:{path_ctx}",
                        f"Lambda:{layer_name}",
                        {"layer_name": layer_name, "class_name": class_name},
                    )
                else:
                    # Check custom / non-standard module or registered_name
                    if isinstance(module, str) and not _is_standard_module(module):
                        _add(
                            "MS016",
                            f"Keras config references custom non-standard module '{module}.{class_name}' in layer '{layer_name}'.",
                            f"{location}:{path_ctx}",
                            f"{module}.{class_name}",
                            {"module": module, "class_name": class_name},
                        )
                    elif isinstance(reg_name, str) and reg_name and not reg_name.startswith("keras.") and reg_name not in _STANDARD_KERAS_CLASSES:
                        _add(
                            "MS016",
                            f"Keras config references custom registered object '{reg_name}' (class '{class_name}').",
                            f"{location}:{path_ctx}",
                            f"{reg_name}",
                            {"registered_name": reg_name, "class_name": class_name},
                        )
                    elif (
                        isinstance(cfg, dict)
                        and "layers" not in cfg
                        and class_name not in _STANDARD_KERAS_CLASSES
                        and not module
                        and class_name.isidentifier()
                        and path_ctx.endswith("layers")
                    ):
                        _add(
                            "MS016",
                            f"Unrecognized custom Keras layer class '{class_name}' in '{layer_name}'.",
                            f"{location}:{path_ctx}",
                            class_name,
                            {"class_name": class_name},
                        )

            for k, v in node.items():
                child_ctx = f"{path_ctx}.{k}" if path_ctx else str(k)
                if isinstance(v, str):
                    m = _URL_PATTERN.search(v)
                    if m:
                        _add(
                            "MS017",
                            f"External URL '{m.group(0)}' referenced in Keras config field '{child_ctx}'.",
                            f"{location}:{child_ctx}",
                            m.group(0)[:120],
                        )
                else:
                    _walk(v, child_ctx)
        elif isinstance(node, list):
            for idx, item in enumerate(node):
                if isinstance(item, str):
                    m = _URL_PATTERN.search(item)
                    if m:
                        _add(
                            "MS017",
                            f"External URL '{m.group(0)}' referenced in Keras config list '{path_ctx}[{idx}]'.",
                            f"{location}:{path_ctx}[{idx}]",
                            m.group(0)[:120],
                        )
                else:
                    _walk(item, path_ctx)

    _walk(obj, "root")


def scan_keras_zip_file(
    path: Path,
    sha256: str,
    file_size: int,
    limits: ScanLimits | None = None,
) -> tuple[list[Finding], ModelBOM]:
    """Scan a Keras v3 (.keras) zip archive statically."""
    limits = limits or ScanLimits()
    file_str = str(path)
    findings: list[Finding] = []
    detected_layers: list[str] = []
    detected_imports: list[str] = []
    metadata: dict[str, Any] = {}
    architecture: str | None = None
    archive_entries: int | None = None
    seen: set[tuple[str, str, str]] = set()

    try:
        with zipfile.ZipFile(path, "r") as zf:
            zip_findings, infos = inspect_zip_safety(zf, file_str, limits, allow_torchscript_code=False)
            findings.extend(zip_findings)
            archive_entries = len(infos)

            for info in infos:
                if info.is_dir():
                    continue
                name = info.filename
                lower = name.lower()

                if lower.endswith(".pkl") or lower.endswith(".pickle"):
                    findings.append(
                        _make_finding(
                            "MS018",
                            file_str,
                            f"Unexpected pickle file '{name}' embedded inside .keras archive.",
                            f"zip:{name}",
                            name,
                        )
                    )
                    with zf.open(info, "r") as fh:
                        raw_pkl = fh.read(limits.max_pickle_bytes + 1)
                    pkl_res = scan_pickle_bytes(raw_pkl, file_str, location_prefix=f"zip:{name}", limits=limits)
                    findings.extend(pkl_res.findings)
                    detected_imports.extend(pkl_res.imports)
                elif Path(lower).name == "config.json":
                    with zf.open(info, "r") as fh:
                        raw = fh.read(16 * 1024 * 1024)
                    try:
                        cfg = json.loads(raw.decode("utf-8"))
                        if isinstance(cfg, dict):
                            architecture = str(cfg.get("class_name", "")) or None
                        _analyze_keras_config(cfg, file_str, f"zip:{name}", findings, detected_layers, seen)
                    except Exception as exc:
                        findings.append(
                            _make_finding(
                                "MS020",
                                file_str,
                                f"Failed to parse Keras config.json: {exc}",
                                f"zip:{name}",
                                str(exc)[:120],
                            )
                        )
                elif Path(lower).name == "metadata.json":
                    with zf.open(info, "r") as fh:
                        raw = fh.read(2 * 1024 * 1024)
                    try:
                        meta = json.loads(raw.decode("utf-8"))
                        if isinstance(meta, dict):
                            metadata.update(meta)
                    except Exception:
                        pass
    except zipfile.BadZipFile as exc:
        findings.append(
            _make_finding(
                "MS013",
                file_str,
                f"Keras archive is corrupt or not a valid ZIP file: {exc}",
                "zip:header",
                str(exc)[:120],
            )
        )

    mbom = ModelBOM(
        file_path=file_str,
        sha256=sha256,
        format="keras-zip",
        file_size_bytes=file_size,
        architecture=architecture,
        metadata=metadata,
        detected_imports=sorted(set(detected_imports)),
        detected_layers=sorted(set(detected_layers)),
        archive_entries=archive_entries,
    )
    return findings, mbom


def _extract_embedded_json_objects(raw: bytes) -> list[tuple[int, dict[str, Any]]]:
    """Safely locate and parse embedded Keras JSON config objects in an HDF5 binary stream."""
    results: list[tuple[int, dict[str, Any]]] = []
    markers = (b'{"class_name"', b'{ "class_name"', b'{"backend"', b'{"loss"')
    decoder = json.JSONDecoder()
    visited_starts: set[int] = set()

    for marker in markers:
        pos = 0
        while True:
            idx = raw.find(marker, pos)
            if idx == -1:
                break
            pos = idx + len(marker)
            if idx in visited_starts:
                continue
            visited_starts.add(idx)

            # Decode a bounded slice starting at idx (max 4 MB per JSON config)
            snippet = raw[idx : idx + 4 * 1024 * 1024]
            try:
                text = snippet.decode("utf-8", errors="ignore")
                obj, _end = decoder.raw_decode(text)
                if isinstance(obj, dict) and (
                    "class_name" in obj or "layers" in obj or "config" in obj or "optimizer_config" in obj
                ):
                    results.append((idx, obj))
            except Exception:
                continue
    return results


def scan_hdf5_file(
    path: Path,
    sha256: str,
    file_size: int,
    limits: ScanLimits | None = None,
) -> tuple[list[Finding], ModelBOM]:
    """Scan a Keras HDF5 (.h5/.hdf5) model file statically without requiring h5py."""
    limits = limits or ScanLimits()
    file_str = str(path)
    findings: list[Finding] = []
    detected_layers: list[str] = []
    metadata: dict[str, Any] = {}
    architecture: str | None = None
    seen: set[tuple[str, str, str]] = set()

    with path.open("rb") as fh:
        header = fh.read(8)
        if header != HDF5_MAGIC:
            findings.append(
                _make_finding(
                    "MS019",
                    file_str,
                    f"File does not start with valid HDF5 signature (got {header!r}).",
                    "hdf5:header",
                    header.hex(),
                )
            )
            mbom = ModelBOM(
                file_path=file_str,
                sha256=sha256,
                format="hdf5-invalid",
                file_size_bytes=file_size,
            )
            return findings, mbom

        fh.seek(0)
        raw = fh.read(limits.max_hdf5_scan_bytes)

    embedded = _extract_embedded_json_objects(raw)
    metadata["embedded_config_count"] = len(embedded)
    for offset, cfg in embedded:
        if architecture is None and isinstance(cfg.get("class_name"), str):
            architecture = cfg["class_name"]
        if isinstance(cfg.get("keras_version"), str):
            metadata["keras_version"] = cfg["keras_version"]
        if isinstance(cfg.get("backend"), str):
            metadata["backend"] = cfg["backend"]
        _analyze_keras_config(cfg, file_str, f"hdf5:offset={offset}", findings, detected_layers, seen)

    # Also check if model_config key exists with malformed JSON right after it
    if not embedded and b"model_config" in raw:
        idx = raw.find(b"model_config")
        tail = raw[idx : idx + 512]
        if b"{" in tail:
            findings.append(
                _make_finding(
                    "MS020",
                    file_str,
                    "HDF5 file references model_config but embedded JSON could not be cleanly decoded.",
                    f"hdf5:offset={idx}",
                    "malformed model_config",
                )
            )

    mbom = ModelBOM(
        file_path=file_str,
        sha256=sha256,
        format="keras-hdf5",
        file_size_bytes=file_size,
        architecture=architecture,
        metadata=metadata,
        detected_layers=sorted(set(detected_layers)),
    )
    return findings, mbom
