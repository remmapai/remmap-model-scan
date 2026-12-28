> **Archived — Consolidated into Flagship [remmapai/remmap](https://github.com/remmapai/remmap) (`v0.12.0+`)**
>
> Full rule parity (MDL001-MDL037) now ships directly inside flagship **RemMap** under the modular `ai-security` module via `remmap model` (plus unified `remmap scan` and MCP server tools).
>
> Install flagship RemMap instead:
> ```bash
> pip install remmap
> remmap model .
> ```

---

# remmap-model-scan

Zero-dependency static security scanner and Model Bill of Materials (MBOM) generator for AI/ML model files.

`remmap-model-scan` inspects untrusted model artifacts **without ever unpickling, loading weights, executing model code, or extracting archives to disk**.

## Supported Formats

| Format | Extensions | Static Checks |
| --- | --- | --- |
| **Pickle / Joblib** | `.pkl`, `.pickle`, `.joblib` | Static `pickletools.genops` opcode & stack/memo analysis (`GLOBAL`, `STACK_GLOBAL`, `INST`, `OBJ`, `REDUCE`, `NEWOBJ`, `NEWOBJ_EX`, `BUILD`, `EXT*`), dangerous callables, obfuscated gadget chains, bounded joblib decompression |
| **PyTorch** | `.pt`, `.pth`, `.bin`, `.ckpt` | Zip-slip traversal, zip-bomb compression ratio/size guards, unexpected scripts/binaries (`.py`, `.sh`, `.exe`, `.so`, `.dll`), embedded `.pkl` scanning, TorchScript `code/*.py` inspection, legacy raw pickle support |
| **Keras (v3 & HDF5)** | `.keras`, `.h5`, `.hdf5` | `Lambda` layer bytecode/code execution, custom/unregistered layer classes, external weight URLs, embedded pickles, HDF5 magic validation and embedded `model_config` extraction without `h5py` |
| **Safetensors** | `.safetensors` | 8-byte header length guard, strict JSON header parsing, tensor `data_offsets` bounds & dtype/shape size validation, overlapping tensor range detection, `__metadata__` script/URL inspection |
| **GGUF** | `.gguf` | Binary `GGUF` v2/v3 header & KV metadata parsing with bounds guards, architecture & quantization extraction, Jinja2 SSTI, string-array & prompt-injection detection in `tokenizer.chat_template` |
| **NumPy** | `.npy`, `.npz` | Pure-stdlib `.npy` v1/v2/v3 header parsing, `dtype=object` embedded pickle detection & opcode scanning, full `.npz` archive inspection |
| **ONNX** | `.onnx` | Pure-stdlib protobuf wire parser detecting external tensor data path traversal/unsafe URIs, custom/non-standard operator domains, and suspicious metadata |

## Installation

```bash
pip install remmap-model-scan
```

Or run directly from source with Python 3.10+ (zero external runtime dependencies):

```bash
PYTHONPATH=src python3 -m remmap_model_scan scan ./models/
```

## Usage

### Scan a model file or directory

```bash
# Human-readable report with MBOM summary
remmap-model-scan scan ./models/ --mbom

# JSON output (includes summary, findings, and full MBOM)
remmap-model-scan scan ./models/ --format json

# SARIF 2.1.0 for GitHub Code Scanning
remmap-model-scan scan ./models/ --format sarif --output model-scan.sarif

# Markdown report for pull requests
remmap-model-scan scan ./models/ --format markdown --output report.md
```

### Generate a standalone Model Bill of Materials (MBOM)

```bash
remmap-model-scan mbom ./models/ --format json --output mbom.json
remmap-model-scan mbom ./models/ --format markdown
```

### Baselines, CI gating, and PR diffs

```bash
# Write a baseline of currently accepted findings
remmap-model-scan scan ./models/ --write-baseline .model-scan-baseline.json --fail-on none

# Scan only new findings not in the baseline, failing on high or critical
remmap-model-scan scan ./models/ --baseline .model-scan-baseline.json --fail-on high

# Scan only model files changed since main
remmap-model-scan scan ./models/ --changed-since origin/main --fail-on high
```

### List all rules

```bash
remmap-model-scan list-rules
remmap-model-scan list-rules --format json
```

## MCP Server Mode

`remmap-model-scan` includes an offline JSON-RPC 2.0 stdio MCP server exposing `scan_model_file`, `scan_model_directory`, `generate_mbom`, and `list_rules`:

```bash
remmap-model-scan-mcp
# or
remmap-model-scan --mcp
# or
remmap-model-scan mcp-server
```

## GitHub Action

```yaml
- name: Static AI Model Security Scan
  uses: remmapai/remmap-model-scan@v0.1.0
  with:
    path: ./models
    fail-on: high
    sarif-file: model-scan.sarif
    mbom-file: mbom.json

- name: Upload SARIF to GitHub Code Scanning
  uses: github/codeql-action/upload-sarif@v3
  if: always()
  with:
    sarif_file: model-scan.sarif
```

## Safety Guarantees

- **Never calls** `pickle.loads`, `torch.load`, `keras.models.load_model`, `eval`, or `exec`.
- **Never extracts** zip archives to disk.
- Enforces strict bounds on header lengths, pickle byte size, opcode count, zip compression ratios, and GGUF KV counts.

## License

MIT License. See [LICENSE](LICENSE).
