---
name: remmap-model-scan
description: Statically scan AI/ML model files (Pickle, PyTorch, NumPy, ONNX, Keras, HDF5, Safetensors, GGUF) for code execution, archive attacks, header corruption, and template injection, and generate a Model Bill of Materials (MBOM).
---

# remmap-model-scan

Use `remmap-model-scan` to inspect AI/ML model artifacts offline without executing code or unpickling:

- **CLI scan:** `remmap-model-scan scan <path> --format json --mbom`
- **SARIF 2.1.0:** `remmap-model-scan scan <path> --format sarif --output model-scan.sarif`
- **MBOM only:** `remmap-model-scan mbom <path> --format json`
- **MCP server:** `remmap-model-scan-mcp` (tools: `scan_model_file`, `scan_model_directory`, `generate_mbom`, `list_rules`)
