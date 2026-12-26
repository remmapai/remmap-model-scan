# Changelog

## 0.1.0 (2026-12-26)

- Initial release of `remmap-model-scan`.
- Added safe static Pickle opcode & stack/memo analyzer (`MS001`–`MS008`) with bounded joblib decompression.
- Added PyTorch archive scanner (`MS009`–`MS014`) with zip-slip, zip-bomb, bundled script, and TorchScript checks.
- Added Keras `.keras` zip and HDF5 `.h5`/`.hdf5` scanner (`MS015`–`MS020`) without requiring `h5py`.
- Added Safetensors binary header validator (`MS021`–`MS024`) with bounds, dtype/shape, overlap, and `__metadata__` checks.
- Added GGUF v2/v3 binary header parser (`MS025`–`MS028`) with Jinja2 SSTI `chat_template` detection.
- Added Model Bill of Materials (MBOM) generation, SARIF 2.1.0 / JSON / Markdown / Text formatters, baselines, `--changed-since`, GitHub Action, and offline stdio MCP server.
