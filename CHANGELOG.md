# Changelog

## 0.2.0 (2026-12-26)

- Added magic-byte-first format detection with extension-mismatch detection (`MS030`) and explicit unrecognized/uninspected format findings (`MS029`).
- Added pure-stdlib NumPy `.npy` (v1/v2/v3) and `.npz` static scanner (`MS032`) that detects `dtype=object` arrays and feeds embedded pickle payloads into the static opcode analyzer.
- Hardened PyTorch archive scanning to inspect every zip member by magic bytes (catching non-`.pkl` pickle members), recursively scan nested zip archives with depth/size bounds, and scan legacy tar-format `.pt` checkpoints.
- Added pure-stdlib ONNX protobuf wire scanner (`MS033`–`MS035`) detecting external tensor data path traversal/unsafe locations, custom/non-standard operator domains, malformed protobufs, and suspicious metadata.
- Enabled bounded gzip/zlib/bz2/lzma decompression across all pickle formats and added `PERSID`/`BINPERSID` opcode detection (`MS031`).
- Hardened GGUF `chat_template` inspection for string arrays and oversized arrays (>256 entries), and added prompt-injection and base64-encoded payload detection (`MS036`) across GGUF, Safetensors, and ONNX metadata.

## 0.1.0 (2026-12-26)

- Initial release of `remmap-model-scan`.
- Added safe static Pickle opcode & stack/memo analyzer (`MS001`–`MS008`) with bounded joblib decompression.
- Added PyTorch archive scanner (`MS009`–`MS014`) with zip-slip, zip-bomb, bundled script, and TorchScript checks.
- Added Keras `.keras` zip and HDF5 `.h5`/`.hdf5` scanner (`MS015`–`MS020`) without requiring `h5py`.
- Added Safetensors binary header validator (`MS021`–`MS024`) with bounds, dtype/shape, overlap, and `__metadata__` checks.
- Added GGUF v2/v3 binary header parser (`MS025`–`MS028`) with Jinja2 SSTI `chat_template` detection.
- Added Model Bill of Materials (MBOM) generation, SARIF 2.1.0 / JSON / Markdown / Text formatters, baselines, `--changed-since`, GitHub Action, and offline stdio MCP server.
