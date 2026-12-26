# Security Policy

## Reporting a Vulnerability

If you discover a security vulnerability in `remmap-model-scan` — such as a scanner bypass, denial-of-service in a binary parser, or unsafe handling of untrusted model artifacts — please report it responsibly by emailing **contact@remmap.com** with:

- A clear description of the issue and affected format/parser.
- Minimal reproduction steps or a synthetic test fixture.
- Expected vs. actual behavior.

Please do not open a public GitHub issue for undisclosed security vulnerabilities.

## Safety Guarantees

`remmap-model-scan` is designed to inspect untrusted AI/ML model files **statically**:

- It **never** calls `pickle.loads`, `torch.load`, `keras.models.load_model`, `eval`, or `exec` on target files.
- It **never** extracts zip archives to disk.
- All parsers enforce bounded read sizes, opcode limits, header limits, and zip-bomb compression ratio guards.
