"""Static rule catalog for remmap-model-scan."""

from __future__ import annotations

from dataclasses import dataclass

from .model import Severity


@dataclass(frozen=True)
class Rule:
    id: str
    title: str
    severity: Severity
    category: str
    cwe: str
    description: str
    remediation: str

    def to_dict(self) -> dict[str, str]:
        return {
            "id": self.id,
            "title": self.title,
            "severity": self.severity.value,
            "category": self.category,
            "cwe": self.cwe,
            "description": self.description,
            "remediation": self.remediation,
        }


_RULE_LIST: tuple[Rule, ...] = (
    # Pickle static opcode rules
    Rule(
        id="MS001",
        title="Pickle OS command or process execution callable",
        severity=Severity.CRITICAL,
        category="pickle",
        cwe="CWE-502",
        description="Pickle bytecode references an OS command or process spawning callable (e.g., os.system, posix.system, nt.system, subprocess.*).",
        remediation="Do not load this pickle artifact. Re-export weights in a safe tensor-only format such as Safetensors.",
    ),
    Rule(
        id="MS002",
        title="Pickle arbitrary code execution or dynamic import callable",
        severity=Severity.CRITICAL,
        category="pickle",
        cwe="CWE-502",
        description="Pickle bytecode references a dynamic code execution or import callable (e.g., builtins.eval, exec, compile, __import__, importlib, runpy, marshal.loads).",
        remediation="Reject this model file and verify provenance. Prefer Safetensors or verified weight-only formats.",
    ),
    Rule(
        id="MS003",
        title="Pickle network or data exfiltration callable",
        severity=Severity.HIGH,
        category="pickle",
        cwe="CWE-502",
        description="Pickle bytecode references a networking or browser callable (e.g., socket, urllib, requests, http.client, webbrowser) capable of outbound callbacks or exfiltration.",
        remediation="Do not deserialize this file. Inspect model provenance and convert trusted weights to Safetensors.",
    ),
    Rule(
        id="MS004",
        title="Pickle native FFI, filesystem, or sensitive builtin callable",
        severity=Severity.HIGH,
        category="pickle",
        cwe="CWE-502",
        description="Pickle bytecode references ctypes, shutil, builtins.open, setattr, or other high-risk system callables.",
        remediation="Audit the model source and avoid pickle deserialization for untrusted artifacts.",
    ),
    Rule(
        id="MS005",
        title="Obfuscated or dynamic pickle gadget chain",
        severity=Severity.HIGH,
        category="pickle",
        cwe="CWE-502",
        description="Pickle bytecode uses operator.attrgetter, methodcaller, builtins.getattr chaining, or a dynamic STACK_GLOBAL whose target cannot be statically verified.",
        remediation="Treat dynamically resolved pickle globals as untrusted code execution and block loading.",
    ),
    Rule(
        id="MS006",
        title="Opaque pickle extension registry opcode",
        severity=Severity.MEDIUM,
        category="pickle",
        cwe="CWE-502",
        description="Pickle bytecode uses EXT1/EXT2/EXT4 extension registry opcodes, which resolve callables from runtime copyreg state and obscure static analysis.",
        remediation="Re-serialize the model without custom copyreg extensions or migrate to Safetensors.",
    ),
    Rule(
        id="MS007",
        title="Suspicious pickle object construction or state mutation",
        severity=Severity.MEDIUM,
        category="pickle",
        cwe="CWE-502",
        description="Pickle bytecode invokes INST, OBJ, or BUILD with a dangerous callable or suspicious state payload.",
        remediation="Verify the exact classes instantiated by this checkpoint before loading.",
    ),
    Rule(
        id="MS008",
        title="Malformed, truncated, or oversized pickle stream",
        severity=Severity.MEDIUM,
        category="pickle",
        cwe="CWE-20",
        description="Pickle stream failed static opcode decoding or exceeded safety bounds (byte size or opcode count), which can indicate corruption or scanner evasion.",
        remediation="Verify file integrity and reject malformed or deliberately padded pickle payloads.",
    ),
    # PyTorch / Archive rules
    Rule(
        id="MS009",
        title="Zip-slip path traversal in model archive",
        severity=Severity.CRITICAL,
        category="archive",
        cwe="CWE-22",
        description="A zip archive entry contains path traversal segments ('../'), absolute paths, or Windows drive prefixes that could overwrite files on extraction.",
        remediation="Reject the archive immediately and never extract untrusted model archives without path canonicalization.",
    ),
    Rule(
        id="MS010",
        title="Zip-bomb compression or size anomaly in model archive",
        severity=Severity.HIGH,
        category="archive",
        cwe="CWE-409",
        description="A zip archive exhibits extreme compression ratios, excessive uncompressed size, or excessive entry count indicative of a decompression bomb.",
        remediation="Do not decompress this archive. Verify the artifact checksum against the upstream publisher.",
    ),
    Rule(
        id="MS011",
        title="Unexpected script, executable, or binary library in model archive",
        severity=Severity.HIGH,
        category="archive",
        cwe="CWE-94",
        description="Model archive contains unexpected executable scripts or native binaries (.py, .sh, .exe, .dll, .so, .dylib, .bat, .ps1, .js).",
        remediation="Inspect why executable files are bundled inside the model archive and remove them or reject the artifact.",
    ),
    Rule(
        id="MS012",
        title="Dangerous code pattern in TorchScript source file",
        severity=Severity.CRITICAL,
        category="pytorch",
        cwe="CWE-94",
        description="A TorchScript code/*.py entry contains suspicious Python execution, OS, or network primitives not expected in standard tensor graphs.",
        remediation="Inspect the embedded TorchScript code entry and reject untrusted checkpoints.",
    ),
    Rule(
        id="MS013",
        title="Corrupt or unreadable zip model archive",
        severity=Severity.MEDIUM,
        category="archive",
        cwe="CWE-20",
        description="Archive structure could not be parsed cleanly as a valid ZIP file.",
        remediation="Verify download integrity and checksum before trusting this artifact.",
    ),
    Rule(
        id="MS014",
        title="Pickle-based PyTorch checkpoint format",
        severity=Severity.INFO,
        category="pytorch",
        cwe="CWE-502",
        description="PyTorch archive relies on pickle serialization (data.pkl). Even without known malicious opcodes, pickle loading executes arbitrary constructors unless weights_only=True is enforced.",
        remediation="Prefer Safetensors (.safetensors) for weight distribution, or load strictly with torch.load(..., weights_only=True).",
    ),
    # Keras & HDF5 rules
    Rule(
        id="MS015",
        title="Keras Lambda layer detected",
        severity=Severity.CRITICAL,
        category="keras",
        cwe="CWE-94",
        description="Keras model configuration defines a Lambda layer, which embeds arbitrary Python bytecode or code executed when the model is loaded.",
        remediation="Replace Lambda layers with standard Keras layers or verified subclassed layers, and load with safe_mode=True.",
    ),
    Rule(
        id="MS016",
        title="Custom or unregistered Keras layer or object",
        severity=Severity.HIGH,
        category="keras",
        cwe="CWE-502",
        description="Keras model configuration references a custom or non-standard module/class outside core keras or tf.keras namespaces.",
        remediation="Audit the custom object implementation and explicitly allowlist only trusted custom_objects during loading.",
    ),
    Rule(
        id="MS017",
        title="External URL in Keras model configuration",
        severity=Severity.HIGH,
        category="keras",
        cwe="CWE-829",
        description="Keras model configuration references an external URL (http/https/ftp/s3/gs), which may trigger unexpected network fetches or untrusted weight downloads.",
        remediation="Bundle weights locally and remove external URL references from model configuration.",
    ),
    Rule(
        id="MS018",
        title="Embedded pickle file inside Keras archive",
        severity=Severity.HIGH,
        category="keras",
        cwe="CWE-502",
        description="A .keras archive contains an embedded pickle (.pkl/.pickle) member, which is unnecessary for standard Keras v3 weight archives.",
        remediation="Reject the archive or re-save the model using standard Keras v3 serialization without pickle artifacts.",
    ),
    Rule(
        id="MS019",
        title="Invalid HDF5 magic header",
        severity=Severity.MEDIUM,
        category="keras",
        cwe="CWE-20",
        description="File has an .h5/.hdf5 extension but does not begin with the standard 8-byte HDF5 signature (\x89HDF\r\n\x1a\n).",
        remediation="Verify the file format and provenance; do not pass spoofed files to HDF5/Keras loaders.",
    ),
    Rule(
        id="MS020",
        title="Malformed Keras configuration JSON",
        severity=Severity.MEDIUM,
        category="keras",
        cwe="CWE-20",
        description="Embedded Keras config.json or HDF5 model_config could not be parsed cleanly as valid JSON.",
        remediation="Verify model integrity and inspect the configuration payload before loading.",
    ),
    # Safetensors rules
    Rule(
        id="MS021",
        title="Safetensors header length exceeds safety limit or file bounds",
        severity=Severity.HIGH,
        category="safetensors",
        cwe="CWE-125",
        description="The 8-byte little-endian header length in a Safetensors file is zero, exceeds file size, or exceeds the maximum safe header size.",
        remediation="Reject the corrupted or crafted Safetensors file and re-download from a verified source.",
    ),
    Rule(
        id="MS022",
        title="Invalid or out-of-bounds Safetensors tensor data_offsets",
        severity=Severity.HIGH,
        category="safetensors",
        cwe="CWE-125",
        description="A tensor entry specifies negative, inverted, out-of-bounds, or size-mismatched data_offsets relative to its declared dtype and shape.",
        remediation="Reject the malformed Safetensors file; tensor offsets must strictly match shape/dtype within file bounds.",
    ),
    Rule(
        id="MS023",
        title="Overlapping tensor byte ranges in Safetensors header",
        severity=Severity.HIGH,
        category="safetensors",
        cwe="CWE-787",
        description="Two or more tensors declare overlapping byte intervals in the Safetensors data section, indicating corruption or payload smuggling.",
        remediation="Reject the file and re-export weights cleanly with the official safetensors serializer.",
    ),
    Rule(
        id="MS024",
        title="Suspicious URL or script pattern in Safetensors __metadata__",
        severity=Severity.MEDIUM,
        category="safetensors",
        cwe="CWE-79",
        description="Safetensors __metadata__ contains suspicious URLs, script tags, shell commands, or code execution strings.",
        remediation="Sanitize untrusted __metadata__ fields before rendering them in dashboards, logs, or downstream agents.",
    ),
    # GGUF rules
    Rule(
        id="MS025",
        title="Jinja2 template injection or code execution pattern in GGUF chat_template",
        severity=Severity.CRITICAL,
        category="gguf",
        cwe="CWE-1336",
        description="GGUF tokenizer.chat_template contains Jinja2 SSTI or Python sandbox-escape patterns (e.g., __class__, __subclasses__, __globals__, __builtins__, os.popen, subprocess).",
        remediation="Do not render this chat_template with an unsandboxed Jinja2 environment. Replace it with a verified template.",
    ),
    Rule(
        id="MS026",
        title="Suspicious URL or command pattern in GGUF metadata",
        severity=Severity.MEDIUM,
        category="gguf",
        cwe="CWE-20",
        description="GGUF metadata key-value entry contains suspicious script, shell command, or external URL patterns.",
        remediation="Review GGUF metadata values and avoid interpolating untrusted metadata into prompts or shell commands.",
    ),
    Rule(
        id="MS027",
        title="Invalid or unsupported GGUF binary header",
        severity=Severity.HIGH,
        category="gguf",
        cwe="CWE-20",
        description="GGUF file has an invalid magic signature, unsupported version (expected v2 or v3), or truncated header/KV payload.",
        remediation="Verify the GGUF file checksum and reject corrupted or non-standard binary headers.",
    ),
    Rule(
        id="MS028",
        title="GGUF metadata count or field length exceeds safety bounds",
        severity=Severity.MEDIUM,
        category="gguf",
        cwe="CWE-400",
        description="GGUF header declares an excessive KV count, string length, or array length that could trigger memory exhaustion during parsing.",
        remediation="Reject oversized GGUF headers and verify the artifact against its upstream hash.",
    ),
)

RULES: dict[str, Rule] = {rule.id: rule for rule in _RULE_LIST}
