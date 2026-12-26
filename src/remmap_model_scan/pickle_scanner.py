"""Safe static Pickle opcode analyzer (never calls pickle.loads)."""

from __future__ import annotations

import bz2
import dataclasses
import gzip
import io
import lzma
import pickletools
import zlib
from typing import Any

from .model import Finding, ScanLimits, Severity
from .rules import RULES

# Dangerous callables grouped by rule ID.
# Prefix entries end with "." and match any attribute in that module.
_MS001_MODULES = (
    "subprocess",
    "commands",
    "pty",
    "pipes",
)
_MS001_EXACT: set[tuple[str, str]] = {
    ("os", "system"),
    ("os", "popen"),
    ("os", "popen2"),
    ("os", "popen3"),
    ("os", "popen4"),
    ("os", "execl"),
    ("os", "execle"),
    ("os", "execlp"),
    ("os", "execlpe"),
    ("os", "execv"),
    ("os", "execve"),
    ("os", "execvp"),
    ("os", "execvpe"),
    ("os", "spawnl"),
    ("os", "spawnle"),
    ("os", "spawnlp"),
    ("os", "spawnlpe"),
    ("os", "spawnv"),
    ("os", "spawnve"),
    ("os", "spawnvp"),
    ("os", "spawnvpe"),
    ("os", "startfile"),
    ("os", "fork"),
    ("os", "forkpty"),
    ("posix", "system"),
    ("posix", "popen"),
    ("posix", "execv"),
    ("posix", "execve"),
    ("posix", "fork"),
    ("nt", "system"),
    ("nt", "popen"),
    ("nt", "startfile"),
    ("platform", "popen"),
    ("multiprocessing", "Process"),
    ("asyncio.subprocess", "create_subprocess_exec"),
    ("asyncio.subprocess", "create_subprocess_shell"),
}

_MS002_MODULES = (
    "importlib",
    "runpy",
    "code",
    "codeop",
    "pydoc",
    "pdb",
    "bdb",
    "timeit",
    "doctest",
    "execnet",
)
_MS002_EXACT: set[tuple[str, str]] = {
    ("builtins", "eval"),
    ("builtins", "exec"),
    ("builtins", "compile"),
    ("builtins", "__import__"),
    ("builtins", "breakpoint"),
    ("__builtin__", "eval"),
    ("__builtin__", "exec"),
    ("__builtin__", "compile"),
    ("__builtin__", "__import__"),
    ("types", "FunctionType"),
    ("types", "CodeType"),
    ("marshal", "loads"),
    ("marshal", "load"),
    ("pickle", "loads"),
    ("pickle", "load"),
    ("_pickle", "loads"),
    ("_pickle", "load"),
    ("cPickle", "loads"),
    ("cPickle", "load"),
    ("dill", "loads"),
    ("cloudpickle", "loads"),
    ("joblib", "load"),
}

_MS003_MODULES = (
    "socket",
    "urllib",
    "http",
    "requests",
    "httpx",
    "aiohttp",
    "webbrowser",
    "ftplib",
    "smtplib",
    "poplib",
    "imaplib",
    "telnetlib",
    "xmlrpc",
    "ssl",
    "paramiko",
)

_MS004_MODULES = (
    "ctypes",
    "cffi",
    "shutil",
    "tempfile",
    "winreg",
    "mmap",
)
_MS004_EXACT: set[tuple[str, str]] = {
    ("builtins", "open"),
    ("builtins", "setattr"),
    ("builtins", "delattr"),
    ("builtins", "globals"),
    ("builtins", "locals"),
    ("builtins", "vars"),
    ("__builtin__", "open"),
    ("__builtin__", "setattr"),
    ("io", "open"),
    ("io", "FileIO"),
    ("os", "remove"),
    ("os", "unlink"),
    ("os", "rmdir"),
    ("os", "rename"),
    ("os", "replace"),
    ("os", "chmod"),
    ("os", "chown"),
    ("os", "environ"),
    ("os", "getenv"),
    ("os", "putenv"),
    ("sys", "modules"),
    ("sys", "exit"),
    ("pathlib", "Path"),
    ("pathlib", "PosixPath"),
    ("pathlib", "WindowsPath"),
}

_MS005_OBFUSCATION_EXACT: set[tuple[str, str]] = {
    ("builtins", "getattr"),
    ("__builtin__", "getattr"),
    ("operator", "attrgetter"),
    ("operator", "methodcaller"),
    ("operator", "itemgetter"),
    ("functools", "partial"),
    ("functools", "reduce"),
    ("builtins", "apply"),
    ("__builtin__", "apply"),
}

_SAFE_ML_PREFIXES = (
    "torch.",
    "numpy.",
    "scipy.",
    "sklearn.",
    "collections.",
    "collections",
    "copyreg",
    "_codecs",
    "codecs",
    "decimal",
    "datetime",
    "fractions",
    "re",
    "typing",
    "dataclasses",
    "enum",
    "pandas.",
    "xgboost.",
    "lightgbm.",
    "catboost.",
    "transformers.",
    "tokenizers.",
    "huggingface_hub.",
    "joblib.",
)


@dataclasses.dataclass
class _Symbol:
    module: str
    name: str
    dynamic: bool = False

    @property
    def full_name(self) -> str:
        return f"{self.module}.{self.name}"


@dataclasses.dataclass
class _Mark:
    pass


@dataclasses.dataclass
class _DynamicValue:
    kind: str = "dynamic"


@dataclasses.dataclass
class PickleAnalysisResult:
    findings: list[Finding]
    imports: list[str]
    opcode_count: int
    protocol: int | None = None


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


def classify_callable(module: str, name: str) -> str | None:
    """Return a rule ID if (module, name) is dangerous, else None."""
    mod = module.strip()
    attr = name.strip()
    pair = (mod, attr)

    if pair in _MS001_EXACT or any(mod == m or mod.startswith(m + ".") for m in _MS001_MODULES):
        return "MS001"
    if pair in _MS002_EXACT or any(mod == m or mod.startswith(m + ".") for m in _MS002_MODULES):
        return "MS002"
    if any(mod == m or mod.startswith(m + ".") for m in _MS003_MODULES):
        return "MS003"
    if pair in _MS004_EXACT or any(mod == m or mod.startswith(m + ".") for m in _MS004_MODULES):
        return "MS004"
    if pair in _MS005_OBFUSCATION_EXACT:
        return "MS005"
    # Catch disguised submodule imports like os.path.__builtins__ or subprocess._posixsubprocess
    if mod in ("_posixsubprocess", "_winapi", "msvcrt"):
        return "MS001"
    if "__builtins__" in attr or "__subclasses__" in attr or "__globals__" in attr:
        return "MS002"
    return None


def _is_safe_ml_module(module: str) -> bool:
    if module in ("builtins", "__builtin__"):
        return False
    return any(module == p.rstrip(".") or module.startswith(p) for p in _SAFE_ML_PREFIXES)


def is_compressed_stream(data: bytes) -> bool:
    """Return True if data starts with gzip, bzip2, xz/lzma, or zlib magic bytes."""
    if data.startswith((b"\x1f\x8b", b"BZh", b"\xfd7zXZ\x00")):
        return True
    if len(data) >= 2 and data[0] == 0x78 and data[1] in (0x01, 0x5E, 0x9C, 0xDA):
        return True
    return False


def safe_decompress_stream(data: bytes, limits: ScanLimits) -> bytes | None:
    """Decompress gzip/zlib/bz2/lzma wrappers with strict output byte bounds."""
    limit = limits.max_joblib_decompressed_bytes

    def _read_bounded(stream: io.BufferedIOBase) -> bytes:
        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = stream.read(65536)
            if not chunk:
                break
            total += len(chunk)
            if total > limit:
                raise ValueError(f"Decompressed payload exceeds {limit} bytes")
            chunks.append(chunk)
        return b"".join(chunks)

    # gzip
    if data.startswith(b"\x1f\x8b"):
        with gzip.GzipFile(fileobj=io.BytesIO(data)) as gz:
            return _read_bounded(gz)
    # bzip2
    if data.startswith(b"BZh"):
        with bz2.BZ2File(io.BytesIO(data)) as bz:
            return _read_bounded(bz)
    # xz / lzma
    if data.startswith(b"\xfd7zXZ\x00"):
        with lzma.LZMAFile(io.BytesIO(data)) as lz:
            return _read_bounded(lz)
    # zlib (common headers: 78 01, 78 5e, 78 9c, 78 da)
    if len(data) >= 2 and data[0] == 0x78 and data[1] in (0x01, 0x5E, 0x9C, 0xDA):
        decomp = zlib.decompressobj()
        out = decomp.decompress(data, limit + 1)
        if len(out) > limit:
            raise ValueError(f"Decompressed zlib payload exceeds {limit} bytes")
        return out
    return None


_safe_decompress_joblib = safe_decompress_stream


def looks_like_pickle(data: bytes) -> bool:
    """Return True if raw bytes appear to be a Python pickle stream (proto 0-5)."""
    if len(data) < 2:
        return False
    # Protocol 2..5: starts with PROTO (0x80) followed by protocol version 2..5
    if data[0] == 0x80 and data[1] in (2, 3, 4, 5):
        try:
            ops = 0
            for _op, _arg, _pos in pickletools.genops(data[:4096]):
                ops += 1
                if ops >= 3:
                    return True
            return ops >= 2
        except Exception:
            # Even if truncated after 4096 bytes, valid PROTO + at least 1 op is pickle
            return False
    # Protocol 0 / 1 heuristics: must start with a classic pickle framing opcode
    if data[0:1] in (b"c", b"(", b"}", b"]", b"P"):
        try:
            ops = 0
            saw_stop = False
            for op, _arg, _pos in pickletools.genops(data[:4096]):
                ops += 1
                if op.name == "STOP":
                    saw_stop = True
                    break
                if ops >= 8:
                    return True
            return saw_stop and ops >= 2
        except Exception:
            return False
    return False


def scan_pickle_bytes(
    data: bytes,
    file_path: str,
    location_prefix: str = "",
    limits: ScanLimits | None = None,
    allow_joblib_decompress: bool = True,
) -> PickleAnalysisResult:
    """Statically inspect pickle bytecode using pickletools.genops without unpickling."""
    limits = limits or ScanLimits()
    findings: list[Finding] = []
    imports: list[str] = []
    seen_finding_keys: set[tuple[str, str, str]] = set()

    def _add(rule_id: str, message: str, loc: str, evidence: str, metadata: dict[str, Any] | None = None) -> None:
        key = (rule_id, loc, evidence)
        if key in seen_finding_keys:
            return
        seen_finding_keys.add(key)
        findings.append(_make_finding(rule_id, file_path, message, loc, evidence, metadata))

    def _fmt_loc(pos: int | None) -> str:
        base = f"offset={pos}" if pos is not None else "stream"
        return f"{location_prefix}:{base}" if location_prefix else base

    if allow_joblib_decompress:
        try:
            decompressed = _safe_decompress_joblib(data, limits)
            if decompressed is not None:
                data = decompressed
        except Exception as exc:
            _add(
                "MS008",
                f"Failed to safely decompress compressed pickle/joblib stream: {exc}",
                _fmt_loc(0),
                str(exc),
            )
            return PickleAnalysisResult(findings=findings, imports=imports, opcode_count=0)

    if len(data) > limits.max_pickle_bytes:
        _add(
            "MS008",
            f"Pickle payload size ({len(data)} bytes) exceeds static scan limit ({limits.max_pickle_bytes} bytes).",
            _fmt_loc(0),
            f"size={len(data)}",
        )
        data = data[: limits.max_pickle_bytes]

    stack: list[Any] = []
    memo: dict[int, Any] = {}
    memo_counter = 0
    opcode_count = 0
    protocol: int | None = None
    saw_stop = False

    def _pop() -> Any:
        return stack.pop() if stack else _DynamicValue("underflow")

    def _pop_to_mark() -> list[Any]:
        items: list[Any] = []
        while stack:
            item = stack.pop()
            if isinstance(item, _Mark):
                items.reverse()
                return items
            items.append(item)
        items.reverse()
        return items

    def _check_symbol(sym: _Symbol, opcode_name: str, pos: int | None, call_args: Any = None) -> None:
        imports.append(sym.full_name)
        rule_id = classify_callable(sym.module, sym.name)
        if rule_id is not None:
            arg_preview = ""
            if isinstance(call_args, (tuple, list)) and call_args:
                preview_parts = [repr(a)[:80] for a in call_args[:3]]
                arg_preview = f" with args ({', '.join(preview_parts)})"
            _add(
                rule_id,
                f"Dangerous pickle callable '{sym.full_name}' referenced via {opcode_name}{arg_preview}.",
                _fmt_loc(pos),
                f"{opcode_name} {sym.full_name}",
                {"module": sym.module, "callable": sym.name, "opcode": opcode_name},
            )
        elif sym.dynamic:
            _add(
                "MS005",
                f"Dynamic or unresolvable STACK_GLOBAL target '{sym.full_name}' cannot be statically verified.",
                _fmt_loc(pos),
                f"{opcode_name} {sym.full_name}",
                {"opcode": opcode_name},
            )

    try:
        for op, arg, pos in pickletools.genops(data):
            opcode_count += 1
            if opcode_count > limits.max_pickle_opcodes:
                _add(
                    "MS008",
                    f"Pickle opcode count exceeded static scan limit ({limits.max_pickle_opcodes}).",
                    _fmt_loc(pos),
                    f"opcodes>{limits.max_pickle_opcodes}",
                )
                break

            name = op.name

            if name == "PROTO":
                if isinstance(arg, int):
                    protocol = arg
            elif name == "STOP":
                saw_stop = True
                break
            elif name == "MARK":
                stack.append(_Mark())
            elif name in (
                "STRING",
                "BINSTRING",
                "SHORT_BINSTRING",
                "UNICODE",
                "BINUNICODE",
                "SHORT_BINUNICODE",
                "BINUNICODE8",
                "INT",
                "BININT",
                "BININT1",
                "BININT2",
                "LONG",
                "LONG1",
                "LONG4",
                "FLOAT",
                "BINFLOAT",
                "NONE",
                "NEWTRUE",
                "NEWFALSE",
                "BINBYTES",
                "SHORT_BINBYTES",
                "BINBYTES8",
                "BYTEARRAY8",
            ):
                stack.append(arg)
            elif name == "EMPTY_TUPLE":
                stack.append(())
            elif name == "EMPTY_LIST":
                stack.append([])
            elif name == "EMPTY_DICT":
                stack.append({})
            elif name == "EMPTY_SET":
                stack.append(set())
            elif name == "TUPLE":
                stack.append(tuple(_pop_to_mark()))
            elif name == "TUPLE1":
                a = _pop()
                stack.append((a,))
            elif name == "TUPLE2":
                b = _pop()
                a = _pop()
                stack.append((a, b))
            elif name == "TUPLE3":
                c = _pop()
                b = _pop()
                a = _pop()
                stack.append((a, b, c))
            elif name == "LIST":
                stack.append(_pop_to_mark())
            elif name == "DICT":
                items = _pop_to_mark()
                d: dict[Any, Any] = {}
                for i in range(0, len(items) - 1, 2):
                    k = items[i]
                    if isinstance(k, (str, int, float, bytes, tuple)):
                        d[k] = items[i + 1]
                stack.append(d)
            elif name == "SETITEM":
                val = _pop()
                key = _pop()
                if stack and isinstance(stack[-1], dict) and isinstance(key, (str, int, float, bytes, tuple)):
                    stack[-1][key] = val
            elif name == "SETITEMS":
                items = _pop_to_mark()
                if stack and isinstance(stack[-1], dict):
                    for i in range(0, len(items) - 1, 2):
                        k = items[i]
                        if isinstance(k, (str, int, float, bytes, tuple)):
                            stack[-1][k] = items[i + 1]
            elif name == "APPEND":
                val = _pop()
                if stack and isinstance(stack[-1], list):
                    stack[-1].append(val)
            elif name == "APPENDS":
                items = _pop_to_mark()
                if stack and isinstance(stack[-1], list):
                    stack[-1].extend(items)
            elif name == "POP":
                _pop()
            elif name == "POP_MARK":
                _pop_to_mark()
            elif name == "DUP":
                if stack:
                    stack.append(stack[-1])
            elif name in ("PUT", "BINPUT", "LONG_BINPUT"):
                idx = int(arg) if arg is not None else memo_counter
                if stack:
                    memo[idx] = stack[-1]
            elif name == "MEMOIZE":
                if stack:
                    memo[memo_counter] = stack[-1]
                    memo_counter += 1
            elif name in ("GET", "BINGET", "LONG_BINGET"):
                idx = int(arg) if arg is not None else -1
                stack.append(memo.get(idx, _DynamicValue(f"memo[{idx}]")))
            elif name == "GLOBAL":
                if isinstance(arg, str):
                    parts = arg.split(" ", 1)
                    mod = parts[0]
                    attr = parts[1] if len(parts) > 1 else ""
                    sym = _Symbol(mod, attr)
                    _check_symbol(sym, "GLOBAL", pos)
                    stack.append(sym)
                else:
                    stack.append(_DynamicValue("GLOBAL"))
            elif name == "STACK_GLOBAL":
                attr_val = _pop()
                mod_val = _pop()
                if isinstance(mod_val, str) and isinstance(attr_val, str):
                    sym = _Symbol(mod_val, attr_val)
                else:
                    sym = _Symbol(str(mod_val), str(attr_val), dynamic=True)
                _check_symbol(sym, "STACK_GLOBAL", pos)
                stack.append(sym)
            elif name == "INST":
                items = _pop_to_mark()
                if isinstance(arg, str):
                    parts = arg.split(" ", 1)
                    mod = parts[0]
                    attr = parts[1] if len(parts) > 1 else ""
                    sym = _Symbol(mod, attr)
                    _check_symbol(sym, "INST", pos, call_args=items)
                    if classify_callable(mod, attr) is None and not _is_safe_ml_module(mod):
                        _add(
                            "MS007",
                            f"INST opcode instantiates non-allowlisted class '{sym.full_name}'.",
                            _fmt_loc(pos),
                            f"INST {sym.full_name}",
                            {"module": mod, "callable": attr, "opcode": "INST"},
                        )
                    stack.append(_DynamicValue(f"inst:{sym.full_name}"))
                else:
                    stack.append(_DynamicValue("INST"))
            elif name == "OBJ":
                items = _pop_to_mark()
                cls = items[0] if items else _DynamicValue("OBJ")
                call_args = items[1:] if len(items) > 1 else []
                if isinstance(cls, _Symbol):
                    _check_symbol(cls, "OBJ", pos, call_args=call_args)
                    if classify_callable(cls.module, cls.name) is None and not _is_safe_ml_module(cls.module):
                        _add(
                            "MS007",
                            f"OBJ opcode constructs non-allowlisted class '{cls.full_name}'.",
                            _fmt_loc(pos),
                            f"OBJ {cls.full_name}",
                            {"module": cls.module, "callable": cls.name, "opcode": "OBJ"},
                        )
                stack.append(_DynamicValue("OBJ"))
            elif name == "REDUCE":
                call_args = _pop()
                func = _pop()
                if isinstance(func, _Symbol):
                    _check_symbol(func, "REDUCE", pos, call_args=call_args)
                    # Detect chained getattr / attrgetter obfuscation targeting dangerous attrs
                    if func.full_name in ("builtins.getattr", "__builtin__.getattr", "operator.attrgetter"):
                        _add(
                            "MS005",
                            f"REDUCE invokes '{func.full_name}' to dynamically resolve attributes at unpickle time.",
                            _fmt_loc(pos),
                            f"REDUCE {func.full_name}({repr(call_args)[:80]})",
                            {"callable": func.full_name, "opcode": "REDUCE"},
                        )
                elif isinstance(func, _DynamicValue) and func.kind.startswith("reduce:"):
                    _add(
                        "MS005",
                        f"Chained REDUCE invocation on dynamically returned callable ({func.kind}).",
                        _fmt_loc(pos),
                        f"REDUCE {func.kind}",
                        {"opcode": "REDUCE"},
                    )
                label = func.full_name if isinstance(func, _Symbol) else "dynamic"
                stack.append(_DynamicValue(f"reduce:{label}"))
            elif name in ("NEWOBJ", "NEWOBJ_EX"):
                if name == "NEWOBJ_EX":
                    _kwargs = _pop()
                    call_args = _pop()
                else:
                    call_args = _pop()
                cls = _pop()
                if isinstance(cls, _Symbol):
                    _check_symbol(cls, name, pos, call_args=call_args)
                stack.append(_DynamicValue(f"{name.lower()}:{cls.full_name if isinstance(cls, _Symbol) else 'dynamic'}"))
            elif name == "BUILD":
                state = _pop()
                target = stack[-1] if stack else _DynamicValue("BUILD")
                if isinstance(state, dict):
                    suspicious_keys = [
                        k for k in state.keys()
                        if isinstance(k, str) and k in ("__reduce__", "__reduce_ex__", "__setstate__", "__getattr__", "__dict__")
                    ]
                    if suspicious_keys:
                        _add(
                            "MS007",
                            f"BUILD mutates sensitive dunder attributes ({', '.join(suspicious_keys)}) on deserialized object.",
                            _fmt_loc(pos),
                            f"BUILD keys={suspicious_keys}",
                            {"opcode": "BUILD", "keys": suspicious_keys},
                        )
                    for v in state.values():
                        if isinstance(v, _Symbol) and classify_callable(v.module, v.name) is not None:
                            _check_symbol(v, "BUILD", pos)
                elif isinstance(target, _Symbol) and classify_callable(target.module, target.name) is not None:
                    _check_symbol(target, "BUILD", pos)
            elif name == "PERSID":
                pid_preview = str(arg)[:120] if arg is not None else ""
                _add(
                    "MS031",
                    f"Pickle uses PERSID opcode (pid={pid_preview!r}), invoking custom persistent_load callback.",
                    _fmt_loc(pos),
                    f"PERSID {pid_preview}",
                    {"opcode": "PERSID", "pid": pid_preview},
                )
                stack.append(_DynamicValue(f"PERSID:{pid_preview}"))
            elif name == "BINPERSID":
                pid_val = _pop()
                pid_preview = repr(pid_val)[:120]
                _add(
                    "MS031",
                    f"Pickle uses BINPERSID opcode (pid={pid_preview}), invoking custom persistent_load callback.",
                    _fmt_loc(pos),
                    f"BINPERSID {pid_preview}",
                    {"opcode": "BINPERSID", "pid": pid_preview},
                )
                stack.append(_DynamicValue(f"BINPERSID:{pid_preview}"))
            elif name == "NEXT_BUFFER":
                stack.append(_DynamicValue("NEXT_BUFFER"))
            elif name == "READONLY_BUFFER":
                pass
            elif name in ("EXT1", "EXT2", "EXT4"):
                _add(
                    "MS006",
                    f"Pickle uses opaque extension registry opcode {name} (code={arg}), hiding target class from static inspection.",
                    _fmt_loc(pos),
                    f"{name} {arg}",
                    {"opcode": name, "code": arg},
                )
                stack.append(_DynamicValue(f"{name}:{arg}"))
    except Exception as exc:
        _add(
            "MS008",
            f"Pickle static opcode parser encountered malformed or truncated bytecode: {exc}",
            _fmt_loc(None),
            str(exc)[:120],
        )

    if opcode_count > 0 and not saw_stop and not any(f.rule_id == "MS008" for f in findings):
        _add(
            "MS008",
            "Pickle stream ended without a STOP opcode (truncated or malformed stream).",
            _fmt_loc(len(data)),
            "missing STOP opcode",
        )

    return PickleAnalysisResult(
        findings=findings,
        imports=sorted(set(imports)),
        opcode_count=opcode_count,
        protocol=protocol,
    )
