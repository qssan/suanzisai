#!/usr/bin/env python3
"""BiSheng CCE (Atlas A2 / Ascend 910B) static pre-flight linter for op_kernel/ and op_host/.

Catches Ascend C++ compiler-only failures that host g++ / mock_ascend.hpp misses:
1. C++11 lambdas inside device kernel files (compiled as __host__ by BiSheng CCE).
2. Any function/method definition in device kernel files missing __aicore__.
3. Host-only std:: / STL headers / exceptions / RTTI in device kernel files.
4. Pure LF line endings + trailing newline across all op_kernel/ and op_host/ files.
"""
import re
import sys
from pathlib import Path

# Device-only files compiled by BiSheng CCE (excluding shared host/tiling headers like *_tiling_data.h)
DEVICE_SKIP_SUFFIXES = ("_tiling_data.h", "_tiling.h")

# Matches real C++ lambdas: [=], [&], [], [&x, y](...) { ... } (never array init like `arr[16]{}`)
LAMBDA_RE = re.compile(
    r'(?<![\w\]])'                              # not preceded by identifier/array subscript
    r'\[(?:\s*|[&=][^;\[\]{}]*)\]\s*'           # empty [] or capture list starting with & or =
    r'(?:\([^)]*\))?\s*'                        # optional parameter list
    r'(?:mutable\s*)?'                          # optional mutable
    r'(?:->\s*[^{;]+)?\{'                       # optional trailing return type + opening brace
)

KERNEL_FORBIDDEN = [
    (LAMBDA_RE, "C++ lambda in device kernel (BiSheng CCE compiles lambdas as __host__)"),
    (re.compile(r'\bstd::'), "std:: usage in device kernel (no host STL on AI Core)"),
    (re.compile(r'#\s*include\s*<(?:vector|string|algorithm|iostream|memory|functional|map|set|array|tuple)>'),
     "Host STL header in device kernel"),
    (re.compile(r'\b(?:throw|try|catch|dynamic_cast)\b'),
     "C++ exception/RTTI construct in device kernel"),
]

CTRL_KEYWORDS = {"if", "else", "for", "while", "switch", "catch", "return", "sizeof", "alignof", "constexpr"}


def strip_comments_and_strings(src: str) -> str:
    src = re.sub(r'//[^\n]*', '', src)
    src = re.sub(r'/\*.*?\*/', '', src, flags=re.S)
    src = re.sub(r'"(?:\\.|[^"\\])*"', '""', src)
    return src


def check_device_file(path: Path) -> list[str]:
    errs = []
    raw = path.read_text("utf-8")
    if "\r" in raw:
        errs.append(f"{path}: contains CRLF")
    if not raw.endswith("\n"):
        errs.append(f"{path}: missing trailing LF")

    clean = strip_comments_and_strings(raw)

    for pat, msg in KERNEL_FORBIDDEN:
        for m in pat.finditer(clean):
            line = clean[:m.start()].count("\n") + 1
            snippet = clean[m.start():m.start() + 60].replace("\n", " ")
            errs.append(f"{path}:{line}: {msg} -> `{snippet}`")

    lines = clean.splitlines()
    for idx, line in enumerate(lines):
        s = line.strip()
        if not s or s.startswith("#") or s.startswith("struct ") or s.startswith("class "):
            continue
        if s.startswith("namespace ") or s.startswith("extern ") or s.startswith("using ") or s.startswith("if "):
            continue
        m = re.match(
            r'^(?:template\s*<[^>]+>\s*)?'
            r'((?:[a-zA-Z_][\w:<>,\s*&]*?))\s+'
            r'([a-zA-Z_~]\w*)\s*\([^;]*\)\s*(?:const\s*)?(\{)?\s*$',
            s,
        )
        if not m:
            continue
        name, has_brace = m.group(2), m.group(3)
        if name in CTRL_KEYWORDS:
            continue
        next_s = lines[idx + 1].strip() if idx + 1 < len(lines) else ""
        if not has_brace and not next_s.startswith("{"):
            continue
        ctx = " ".join(lines[max(0, idx - 2):idx + 1])
        if "__aicore__" not in ctx:
            errs.append(f"{path}:{idx + 1}: function `{name}` missing __aicore__ annotation")

    return errs


def check_code_dir(code_dir: Path) -> list[str]:
    errs = []
    kernel_dir = code_dir / "op_kernel"
    if not kernel_dir.is_dir():
        return [f"Missing {kernel_dir}"]
    for p in sorted(kernel_dir.rglob("*")):
        if not (p.is_file() and p.suffix in (".h", ".hpp", ".cpp", ".cc", ".c")):
            continue
        if any(p.name.endswith(sfx) for sfx in DEVICE_SKIP_SUFFIXES):
            raw = p.read_bytes()
            if b"\r" in raw:
                errs.append(f"{p}: contains CRLF")
            if not raw.endswith(b"\n"):
                errs.append(f"{p}: missing trailing LF")
            continue
        errs.extend(check_device_file(p))
    host_dir = code_dir / "op_host"
    if host_dir.is_dir():
        for p in sorted(host_dir.rglob("*")):
            if p.is_file() and p.suffix in (".h", ".hpp", ".cpp", ".cc", ".c"):
                raw = p.read_bytes()
                if b"\r" in raw:
                    errs.append(f"{p}: contains CRLF")
                if not raw.endswith(b"\n"):
                    errs.append(f"{p}: missing trailing LF")
    return errs


def main():
    if len(sys.argv) < 2:
        print("Usage: check_bisheng_cce.py <code_dir_or_case_tag> [...]")
        sys.exit(2)
    root = Path(__file__).resolve().parent.parent
    all_errs = []
    for arg in sys.argv[1:]:
        p = Path(arg)
        if not p.exists():
            p = root / "cases" / arg / "code"
        errs = check_code_dir(p)
        if errs:
            all_errs.extend(errs)
        else:
            print(f"PASS BiSheng CCE pre-flight: {p}")
    if all_errs:
        for e in all_errs:
            print("ERROR:", e)
        sys.exit(1)


if __name__ == "__main__":
    main()
