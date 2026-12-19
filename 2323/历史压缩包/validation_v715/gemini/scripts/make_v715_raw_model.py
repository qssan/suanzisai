#!/usr/bin/env python3
"""Extract the real #if !defined(CTD_SOFT_MOCK) raw CCE kernel body for direct RawModel testing."""
from pathlib import Path
import re
import sys


def extract_raw_body(kernel_cpp: Path, out_inc: Path) -> None:
    s = kernel_cpp.read_text(encoding="utf-8")
    start_marker = "// Whole-kernel ownership:"
    a = s.index(start_marker)
    b = s.index("\n#endif", a)
    body = s[a:b] + "\n"
    # Map raw UB pointer casts `(__ubuf__ T*)uint64_t(offset)` to `reinterpret_cast<T*>(Arena(offset))`.
    body = re.sub(
        r"\(__ubuf__\s+(uint8_t|int32_t|uint32_t|float)\*\)uint64_t\(([^\n;]*?)\)",
        r"reinterpret_cast<\1*>(Arena(\2))",
        body,
    )
    out_inc.write_text(body, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: make_v715_raw_model.py <kernel_cpp> <out_inc>", file=sys.stderr)
        sys.exit(2)
    extract_raw_body(Path(sys.argv[1]), Path(sys.argv[2]))
