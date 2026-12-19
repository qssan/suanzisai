"""Audit and clean the seven measured 910B3 submission archives.

This tool does not alter any existing zip. It also emits a narrowly gated
LayerNorm experiment that requires fresh device testing.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parent
SOURCES = [
    ("2323", "ConfusionTransposeD_2323_V765_V736_COMBO_SAFE.zip"),
    ("2323", "ConfusionTransposeD_2323_V766_V736_COMBO_RAWGRID.zip"),
    ("2326", "LayerNormV3_2326_V61A_SAFE_4PATCH.zip"),
    ("2326", "LayerNormV3_2326_V61B_SAFE_5PATCH_W768.zip"),
    ("2327", "MultilabelMarginLoss_2327_v56_01_NO_INTRAROW_B12_SBUF.zip"),
    ("2327", "MultilabelMarginLoss_2327_v56_03_NO_INTRAROW_B12_OVERLAP.zip"),
    ("2327", "MultilabelMarginLoss_2327_v55_01_NO_INTRAROW_C4096.zip"),
]


def inspect(items: dict[str, bytes]) -> None:
    assert len(items) == 38, f"file count {len(items)}"
    assert len(items) == len(set(items))
    assert all(k.startswith("code/") and not k.endswith("/") for k in items)
    assert all(not k.endswith((".orig", ".rej")) for k in items)
    assert all(b"\r" not in v for v in items.values())
    assert all(v.endswith(b"\n") for k, v in items.items() if k.endswith((".c", ".cc", ".cpp", ".h", ".hpp", ".sh")))


def emit(dest: Path, items: dict[str, bytes]) -> dict:
    inspect(items)
    if not dest.exists():
        with ZipFile(dest, "x", ZIP_DEFLATED, compresslevel=9) as z:
            for name in sorted(items):
                z.writestr(name, items[name])
    with ZipFile(dest) as z:
        check = {n: z.read(n) for n in z.namelist() if not n.endswith("/")}
    inspect(check)
    assert check == items
    record = {"path": str(dest.relative_to(ROOT)).replace("\\", "/"),
              "bytes": dest.stat().st_size,
              "sha256": hashlib.sha256(dest.read_bytes()).hexdigest(),
              "files": len(check), "crlf_files": 0, "residual_files": 0}
    print(json.dumps(record, ensure_ascii=False))
    return record


def main() -> None:
    records = []
    for problem, name in SOURCES:
        folder = ROOT / problem / "历史压缩包"
        src = folder / name
        with ZipFile(src) as z:
            raw = {n: z.read(n) for n in z.namelist() if not n.endswith("/")}
        items = {k: (v + b"\n" if k.endswith((".c", ".cc", ".cpp", ".h", ".hpp", ".sh")) and not v.endswith(b"\n") else v)
                 for k, v in raw.items() if not k.endswith((".orig", ".rej"))}
        assert len(items) == 38
        assert all(b"\r" not in v for v in items.values())
        dest = folder / name.replace(".zip", "_CODEX_CLEAN38.zip")
        records.append(emit(dest, items))
        if problem == "2326" and "V61B" in name:
            candidate = items.copy()
            key = "code/op_kernel/layer_norm_v3.h"
            old = b"if (width > 512U && width < 1024U && tail == 0U && width == rowStride) {"
            new = b"if (width == 768U && tail == 0U && width == rowStride) {"
            assert candidate[key].count(old) == 1
            candidate[key] = candidate[key].replace(old, new)
            dest2 = folder / "LayerNormV3_2326_V61C_W768_ONLY_PENDING_910B3_CODEX_CLEAN38.zip"
            records.append(emit(dest2, candidate))
    (ROOT / "CODEX_910B3_PACKAGE_MANIFEST.json").write_text(
        json.dumps(records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
