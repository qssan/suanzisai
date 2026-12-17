#!/usr/bin/env python3
"""将 V728_A1_160KB_NO_5HD 相对 BISECT_A1 的 6 行 SelectGridHost 改动拆为 3 个单变量 910B3 诊断包：
  1. V728_ONLY_160KB    : 仅将 budget 改为 160 KB (safeUb <= 163840ULL)
  2. V728_ONLY_W256     : 仅将 width 上限从 128 放宽至 256
  3. V728_ONLY_MULTITILE: 仅将 depth=2 与 score 判定从 waves>1 扩为 (waves>1 || pack>1)

严禁提交 CANNJudge！仅用于 910B3 实机 3 分钟二分定位 RE-14 根因。

用法：
  python3 2323/validation_v722_gemini/build_v728_split_910b3.py
"""
import argparse
import difflib
import hashlib
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

EXPECTED_FILES = 38
HOST_FILE = "code/op_host/confusion_transpose_d_tiling.cpp"
FROZEN_KERNELS = (
    "code/op_kernel/confusion_transpose_d.cpp",
    "code/op_kernel/confusion_transpose_d.h",
)
FORBIDDEN_SUFFIXES = (".orig", ".rej")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def normalize_lf(raw: bytes) -> bytes:
    if b"\x00" in raw:
        return raw
    out = raw.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    if out and not out.endswith(b"\n"):
        out += b"\n"
    return out


def read_zip_checked(zip_path: Path) -> dict[str, bytes]:
    if not zip_path.is_file():
        raise FileNotFoundError(f"找不到 BISECT_A1 基线包: {zip_path}")
    entries: dict[str, bytes] = {}
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            name = info.filename.replace("\\", "/")
            if not name.startswith("code/") or name.endswith(FORBIDDEN_SUFFIXES):
                raise RuntimeError(f"基线包非法条目: {name}")
            entries[name] = normalize_lf(zf.read(info.filename))
    if len(entries) != EXPECTED_FILES:
        raise RuntimeError(f"基线包文件数异常: 期望 {EXPECTED_FILES}，实际 {len(entries)}")
    return entries


def replace_unique(text: str, old: str, new: str, label: str) -> str:
    cnt = text.count(old)
    if cnt != 1:
        raise RuntimeError(f"[{label}] 锚点匹配数异常: 期望 1，实际 {cnt}")
    return text.replace(old, new, 1)


def patch_only_160kb(host_src: str) -> str:
    out = host_src
    if "bool SelectGridHost(const CTDCompact& p, CTDGridMeta& g)" in out:
        out = replace_unique(
            out,
            "bool SelectGridHost(const CTDCompact& p, CTDGridMeta& g)",
            "bool SelectGridHost(const CTDCompact& p, uint64_t ub, CTDGridMeta& g)",
            "ONLY_160KB sig",
        )
        out = replace_unique(
            out,
            "} else if (SelectGridHost(t, grid)) {",
            "} else if (SelectGridHost(t, ub, grid)) {",
            "ONLY_160KB call",
        )
    old_budget = "    const uint32_t budget = p.tileBytes * p.slots;"
    new_budget = (
        "    const uint64_t safeUb = ub > 16384 ? std::min<uint64_t>(ub - 16384, 163840ULL) : (ub > 4096 ? ub - 4096 : ub);\n"
        "    const uint32_t budget = static_cast<uint32_t>(safeUb);"
    )
    return replace_unique(out, old_budget, new_budget, "ONLY_160KB budget")


def patch_only_w256(host_src: str) -> str:
    return replace_unique(
        host_src,
        "        uint32_t width = std::min<uint32_t>(rows, 128);",
        "        uint32_t width = std::min<uint32_t>(rows, 256);",
        "ONLY_W256 width",
    )


def patch_only_multitile(host_src: str) -> str:
    old_blk = """\
        const uint32_t depth = waves > 1 && 4 * area * run + tableRows * tableBytes <= budget ? 2U : 1U;
        const uint64_t score = uint64_t(waves) * pack *
            (96 * (1 + std::min(n1, n2)) + span / 2 + width / 4 + area * run / 128 + 12 * (width / tableRows)) *
            (depth == 1 && waves > 1 ? 5ULL : 4ULL);"""
    new_blk = """\
        const bool multiTile = waves > 1 || pack > 1;
        const uint32_t depth = multiTile && 4 * area * run + tableRows * tableBytes <= budget ? 2U : 1U;
        const uint64_t score = uint64_t(waves) * pack *
            (96 * (1 + std::min(n1, n2)) + span / 2 + width / 4 + area * run / 128 + 12 * (width / tableRows)) *
            (depth == 1 && multiTile ? 5ULL : 4ULL);"""
    return replace_unique(host_src, old_blk, new_blk, "ONLY_MULTITILE block")


def build_variant(repo_root: Path, base: dict[str, bytes], out_root: Path,
                  name: str, transform, run_cce: bool) -> Path:
    base_host = base[HOST_FILE].decode("utf-8")
    new_host = transform(base_host)
    if new_host == base_host:
        raise RuntimeError(f"[{name}] Host 未产生有效差异")

    cand = dict(base)
    cand[HOST_FILE] = normalize_lf(new_host.encode("utf-8"))

    changed = {k for k in base if base[k] != cand[k]}
    if changed != {HOST_FILE}:
        raise RuntimeError(f"[{name}] 改动文件越界: {sorted(changed)}")
    for fk in FROZEN_KERNELS:
        assert sha256_bytes(base[fk]) == sha256_bytes(cand[fk])

    vdir = out_root / name
    if vdir.exists():
        shutil.rmtree(vdir)
    for rel, raw in sorted(cand.items()):
        dest = vdir / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(raw)

    patch_txt = "".join(difflib.unified_diff(
        base_host.splitlines(keepends=True),
        new_host.splitlines(keepends=True),
        fromfile="a/op_host/confusion_transpose_d_tiling.cpp",
        tofile="b/op_host/confusion_transpose_d_tiling.cpp",
    ))
    (vdir / f"{name}.patch").write_text(patch_txt, encoding="utf-8", newline="\n")

    if run_cce:
        checker = repo_root / "2323/validation_v722_gemini/check_bisheng_cce.py"
        subprocess.run([sys.executable, str(checker), str(vdir / "code")], check=True)

    print(f"[OK] {name:20s} -> {vdir}/code  (patch: {len(patch_txt.splitlines())} 行, Kernel 0 diff)")
    return vdir


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-root", default=".")
    ap.add_argument("--a1-zip", default="2323/历史压缩包/ConfusionTransposeD_2323_BISECT_A1_PLANS_ONLY.zip")
    ap.add_argument("--out-root", default="2323/validation_v722_gemini/v728_split_910b3")
    ap.add_argument("--skip-cce", action="store_true")
    args = ap.parse_args()

    repo_root = Path(args.repo_root).resolve()
    out_root = (repo_root / args.out_root).resolve()
    for banned in ("2323/code", "2326", "2327"):
        bp = (repo_root / banned).resolve()
        if out_root == bp or bp in out_root.parents:
            raise RuntimeError(f"红线违背：输出目录禁止位于 {bp}")

    base = read_zip_checked(repo_root / args.a1_zip)
    out_root.mkdir(parents=True, exist_ok=True)

    for name, fn in (
        ("V728_ONLY_160KB", patch_only_160kb),
        ("V728_ONLY_W256", patch_only_w256),
        ("V728_ONLY_MULTITILE", patch_only_multitile),
    ):
        build_variant(repo_root, base, out_root, name, fn, not args.skip_cce)

    print("\n[HOLD / 910B3 DIAGNOSTIC ONLY] 严禁将上述 3 个诊断目录提交至 CANNJudge！")
    print("910B3 到位后对每个目录执行 `bash build.sh` 安装独立 OPP，随后用最小复现 JSON 逐一执行：")
    print("  for tag in V728_ONLY_160KB V728_ONLY_W256 V728_ONLY_MULTITILE; do")
    print("    ASCEND_CUSTOM_OPP_PATH=/tmp/opp_$tag ./build_runner/run_ctd_910b3 --mode verify --cases /tmp/grid_repro/hit_1_*/min_repro.json")
    print("  done")


if __name__ == "__main__":
    main()
