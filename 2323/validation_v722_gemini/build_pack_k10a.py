#!/usr/bin/env python3
"""K10A (V730 + Key 10 ByteGather TPipe scratchWords 1024->2048, UB 死锁 172KB) 一键构建与门禁脚本。

用法：
  python3 2323/validation_v722_gemini/build_pack_k10a.py
  python3 2323/validation_v722_gemini/build_pack_k10a.py --skip-gates   # 仅打补丁+静态审计+导出 .patch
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
CPP_FILE = "code/op_kernel/confusion_transpose_d.cpp"
FROZEN_H = "code/op_kernel/confusion_transpose_d.h"
FORBIDDEN_SUFFIXES = (".orig", ".rej")

HOST_OLD = """\
    const bool useSeed = seed % 8 == 0 && seed <= 64;
    const uint64_t scratch = useSeed ? 0 : 3 * ((std::min<uint64_t>(total, 1024) * 4 + 31) / 32 * 32);
    if (buffers + scratch > available) return false;
    f.totalBytes = static_cast<uint32_t>(total); f.wordBytes = 1;
    f.tileWords = static_cast<uint32_t>(total); f.rank = p.axisCount;
    f.runBytes = static_cast<uint32_t>(p.runBytes); f.kind = useSeed ? 2 : 0;
    f.seedWords = useSeed ? static_cast<uint32_t>(seed) : 0;
    f.seedAxis = axis; f.seedGroup = group;"""

HOST_NEW = """\
    const bool useSeed = seed % 8 == 0 && seed <= 64;
    const uint64_t scratch1024 = 3 * ((std::min<uint64_t>(total, 1024) * 4 + 31) / 32 * 32);
    const uint64_t scratch2048 = 3 * ((std::min<uint64_t>(total, 2048) * 4 + 31) / 32 * 32);
    const uint64_t bigCap = std::min<uint64_t>(available, 172U * 1024U);
    const bool useBigScratch = !useSeed && total > 1024 && buffers + scratch2048 <= bigCap;
    const uint64_t scratch = useSeed ? 0 : (useBigScratch ? scratch2048 : scratch1024);
    if (buffers + scratch > available) return false;
    f.totalBytes = static_cast<uint32_t>(total); f.wordBytes = 1;
    f.tileWords = static_cast<uint32_t>(total); f.rank = p.axisCount;
    f.runBytes = static_cast<uint32_t>(p.runBytes); f.kind = useSeed ? 2 : 0;
    f.seedWords = useSeed ? static_cast<uint32_t>(seed) : (useBigScratch ? 2048U : 0U);
    f.seedAxis = axis; f.seedGroup = group;"""

CPP_OLD = """\
__aicore__ inline void ByteGather(GM_ADDR x, GM_ADDR y, const CTDFlat& p)
{
    if (GetBlockIdx()) return;
    const uint32_t total = p.totalBytes;
    const uint32_t scratchWords = static_cast<uint32_t>(Minimum(total, 1024));"""

CPP_NEW = """\
__aicore__ inline void ByteGather(GM_ADDR x, GM_ADDR y, const CTDFlat& p)
{
    if (GetBlockIdx()) return;
    const uint32_t total = p.totalBytes;
    const uint32_t maxScratch = (p.kind == 0 && p.seedWords == 2048U) ? 2048U : 1024U;
    const uint32_t scratchWords = static_cast<uint32_t>(Minimum(total, maxScratch));"""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def normalize_lf(raw: bytes) -> bytes:
    if b"\x00" in raw:
        return raw
    out = raw.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    if out and not out.endswith(b"\n"):
        out += b"\n"
    return out


def extract_func_body(text: str, marker: str) -> str:
    idx = text.find(marker)
    if idx < 0:
        return ""
    brace = text.find("{", idx)
    if brace < 0:
        return ""
    depth = 0
    for pos in range(brace, len(text)):
        if text[pos] == "{":
            depth += 1
        elif text[pos] == "}":
            depth -= 1
            if depth == 0:
                return text[idx:pos + 1]
    return ""


def read_zip_checked(zip_path: Path) -> dict[str, bytes]:
    if not zip_path.is_file():
        raise FileNotFoundError(f"找不到基线包: {zip_path}")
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


def make_unified_patch(v730: dict[str, bytes], cand: dict[str, bytes], files: tuple[str, ...]) -> str:
    chunks: list[str] = []
    for rel in files:
        sub = rel.removeprefix("code/")
        old_lines = v730[rel].decode("utf-8").splitlines(keepends=True)
        new_lines = cand[rel].decode("utf-8").splitlines(keepends=True)
        chunks.extend(difflib.unified_diff(old_lines, new_lines, fromfile=f"a/{sub}", tofile=f"b/{sub}"))
    return "".join(chunks)


def audit_k10a(v730: dict[str, bytes], k10a: dict[str, bytes]) -> None:
    changed = {k for k in v730 if v730[k] != k10a[k]}
    if changed != {HOST_FILE, CPP_FILE}:
        raise RuntimeError(f"K10A 仅允许改动 Host + .cpp，实际改动: {sorted(changed)}")
    if sha256_bytes(v730[FROZEN_H]) != sha256_bytes(k10a[FROZEN_H]):
        raise RuntimeError("红线违背：confusion_transpose_d.h 被修改")

    b_host, n_host = v730[HOST_FILE].decode("utf-8"), k10a[HOST_FILE].decode("utf-8")
    if extract_func_body(b_host, "SelectGridHost(") != extract_func_body(n_host, "SelectGridHost("):
        raise RuntimeError("红线违背：SelectGridHost 发生改动")
    if "p.totalBytes > 16384" not in extract_func_body(n_host, "BytePlan("):
        raise RuntimeError("红线违背：BytePlan 16384 上限守卫缺失 (RE-7)")

    b_cpp, n_cpp = v730[CPP_FILE].decode("utf-8"), k10a[CPP_FILE].decode("utf-8")
    for fn in ("SelectGrid(", "GridTranspose("):
        if extract_func_body(b_cpp, fn) != extract_func_body(n_cpp, fn):
            raise RuntimeError(f"红线违背：冻结函数 {fn} 发生改动")
    print("[AUDIT K10A] SelectGridHost/GridTranspose 0 diff | BytePlan<=16384 | 172KB cap: PASS")


def run_gates(repo_root: Path, code_dir: Path, tag: str) -> None:
    checker = repo_root / "2323/validation_v722_gemini/check_bisheng_cce.py"
    subprocess.run([sys.executable, str(checker), str(code_dir)], check=True)
    campaign_dir = repo_root / "2323/validation_v722_gemini/g13_to_g32_campaign"
    if not campaign_dir.is_dir():
        raise FileNotFoundError(f"未找到本地门禁目录: {campaign_dir}（如需预览请加 --skip-gates）")
    sys.path.insert(0, str(campaign_dir))
    import eval_round as er  # type: ignore

    r500 = er.compile_and_run_replay500(str(code_dir), tag)
    print(f"[GATE replay500] {r500}")
    if r500 is False or (isinstance(r500, dict) and r500.get("pass") is False):
        raise RuntimeError(f"replay500 失败: {r500}")

    reg = er.compile_and_run_regression(str(code_dir), tag)
    print(f"[GATE regression] {reg}")
    if reg is False or (isinstance(reg, dict) and reg.get("pass") is False):
        raise RuntimeError(f"regression 失败: {reg}")


def pack_zip(work_dir: Path, out_zip: Path) -> None:
    code_root = work_dir / "code"
    files = sorted(p for p in code_root.rglob("*") if p.is_file())
    if len(files) != EXPECTED_FILES:
        raise RuntimeError(f"文件数错误: 期望 {EXPECTED_FILES}，实际 {len(files)}")
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in files:
            zf.writestr(p.relative_to(work_dir).as_posix(), normalize_lf(p.read_bytes()))
    with zipfile.ZipFile(out_zip, "r") as zf:
        names = [n for n in zf.namelist() if not n.endswith("/")]
        assert len(names) == EXPECTED_FILES
        for n in names:
            assert n.startswith("code/") and not n.endswith(FORBIDDEN_SUFFIXES)
            b = zf.read(n)
            if b"\x00" not in b:
                assert b"\r" not in b and ((not b) or b.endswith(b"\n"))
    print(f"[PACK OK] {out_zip} | {EXPECTED_FILES} 文件 | 纯 LF | SHA256={sha256_bytes(out_zip.read_bytes())}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-root", default=".")
    ap.add_argument("--v730-zip", default="2323/历史压缩包/ConfusionTransposeD_2323_V730_V727_G10A.zip")
    ap.add_argument("--work-dir", default="2323/validation_v722_gemini/k10a_build")
    ap.add_argument("--out-zip", default="2323/validation_v722_gemini/k10a_build/ConfusionTransposeD_2323_K10A_SCRATCH2048.zip")
    ap.add_argument("--tag", default="K10A_V730_SCRATCH2048")
    ap.add_argument("--skip-gates", action="store_true")
    args = ap.parse_args()

    repo_root = Path(args.repo_root).resolve()
    work_dir = (repo_root / args.work_dir).resolve()
    for banned in ("2323/code", "2326", "2327"):
        bp = (repo_root / banned).resolve()
        if work_dir == bp or bp in work_dir.parents:
            raise RuntimeError(f"红线违背：工作目录禁止位于 {bp}")

    v730 = read_zip_checked(repo_root / args.v730_zip)
    k10a = dict(v730)
    k10a[HOST_FILE] = normalize_lf(replace_unique(v730[HOST_FILE].decode("utf-8"), HOST_OLD, HOST_NEW, "BytePlan").encode("utf-8"))
    k10a[CPP_FILE] = normalize_lf(replace_unique(v730[CPP_FILE].decode("utf-8"), CPP_OLD, CPP_NEW, "ByteGather").encode("utf-8"))
    audit_k10a(v730, k10a)

    if work_dir.exists():
        shutil.rmtree(work_dir)
    for rel, raw in sorted(k10a.items()):
        dest = work_dir / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(raw)

    patch_path = work_dir / "K10A_KEY10_SCRATCH2048.patch"
    patch_path.write_text(make_unified_patch(v730, k10a, (HOST_FILE, CPP_FILE)), encoding="utf-8", newline="\n")
    print(f"[PATCH SAVED] {patch_path}")

    if not args.skip_gates:
        run_gates(repo_root, work_dir / "code", args.tag)
    else:
        print("[WARN] 已跳过门禁回归（--skip-gates）")

    pack_zip(work_dir, repo_root / args.out_zip)
    print("[NOTE] K10A 建议先在 910B3 上与 V730/K10B 做完 A/B 实测后再决定是否排入 CANNJudge。")


if __name__ == "__main__":
    main()
