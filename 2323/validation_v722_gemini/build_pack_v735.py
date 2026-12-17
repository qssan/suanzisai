#!/usr/bin/env python3
"""V735 (V730 + V733[.h: G7A+纯净G5B] + V734[.cpp: G12A]) 一键正交合包、全量门禁与 38 文件纯 LF 打包脚本。

用法（明日第 5 枪）：
  python3 2323/validation_v722_gemini/build_pack_v735.py

仅预览合包与静态审计（跳过耗时回归）：
  python3 2323/validation_v722_gemini/build_pack_v735.py --skip-gates
"""
import argparse
import hashlib
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

EXPECTED_FILES = 38
TARGET_H = "code/op_kernel/confusion_transpose_d.h"
TARGET_CPP = "code/op_kernel/confusion_transpose_d.cpp"
FROZEN_HOST = "code/op_host/confusion_transpose_d_tiling.cpp"
FROZEN_CPP_FUNCS = (
    "SelectGrid(",
    "IssueGridRead(",
    "FinishGridTile(",
    "GridTranspose(",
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


def read_zip_checked(zip_path: Path, label: str) -> dict[str, bytes]:
    if not zip_path.is_file():
        raise FileNotFoundError(f"[{label}] 找不到提交包: {zip_path}")
    entries: dict[str, bytes] = {}
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            name = info.filename.replace("\\", "/")
            if not name.startswith("code/"):
                raise RuntimeError(f"[{label}] 非法前缀: {name}")
            if name.endswith(FORBIDDEN_SUFFIXES) or "__pycache__" in name:
                raise RuntimeError(f"[{label}] 发现禁止残留文件: {name}")
            entries[name] = normalize_lf(zf.read(info.filename))
    if len(entries) != EXPECTED_FILES:
        raise RuntimeError(f"[{label}] 文件数异常: 期望 {EXPECTED_FILES}，实际 {len(entries)}")
    return entries


def extract_func_body(text: str, marker: str) -> str:
    idx = text.find(marker)
    if idx < 0:
        return ""
    brace = text.find("{", idx)
    if brace < 0:
        return ""
    depth = 0
    for pos in range(brace, len(text)):
        ch = text[pos]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[idx:pos + 1]
    return ""


def verify_exact_diff(base: dict[str, bytes], cand: dict[str, bytes],
                      expected_changed: set[str], label: str) -> None:
    if set(base.keys()) != set(cand.keys()):
        raise RuntimeError(f"[{label}] 文件清单与 V730 不一致")
    changed = {k for k in base if base[k] != cand[k]}
    if changed != expected_changed:
        raise RuntimeError(f"[{label}] 改动文件集越界！期望 {sorted(expected_changed)}，实际 {sorted(changed)}")


def audit_v735_redlines(v730: dict[str, bytes], v735: dict[str, bytes]) -> None:
    if sha256_bytes(v730[FROZEN_HOST]) != sha256_bytes(v735[FROZEN_HOST]):
        raise RuntimeError("红线违背：Host 文件被修改！")

    h_txt = v735[TARGET_H].decode("utf-8")
    for forbidden_sym in ("dualCopy_", "copy1_"):
        cnt = len(re.findall(rf"\b{forbidden_sym}\b", h_txt))
        if cnt != 0:
            raise RuntimeError(f"红线违背：{TARGET_H} 检测到 {forbidden_sym} ({cnt} 次，违反 REG-1)")
    for req in ("fitH", "8192", "IssueDensePackTo", "4095"):
        if req not in h_txt:
            raise RuntimeError(f"[V735] {TARGET_H} 缺少预期符号: {req}")

    base_cpp = v730[TARGET_CPP].decode("utf-8")
    new_cpp = v735[TARGET_CPP].decode("utf-8")
    for fn in FROZEN_CPP_FUNCS:
        if extract_func_body(base_cpp, fn) != extract_func_body(new_cpp, fn):
            raise RuntimeError(f"红线违背：冻结函数 `{fn}` 在 {TARGET_CPP} 中发生改动！")
    if len(re.findall(r"\bTPipe\b", new_cpp)) > len(re.findall(r"\bTPipe\b", base_cpp)):
        raise RuntimeError("红线违背：.cpp 新增了 TPipe 实例")
    raw_rows = extract_func_body(new_cpp, "RawRows(")
    for m in re.finditer(r"copy_ubuf_to_gm_align_b8\s*\(([^;]+)\)", raw_rows):
        args = [a.strip() for a in m.group(1).split(",")]
        if len(args) >= 9 and args[7] not in ("0", "0U"):
            raise RuntimeError(f"红线违背：RawRows 检测到非零 dstGap -> {m.group(0)}")

    print("[AUDIT PASS] Host 0 diff | Grid 函数 0 diff | dualCopy_=0 | copy1_=0 | TPipe 无新增")


def write_tree(work_dir: Path, entries: dict[str, bytes]) -> None:
    if work_dir.exists():
        shutil.rmtree(work_dir)
    for rel, raw in sorted(entries.items()):
        dest = work_dir / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(raw)


def run_gates(repo_root: Path, code_dir: Path, tag: str) -> None:
    checker = repo_root / "2323/validation_v722_gemini/check_bisheng_cce.py"
    subprocess.run([sys.executable, str(checker), str(code_dir)], check=True)

    campaign_dir = repo_root / "2323/validation_v722_gemini/g13_to_g32_campaign"
    if not campaign_dir.is_dir():
        raise FileNotFoundError(f"未找到本地门禁目录: {campaign_dir}（如需预览可加 --skip-gates）")
    sys.path.insert(0, str(campaign_dir))
    import eval_round as er  # type: ignore

    r500 = er.compile_and_run_replay500(str(code_dir), tag)
    print(f"[GATE replay500] {r500}")
    if r500 is False or (isinstance(r500, dict) and r500.get("pass") is False):
        raise RuntimeError(f"replay500 门禁失败: {r500}")

    reg = er.compile_and_run_regression(str(code_dir), tag)
    print(f"[GATE regression] {reg}")
    if reg is False or (isinstance(reg, dict) and reg.get("pass") is False):
        raise RuntimeError(f"regression 门禁失败: {reg}")


def pack_and_audit_zip(work_dir: Path, out_zip: Path) -> None:
    code_root = work_dir / "code"
    files = sorted(p for p in code_root.rglob("*") if p.is_file())
    if len(files) != EXPECTED_FILES:
        raise RuntimeError(f"文件数异常: 期望 {EXPECTED_FILES}，实际 {len(files)}")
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

    print(f"[PACK OK] {out_zip} | {len(files)} 文件 | 纯 LF | SHA256={sha256_bytes(out_zip.read_bytes())}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-root", default=".")
    ap.add_argument("--v730-zip", default="2323/历史压缩包/ConfusionTransposeD_2323_V730_V727_G10A.zip")
    ap.add_argument("--v733-zip", default="2323/历史压缩包/ConfusionTransposeD_2323_V733_V730_G7A_G5B.zip")
    ap.add_argument("--v734-zip", default="2323/历史压缩包/ConfusionTransposeD_2323_V734_V730_G12A_KEY8_COMPACT.zip")
    ap.add_argument("--work-dir", default="2323/validation_v722_gemini/v735_build")
    ap.add_argument("--out-zip", default="2323/历史压缩包/ConfusionTransposeD_2323_V735_V730_G7A_G5B_G12A.zip")
    ap.add_argument("--tag", default="V735_V730_G7A_G5B_G12A")
    ap.add_argument("--skip-gates", action="store_true")
    args = ap.parse_args()

    repo_root = Path(args.repo_root).resolve()
    work_dir = (repo_root / args.work_dir).resolve()
    for banned in ("2323/code", "2326", "2327"):
        bp = (repo_root / banned).resolve()
        if work_dir == bp or bp in work_dir.parents:
            raise RuntimeError(f"红线违背：工作目录禁止落在 {bp}")

    v730 = read_zip_checked(repo_root / args.v730_zip, "V730")
    v733 = read_zip_checked(repo_root / args.v733_zip, "V733")
    v734 = read_zip_checked(repo_root / args.v734_zip, "V734")

    verify_exact_diff(v730, v733, {TARGET_H}, "V733")
    verify_exact_diff(v730, v734, {TARGET_CPP}, "V734")

    v735 = dict(v730)
    v735[TARGET_H] = v733[TARGET_H]
    v735[TARGET_CPP] = v734[TARGET_CPP]
    verify_exact_diff(v730, v735, {TARGET_H, TARGET_CPP}, "V735")
    audit_v735_redlines(v730, v735)

    write_tree(work_dir, v735)
    if not args.skip_gates:
        run_gates(repo_root, work_dir / "code", args.tag)
    else:
        print("[WARN] 已跳过门禁回归（--skip-gates），提交前必须全量跑通")

    pack_and_audit_zip(work_dir, repo_root / args.out_zip)


if __name__ == "__main__":
    main()
