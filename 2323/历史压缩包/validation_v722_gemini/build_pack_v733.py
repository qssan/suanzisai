#!/usr/bin/env python3
"""V733 (V730 + V731 G7A + V732 纯净 G5B) 一键正交合包、门禁验收与 38 文件纯 LF 打包脚本。

用法：
  python3 2323/validation_v722_gemini/build_pack_v733.py \
      --v732-zip 2323/历史压缩包/ConfusionTransposeD_2323_V732_V730_G5B_NLAST_FUSE.zip

仅预览合包与静态检查（跳过耗时回归）：
  python3 2323/validation_v722_gemini/build_pack_v733.py --skip-gates
"""
import argparse
import difflib
import hashlib
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

EXPECTED_FILES = 38
TARGET_HEADER = "code/op_kernel/confusion_transpose_d.h"
FROZEN_FILES = (
    "code/op_host/confusion_transpose_d_tiling.cpp",
    "code/op_kernel/confusion_transpose_d.cpp",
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
                raise RuntimeError(f"[{label}] 非法前缀（必须以 code/ 开头）: {name}")
            if name.endswith(FORBIDDEN_SUFFIXES) or "__pycache__" in name:
                raise RuntimeError(f"[{label}] 禁止残留文件: {name}")
            entries[name] = zf.read(info.filename)
    if len(entries) != EXPECTED_FILES:
        raise RuntimeError(f"[{label}] 文件数异常: 期望 {EXPECTED_FILES}，实际 {len(entries)}")
    return entries


def verify_single_header_diff(base: dict[str, bytes], cand: dict[str, bytes], label: str) -> None:
    if set(base.keys()) != set(cand.keys()):
        raise RuntimeError(f"[{label}] 文件集合与 V730 不一致")
    changed = [k for k in sorted(base) if normalize_lf(base[k]) != normalize_lf(cand[k])]
    if changed != [TARGET_HEADER]:
        raise RuntimeError(f"[{label}] 仅允许改动 {TARGET_HEADER}，实际改动: {changed}")
    for frozen in FROZEN_FILES:
        if sha256_bytes(normalize_lf(base[frozen])) != sha256_bytes(normalize_lf(cand[frozen])):
            raise RuntimeError(f"[{label}] 红线违背：冻结文件被修改 -> {frozen}")


def extract_function_block(text: str, marker: str) -> str:
    idx = text.find(marker)
    if idx < 0:
        return ""
    brace_start = text.find("{", idx)
    if brace_start < 0:
        return ""
    depth = 0
    for pos in range(brace_start, len(text)):
        ch = text[pos]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[idx:pos + 1]
    return ""


def check_dualcopy_safety(base_h: str, v732_h: str, merged_h: str, strict_zero: bool) -> None:
    for name, txt in (("V730", base_h), ("V732", v732_h), ("V733", merged_h)):
        c_dual = len(re.findall(r"\bdualCopy_\b", txt))
        c_copy1 = len(re.findall(r"\bcopy1_\b", txt))
        print(f"[CHECK] {name}: dualCopy_={c_dual}, copy1_={c_copy1}")

    base_dual = len(re.findall(r"\bdualCopy_\b", base_h))
    base_copy1 = len(re.findall(r"\bcopy1_\b", base_h))
    for name, txt in (("V732", v732_h), ("V733", merged_h)):
        c_dual = len(re.findall(r"\bdualCopy_\b", txt))
        c_copy1 = len(re.findall(r"\bcopy1_\b", txt))
        if strict_zero and (c_dual > 0 or c_copy1 > 0):
            raise RuntimeError(f"[{name}] --strict-zero-dualcopy 失败: dualCopy_={c_dual}, copy1_={c_copy1}")
        if c_dual > base_dual or c_copy1 > base_copy1:
            raise RuntimeError(f"[{name}] 检测到新增 dualCopy_/copy1_（违反 REG-1 红线）")

        dense_fn = extract_function_block(txt, "IssueDensePackTo")
        if not dense_fn:
            raise RuntimeError(f"[{name}] 未找到 IssueDensePackTo（确认传入的是纯净 V732 包）")
        if "4095" not in dense_fn:
            raise RuntimeError(f"[{name}] IssueDensePackTo 缺失 4095 nBurst 硬守卫")
        if re.search(r"\b(dualCopy_|copy1_)\b", dense_fn):
            raise RuntimeError(f"[{name}] IssueDensePackTo 内严禁出现 dualCopy_/copy1_")

        nlast_blk = extract_function_block(txt, "if constexpr (schMode == CTD_NLAST)")
        if nlast_blk and re.search(r"\b(dualCopy_|copy1_)\b", nlast_blk):
            raise RuntimeError(f"[{name}] CTD_NLAST 融合写块内严禁出现 dualCopy_/copy1_")

    if "fitH" not in merged_h or "8192" not in merged_h:
        raise RuntimeError("[V733] 合并后缺少 V731 的 fitH 或 8192 Gather 切分逻辑")


def three_way_merge_disjoint(base_text: str, a_text: str, b_text: str) -> str:
    base = base_text.splitlines(keepends=True)
    la = a_text.splitlines(keepends=True)
    lb = b_text.splitlines(keepends=True)

    ops_a = [op for op in difflib.SequenceMatcher(None, base, la, autojunk=False).get_opcodes() if op[0] != "equal"]
    ops_b = [op for op in difflib.SequenceMatcher(None, base, lb, autojunk=False).get_opcodes() if op[0] != "equal"]
    if not ops_a or not ops_b:
        raise RuntimeError("V731 或 V732 相对 V730 无有效差异 hunk")

    for tag_a, a1, a2, _, _ in ops_a:
        for tag_b, b1, b2, _, _ in ops_b:
            if a1 == a2 and b1 == b2 and a1 == b1:
                raise RuntimeError(f"同点插入冲突: line {a1 + 1}")
            if max(a1, b1) < min(a2, b2):
                raise RuntimeError(f"行区间重叠冲突: V731[{a1 + 1},{a2}] vs V732[{b1 + 1},{b2}]")

    edits = [(i1, i2, la[j1:j2], "V731") for _, i1, i2, j1, j2 in ops_a]
    edits += [(i1, i2, lb[j1:j2], "V732") for _, i1, i2, j1, j2 in ops_b]
    edits.sort(key=lambda x: (x[0], x[1]), reverse=True)

    merged = list(base)
    for i1, i2, repl, src in edits:
        print(f"[MERGE] 应用 {src} hunk: base[{i1 + 1}..{i2}] -> {len(repl)} 行")
        merged[i1:i2] = repl

    return "".join(merged)


def write_clean_tree(work_dir: Path, entries: dict[str, bytes]) -> None:
    if work_dir.exists():
        shutil.rmtree(work_dir)
    for rel, raw in sorted(entries.items()):
        dest = work_dir / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(normalize_lf(raw))


def run_gates(repo_root: Path, code_dir: Path, tag: str) -> None:
    checker = repo_root / "2323/validation_v722_gemini/check_bisheng_cce.py"
    print(f"[GATE 1] 运行 BiSheng CCE 静态预检: {checker}")
    subprocess.run([sys.executable, str(checker), str(code_dir)], check=True)

    campaign_dir = repo_root / "2323/validation_v722_gemini/g13_to_g32_campaign"
    print(f"[GATE 2] 直接调用 eval_round 模块 API（避开 CLI 固定 STAGE 坑）: {campaign_dir}")
    if not campaign_dir.is_dir():
        raise FileNotFoundError(f"未找到本地门禁目录: {campaign_dir}（如需先跳过门禁预览，请加 --skip-gates）")
    sys.path.insert(0, str(campaign_dir))
    import eval_round as er  # type: ignore

    r500 = er.compile_and_run_replay500(str(code_dir), tag)
    print(f"[GATE 2a] replay500 返回: {r500}")
    if r500 is False or (isinstance(r500, dict) and r500.get("pass") is False):
        raise RuntimeError(f"replay500 门禁失败: {r500}")

    reg = er.compile_and_run_regression(str(code_dir), tag)
    print(f"[GATE 2b] regression 返回: {reg}")
    if reg is False or (isinstance(reg, dict) and reg.get("pass") is False):
        raise RuntimeError(f"regression 门禁失败: {reg}")


def pack_and_audit_zip(work_dir: Path, out_zip: Path) -> None:
    code_root = work_dir / "code"
    files: list[Path] = []
    for p in sorted(code_root.rglob("*")):
        if p.is_dir():
            continue
        if p.name.endswith(FORBIDDEN_SUFFIXES) or "__pycache__" in p.parts:
            raise RuntimeError(f"打包前发现禁止文件: {p}")
        files.append(p)
    if len(files) != EXPECTED_FILES:
        raise RuntimeError(f"打包文件数错误: 期望 {EXPECTED_FILES}，实际 {len(files)}")

    out_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in files:
            arcname = p.relative_to(work_dir).as_posix()
            raw = normalize_lf(p.read_bytes())
            zf.writestr(arcname, raw)

    with zipfile.ZipFile(out_zip, "r") as zf:
        names = [n for n in zf.namelist() if not n.endswith("/")]
        assert len(names) == EXPECTED_FILES, f"复审文件数异常: {len(names)}"
        for n in names:
            assert n.startswith("code/"), f"前缀错误: {n}"
            assert not n.endswith(FORBIDDEN_SUFFIXES), f"残留文件: {n}"
            b = zf.read(n)
            if b"\x00" not in b:
                assert b"\r" not in b, f"含 CRLF: {n}"
                assert (not b) or b.endswith(b"\n"), f"缺少尾部换行: {n}"

    digest = sha256_bytes(out_zip.read_bytes())
    print(f"[PACK OK] {out_zip} | {len(files)} 文件 | 纯 LF + 尾部换行 | SHA256={digest}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-root", default=".")
    ap.add_argument("--v730-zip", default="2323/历史压缩包/ConfusionTransposeD_2323_V730_V727_G10A.zip")
    ap.add_argument("--v731-zip", default="2323/历史压缩包/ConfusionTransposeD_2323_V731_V730_G7A_RECT_FIT.zip")
    ap.add_argument("--v732-zip", default="2323/历史压缩包/ConfusionTransposeD_2323_V732_V730_G5B_NLAST_FUSE.zip")
    ap.add_argument("--work-dir", default="2323/validation_v722_gemini/v733_build")
    ap.add_argument("--out-zip", default="2323/历史压缩包/ConfusionTransposeD_2323_V733_V730_G7A_G5B.zip")
    ap.add_argument("--tag", default="V733_V730_G7A_G5B")
    ap.add_argument("--strict-zero-dualcopy", action="store_true")
    ap.add_argument("--skip-gates", action="store_true")
    args = ap.parse_args()

    repo_root = Path(args.repo_root).resolve()
    work_dir = (repo_root / args.work_dir).resolve()
    for banned in ("2323/code", "2326", "2327"):
        bp = (repo_root / banned).resolve()
        if work_dir == bp or bp in work_dir.parents:
            raise RuntimeError(f"红线违背：工作目录禁止位于 {bp}")

    v730 = read_zip_checked(repo_root / args.v730_zip, "V730")
    v731 = read_zip_checked(repo_root / args.v731_zip, "V731")
    v732 = read_zip_checked(repo_root / args.v732_zip, "V732")

    verify_single_header_diff(v730, v731, "V731")
    verify_single_header_diff(v730, v732, "V732")

    base_h = normalize_lf(v730[TARGET_HEADER]).decode("utf-8")
    v731_h = normalize_lf(v731[TARGET_HEADER]).decode("utf-8")
    v732_h = normalize_lf(v732[TARGET_HEADER]).decode("utf-8")

    merged_h = three_way_merge_disjoint(base_h, v731_h, v732_h)
    check_dualcopy_safety(base_h, v732_h, merged_h, args.strict_zero_dualcopy)

    v733 = dict(v730)
    v733[TARGET_HEADER] = normalize_lf(merged_h.encode("utf-8"))
    verify_single_header_diff(v730, v733, "V733")

    write_clean_tree(work_dir, v733)
    print(f"[BUILD OK] 已写入隔离目录: {work_dir}/code")

    if not args.skip_gates:
        run_gates(repo_root, work_dir / "code", args.tag)
    else:
        print("[WARN] 已跳过门禁回归（--skip-gates），提交前必须去掉该参数跑通全量门禁")

    pack_and_audit_zip(work_dir, repo_root / args.out_zip)


if __name__ == "__main__":
    main()
