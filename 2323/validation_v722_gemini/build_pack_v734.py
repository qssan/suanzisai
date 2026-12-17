#!/usr/bin/env python3
"""V734 (V730 + g12_opt/G12A_KEY8_ROW_COMPACT_WRITE.patch) 一键隔离构建、门禁验收与 38 文件纯 LF 打包脚本。

用法：
  python3 2323/validation_v722_gemini/build_pack_v734.py

仅试贴补丁与静态安全终审（跳过耗时回归）：
  python3 2323/validation_v722_gemini/build_pack_v734.py --skip-gates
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
TARGET_CPP = "code/op_kernel/confusion_transpose_d.cpp"
FROZEN_FILES = (
    "code/op_host/confusion_transpose_d_tiling.cpp",
    "code/op_kernel/confusion_transpose_d.h",
)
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
                raise RuntimeError(f"[{label}] 禁止残留文件: {name}")
            entries[name] = zf.read(info.filename)
    if len(entries) != EXPECTED_FILES:
        raise RuntimeError(f"[{label}] 文件数异常: 期望 {EXPECTED_FILES}，实际 {len(entries)}")
    return entries


def write_clean_tree(work_dir: Path, entries: dict[str, bytes]) -> None:
    if work_dir.exists():
        shutil.rmtree(work_dir)
    for rel, raw in sorted(entries.items()):
        dest = work_dir / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(normalize_lf(raw))


def extract_func_body(text: str, signature_needle: str) -> str:
    idx = text.find(signature_needle)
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


def apply_patch_safely(code_dir: Path, patch_file: Path) -> None:
    if not patch_file.is_file():
        raise FileNotFoundError(f"找不到 G12A 补丁文件: {patch_file}")
    patch_bytes = normalize_lf(patch_file.read_bytes())

    for mode, extra in (("strict(fuzz=0)", ["--fuzz=0"]), ("context(default)", [])):
        dry = subprocess.run(
            ["patch", "-p1", "--dry-run", "--batch", "--no-backup-if-mismatch", *extra],
            cwd=str(code_dir),
            input=patch_bytes,
            capture_output=True,
        )
        if dry.returncode == 0:
            print(f"[PATCH] dry-run ({mode}) 通过，开始正式合入...")
            res = subprocess.run(
                ["patch", "-p1", "--batch", "--no-backup-if-mismatch", *extra],
                cwd=str(code_dir),
                input=patch_bytes,
                capture_output=True,
            )
            if res.returncode != 0:
                raise RuntimeError(f"正式合入失败:\n{res.stdout.decode()}\n{res.stderr.decode()}")
            print(res.stdout.decode().strip())
            return
        print(f"[PATCH] dry-run ({mode}) 未直接命中: {dry.stderr.decode().strip() or dry.stdout.decode().strip()}")

    raise RuntimeError(
        f"补丁无法自动贴合 V730（请检查 {patch_file} 与 V730 RawRows 上下文差异）"
    )


def audit_v734_invariants(base_entries: dict[str, bytes], work_dir: Path) -> None:
    code_root = work_dir / "code"
    cur_entries: dict[str, bytes] = {}
    for p in sorted(code_root.rglob("*")):
        if p.is_dir():
            continue
        if p.name.endswith(FORBIDDEN_SUFFIXES) or "__pycache__" in p.parts:
            raise RuntimeError(f"红线违背：检测到禁止残留文件 {p}")
        rel = p.relative_to(work_dir).as_posix()
        raw = normalize_lf(p.read_bytes())
        p.write_bytes(raw)
        cur_entries[rel] = raw

    if set(cur_entries.keys()) != set(base_entries.keys()):
        raise RuntimeError("文件集合相对 V730 发生变化")

    changed = [
        k for k in sorted(base_entries)
        if normalize_lf(base_entries[k]) != cur_entries[k]
    ]
    if changed != [TARGET_CPP]:
        raise RuntimeError(f"红线违背：V734 仅允许修改 {TARGET_CPP}，实际修改: {changed}")

    for frozen in FROZEN_FILES:
        if sha256_bytes(normalize_lf(base_entries[frozen])) != sha256_bytes(cur_entries[frozen]):
            raise RuntimeError(f"红线违背：冻结文件被修改 -> {frozen}")

    base_cpp = normalize_lf(base_entries[TARGET_CPP]).decode("utf-8")
    new_cpp = cur_entries[TARGET_CPP].decode("utf-8")

    for fn in FROZEN_CPP_FUNCS:
        b_body = extract_func_body(base_cpp, fn)
        n_body = extract_func_body(new_cpp, fn)
        if b_body != n_body:
            raise RuntimeError(f"红线违背：永久冻结函数 `{fn}` 发生变动！")
    print("[AUDIT] Grid 相关函数体 0 字节改动: PASS")

    base_tpipe = len(re.findall(r"\bTPipe\b", base_cpp))
    new_tpipe = len(re.findall(r"\bTPipe\b", new_cpp))
    if new_tpipe > base_tpipe:
        raise RuntimeError(f"红线违背：新增了 TPipe ({base_tpipe} -> {new_tpipe})")
    if re.search(r"\bdualCopy_\b", new_cpp):
        raise RuntimeError("红线违背：.cpp 中出现 dualCopy_")

    raw_rows_body = extract_func_body(new_cpp, "RawRows(")
    if not raw_rows_body:
        raise RuntimeError("未能在 .cpp 中定位 RawRows")
    if "copy_ubuf_to_gm_align_b8" in raw_rows_body:
        for m in re.finditer(r"copy_ubuf_to_gm_align_b8\s*\(([^;]+)\)", raw_rows_body):
            args = [a.strip() for a in m.group(1).split(",")]
            if len(args) >= 9 and args[7] not in ("0", "0U"):
                raise RuntimeError(f"高危 RE-6 违背：检测到非零 dstGap -> {m.group(0)}")
    print(f"[AUDIT] TPipe={new_tpipe} (无新增), RawRows 安全不变量: PASS")


def run_gates(repo_root: Path, code_dir: Path, tag: str) -> None:
    checker = repo_root / "2323/validation_v722_gemini/check_bisheng_cce.py"
    print(f"[GATE 1] 运行 BiSheng CCE 静态预检: {checker}")
    subprocess.run([sys.executable, str(checker), str(code_dir)], check=True)

    campaign_dir = repo_root / "2323/validation_v722_gemini/g13_to_g32_campaign"
    if not campaign_dir.is_dir():
        raise FileNotFoundError(f"未找到本地门禁目录: {campaign_dir}（如需预览可加 --skip-gates）")
    sys.path.insert(0, str(campaign_dir))
    import eval_round as er  # type: ignore

    print(f"[GATE 2a] 调用 er.compile_and_run_replay500({code_dir}, {tag})")
    r500 = er.compile_and_run_replay500(str(code_dir), tag)
    print(f"[GATE 2a] replay500 返回: {r500}")
    if r500 is False or (isinstance(r500, dict) and r500.get("pass") is False):
        raise RuntimeError(f"replay500 失败: {r500}")

    print(f"[GATE 2b] 调用 er.compile_and_run_regression({code_dir}, {tag})")
    reg = er.compile_and_run_regression(str(code_dir), tag)
    print(f"[GATE 2b] regression 返回: {reg}")
    if reg is False or (isinstance(reg, dict) and reg.get("pass") is False):
        raise RuntimeError(f"regression 失败: {reg}")


def pack_and_audit_zip(work_dir: Path, out_zip: Path) -> None:
    code_root = work_dir / "code"
    files = sorted(p for p in code_root.rglob("*") if p.is_file())
    if len(files) != EXPECTED_FILES:
        raise RuntimeError(f"文件数错误: 期望 {EXPECTED_FILES}，实际 {len(files)}")

    out_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in files:
            arcname = p.relative_to(work_dir).as_posix()
            zf.writestr(arcname, normalize_lf(p.read_bytes()))

    with zipfile.ZipFile(out_zip, "r") as zf:
        names = [n for n in zf.namelist() if not n.endswith("/")]
        assert len(names) == EXPECTED_FILES
        for n in names:
            assert n.startswith("code/")
            assert not n.endswith(FORBIDDEN_SUFFIXES)
            raw = zf.read(n)
            if b"\x00" not in raw:
                assert b"\r" not in raw, f"发现 CRLF: {n}"
                assert (not raw) or raw.endswith(b"\n"), f"缺少尾部换行: {n}"

    print(f"[PACK OK] {out_zip} | {len(files)} 文件 | 纯 LF | SHA256={sha256_bytes(out_zip.read_bytes())}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-root", default=".")
    ap.add_argument("--v730-zip", default="2323/历史压缩包/ConfusionTransposeD_2323_V730_V727_G10A.zip")
    ap.add_argument("--g12a-patch", default="2323/validation_v722_gemini/g12_opt/G12A_KEY8_ROW_COMPACT_WRITE.patch")
    ap.add_argument("--work-dir", default="2323/validation_v722_gemini/v734_build")
    ap.add_argument("--out-zip", default="2323/历史压缩包/ConfusionTransposeD_2323_V734_V730_G12A_KEY8_COMPACT.zip")
    ap.add_argument("--tag", default="V734_V730_G12A_KEY8_COMPACT")
    ap.add_argument("--skip-gates", action="store_true")
    args = ap.parse_args()

    repo_root = Path(args.repo_root).resolve()
    work_dir = (repo_root / args.work_dir).resolve()
    for banned in ("2323/code", "2326", "2327"):
        bp = (repo_root / banned).resolve()
        if work_dir == bp or bp in work_dir.parents:
            raise RuntimeError(f"红线违背：工作目录禁止位于 {bp}")

    v730 = read_zip_checked(repo_root / args.v730_zip, "V730")
    write_clean_tree(work_dir, v730)
    apply_patch_safely(work_dir / "code", repo_root / args.g12a_patch)
    audit_v734_invariants(v730, work_dir)

    if not args.skip_gates:
        run_gates(repo_root, work_dir / "code", args.tag)
    else:
        print("[WARN] 已跳过门禁回归（--skip-gates），正式提交前必须去掉该参数")

    pack_and_audit_zip(work_dir, repo_root / args.out_zip)


if __name__ == "__main__":
    main()
