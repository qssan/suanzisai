#!/usr/bin/env python3
"""K4A (V730 + Key 4 RawSmallGather 复用 in 缓冲零额外 UB 紧缩) 独立构建、红线终审与 38 文件打包脚本。

重要红线：K4A 含设备端 RawReorderWord 原地回写 in + 单段 RawWrite 改造，
必须先在 910B3 实机通过精度 + 4 模式 mssanitizer 零异常 + msprof 正收益后再提交 CANNJudge！

用法：
  python3 2323/validation_v722_gemini/build_pack_k4_compact.py                        # 默认路径 A（零额外 UB）
  python3 2323/validation_v722_gemini/build_pack_k4_compact.py --enable-vec-compact   # 路径 A + 路径 B (3KB 向量长尾)
  python3 2323/validation_v722_gemini/build_pack_k4_compact.py --skip-gates           # 仅打补丁+静态审计+导 patch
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
CPP_FILE = "code/op_kernel/confusion_transpose_d.cpp"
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


def build_raw_small_gather_src(enable_vec_compact: bool) -> str:
    vec_block = ""
    if enable_vec_compact:
        vec_block = """
    const uint32_t scWords = static_cast<uint32_t>(Minimum(totalWords, 256U));
    const uint32_t scBytes = Align32(scWords * 4U);
    const uint32_t scBase = 256U + Align32(t.total) + Align32(outBytes) +
                            Align32(outBytes / word * 4U);
    if (totalSegs >= 16U && totalWords <= 8192U && scBase + 3U * scBytes <= 184U * 1024U) {
        auto pos = (__ubuf__ float*)  uint64_t(scBase);
        auto q   = (__ubuf__ float*)  uint64_t(scBase + scBytes);
        auto iq  = (__ubuf__ int32_t*)uint64_t(scBase + 2U * scBytes);
        const float invRowWords = 1.0f / static_cast<float>(static_cast<int32_t>(rowWords));
        const int32_t rowGap = static_cast<int32_t>(pitch - rowBytes);
        set_flag(PIPE_V, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
        for (uint32_t start = 0; start < totalWords; start += scWords) {
            const uint32_t n = static_cast<uint32_t>(Minimum(scWords, totalWords - start));
            if (start == 0U) {
                for (uint32_t i = 0; i < 8U; ++i) {
                    index[i] = static_cast<int32_t>(i * word);
                    pos[i] = static_cast<float>(static_cast<int32_t>(i)) + 0.5f;
                }
                RawScalarReady();
                for (uint32_t at = 8U; at < n; at *= 2U) {
                    const int32_t more = static_cast<int32_t>(Minimum(at, n - at));
                    AddsImpl<int32_t>(index + at, index, static_cast<int32_t>(at * word), more);
                    AddsImpl<float>(pos + at, pos, static_cast<float>(static_cast<int32_t>(at)), more);
                    pipe_barrier(PIPE_V);
                }
            } else {
                AddsImpl<float>(pos, pos, static_cast<float>(static_cast<int32_t>(scWords)),
                                static_cast<int32_t>(n));
                pipe_barrier(PIPE_V);
                CastImpl<int32_t, float>(index + start, pos, RoundMode::CAST_FLOOR, n);
                pipe_barrier(PIPE_V);
                MulsImpl<int32_t>(index + start, index + start, static_cast<int32_t>(word),
                                  static_cast<int32_t>(n));
                pipe_barrier(PIPE_V);
            }
            MulsImpl<float>(q, pos, invRowWords, static_cast<int32_t>(n));
            pipe_barrier(PIPE_V);
            CastImpl<int32_t, float>(iq, q, RoundMode::CAST_FLOOR, n);
            pipe_barrier(PIPE_V);
            MulsImpl<int32_t>(iq, iq, rowGap, static_cast<int32_t>(n));
            pipe_barrier(PIPE_V);
            AddImpl<int32_t>(index + start, index + start, iq, static_cast<int32_t>(n));
            pipe_barrier(PIPE_V);
        }
        RawReorderWord(in, out, index, word, t.total, outBytes);
        RawWrite(y, in, 1U, t.total, 0U);
        return;
    }
"""
    return f"""__aicore__ inline void RawSmallGather(GM_ADDR x, GM_ADDR y, const CTDSmall& t,
                                      uint32_t rows, uint32_t cols, uint32_t height)
{{
    if (GetBlockIdx()) return;
    const uint32_t word = kPayloadBytes ? (kPayloadBytes >= 4 ? 4U : 2U)
                                        : ((t.tile & 0x80000000U) ? 2U : 4U);
    const uint32_t outBytes = height * cols * t.groups * t.run;
    auto in = (__ubuf__ uint8_t*)uint64_t(256U);
    auto out = (__ubuf__ uint8_t*)uint64_t(256U + Align32(t.total));
    auto index = (__ubuf__ int32_t*)uint64_t(256U + Align32(t.total) + Align32(outBytes));
    RawRead(in, x, t.total);
    const uint32_t lanes = t.run / word, entries = height * lanes;
    uint32_t seed = lanes;
    while (seed % 8U) seed *= 2U;
    const uint32_t initial = height == rows ? seed : entries;
    for (uint32_t i = 0; i < initial; ++i) {{
        index[i] = static_cast<int32_t>(((i / lanes) < rows ? i / lanes : 0U) * cols * t.run +
                                        (i % lanes) * word);
    }}
    RawScalarReady();
    if (height == rows) RawRepeat(index, seed, entries / seed, (seed / lanes) * cols * t.run);
    RawRepeat(index, entries, cols, t.run);
    RawRepeat(index, entries * cols, t.groups, rows * cols * t.run);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    RawReorderWord(out, in, index, word, outBytes, t.total);
    if (height == rows) {{
        RawWrite(y, out, 1U, t.total, 0U);
        return;
    }}
    const uint32_t totalSegs = uint32_t(t.groups) * cols;
    const uint32_t rowBytes = rows * t.run;
    const uint32_t pitch = height * t.run;
    const uint32_t rowWords = rowBytes / word;
    const uint32_t totalWords = t.total / word;
    const uint32_t low = rowWords & (0U - rowWords);
    const uint32_t group = (rowWords & 7U) ? (8U / low) : 1U;
    const uint32_t unit = group * rowWords;
    if (totalSegs >= 16U && totalSegs >= group && unit <= 64U) {{
        set_flag(PIPE_V, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
        uint32_t at = 0;
        for (uint32_t g = 0; g < group; ++g) {{
            const uint32_t base = g * pitch;
            for (uint32_t w = 0; w < rowWords; ++w) {{
                index[at++] = static_cast<int32_t>(base + w * word);
            }}
        }}
        RawScalarReady();
        const uint32_t copies = totalSegs / group;
        RawRepeat(index, unit, copies, group * pitch);
        const uint32_t tail = totalWords - copies * unit;
        if (tail) {{
            AddsImpl<int32_t>(index + copies * unit, index,
                              static_cast<int32_t>(copies * group * pitch),
                              static_cast<int32_t>(tail));
            pipe_barrier(PIPE_V);
        }}
        RawReorderWord(in, out, index, word, t.total, outBytes);
        RawWrite(y, in, 1U, t.total, 0U);
        return;
    }}
{vec_block}    RawWrite(y, out, totalSegs, rowBytes, (pitch - Align32(rowBytes)) / 32U);
}}"""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def normalize_lf(raw: bytes) -> bytes:
    if b"\x00" in raw:
        return raw
    out = raw.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    if out and not out.endswith(b"\n"):
        out += b"\n"
    return out


def find_func_span(text: str, needle: str) -> tuple[int, int]:
    idx = text.find(needle)
    if idx < 0:
        return (-1, -1)
    line_start = text.rfind("\n", 0, idx) + 1
    brace = text.find("{", idx)
    if brace < 0:
        return (-1, -1)
    depth = 0
    for pos in range(brace, len(text)):
        if text[pos] == "{":
            depth += 1
        elif text[pos] == "}":
            depth -= 1
            if depth == 0:
                return (line_start, pos + 1)
    return (-1, -1)


def extract_func_body(text: str, needle: str) -> str:
    s, e = find_func_span(text, needle)
    return "" if s < 0 else text[s:e]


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


def audit_k4(v730: dict[str, bytes], k4: dict[str, bytes]) -> None:
    changed = {k for k in v730 if v730[k] != k4[k]}
    if changed != {CPP_FILE}:
        raise RuntimeError(f"K4 仅允许修改 {CPP_FILE}，实际修改: {sorted(changed)}")
    for f in FROZEN_FILES:
        if sha256_bytes(v730[f]) != sha256_bytes(k4[f]):
            raise RuntimeError(f"红线违背：冻结文件被修改 -> {f}")

    b_cpp = v730[CPP_FILE].decode("utf-8")
    n_cpp = k4[CPP_FILE].decode("utf-8")
    for fn in FROZEN_CPP_FUNCS:
        if extract_func_body(b_cpp, fn) != extract_func_body(n_cpp, fn):
            raise RuntimeError(f"红线违背：冻结函数 `{fn}` 发生改动")

    fn_body = extract_func_body(n_cpp, "RawSmallGather(")
    if not fn_body:
        raise RuntimeError("未找到替换后的 RawSmallGather")
    if "TPipe" in fn_body:
        raise RuntimeError("红线违背：RawSmallGather 严禁出现 TPipe")
    if "PIPE_MTE2, PIPE_MTE3" in fn_body or "PIPE_MTE3, PIPE_MTE2" in fn_body:
        raise RuntimeError("红线违背：检测到 RE-10 MTE2<->MTE3 直连")
    if "set_flag(PIPE_V, PIPE_S, EVENT_ID0);" not in fn_body:
        raise RuntimeError("安全缺口：覆写 index 前缺少 PIPE_V -> PIPE_S 同步")
    if "unit <= 64U" not in fn_body or "totalSegs >= 16U" not in fn_body:
        raise RuntimeError("安全缺口：缺少防 G11A 大标量退化门控")
    if re.search(r"static_cast<float>\(\s*(?:i|at|scWords|rowWords)\s*\)", fn_body):
        raise RuntimeError("红线违背：检测到 CE-5 无符号直转 float")
    print("[AUDIT K4A] 零 TPipe | 零 RE-10 | 零 CE-5 | V->S 同步完整 | Grid/Host/.h 0 diff: PASS")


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
    ap.add_argument("--enable-vec-compact", action="store_true", help="启用路径 B（3 KB 临时 UB 向量 floor 长尾）")
    ap.add_argument("--work-dir", default="")
    ap.add_argument("--out-zip", default="")
    ap.add_argument("--skip-gates", action="store_true")
    args = ap.parse_args()

    variant = "k4b_vec" if args.enable_vec_compact else "k4a_seed"
    tag = f"{variant.upper()}_V730_KEY4_COMPACT"
    repo_root = Path(args.repo_root).resolve()
    work_dir = (repo_root / (args.work_dir or f"2323/validation_v722_gemini/{variant}_build")).resolve()
    out_zip = repo_root / (args.out_zip or f"2323/validation_v722_gemini/{variant}_build/ConfusionTransposeD_2323_{tag}.zip")

    for banned in ("2323/code", "2326", "2327"):
        bp = (repo_root / banned).resolve()
        if work_dir == bp or bp in work_dir.parents:
            raise RuntimeError(f"红线违背：工作目录禁止位于 {bp}")

    v730 = read_zip_checked(repo_root / args.v730_zip)
    b_cpp = v730[CPP_FILE].decode("utf-8")
    s, e = find_func_span(b_cpp, "void RawSmallGather(")
    if s < 0:
        raise RuntimeError("未在 V730 .cpp 中定位到 RawSmallGather 函数定义")

    new_cpp = b_cpp[:s] + build_raw_small_gather_src(args.enable_vec_compact) + b_cpp[e:]
    k4 = dict(v730)
    k4[CPP_FILE] = normalize_lf(new_cpp.encode("utf-8"))
    audit_k4(v730, k4)

    if work_dir.exists():
        shutil.rmtree(work_dir)
    for rel, raw in sorted(k4.items()):
        dest = work_dir / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(raw)

    patch_txt = "".join(difflib.unified_diff(
        b_cpp.splitlines(keepends=True),
        new_cpp.splitlines(keepends=True),
        fromfile="a/op_kernel/confusion_transpose_d.cpp",
        tofile="b/op_kernel/confusion_transpose_d.cpp",
    ))
    patch_path = work_dir / f"{tag}.patch"
    patch_path.write_text(patch_txt, encoding="utf-8", newline="\n")
    print(f"[PATCH SAVED] {patch_path}")

    if not args.skip_gates:
        run_gates(repo_root, work_dir / "code", tag)
    else:
        print("[WARN] 已跳过门禁回归（--skip-gates）")

    pack_zip(work_dir, out_zip)
    print("[HOLD] 严禁直接交 CANNJudge！请等 910B3 实机跑通精度 + 4 模式 mssanitizer + msprof 正收益后再排入队列。")


if __name__ == "__main__":
    main()
