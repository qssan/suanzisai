#!/usr/bin/env python3
"""K10B (V730 + Key 10 零 TPipe RawByteGather) 一键构建、红线终审与 38 文件打包脚本。

重要红线：K10B 含设备端 CastImpl + RawReorder 组合，必须先在 910B3 实机跑通
bench_k10_910b3.py（精度 + 4 模式 mssanitizer 零异常 + 正收益）后方可提交 CANNJudge！

用法：
  python3 2323/validation_v722_gemini/build_pack_k10b.py                 # 纯 K10B (scratch=1024)
  python3 2323/validation_v722_gemini/build_pack_k10b.py --with-k10a     # K10B + K10A (scratch=2048)
  python3 2323/validation_v722_gemini/build_pack_k10b.py --align32-cast  # 保守 32B 对齐 Cast 尾部模式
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
HOST_FILE = "code/op_host/confusion_transpose_d_tiling.cpp"
CPP_FILE = "code/op_kernel/confusion_transpose_d.cpp"
FROZEN_H = "code/op_kernel/confusion_transpose_d.h"
FORBIDDEN_SUFFIXES = (".orig", ".rej")

HOST_K10A_OLD = """\
    const bool useSeed = seed % 8 == 0 && seed <= 64;
    const uint64_t scratch = useSeed ? 0 : 3 * ((std::min<uint64_t>(total, 1024) * 4 + 31) / 32 * 32);
    if (buffers + scratch > available) return false;
    f.totalBytes = static_cast<uint32_t>(total); f.wordBytes = 1;
    f.tileWords = static_cast<uint32_t>(total); f.rank = p.axisCount;
    f.runBytes = static_cast<uint32_t>(p.runBytes); f.kind = useSeed ? 2 : 0;
    f.seedWords = useSeed ? static_cast<uint32_t>(seed) : 0;
    f.seedAxis = axis; f.seedGroup = group;"""

HOST_K10A_NEW = """\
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

RAWFLAT_END_OLD = """\
        RawReorderWord(out,in,index,word,active*word,total);RawWrite(y+first*word,out,1,active*word);
        // RawWrite waits MTE3->S, after its V->MTE3 dependency: no live LUT reads remain.
    }
}
#endif"""

DISPATCH_OLD = """\
    } else if constexpr (schMode == CTD_BYTE) {
        if constexpr (kPayloadBytes == 0 || kPayloadBytes == 1) {
            GET_TILING_DATA_WITH_STRUCT(CTDFlat, data, tiling);
            ByteGather(x, y, data);
        }"""

DISPATCH_NEW = """\
    } else if constexpr (schMode == CTD_BYTE) {
        if constexpr (kPayloadBytes == 0 || kPayloadBytes == 1) {
            GET_TILING_DATA_WITH_STRUCT(CTDFlat, data, tiling);
#if defined(CTD_SOFT_MOCK) || (defined(ASCENDC_CPU_DEBUG) && ASCENDC_CPU_DEBUG == 1)
            ByteGather(x, y, data);
#else
            RawByteGather(x, y, data);
#endif
        }"""


def build_raw_byte_gather_src(align32_cast: bool) -> str:
    cast_len = "Align32(total)" if align32_cast else "total"
    return f"""\
        RawReorderWord(out,in,index,word,active*word,total);RawWrite(y+first*word,out,1,active*word);
        // RawWrite waits MTE3->S, after its V->MTE3 dependency: no live LUT reads remain.
    }}
}}
__aicore__ inline void RawByteGather(GM_ADDR x, GM_ADDR y, const CTDFlat& p)
{{
    if (GetBlockIdx()) return;
    const uint32_t total = p.totalBytes;
    const uint32_t c1 = Align32(total);
    const uint32_t c2 = Align32(total * 2U);
    const uint32_t c4 = Align32(total * 4U);
    auto in       = (__ubuf__ uint8_t*)uint64_t(256U);
    auto out      = (__ubuf__ uint8_t*)uint64_t(256U + c1);
    auto widened  = (__ubuf__ half*)   uint64_t(256U + 2U * c1);
    auto gathered = (__ubuf__ half*)   uint64_t(256U + 2U * c1 + c2);
    auto index    = (__ubuf__ int32_t*)uint64_t(256U + 2U * c1 + 2U * c2);
    RawRead(in, x, total);
    if (p.kind == 2) {{
        if (p.seedWords == p.runBytes) {{
            for (uint32_t i = 0; i < p.seedWords; ++i) index[i] = static_cast<int32_t>(2U * i);
        }} else {{
            const uint32_t runs = p.seedWords / p.runBytes;
            uint8_t coord[16]{{}};
            uint32_t off = 0, at = 0;
            for (uint32_t r = 0; r < runs; ++r) {{
                for (uint32_t l = 0; l < p.runBytes; ++l) index[at++] = static_cast<int32_t>(2U * (off + l));
                if (r + 1U < runs) {{
                    for (uint32_t d = p.rank; d-- > 0;) {{
                        if (++coord[d] < p.extent[d]) {{ off += p.srcStride[d]; break; }}
                        off -= (p.extent[d] - 1U) * p.srcStride[d];
                        coord[d] = 0;
                    }}
                }}
            }}
        }}
        RawScalarReady();
        uint32_t entries = p.seedWords;
        if (p.seedAxis < p.rank) {{
            const uint32_t n = p.extent[p.seedAxis] / p.seedGroup;
            RawRepeat(index, entries, n, 2U * p.seedGroup * p.srcStride[p.seedAxis]);
            entries *= n;
        }}
        for (uint32_t d = p.seedAxis; d > 0; --d) {{
            RawRepeat(index, entries, p.extent[d - 1], 2U * p.srcStride[d - 1]);
            entries *= p.extent[d - 1];
        }}
    }} else {{
        const uint32_t maxScratch = (p.seedWords == 2048U) ? 2048U : 1024U;
        const uint32_t scratchWords = static_cast<uint32_t>(Minimum(total, maxScratch));
        const uint32_t scBytes = Align32(scratchWords * 4U);
        const uint32_t scBase = 256U + 2U * c1 + 2U * c2 + c4;
        auto pos = (__ubuf__ float*)  uint64_t(scBase);
        auto q   = (__ubuf__ float*)  uint64_t(scBase + scBytes);
        auto iq  = (__ubuf__ int32_t*)uint64_t(scBase + 2U * scBytes);
        const bool foldFirst = p.axisCount > 0 && p.inverse[0] == 1.0f;
        const int32_t step = foldFirst ? (2 + p.coefficient[0]) : 2;
        const uint32_t startAxis = foldFirst ? 1U : 0U;
        for (uint32_t start = 0; start < total; start += scratchWords) {{
            const uint32_t n = static_cast<uint32_t>(Minimum(scratchWords, total - start));
            if (start == 0U) {{
                for (uint32_t i = 0; i < 8U; ++i) {{
                    index[i] = static_cast<int32_t>(i) * step;
                    pos[i] = static_cast<float>(static_cast<int32_t>(i)) + 0.5f;
                }}
                RawScalarReady();
                for (uint32_t at = 8U; at < n; at *= 2U) {{
                    const int32_t more = static_cast<int32_t>(Minimum(at, n - at));
                    AddsImpl<int32_t>(index + at, index, static_cast<int32_t>(at) * step, more);
                    AddsImpl<float>(pos + at, pos, static_cast<float>(static_cast<int32_t>(at)), more);
                    pipe_barrier(PIPE_V);
                }}
            }} else {{
                AddsImpl<float>(pos, pos, static_cast<float>(static_cast<int32_t>(scratchWords)),
                                static_cast<int32_t>(n));
                pipe_barrier(PIPE_V);
                CastImpl<int32_t, float>(index + start, pos, RoundMode::CAST_FLOOR, n);
                pipe_barrier(PIPE_V);
                MulsImpl<int32_t>(index + start, index + start, step, static_cast<int32_t>(n));
                pipe_barrier(PIPE_V);
            }}
            for (uint32_t d = startAxis; d < p.axisCount; ++d) {{
                MulsImpl<float>(q, pos, p.inverse[d], static_cast<int32_t>(n));
                pipe_barrier(PIPE_V);
                CastImpl<int32_t, float>(iq, q, RoundMode::CAST_FLOOR, n);
                pipe_barrier(PIPE_V);
                MulsImpl<int32_t>(iq, iq, p.coefficient[d], static_cast<int32_t>(n));
                pipe_barrier(PIPE_V);
                AddImpl<int32_t>(index + start, index + start, iq, static_cast<int32_t>(n));
                pipe_barrier(PIPE_V);
            }}
        }}
    }}
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    CastImpl<half, uint8_t>(widened, in, RoundMode::CAST_NONE, {cast_len});
    pipe_barrier(PIPE_V);
    RawReorder<uint16_t>(reinterpret_cast<__ubuf__ uint8_t*>(gathered),
                         reinterpret_cast<__ubuf__ uint8_t*>(widened),
                         index, total * 2U, total * 2U);
    CastImpl<uint8_t, half>(out, gathered, RoundMode::CAST_NONE, {cast_len});
    RawWrite(y, out, 1U, total);
}}
#endif"""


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


def make_unified_patch(v730: dict[str, bytes], cand: dict[str, bytes], files: list[str]) -> str:
    chunks: list[str] = []
    for rel in files:
        sub = rel.removeprefix("code/")
        old_lines = v730[rel].decode("utf-8").splitlines(keepends=True)
        new_lines = cand[rel].decode("utf-8").splitlines(keepends=True)
        chunks.extend(difflib.unified_diff(old_lines, new_lines, fromfile=f"a/{sub}", tofile=f"b/{sub}"))
    return "".join(chunks)


def audit_k10b(v730: dict[str, bytes], k10b: dict[str, bytes], with_k10a: bool) -> None:
    expected = {CPP_FILE, HOST_FILE} if with_k10a else {CPP_FILE}
    changed = {k for k in v730 if v730[k] != k10b[k]}
    if changed != expected:
        raise RuntimeError(f"改动文件越界！期望 {sorted(expected)}，实际 {sorted(changed)}")
    if sha256_bytes(v730[FROZEN_H]) != sha256_bytes(k10b[FROZEN_H]):
        raise RuntimeError("红线违背：confusion_transpose_d.h 被修改")

    b_host, n_host = v730[HOST_FILE].decode("utf-8"), k10b[HOST_FILE].decode("utf-8")
    if extract_func_body(b_host, "SelectGridHost(") != extract_func_body(n_host, "SelectGridHost("):
        raise RuntimeError("红线违背：SelectGridHost 发生改动")

    b_cpp, n_cpp = v730[CPP_FILE].decode("utf-8"), k10b[CPP_FILE].decode("utf-8")
    for fn in ("SelectGrid(", "GridTranspose("):
        if extract_func_body(b_cpp, fn) != extract_func_body(n_cpp, fn):
            raise RuntimeError(f"红线违背：冻结函数 {fn} 发生改动")

    fn_body = extract_func_body(n_cpp, "RawByteGather(")
    if not fn_body:
        raise RuntimeError("未找到 RawByteGather 函数体")
    if "TPipe" in fn_body:
        raise RuntimeError("红线违背：RawByteGather 严禁出现 TPipe")
    if "PIPE_MTE2, PIPE_MTE3" in fn_body or "PIPE_MTE3, PIPE_MTE2" in fn_body:
        raise RuntimeError("红线违背：RawByteGather 出现 RE-10 MTE2<->MTE3 直连")
    if re.search(r"static_cast<float>\(\s*(?:i|at|scratchWords|total)\s*\)", fn_body):
        raise RuntimeError("红线违背：检测到 CE-5 无符号直转 float（必须先转 int32_t）")
    if "RawWrite(y, out, 1U, total)" not in fn_body:
        raise RuntimeError("RawByteGather 必须以单段 RawWrite(y, out, 1U, total) 写出")

    print("[AUDIT K10B] 零 TPipe | 零 RE-10 | 零 CE-5 | Grid 0 diff: PASS")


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
    ap.add_argument("--with-k10a", action="store_true", help="同时合入 K10A 的 2048 窗口标记")
    ap.add_argument("--align32-cast", action="store_true", help="将 CastImpl 元素数向上对齐 Align32(total)")
    ap.add_argument("--work-dir", default="")
    ap.add_argument("--out-zip", default="")
    ap.add_argument("--skip-gates", action="store_true")
    args = ap.parse_args()

    variant = "k10ab" if args.with_k10a else "k10b"
    if args.align32_cast:
        variant += "_align32"
    tag = f"{variant.upper()}_V730_RAW_BYTE_GATHER"

    repo_root = Path(args.repo_root).resolve()
    work_dir = (repo_root / (args.work_dir or f"2323/validation_v722_gemini/{variant}_build")).resolve()
    out_zip = repo_root / (args.out_zip or f"2323/validation_v722_gemini/{variant}_build/ConfusionTransposeD_2323_{tag}.zip")

    for banned in ("2323/code", "2326", "2327"):
        bp = (repo_root / banned).resolve()
        if work_dir == bp or bp in work_dir.parents:
            raise RuntimeError(f"红线违背：工作目录禁止位于 {bp}")

    v730 = read_zip_checked(repo_root / args.v730_zip)
    k10b = dict(v730)
    patched_files = [CPP_FILE]

    if args.with_k10a:
        k10b[HOST_FILE] = normalize_lf(
            replace_unique(v730[HOST_FILE].decode("utf-8"), HOST_K10A_OLD, HOST_K10A_NEW, "BytePlan").encode("utf-8")
        )
        patched_files.insert(0, HOST_FILE)

    cpp_txt = v730[CPP_FILE].decode("utf-8")
    cpp_txt = replace_unique(cpp_txt, RAWFLAT_END_OLD, build_raw_byte_gather_src(args.align32_cast), "RawFlatEnd")
    cpp_txt = replace_unique(cpp_txt, DISPATCH_OLD, DISPATCH_NEW, "CTD_BYTE dispatch")
    k10b[CPP_FILE] = normalize_lf(cpp_txt.encode("utf-8"))

    audit_k10b(v730, k10b, args.with_k10a)

    if work_dir.exists():
        shutil.rmtree(work_dir)
    for rel, raw in sorted(k10b.items()):
        dest = work_dir / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(raw)

    patch_path = work_dir / f"{tag}.patch"
    patch_path.write_text(make_unified_patch(v730, k10b, patched_files), encoding="utf-8", newline="\n")
    print(f"[PATCH SAVED] {patch_path}")

    if not args.skip_gates:
        run_gates(repo_root, work_dir / "code", tag)
    else:
        print("[WARN] 已跳过门禁回归（--skip-gates）")

    pack_zip(work_dir, out_zip)
    print("[HOLD] 严禁直接交 CANNJudge！请等 910B3 实机跑通 bench_k10_910b3.py（精度+4模式sanitizer+正收益）后再上线。")


if __name__ == "__main__":
    main()
