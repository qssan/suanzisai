#!/usr/bin/env python3
"""Ascend 910B3 实机 CTD_GRID RE 最小复现与 ACL 错误码抓取脚本（对照 BISECT_A1 vs V728_A1_160KB_NO_5HD）。

功能：
  1. 优先构造精准命中 I-1 / I-2 / I-3 / I-5 数学边界不等式的用例，随后覆盖 H1–H6 全量边界矩阵集；
  2. 逐用例分别在 BISECT_A1（PASS 基线）与 V728（RE 对照）下实机执行，自动抓取 stdout/stderr/plog 中的 ACL 错误码；
  3. 命中首个“A1 PASS 且 V728 RE/FAIL”用例后，自动触发 4 模式 mssanitizer 定位源码行号并落盘最小复现 JSON。

示例：
  python3 repro_grid_v728_910b3.py \
      --runner ./build_runner/run_ctd_910b3 \
      --opp-a1 /tmp/opp_bisect_a1 \
      --opp-v728 /tmp/opp_v728 \
      --filter I3 --stop-on-first
"""
import argparse
import json
import os
import re
import subprocess
from pathlib import Path

ACL_ERR_RE = re.compile(
    r"(EZ\d{4}|EL\d{4}|EH\d{4}|507\d{3}|361\d{3}|107\d{3}|AICORE ERROR|exception_info|pc_start|current_pc)",
    re.IGNORECASE,
)


def build_targeted_inequality_cases() -> list[dict]:
    """精准对应 BISECT_A1 vs V728 六行差异的 I-3 / I-2 / I-5 / I-1 数学边界用例（优先排在队列最前）。"""
    cases: list[dict] = []

    def add(name: str, shape: list[int], perm: list[int], dtype: str, y_bias: int, tag: str, tf: bool = True):
        cases.append({
            "name": name, "shape": shape, "perm": perm, "tf": tf,
            "dtype": dtype, "yBias": y_bias, "hypothesis": tag,
        })

    # === I-3 (P0): A1 width<=128 仅跑 q=0；V728 width=256 > maxTableRows，第 2 轮 base=q*run 非 32B 对齐 ===
    for name, shape, perm, dt in (
        ("i3_run6_14x48x16x256x3",        [14, 48, 16, 256, 3], [0, 3, 2, 1, 4], "float16"),
        ("i3_run12_14x48x8x256x3",        [14, 48, 8, 256, 3],  [0, 3, 2, 1, 4], "float32"),
        ("i3_run20_14x24x16x256x5",       [14, 24, 16, 256, 5], [0, 3, 2, 1, 4], "float32"),
        ("i3_run28_14x24x16x256x7",       [14, 24, 16, 256, 7], [0, 3, 2, 1, 4], "float32"),
        ("i3_run6_tail_14x48x16x177x3",   [14, 48, 16, 177, 3], [0, 3, 2, 1, 4], "float16"),
        ("i3_run12_tail_14x48x8x177x3",   [14, 48, 8, 177, 3],  [0, 3, 2, 1, 4], "float32"),
        ("i3_run20_tail_14x24x16x211x5",  [14, 24, 16, 211, 5], [0, 3, 2, 1, 4], "float32"),
        ("i3_run28_tail_14x24x16x153x7",  [14, 24, 16, 153, 7], [0, 3, 2, 1, 4], "float32"),
    ):
        for bias in (0, 32):
            add(f"{name}_o{bias}", shape, perm, dt, bias, "I3_unaligned_srcbase")

    # === I-2 (P0): extentLast > 1024 使 A1 slots=2 (budget<=128KB)，V728 强提至 160KB ===
    for name, shape, dt in (
        ("i2_512x2048_fp32",   [512, 2048],  "float32"),
        ("i2_512x2048_int64",  [512, 2048],  "int64"),
        ("i2_256x2048_int64",  [256, 2048],  "int64"),
        ("i2_1024x2048_fp16",  [1024, 2048], "float16"),
        ("i2_512x1536_int64",  [512, 1536],  "int64"),
    ):
        for bias in (0, 32):
            add(f"{name}_o{bias}", shape, [1, 0], dt, bias, "I2_ub128_to_160")

    # === I-5 (P0): 16KB~48KB 区间 A1 budget 随 desired 收缩，V728 固定 160KB 新拉入 CTD_GRID ===
    for name, shape, dt in (
        ("i5_64x64_fp32",   [64, 64],   "float32"),
        ("i5_64x128_fp16",  [64, 128],  "float16"),
        ("i5_128x64_fp32",  [128, 64],  "float32"),
        ("i5_64x64_int64",  [64, 64],   "int64"),
        ("i5_96x128_fp32",  [96, 128],  "float32"),
    ):
        for bias in (0, 32):
            add(f"{name}_o{bias}", shape, [1, 0], dt, bias, "I5_new_grid_entry")

    # === I-1 (P2): waves==1 && pack>=2 -> A1 给 depth=1，V728 给 depth=2 ===
    for name, shape, perm, dt in (
        ("i1_fp32_24x16x128",  [24, 16, 128], [2, 1, 0], "float32"),
        ("i1_fp16_48x16x128",  [48, 16, 128], [2, 1, 0], "float16"),
        ("i1_int8_96x16x128",  [96, 16, 128], [2, 1, 0], "int8"),
        ("i1_i64_24x8x128",    [24, 8, 128],  [2, 1, 0], "int64"),
        ("i1_fp32_24x16x256",  [24, 16, 256], [2, 1, 0], "float32"),
        ("i1_fp16_48x16x256",  [48, 16, 256], [2, 1, 0], "float16"),
    ):
        for bias in (0, 32):
            add(f"{name}_o{bias}", shape, perm, dt, bias, "I1_multitile_depth2")

    return cases


def build_grid_stress_cases() -> list[dict]:
    cases: list[dict] = build_targeted_inequality_cases()

    def add(name: str, shape: list[int], perm: list[int], dtype: str, y_bias: int, tag: str, tf: bool = True):
        cases.append({
            "name": name, "shape": shape, "perm": perm, "tf": tf,
            "dtype": dtype, "yBias": y_bias, "hypothesis": tag,
        })

    for rows in (160, 192, 224, 256, 257, 300, 384, 512, 513):
        for cols in (64, 128, 256, 512):
            for dt in ("int8", "float16", "float32", "int64"):
                for bias in (0, 32):
                    add(f"h1_r{rows}_c{cols}_{dt}_o{bias}", [rows, cols], [1, 0], dt, bias, "H1_width256")

    for shape, perm in (
        ([512, 512], [1, 0]),
        ([512, 1024], [1, 0]),
        ([1024, 512], [1, 0]),
        ([1024, 1024], [1, 0]),
        ([2, 512, 512], [0, 2, 1]),
        ([4, 256, 256], [0, 2, 1]),
        ([3, 384, 256], [0, 2, 1]),
        ([8, 256, 128], [0, 2, 1]),
    ):
        for dt in ("int8", "float16", "float32", "int64"):
            for bias in (0, 32, 480):
                s_tag = "x".join(map(str, shape))
                add(f"h2_{s_tag}_{dt}_o{bias}", shape, perm, dt, bias, "H2_ub160_depth2")

    for shape, perm in (
        ([257, 128], [1, 0]),
        ([259, 256], [1, 0]),
        ([333, 512], [1, 0]),
        ([515, 256], [1, 0]),
        ([192, 4096], [1, 0]),
        ([16, 257, 64], [0, 2, 1]),
        ([4, 16, 257, 32], [0, 1, 3, 2]),
        ([2, 32, 129, 64], [0, 2, 1, 3]),
        ([3, 17, 256, 32], [0, 2, 1, 3]),
    ):
        for dt in ("int8", "float16", "float32", "int64"):
            for bias in (0, 32):
                s_tag = "x".join(map(str, shape))
                add(f"h34_{s_tag}_{dt}_o{bias}", shape, perm, dt, bias, "H34_tail_nd")

    for bias in (16, 32, 64, 96, 128, 256, 448, 480):
        for shape in ([256, 256], [512, 256], [3, 256, 256], [7, 128, 128]):
            perm = [1, 0] if len(shape) == 2 else [0, 2, 1]
            s_tag = "x".join(map(str, shape))
            for dt in ("float16", "float32", "int64"):
                add(f"h5_{s_tag}_{dt}_o{bias}", shape, perm, dt, bias, "H5_shift_bias")

    for shape, dt in (
        ([4096, 4096], "float32"),
        ([8192, 4096], "float32"),
        ([8192, 8192], "float32"),
        ([4096, 4096], "int64"),
    ):
        for bias in (0, 32):
            s_tag = "x".join(map(str, shape))
            add(f"h6_large_{s_tag}_{dt}_o{bias}", shape, [1, 0], dt, bias, "H6_large_mem")

    return cases


def run_one(runner: Path, opp: Path, case_json: Path, log_dir: Path) -> tuple[bool, int, list[str], str]:
    log_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["ASCEND_CUSTOM_OPP_PATH"] = str(opp)
    env["ASCEND_SLOG_PRINT_TO_STDOUT"] = "1"
    env["ASCEND_GLOBAL_LOG_LEVEL"] = "3"
    env["ASCEND_PROCESS_LOG_PATH"] = str(log_dir)
    lib_dir = opp / "op_api" / "lib"
    if lib_dir.is_dir():
        env["LD_LIBRARY_PATH"] = f"{lib_dir}:{env.get('LD_LIBRARY_PATH', '')}"

    res = subprocess.run(
        [str(runner), "--mode", "verify", "--cases", str(case_json)],
        env=env, capture_output=True, text=True, timeout=120,
    )
    combined = res.stdout + "\n" + res.stderr
    for plog in sorted(log_dir.rglob("*.log")):
        try:
            combined += "\n" + plog.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            pass
    hits = sorted({m.group(0) for m in ACL_ERR_RE.finditer(combined)})
    ok = (res.returncode == 0) and ("MISMATCH" not in combined.upper()) and ("AICORE ERROR" not in combined.upper())
    return ok, res.returncode, hits, combined[-3000:]


def run_sanitizer_on_repro(runner: Path, opp: Path, case_json: Path, out_dir: Path) -> None:
    env = os.environ.copy()
    env["ASCEND_CUSTOM_OPP_PATH"] = str(opp)
    lib_dir = opp / "op_api" / "lib"
    if lib_dir.is_dir():
        env["LD_LIBRARY_PATH"] = f"{lib_dir}:{env.get('LD_LIBRARY_PATH', '')}"
    for tool in ("memcheck", "synccheck", "racecheck", "initcheck"):
        res = subprocess.run(
            ["mssanitizer", "--tool", tool, "--", str(runner), "--mode", "verify", "--cases", str(case_json)],
            env=env, capture_output=True, text=True, timeout=180,
        )
        log_file = out_dir / f"repro_sanitizer_{tool}.log"
        log_file.write_text(res.stdout + "\n" + res.stderr, encoding="utf-8")
        print(f"[REPRO SANITIZER] {tool:9s} rc={res.returncode} -> {log_file}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runner", required=True)
    ap.add_argument("--opp-a1", required=True, help="BISECT_A1 (PASS 基线) OPP 路径")
    ap.add_argument("--opp-v728", required=True, help="V728_A1_160KB_NO_5HD (RE 版本) OPP 路径")
    ap.add_argument("--out-dir", default="/tmp/grid_repro_v728")
    ap.add_argument("--stop-on-first", action="store_true", help="命中首个 A1-PASS / V728-FAIL 立即停机并跑 sanitizer")
    ap.add_argument("--filter", default="", help="仅运行 hypothesis 或 name 包含该子串的用例，如 I3/I2/I5/I1/H1/H2")
    args = ap.parse_args()

    runner = Path(args.runner).resolve()
    opp_a1 = Path(args.opp_a1).resolve()
    opp_v728 = Path(args.opp_v728).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    cases = build_grid_stress_cases()
    if args.filter:
        cases = [c for c in cases if args.filter in c["name"] or args.filter in c["hypothesis"]]
    print(f"[INFO] 即将扫测 {len(cases)} 组 CTD_GRID 边界用例 (BISECT_A1 vs V728)")

    repros: list[dict] = []
    for idx, c in enumerate(cases, 1):
        cj = out_dir / "tmp_case.json"
        cj.write_text(json.dumps([c]), encoding="utf-8")
        ok_v, rc_v, hits_v, tail_v = run_one(runner, opp_v728, cj, out_dir / "plog_v728" / c["name"])
        if ok_v:
            continue

        ok_a, rc_a, hits_a, _ = run_one(runner, opp_a1, cj, out_dir / "plog_a1" / c["name"])
        rec = {
            "index": idx, "case": c,
            "v728_rc": rc_v, "v728_acl_hits": hits_v,
            "a1_pass": ok_a, "a1_rc": rc_a, "a1_acl_hits": hits_a,
        }
        repros.append(rec)
        print(f"[HIT #{len(repros)}] {c['name']} ({c['hypothesis']}) | V728 rc={rc_v} hits={hits_v} | A1_PASS={ok_a}")

        repro_dir = out_dir / f"hit_{len(repros)}_{c['name']}"
        repro_dir.mkdir(parents=True, exist_ok=True)
        min_json = repro_dir / "min_repro.json"
        min_json.write_text(json.dumps([c], indent=2), encoding="utf-8")
        (repro_dir / "v728_tail.log").write_text(tail_v, encoding="utf-8")
        run_sanitizer_on_repro(runner, opp_v728, min_json, repro_dir)

        if args.stop_on_first and ok_a:
            print("[STOP] 已捕获首个纯净 A1-PASS / V728-RE 最小复现用例，提前终止扫描。")
            break

    summary_path = out_dir / "repro_summary.json"
    summary_path.write_text(json.dumps({"total_tested": len(cases), "hits": repros}, indent=2), encoding="utf-8")
    print(f"[DONE] 扫描完成：共测试 {len(cases)} 例，捕获 {len(repros)} 例异常 -> {summary_path}")


if __name__ == "__main__":
    main()
