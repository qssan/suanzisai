#!/usr/bin/env python3
"""Ascend 910B3 实机 Key 10 (V730 vs K10A vs K10B) 逐位精度 + mssanitizer + 正反双轮 msprof A/B 压测脚本。

示例：
  python3 bench_k10_910b3.py \
      --runner ./build_runner/run_ctd_910b3 \
      --opp V730=/tmp/opp_v730 \
      --opp K10A=/tmp/opp_k10a \
      --opp K10B=/tmp/opp_k10b \
      --out-dir /tmp/k10_ab_report
"""
import argparse
import csv
import json
import math
import os
import statistics
import subprocess
from pathlib import Path

K10_CASES = [
    {"name": "perm_7x20x64_dt4_off0",    "shape": [7, 20, 64],     "perm": [0, 2, 1],    "tf": True,  "dtype": "int8",  "yBias": 0,  "note": "Top20 #1 (8960B, kind=0)"},
    {"name": "perm_7x20x64_dt4_off32",   "shape": [7, 20, 64],     "perm": [0, 2, 1],    "tf": True,  "dtype": "int8",  "yBias": 32, "note": "Top20 #1 off32"},
    {"name": "nhwc_c80_p3_dt4_off0",     "shape": [1, 77, 80],     "perm": [0, 2, 1],    "tf": True,  "dtype": "int8",  "yBias": 0,  "note": "Top20 (6160B)"},
    {"name": "nhwc_c80_p3_dt4_off32",    "shape": [1, 77, 80],     "perm": [0, 2, 1],    "tf": True,  "dtype": "int8",  "yBias": 32, "note": "Top20 off32"},
    {"name": "nhwc_c100_p3_dt4_off0",    "shape": [1, 77, 100],    "perm": [0, 2, 1],    "tf": True,  "dtype": "int8",  "yBias": 0,  "note": "Top20 (7700B)"},
    {"name": "nhwc_c48_p3_dt4_off0",     "shape": [1, 77, 48],     "perm": [0, 2, 1],    "tf": True,  "dtype": "int8",  "yBias": 0,  "note": "Top20 (3696B)"},
    {"name": "descriptor_17x241_dt4_o0", "shape": [17, 241],       "perm": [1, 0],       "tf": True,  "dtype": "int8",  "yBias": 0,  "note": "4097B 素数非256B对齐尾部"},
    {"name": "descriptor_17x241_dt4_o32","shape": [17, 241],       "perm": [1, 0],       "tf": True,  "dtype": "uint8", "yBias": 32, "note": "4097B uint8 无符号验证"},
    {"name": "descriptor_33x127_dt4_o0", "shape": [33, 127],       "perm": [1, 0],       "tf": True,  "dtype": "int8",  "yBias": 0,  "note": "4191B 奇数非256B对齐"},
    {"name": "descriptor_5x819_dt4_o0",  "shape": [5, 819],        "perm": [1, 0],       "tf": True,  "dtype": "int8",  "yBias": 0,  "note": "4095B 边界"},
    {"name": "descriptor_5x820_dt4_o0",  "shape": [5, 820],        "perm": [1, 0],       "tf": True,  "dtype": "int8",  "yBias": 0,  "note": "4100B"},
    {"name": "mat_33x63_dt4_o0",         "shape": [33, 63],        "perm": [1, 0],       "tf": True,  "dtype": "int8",  "yBias": 0,  "note": "2079B 跨2048阈值+31B尾"},
    {"name": "mat_13x65_dt4_o0",         "shape": [13, 65],        "perm": [1, 0],       "tf": True,  "dtype": "int8",  "yBias": 0,  "note": "845B <1024 小奇数"},
    {"name": "edge_odd_run3_17x23x3",    "shape": [17, 23, 3],     "perm": [1, 0, 2],    "tf": True,  "dtype": "int8",  "yBias": 0,  "note": "runBytes=3 奇数run"},
    {"name": "edge_seed_kind2_8x256",    "shape": [8, 256],        "perm": [1, 0],       "tf": True,  "dtype": "int8",  "yBias": 0,  "note": "kind=2 整数seed路径"},
    {"name": "edge_15103_big_scratch",   "shape": [107, 141],      "perm": [1, 0],       "tf": True,  "dtype": "int8",  "yBias": 0,  "note": "15087B 临界172KB回落边界"},
    {"name": "edge_16383_odd_max",       "shape": [127, 129],      "perm": [1, 0],       "tf": True,  "dtype": "uint8", "yBias": 0,  "note": "16383B 最大奇数非对齐"},
    {"name": "edge_16384_exact_max",     "shape": [16, 1024],      "perm": [1, 0],       "tf": True,  "dtype": "int8",  "yBias": 32, "note": "16384B BytePlan上限"},
]

SANITIZER_TOOLS = ("memcheck", "synccheck", "racecheck", "initcheck")
SANITIZER_SUBSET = ("descriptor_17x241_dt4_o0", "mat_33x63_dt4_o0", "edge_seed_kind2_8x256", "edge_16383_odd_max")


def make_env(opp_path: Path) -> dict[str, str]:
    env = os.environ.copy()
    env["ASCEND_CUSTOM_OPP_PATH"] = str(opp_path)
    lib_dir = opp_path / "op_api" / "lib"
    if lib_dir.is_dir():
        env["LD_LIBRARY_PATH"] = f"{lib_dir}:{env.get('LD_LIBRARY_PATH', '')}"
    return env


def run_correctness(runner: Path, opp_path: Path, cases_json: Path, label: str) -> dict:
    cmd = [str(runner), "--mode", "verify", "--cases", str(cases_json)]
    res = subprocess.run(cmd, env=make_env(opp_path), capture_output=True, text=True)
    ok = (res.returncode == 0) and ("MISMATCH" not in res.stdout.upper())
    print(f"[VERIFY] {label}: {'PASS' if ok else 'FAIL'} (rc={res.returncode})")
    if not ok:
        print(res.stdout[-1200:])
        print(res.stderr[-1200:])
    return {"pass": ok, "rc": res.returncode, "tail": (res.stdout + "\n" + res.stderr)[-800:]}


def run_sanitizer(runner: Path, opp_path: Path, subset_json: Path, label: str, max_retries: int = 3) -> dict:
    report = {}
    env = make_env(opp_path)
    for tool in SANITIZER_TOOLS:
        passed = False
        retries = 0
        last_out = ""
        for _ in range(1, max_retries + 1):
            cmd = [
                "mssanitizer", "--tool", tool, "--",
                str(runner), "--mode", "verify", "--cases", str(subset_json),
            ]
            res = subprocess.run(cmd, env=env, capture_output=True, text=True)
            out = res.stdout + "\n" + res.stderr
            last_out = out[-800:]
            has_err = ("ERROR Summary: 0" not in out) and ("ERROR" in out or res.returncode != 0)
            if res.returncode != 0 and ("allocate" in out.lower() or "device busy" in out.lower()):
                retries += 1
                continue
            passed = not has_err
            break
        report[tool] = {"pass": passed, "retries": retries, "tail": last_out}
        print(f"[SANITIZER] {label} | {tool:9s}: {'PASS' if passed else 'FAIL'} (retries={retries})")
    return report


def parse_msprof_task_durations(prof_dir: Path) -> list[float]:
    csvs = sorted(prof_dir.rglob("op_summary_*.csv"))
    if not csvs:
        raise FileNotFoundError(f"未在 {prof_dir} 找到 op_summary_*.csv")
    durations: list[float] = []
    with csvs[-1].open("r", encoding="utf-8", errors="ignore") as f:
        reader = csv.DictReader(f)
        for row in reader:
            op_name = (row.get("Op Name") or row.get("OP Name") or "").lower()
            if "confusiontranspose" not in op_name and "confusion_transpose" not in op_name:
                continue
            val = row.get("Task Duration(us)") or row.get("Task Duration (us)")
            if val:
                durations.append(float(val))
    return durations


def run_msprof_pass(runner: Path, opp_path: Path, cases: list[dict], out_dir: Path,
                    label: str, warmup: int, samples: int) -> dict[str, list[float]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    env = make_env(opp_path)
    iters = warmup + samples
    per_case: dict[str, list[float]] = {}
    for c in cases:
        cj = out_dir / f"{c['name']}.json"
        cj.write_text(json.dumps([c]), encoding="utf-8")
        pdir = out_dir / f"prof_{c['name']}"
        cmd = [
            "msprof", f"--output={pdir}", "--application",
            f"{runner} --mode bench --cases {cj} --iters {iters}",
        ]
        subprocess.run(cmd, env=env, check=True, capture_output=True)
        durs = parse_msprof_task_durations(pdir)
        if len(durs) < iters:
            raise RuntimeError(f"[{label}:{c['name']}] 采样数不足: {len(durs)} < {iters}")
        per_case[c["name"]] = durs[warmup:warmup + samples]
    return per_case


def audit_key_sizes(opp_path: Path) -> dict[str, int]:
    sizes: dict[str, int] = {}
    for obj in sorted(opp_path.rglob("*.o")):
        res = subprocess.run(["llvm-nm", "--print-size", "--size-sort", str(obj)],
                             capture_output=True, text=True)
        if res.returncode != 0:
            continue
        for line in res.stdout.splitlines():
            if "confusion_transpose_d" in line and ("T" in line.split() or "t" in line.split()):
                parts = line.split()
                if len(parts) >= 4:
                    sizes[f"{obj.name}:{parts[3][:48]}"] = int(parts[1], 16)
    return sizes


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runner", required=True, help="910B3 aclnn 执行器二进制路径")
    ap.add_argument("--opp", action="append", required=True, help="格式: TAG=/path/to/custom_opp（至少含 V730）")
    ap.add_argument("--out-dir", default="/tmp/k10_910b3_ab")
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--samples", type=int, default=20)
    ap.add_argument("--skip-sanitizer", action="store_true")
    ap.add_argument("--skip-msprof", action="store_true")
    args = ap.parse_args()

    runner = Path(args.runner).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    opps: dict[str, Path] = {}
    for item in args.opp:
        tag, path_s = item.split("=", 1)
        opps[tag] = Path(path_s).resolve()
    tags = list(opps.keys())
    base_tag = "V730" if "V730" in opps else tags[0]

    all_json = out_dir / "k10_all_cases.json"
    all_json.write_text(json.dumps(K10_CASES, indent=2), encoding="utf-8")
    sub_json = out_dir / "k10_sanitizer_cases.json"
    sub_json.write_text(
        json.dumps([c for c in K10_CASES if c["name"] in SANITIZER_SUBSET], indent=2),
        encoding="utf-8",
    )

    summary = {"tags": tags, "base": base_tag, "verify": {}, "sanitizer": {}, "sizes": {}, "timing": {}}

    for tag, opp in opps.items():
        summary["verify"][tag] = run_correctness(runner, opp, all_json, tag)
        summary["sizes"][tag] = audit_key_sizes(opp)

    if not args.skip_sanitizer:
        for tag, opp in opps.items():
            summary["sanitizer"][tag] = run_sanitizer(runner, opp, sub_json, tag)

    if not args.skip_msprof:
        pooled: dict[str, dict[str, list[float]]] = {t: {c["name"]: [] for c in K10_CASES} for t in tags}
        for rnd_name, order in (("forward", tags), ("reverse", list(reversed(tags)))):
            for tag in order:
                if not summary["verify"][tag]["pass"]:
                    print(f"[SKIP] {tag} 精度未通过，跳过 msprof")
                    continue
                res = run_msprof_pass(
                    runner, opps[tag], K10_CASES, out_dir / rnd_name / tag,
                    f"{rnd_name}:{tag}", args.warmup, args.samples,
                )
                for cname, vals in res.items():
                    pooled[tag][cname].extend(vals)

        print("\n=== Key 10 910B3 正反双轮合并中位数 (µs) ===")
        header = f"{'Case':28s} " + " ".join(f"{t:>10s}" for t in tags) + "  BestSpeedup"
        print(header)
        ratios: dict[str, list[float]] = {t: [] for t in tags}
        for c in K10_CASES:
            cname = c["name"]
            meds = {t: (statistics.median(pooled[t][cname]) if pooled[t][cname] else float("nan")) for t in tags}
            base_m = meds[base_tag]
            best_sp = max((base_m / meds[t] for t in tags if meds[t] > 0), default=1.0)
            row_s = f"{cname:28s} " + " ".join(f"{meds[t]:10.2f}" for t in tags) + f"  {best_sp:8.3f}x"
            print(row_s)
            summary["timing"][cname] = meds
            for t in tags:
                if base_m > 0 and meds[t] > 0:
                    ratios[t].append(base_m / meds[t])

        print("\n=== 几何平均加速比（相对", base_tag, "）===")
        for t in tags:
            gm = math.exp(sum(math.log(r) for r in ratios[t]) / len(ratios[t])) if ratios[t] else 0.0
            print(f"  {t:12s}: {gm:.4f}x")
            summary.setdefault("geomean", {})[t] = gm

    report_path = out_dir / "k10_910b3_summary.json"
    report_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[DONE] 汇总报告已写入: {report_path}")


if __name__ == "__main__":
    main()
