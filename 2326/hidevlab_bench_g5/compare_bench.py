#!/usr/bin/env python3
"""Compare baseline vs candidate bench_2326 CSVs (supports single CSV or paired fwd+rev average)."""
import csv
import math
import sys


def load_csv(path: str):
    rows = {}
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows[r["case"]] = {
                "med": float(r["median_us"]),
                "status": r["status"],
                "bf_diff": int(r["bf16_bit_diff"]),
            }
    return rows


def load_maybe_paired(spec: str):
    parts = spec.split("+")
    dicts = [load_csv(p) for p in parts]
    out = {}
    for k in dicts[0]:
        if all(k in d for d in dicts):
            out[k] = {
                "med": sum(d[k]["med"] for d in dicts) / len(dicts),
                "status": "PASS" if all(d[k]["status"] == "PASS" for d in dicts) else "FAIL",
                "bf_diff": max(d[k]["bf_diff"] for d in dicts),
            }
    return out


def main():
    if len(sys.argv) != 3:
        print("Usage: python3 compare_bench.py <base.csv|fwd+rev> <cand.csv|fwd+rev>")
        sys.exit(1)
    base = load_maybe_paired(sys.argv[1])
    cand = load_maybe_paired(sys.argv[2])
    common = [k for k in base if k in cand]
    if not common:
        print("No overlapping cases found.")
        sys.exit(1)

    print(f"{'CASE':24s} {'BASE_US':>9s} {'CAND_US':>9s} {'SPEEDUP':>9s} {'DELTA_%':>9s} {'STATUS':>10s}")
    ratios = []
    slow5 = []
    t15_b = t15_c = 0.0
    for k in common:
        b = base[k]["med"]
        c = cand[k]["med"]
        sp = b / c if c > 0 else 0.0
        pct = (b - c) / b * 100.0 if b > 0 else 0.0
        st = f"{base[k]['status']}/{cand[k]['status']}"
        ratios.append(sp)
        if pct < -5.0:
            slow5.append(f"{k}({pct:+.1f}%)")
        if k.startswith(("T1_", "T2_", "T3_", "T4_", "T5_")):
            t15_b += b
            t15_c += c
        print(f"{k:24s} {b:9.2f} {c:9.2f} {sp:8.3f}x {pct:+8.2f}% {st:>10s}")

    geo = math.exp(sum(math.log(r) for r in ratios if r > 0) / len(ratios))
    avg_ratio = sum(ratios) / len(ratios)
    print("-" * 74)
    print(f"Cases={len(common)} | GeoMean={geo:.4f}x | MeanRatio={avg_ratio:.4f}x | >5% Slow={len(slow5)}")
    if t15_b > 0:
        print(f"T1-T5 Sum: {t15_b:.2f}us -> {t15_c:.2f}us ({(t15_b - t15_c)/t15_b*100:+.2f}%)")
    if slow5:
        print("Slow(>5%): " + ", ".join(slow5))
    print(f"Est. score factor (base=52.21): {52.21 * avg_ratio:.2f} (delta {52.21 * (avg_ratio - 1.0):+.2f} pts)")


if __name__ == "__main__":
    main()
