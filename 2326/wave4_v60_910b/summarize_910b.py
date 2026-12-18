#!/usr/bin/env python3
import re
import sys
from pathlib import Path

res_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("results")
logs = sorted([p for p in res_dir.glob("*.log") if not p.name.endswith("_build.log") and not p.name.startswith("msprof_")])
if not logs:
    print("No result logs found.")
    sys.exit(0)

line_re = re.compile(r"^\s*([A-Za-z0-9_]+)\s+.*?(\d+\.\d+)\s*us.*?\b(PASS|FAIL)\b")
data = {}
cases_order = []

for lp in logs:
    vname = lp.stem
    txt = lp.read_text(errors="ignore")
    if txt.strip() in ("BUILD_FAILED", "LINK_FAILED"):
        data[vname] = {"__STATUS__": txt.strip()}
        continue
    vmap = {}
    for line in txt.splitlines():
        m = line_re.search(line)
        if m:
            cname, us, st = m.group(1), float(m.group(2)), m.group(3)
            vmap[cname] = (us, st)
            if cname not in cases_order:
                cases_order.append(cname)
    data[vname] = vmap

vnames = list(data.keys())
base = vnames[0]

header = f"{'Case':24s}" + "".join(f" | {v[:15]:>15s}" for v in vnames)
print(header)
print("-" * len(header))

totals = {v: 0.0 for v in vnames}
t15 = {v: 0.0 for v in vnames}
fails = {v: 0 for v in vnames}

for c in cases_order:
    row = f"{c:24s}"
    b_us = data[base].get(c, (None, None))[0] if "__STATUS__" not in data[base] else None
    for v in vnames:
        if "__STATUS__" in data[v]:
            row += f" | {data[v]['__STATUS__']:>15s}"
            continue
        if c not in data[v]:
            row += f" | {'-':>15s}"
            continue
        us, st = data[v][c]
        totals[v] += us
        if c.startswith(("T1_", "T2_", "T3_", "T4_", "T5_")):
            t15[v] += us
        if st != "PASS":
            fails[v] += 1
        mark = "" if st == "PASS" else "!"
        if v != base and b_us and b_us > 0:
            pct = (us - b_us) / b_us * 100.0
            cell = f"{us:6.2f}({pct:+4.0f}%){mark}"
        else:
            cell = f"{us:7.2f} us{mark}"
        row += f" | {cell:>15s}"
    print(row)

print("-" * len(header))
row_t15 = f"{'T1-T5 SUM (us)':24s}"
row_all = f"{'ALL CASES SUM (us)':24s}"
row_fl  = f"{'FAIL COUNT':24s}"
for v in vnames:
    if "__STATUS__" in data[v]:
        row_t15 += f" | {'ERR':>15s}"
        row_all += f" | {'ERR':>15s}"
        row_fl  += f" | {'ERR':>15s}"
    else:
        row_t15 += f" | {t15[v]:12.2f} us"
        row_all += f" | {totals[v]:12.2f} us"
        row_fl  += f" | {fails[v]:15d}"
print(row_t15)
print(row_all)
print(row_fl)
