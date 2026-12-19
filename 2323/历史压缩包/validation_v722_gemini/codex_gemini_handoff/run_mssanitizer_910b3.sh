#!/usr/bin/env bash
# Ready-to-run 2-minute 910B3 mssanitizer & profiler readout script for Codex
# Assumes existing compiled binaries in /workspace/ctd_2323_re.C9wVTD6q/run.Z7T0Ra
set -euo pipefail
source /usr/local/Ascend/cann-9.1.0/set_env.sh
export PATH=/usr/local/python3.12.13/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/python3.12.13/lib:${LD_LIBRARY_PATH:-}

ROOT="/workspace/ctd_2323_re.C9wVTD6q/run.Z7T0Ra"
cd "$ROOT"

echo "=== 1. Check already-collected tim1 msprof CSVs (H2 / M1 / N1) ==="
for v in H2 M1 N1; do
  echo "--- $v tim1 ---"
  find "$v/tim1" -name "op_summary*.csv" -exec head -n 5 {} + 2>/dev/null || true
done

echo "=== 2. Run mssanitizer (memcheck + synccheck + racecheck) on targeted edge probes ==="
for tool in memcheck synccheck racecheck; do
  for v in H2 M1 N1 N2; do
    echo "--- mssanitizer --tool=$tool on $v ---"
    mssanitizer --tool="$tool" --log-level=warn --log-file="${v}_${tool}.log"       python3 -Bu run.py q1 "$v" || echo "CAUGHT FAILURE: $v $tool (see ${v}_${tool}.log)"
  done
done

echo "=== 3. If G2_repro_edge_cases.json is uploaded to $ROOT, run rank17..25 & M1b probes under mssanitizer ==="
