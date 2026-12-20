import base64, io, os, subprocess, sys, tarfile, tempfile, time
from pathlib import Path

OUT_DIR = Path(r'c:\Users\LENOVO\Desktop\算子赛\xray_910b3\wave5_20261220_results')
OUT_DIR.mkdir(parents=True, exist_ok=True)
LOG_FILE = OUT_DIR / 'remote_live.log'

JUMP = 'jt_F57613ABFBDD00145E4D5571:24DF5CE8748D0F804D7F82AC226F8E5B001912027C81926F89B1F54A06D37F23926A08FE52F8915CBEE5B98B6EE87166DC@113.47.8.48:2234'

REMOTE_SCRIPT = r'''#!/usr/bin/env bash
set -u
export PYTHONUTF8=1

for home in "${ASCEND_HOME_PATH:-}" /usr/local/Ascend/cann-9.1.0 /usr/local/Ascend/ascend-toolkit/latest /home/judge/Ascend/cann-9.1.0; do
  [[ -n "$home" && -d "$home/include" ]] || continue
  export ASCEND_HOME_PATH="$home"
  for envfile in "$home/set_env.sh" "$home/../set_env.sh" "$home/bin/setenv.bash"; do
    if [[ -f "$envfile" ]]; then source "$envfile"; break; fi
  done
  break
done
export PATH="$ASCEND_HOME_PATH/aarch64-linux/bin:$PATH"
echo "=== ENV READY: ASCEND_HOME_PATH=${ASCEND_HOME_PATH:-NONE} $(date '+%F %T') ==="

emit_tar() {
  local tag="$1"
  local tgz="$2"
  if [[ -f "$tgz" ]]; then
    echo "<<<TAR_BEGIN:$tag>>>"
    base64 "$tgz"
    echo "<<<TAR_END:$tag>>>"
  fi
}

# ============================================================
# PART 1: 2326 (LayerNormV3) — G3B vs G5B paired + mssanitizer
# ============================================================
echo "================ [PART 1] 2326 G3B vs G5B $(date '+%T') ================"
mkdir -p /root/wave5_run/bench2326
unzip -qo /root/wave5_run/2326_HIDEVLAB_BENCH_20261220.zip -d /root/wave5_run/bench2326
B2326=/root/wave5_run/bench2326/hidevlab_bench_2326
cd "$B2326"
chmod +x run_bench.sh
echo "--- Running 2326 G3B paired ---"
bash run_bench.sh /root/wave5_run/2326_G3B_WIDE64_MEDBF16_SPLITFP32_CLEAN38.zip g3b 0 '' --paired 2>&1 | tee g3b_run.log || true
echo "--- Running 2326 G5B paired ---"
bash run_bench.sh /root/wave5_run/2326_G5B_BATCHES_EARLY_PREFETCH_MIXEDBF16_CLEAN38.zip g5b 0 '' --paired 2>&1 | tee g5b_run.log || true
echo "--- Comparing G3B vs G5B ---"
python3 compare_bench.py results_g3b_fwd.csv+results_g3b_rev.csv results_g5b_fwd.csv+results_g5b_rev.csv 2>&1 | tee compare_g3b_vs_g5b.txt || true

echo "--- Running mssanitizer (memcheck + racecheck) on 2326 G5B ---"
G5B_OPP="$B2326/work_g5b/code/build/packages/vendors/layer_norm_v3_custom"
G5B_BIN="$B2326/work_g5b/bench_build/bench_2326"
if [[ -x "$G5B_BIN" ]]; then
  export ASCEND_CUSTOM_OPP_PATH="$G5B_OPP:${ASCEND_CUSTOM_OPP_PATH:-}"
  export LD_LIBRARY_PATH="$G5B_OPP/op_api/lib:${LD_LIBRARY_PATH:-}"
  for tool in memcheck racecheck; do
    for flt in T3 M5 B1 TR1 U1; do
      echo "[san 2326 g5b $tool $flt]"
      mssanitizer --tool="$tool" --log-level=warn --log-file="$B2326/san_g5b_${tool}_${flt}.log" -- "$G5B_BIN" 0 "$flt" 1 1 "$B2326/tmp_san_${tool}_${flt}.csv" 2>&1 | tail -n 20 || true
    done
  done
fi
tar -czf /root/wave5_run/res_2326.tar.gz -C "$B2326" $(ls "$B2326" | grep -E '\.(csv|txt|log)$' || true) 2>/dev/null || true
emit_tar "2326" "/root/wave5_run/res_2326.tar.gz"

# ============================================================
# PART 2: 2327 (MultilabelMarginLoss) — Stage-4 G3A/G4A/G5A X-Ray
# ============================================================
echo "================ [PART 2] 2327 Stage-4 X-Ray $(date '+%T') ================"
rm -rf /root/wave5_run/xray2327
mkdir -p /root/wave5_run/xray2327
tar -xzf /root/wave5_run/xray_910b3_2327_stage4_upload.tar.gz -C /root/wave5_run/xray2327
X2327=/root/wave5_run/xray2327/xray_910b3_2327_stage4
cd "$X2327"
sha256sum -c SHA256SUMS_STAGE4 || true
bash run_stage2.sh --op 2327 2>&1 | tee run_2327.log || true
tar -czf /root/wave5_run/res_2327.tar.gz -C "$X2327" run_2327.log $(ls -d out 2>/dev/null || true) 2>/dev/null || true
emit_tar "2327" "/root/wave5_run/res_2327.tar.gz"

# ============================================================
# PART 3: 2323 (ConfusionTransposeD) — Wave 5 KIT (G5A + W5_1..W5_4)
# ============================================================
echo "================ [PART 3] 2323 Wave 5 KIT $(date '+%T') ================"
rm -rf /root/wave5_run/kit2323 /root/wave5_run/xray2323
mkdir -p /root/wave5_run/kit2323
unzip -qo /root/wave5_run/2323_910B3_WAVE5_G5_KIT.zip -d /root/wave5_run/kit2323
cp -a /root/xray_run/xray_910b3 /root/wave5_run/xray2323
X2323=/root/wave5_run/xray2323
cd "$X2323"
rm -rf out work

python3 - << 'PYEOF'
from pathlib import Path
import re

p = Path('/root/wave5_run/xray2323/run_stage2.py')
s = p.read_text(encoding='utf8')
# Inspect how 2323 variants are defined and replace them with Wave5 KIT variants
kit = '/root/wave5_run/kit2323'
# Replace the 2323 list inside VARIANTS or build a clean runner script that reuses run_stage2 helpers
print('run_stage2.py size:', len(s))
for line in s.splitlines()[:90]:
    if '2323' in line or 'zip' in line or 'VARIANTS' in line or 'SPEC' in line:
        print('  ', line)
PYEOF

python3 - << 'PYEOF'
from pathlib import Path
import re, sys

# Patch bench_2323_xray.cpp to append Wave5 targeted ViT non-pow2 / 4D 32-128KiB / W256 fp16 cases!
bp = Path('/root/wave5_run/xray2323/bench_2323_xray.cpp')
bs = bp.read_text(encoding='utf8')
# Check how cases are added in bench_2323_xray.cpp
m = re.search(r'(add_case|cases\.push_back|Case\s*\{)[^\n]+', bs)
print('bench_2323 sample:', m.group(0) if m else 'NONE')

# Patch run_stage2.py to run 2323 Wave 5 KIT variants cleanly (G5A as baseline, W5_2, W5_1, W5_4, W5_3)
rp = Path('/root/wave5_run/xray2323/run_stage2.py')
rs = rp.read_text(encoding='utf8')
# Find the 2323 entries list in run_stage2.py
idx = rs.find('"2323"')
if idx == -1:
    idx = rs.find("'2323'")
print('2323 section preview:\n', rs[max(0, idx-40):idx+900])
PYEOF

# Dynamically generate run_wave5_2323.py reusing run_stage2.py directly
python3 - << 'PYEOF'
from pathlib import Path
import re

rp = Path('/root/wave5_run/xray2323/run_stage2.py')
rs = rp.read_text(encoding='utf8')

# Replace whatever 2323 zip list exists in VARIANTS/OPS with Wave5 KIT (G5A baseline + W5_2, W5_1, W5_4, W5_3)
# First print all lines containing .zip in run_stage2.py
lines = rs.splitlines()
out = []
in_2323 = False
replaced = False
for line in lines:
    if re.search('["\x27]2323["\x27]\\s*:', line):
        in_2323 = True
    if in_2323 and '2323_' in line and '.zip' in line:
        if not replaced:
            indent = line[:len(line) - len(line.lstrip())]
            kit = '/root/wave5_run/kit2323'
            # Preserve tuple/dict format of original line!
            if line.strip().startswith('('):
                # e.g. ("2323_PB", "path", True) or ("2323_PB", "path")
                parts = line.strip().rstrip(',').strip('()').split(',')
                nfields = len(parts)
                if nfields == 2:
                    items = [
                        f'("2323_G5A", "{kit}/2323_G5A_G2A_HOST_PLUS_HALF5HD_CLEAN38.zip"),',
                        f'("2323_W5_2", "{kit}/2323_W5_2_GRID_NONPOW2_STEP_CLEAN38.zip"),',
                        f'("2323_W5_1", "{kit}/2323_W5_1_HALF5HD_NOPB_CLEAN38.zip"),',
                        f'("2323_W5_4", "{kit}/2323_W5_4_GRID_5HD_W256_CLEAN38.zip"),',
                        f'("2323_W5_3", "{kit}/2323_W5_3_FLAT_CAP32K_4D_CLEAN38.zip"),',
                    ]
                else:
                    items = [
                        f'("2323_G5A", "{kit}/2323_G5A_G2A_HOST_PLUS_HALF5HD_CLEAN38.zip", True),',
                        f'("2323_W5_2", "{kit}/2323_W5_2_GRID_NONPOW2_STEP_CLEAN38.zip", False),',
                        f'("2323_W5_1", "{kit}/2323_W5_1_HALF5HD_NOPB_CLEAN38.zip", False),',
                        f'("2323_W5_4", "{kit}/2323_W5_4_GRID_5HD_W256_CLEAN38.zip", False),',
                        f'("2323_W5_3", "{kit}/2323_W5_3_FLAT_CAP32K_4D_CLEAN38.zip", False),',
                    ]
            else:
                # dict style {"name": ..., "zip": ...}
                items = [
                    f'{{"name": "2323_G5A", "zip": "{kit}/2323_G5A_G2A_HOST_PLUS_HALF5HD_CLEAN38.zip", "is_pb": True}},',
                    f'{{"name": "2323_W5_2", "zip": "{kit}/2323_W5_2_GRID_NONPOW2_STEP_CLEAN38.zip", "is_pb": False}},',
                    f'{{"name": "2323_W5_1", "zip": "{kit}/2323_W5_1_HALF5HD_NOPB_CLEAN38.zip", "is_pb": False}},',
                    f'{{"name": "2323_W5_4", "zip": "{kit}/2323_W5_4_GRID_5HD_W256_CLEAN38.zip", "is_pb": False}},',
                    f'{{"name": "2323_W5_3", "zip": "{kit}/2323_W5_3_FLAT_CAP32K_4D_CLEAN38.zip", "is_pb": False}},',
                ]
            for it in items:
                out.append(indent + it)
            replaced = True
        continue
    if in_2323 and re.search('["\x27]2326["\x27]\\s*:', line):
        in_2323 = False
    out.append(line)

assert replaced, 'Could not find 2323 zip entries in run_stage2.py!'
Path('/root/wave5_run/xray2323/run_stage2_w5.py').write_text('\n'.join(out) + '\n', encoding='utf8')
print('Wrote run_stage2_w5.py successfully!')
PYEOF

python3 run_stage2_w5.py --op 2323 2>&1 | tee run_2323_w5.log || true

# Also run extra initcheck + racecheck on 2323_G5A, W5_1, W5_2, W5_4 if binaries built
for v in 2323_G5A 2323_W5_2 2323_W5_1 2323_W5_4; do
  VBIN=$(find "$X2323/work/$v" -maxdepth 3 -name 'bench_2323*' -type f -executable 2>/dev/null | head -n 1 || true)
  VOPP=$(find "$X2323/work/$v" -maxdepth 5 -type d -name 'confusion_transpose_d_custom' 2>/dev/null | head -n 1 || true)
  if [[ -n "$VBIN" && -n "$VOPP" ]]; then
    echo "[extra san $v racecheck/initcheck]"
    ASCEND_CUSTOM_OPP_PATH="$VOPP:${ASCEND_CUSTOM_OPP_PATH:-}" LD_LIBRARY_PATH="$VOPP/op_api/lib:${LD_LIBRARY_PATH:-}" \
      mssanitizer --tool=racecheck --log-level=warn --log-file="$X2323/out/san_${v}_racecheck.log" -- "$VBIN" --verify --only grid5HD,batch5HD_3d,grid_512x512_off32 2>&1 | tail -n 15 || true
    ASCEND_CUSTOM_OPP_PATH="$VOPP:${ASCEND_CUSTOM_OPP_PATH:-}" LD_LIBRARY_PATH="$VOPP/op_api/lib:${LD_LIBRARY_PATH:-}" \
      mssanitizer --tool=initcheck --log-level=warn --log-file="$X2323/out/san_${v}_initcheck.log" -- "$VBIN" --verify --only grid5HD,batch5HD_3d,grid_512x512_off32 2>&1 | tail -n 15 || true
  fi
done

tar -czf /root/wave5_run/res_2323.tar.gz -C "$X2323" run_2323_w5.log $(ls -d out 2>/dev/null || true) 2>/dev/null || true
emit_tar "2323" "/root/wave5_run/res_2323.tar.gz"

echo "================ ALL 3 PARTS DONE $(date '+%F %T') ================"
'''

ask = Path(tempfile.gettempdir()) / 'askpass_910b3.cmd'
ask.write_text('@echo 2XE4aIrzwRnQdzE9\r\n', encoding='ascii')
env = os.environ.copy()
env['SSH_ASKPASS'] = str(ask)
env['SSH_ASKPASS_REQUIRE'] = 'force'
env['DISPLAY'] = '1'

cmd = [
    'ssh', '-o', 'StrictHostKeyChecking=no', '-o', 'ConnectTimeout=15',
    '-o', 'ServerAliveInterval=20', '-o', 'ServerAliveCountMax=30',
    '-J', JUMP, 'root@179.43.53.177', 'bash -s'
]

proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env)
# Pure LF bytes!
proc.stdin.write(REMOTE_SCRIPT.replace('\r\n', '\n').encode('utf-8'))
proc.stdin.close()

cur_tag = None
b64_lines = []
with LOG_FILE.open('w', encoding='utf-8') as lf:
    for raw in proc.stdout:
        line = raw.decode('utf-8', 'replace')
        if line.startswith('<<<TAR_BEGIN:') and line.strip().endswith('>>>'):
            cur_tag = line.strip()[len('<<<TAR_BEGIN:'):-3]
            b64_lines = []
            msg = f'[LOCAL] Receiving tarball for {cur_tag}...\n'
            sys.stdout.write(msg); sys.stdout.flush(); lf.write(msg); lf.flush()
            continue
        if cur_tag is not None:
            if line.strip() == f'<<<TAR_END:{cur_tag}>>>':
                data = base64.b64decode(''.join(b64_lines))
                tgz = OUT_DIR / f'res_{cur_tag}.tar.gz'
                tgz.write_bytes(data)
                sub = OUT_DIR / cur_tag
                sub.mkdir(parents=True, exist_ok=True)
                with tarfile.open(fileobj=io.BytesIO(data), mode='r:gz') as tf:
                    tf.extractall(sub)
                msg = f'[LOCAL] SAVED & EXTRACTED {tgz.name} ({len(data)} B) -> {sub}\n'
                sys.stdout.write(msg); sys.stdout.flush(); lf.write(msg); lf.flush()
                cur_tag = None
                b64_lines = []
            else:
                b64_lines.append(line.strip())
            continue
        sys.stdout.write(line); sys.stdout.flush()
        lf.write(line); lf.flush()

rc = proc.wait()
print(f'[LOCAL] SSH exited with rc={rc}')
sys.exit(rc)
