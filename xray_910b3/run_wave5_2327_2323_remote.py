import base64, io, os, subprocess, sys, tarfile, tempfile
from pathlib import Path

OUT_DIR = Path(r'c:\Users\LENOVO\Desktop\算子赛\xray_910b3\wave5_20261220_results')
OUT_DIR.mkdir(parents=True, exist_ok=True)
LOG_FILE = OUT_DIR / 'remote_2327_2323_live.log'

JUMP = sys.argv[1]

INNER_SCRIPT = r'''#!/usr/bin/env bash
export PYTHONUTF8=1

pkill -f 'mssanitizer|bench_2326|run_stage2' 2>/dev/null || true
sleep 1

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

# ============================================================
# PART 2: 2327 (MultilabelMarginLoss) — Stage-4 G3A/G4A/G5A X-Ray
# ============================================================
echo "================ [PART 2] 2327 Stage-4 X-Ray $(date '+%T') ================"
rm -rf /root/wave5_run/xray2327 /root/wave5_run/res_2327.tar.gz /root/wave5_run/done_2327
mkdir -p /root/wave5_run/xray2327
tar -xzf /root/wave5_run/xray_910b3_2327_stage4_upload.tar.gz -C /root/wave5_run/xray2327
X2327=/root/wave5_run/xray2327/xray_910b3_2327_stage4
cd "$X2327"
sha256sum -c SHA256SUMS_STAGE4 || true
bash run_stage2.sh --op 2327 2>&1 | tee run_2327.log || true
tar -czf /root/wave5_run/res_2327.tar.gz -C "$X2327" run_2327.log $(ls -d out 2>/dev/null || true) 2>/dev/null || true
touch /root/wave5_run/done_2327
echo "================ [PART 2 DONE] $(date '+%T') ================"

# ============================================================
# PART 3: 2323 (ConfusionTransposeD) — Wave 5 KIT (G5A + W5_2/W5_1/W5_4/W5_3)
# ============================================================
echo "================ [PART 3] 2323 Wave 5 KIT $(date '+%T') ================"
rm -rf /root/wave5_run/kit2323 /root/wave5_run/xray2323 /root/wave5_run/res_2323.tar.gz /root/wave5_run/done_2323
mkdir -p /root/wave5_run/kit2323
unzip -qo /root/wave5_run/2323_910B3_WAVE5_G5_KIT.zip -d /root/wave5_run/kit2323
cp -a /root/xray_run/xray_910b3 /root/wave5_run/xray2323
X2323=/root/wave5_run/xray2323
cd "$X2323"
rm -rf out work

python3 - << 'PYEOF'
from pathlib import Path
import re

rp = Path('/root/wave5_run/xray2323/run_stage2.py')
rs = rp.read_text(encoding='utf8')
lines = rs.splitlines()
out = []
in_2323 = False
replaced = False
kit = '/root/wave5_run/kit2323'

for line in lines:
    if re.search('["\x27]2323["\x27]\\s*:', line):
        in_2323 = True
    if in_2323 and '2323_' in line and '.zip' in line:
        if not replaced:
            indent = line[:len(line) - len(line.lstrip())]
            if line.strip().startswith('('):
                parts = line.strip().rstrip(',').strip('()').split(',')
                if len(parts) == 2:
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

for v in 2323_G5A 2323_W5_2 2323_W5_1 2323_W5_4; do
  VBIN=$(find "$X2323/work/$v" -maxdepth 3 -name 'bench_2323*' -type f -executable 2>/dev/null | head -n 1 || true)
  VOPP=$(find "$X2323/work/$v" -maxdepth 5 -type d -name 'confusion_transpose_d_custom' 2>/dev/null | head -n 1 || true)
  if [[ -n "$VBIN" && -n "$VOPP" ]]; then
    for tool in racecheck initcheck; do
      echo "[extra san $v $tool]"
      ASCEND_CUSTOM_OPP_PATH="$VOPP:${ASCEND_CUSTOM_OPP_PATH:-}" LD_LIBRARY_PATH="$VOPP/op_api/lib:${LD_LIBRARY_PATH:-}" \
        timeout 120 mssanitizer --tool="$tool" --log-level=warn --log-file="$X2323/out/san_${v}_${tool}.log" -- "$VBIN" --mode verify --case grid5HD 2>&1 | tail -n 15 || true
    done
  fi
done

tar -czf /root/wave5_run/res_2323.tar.gz -C "$X2323" run_2323_w5.log $(ls -d out 2>/dev/null || true) 2>/dev/null || true
touch /root/wave5_run/done_2323
echo "================ ALL DONE $(date '+%F %T') ================"
'''

WRAPPER = f'''#!/usr/bin/env bash
mkdir -p /root/wave5_run
cat << 'EOF_INNER' > /root/wave5_run/run_all.sh
{INNER_SCRIPT}
EOF_INNER
chmod +x /root/wave5_run/run_all.sh
rm -f /root/wave5_run/run_all.log /root/wave5_run/done_2327 /root/wave5_run/done_2323
nohup setsid bash /root/wave5_run/run_all.sh > /root/wave5_run/run_all.log 2>&1 < /dev/null &
RPID=$!
echo "=== DETACHED REMOTE JOB PID=$RPID ==="

SENT27=0
SENT23=0
LINES=0
while true; do
  CUR=$(wc -l < /root/wave5_run/run_all.log 2>/dev/null || echo 0)
  if [[ "$CUR" -gt "$LINES" ]]; then
    sed -n "$((LINES+1)),${{CUR}}p" /root/wave5_run/run_all.log
    LINES=$CUR
  else
    echo "[KEEPALIVE $(date '+%T')] PID=$RPID running..."
  fi
  if [[ "$SENT27" -eq 0 && -f /root/wave5_run/done_2327 && -f /root/wave5_run/res_2327.tar.gz ]]; then
    echo "<<<TAR_BEGIN:2327>>>"
    base64 /root/wave5_run/res_2327.tar.gz
    echo "<<<TAR_END:2327>>>"
    SENT27=1
  fi
  if [[ "$SENT23" -eq 0 && -f /root/wave5_run/done_2323 && -f /root/wave5_run/res_2323.tar.gz ]]; then
    echo "<<<TAR_BEGIN:2323>>>"
    base64 /root/wave5_run/res_2323.tar.gz
    echo "<<<TAR_END:2323>>>"
    SENT23=1
  fi
  if ! kill -0 "$RPID" 2>/dev/null; then
    CUR=$(wc -l < /root/wave5_run/run_all.log 2>/dev/null || echo 0)
    if [[ "$CUR" -gt "$LINES" ]]; then
      sed -n "$((LINES+1)),${{CUR}}p" /root/wave5_run/run_all.log
    fi
    if [[ "$SENT27" -eq 0 && -f /root/wave5_run/res_2327.tar.gz ]]; then
      echo "<<<TAR_BEGIN:2327>>>"; base64 /root/wave5_run/res_2327.tar.gz; echo "<<<TAR_END:2327>>>"
    fi
    if [[ "$SENT23" -eq 0 && -f /root/wave5_run/res_2323.tar.gz ]]; then
      echo "<<<TAR_BEGIN:2323>>>"; base64 /root/wave5_run/res_2323.tar.gz; echo "<<<TAR_END:2323>>>"
    fi
    break
  fi
  sleep 10
done
echo "=== REMOTE MONITOR FINISHED ==="
'''

ask = Path(tempfile.gettempdir()) / 'askpass_910b3.cmd'
ask.write_text('@echo 2XE4aIrzwRnQdzE9\r\n', encoding='ascii')
env = os.environ.copy()
env['SSH_ASKPASS'] = str(ask)
env['SSH_ASKPASS_REQUIRE'] = 'force'
env['DISPLAY'] = '1'

cmd = [
    'ssh', '-o', 'StrictHostKeyChecking=no', '-o', 'ConnectTimeout=15',
    '-o', 'ServerAliveInterval=10', '-o', 'ServerAliveCountMax=60',
    '-J', JUMP, 'root@179.43.53.177', 'bash -s'
]

proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env)
proc.stdin.write(WRAPPER.replace('\r\n', '\n').encode('utf-8'))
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
