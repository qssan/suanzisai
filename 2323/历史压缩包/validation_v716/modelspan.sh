set -e
source /usr/local/Ascend/cann-9.1.0/set_env.sh
export PATH=/usr/local/python3.12.13/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/python3.12.13/lib:$LD_LIBRARY_PATH
root=/workspace/ctd_v716_hw
c=$root/b3span/span
while [ ! -f "$c/target.json" ]; do sleep 1; done
export ASCEND_CUSTOM_OPP_PATH=$c/code/build/packages/vendors/confusion_transpose_d_custom
export LD_LIBRARY_PATH=$ASCEND_CUSTOM_OPP_PATH/op_api/lib:$LD_LIBRARY_PATH
python3 - <<'PY'
from pathlib import Path
import time,shutil,json
r=Path('/workspace/ctd_v716_hw')
w=r/'span-b3-model';w.mkdir()
v=r/'b3span/span/verify_target';rep=json.loads((v.parent/'target.json').read_text())
paths=[]
for n in ['edge_9_0_0','edge_1_2_32','edge_27_3_511','edge_0_0_32','edge_4_0_0','edge_2_1_32','edge_27_0_511','axes_0_0','axes_0_1','axes_4_1']:
 p=v/n;q=w/n
 shutil.copytree(p,q)
 for name in ['x.bin','y.bin']:(q/'output'/name).unlink(missing_ok=True)
 paths.append(str(q))
 print(q.name,rep[q.name]['bytes'],rep[q.name]['blocks'])
(w/'suite.txt').write_text('\n'.join(paths)+'\n')
(w/'start_ns.txt').write_text(str(time.time_ns()))
PY
msprof op simulator --soc-version=Ascend910B3 --output=$root/span-b3-profile --application="$c/verify_target/build/sample $root/span-b3-model/suite.txt 1"
python3 - <<'PY'
from pathlib import Path
import hashlib,json
r=Path('/workspace/ctd_v716_hw');w=r/'span-b3-model';start=int((w/'start_ns.txt').read_text());out=[]
for p in sorted(w.glob('*/spec.txt')):
 dst=p.parent/'output/y.bin';actual=dst.read_bytes();gold=(p.parent/'golden.bin').read_bytes()
 assert actual==gold and dst.stat().st_mtime_ns>=start,p.parent.name
 out.append({'name':p.parent.name,'spec':p.read_text(),'bytes':len(actual),'sha256':hashlib.sha256(actual).hexdigest(),'fresh':True})
assert len(out)==10
(r/'span-b3-model-check.json').write_text(json.dumps({'target':'Ascend910B3 simulator','physical_B3_tested':False,'cases':out},indent=2)+'\n')
print('B3_MODEL_PASS',len(out))
PY
