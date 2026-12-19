set -e
source /usr/local/Ascend/cann-9.1.0/set_env.sh
export PATH=/usr/local/python3.12.13/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/python3.12.13/lib:${LD_LIBRARY_PATH:-}
root=/workspace/ctd_v713_hw
export ASCEND_CUSTOM_OPP_PATH=$root/final/code/build/packages/vendors/confusion_transpose_d_custom
export LD_LIBRARY_PATH=$ASCEND_CUSTOM_OPP_PATH/op_api/lib:$LD_LIBRARY_PATH
python3 - <<'PY'
from pathlib import Path
import shutil,time
r=Path('/workspace/ctd_v713_hw');w=r/'final-b3-model';w.mkdir()
paths=[]
for n in ['all11_d0_s8_b0','all11_d4_s8_b511','all11_d0_s3_b32']:
    p=w/n;shutil.copytree(r/'final/verify_all11'/n,p)
    (p/'output/y.bin').unlink(missing_ok=True)
    paths.append(str(p))
(w/'suite.txt').write_text('\n'.join(paths)+'\n')
(w/'start_ns.txt').write_text(str(time.time_ns()))
PY
msprof op simulator --soc-version=Ascend910B3 --output=$root/final-b3-profile --application="$root/final/verify_all11/build/sample $root/final-b3-model/suite.txt 1"
python3 - <<'PY'
from pathlib import Path
import hashlib,json
r=Path('/workspace/ctd_v713_hw');w=r/'final-b3-model';start=int((w/'start_ns.txt').read_text());out=[]
for p in w.glob('*/spec.txt'):
    dst=p.parent/'output/y.bin';actual=dst.read_bytes();gold=(p.parent/'golden.bin').read_bytes()
    assert actual==gold and dst.stat().st_mtime_ns>=start,p.parent.name
    out.append({'name':p.parent.name,'bytes':len(actual),'sha256':hashlib.sha256(actual).hexdigest(),'fresh':True})
(r/'final-b3-model-check.json').write_text(json.dumps({'target':'Ascend910B3 simulator','physical_B3_tested':False,'cases':out},indent=2)+'\n')
print('FINAL_B3_MODEL_PASS',len(out))
PY
# Native PMU: supported option names were checked against this installed msprof.
for version in v712 v713; do
  if [ "$version" = v712 ]; then
    export ASCEND_CUSTOM_OPP_PATH=/workspace/ctd_v712_hw/selected/code/build/packages/vendors/confusion_transpose_d_custom
  else
    export ASCEND_CUSTOM_OPP_PATH=$root/final/code/build/packages/vendors/confusion_transpose_d_custom
  fi
  export LD_LIBRARY_PATH=$ASCEND_CUSTOM_OPP_PATH/op_api/lib:/usr/local/python3.12.13/lib:/usr/local/Ascend/cann-9.1.0/lib64:${LD_LIBRARY_PATH:-}
  for name in all11_d0_s8_b0 all11_d0_s3_b32; do
    echo "$root/final/verify_all11/$name" > "$root/profile-one.txt"
    msprof op --warm-up=0 --launch-count=1 --aic-metrics=PipeUtilization --output="$root/pmu-$version-$name" --application="$root/final/verify_all11/build/sample $root/profile-one.txt 1"
  done
done
