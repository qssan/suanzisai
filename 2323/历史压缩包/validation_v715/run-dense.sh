set -e
source /usr/local/Ascend/cann-9.1.0/set_env.sh
export PATH=/usr/local/python3.12.13/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/python3.12.13/lib:${LD_LIBRARY_PATH:-}
export PYTHONPATH=/workspace/ctd_v78_hw
r=/workspace/ctd_v715_hw
b=/workspace/ctd_v714_hw/work/final
c=$r/work/dense_safe
while [ ! -f safe-run.exit ] || [ ! -f dense_safe-build.exit ]; do sleep 2; done
test "$(cat dense_safe-build.exit)" = 0
python3 /workspace/ctd_v713_hw/hardware_all11_713.py $c all11
python3 $r/hardware_key5715.py strict $c k5strict
python3 $r/hardware_key5715.py timing $b densek5a
python3 $r/hardware_key5715.py timing $c k5a
python3 $r/hardware_key5715.py timing $c k5b
python3 $r/hardware_key5715.py timing $b densek5b
python3 /workspace/ctd_v78_hw/hardware500.py $b densea
python3 /workspace/ctd_v78_hw/hardware500.py $c a
python3 /workspace/ctd_v78_hw/hardware500.py $c b
python3 /workspace/ctd_v78_hw/hardware500.py $b denseb
for t in "$b dense" "$c "; do
  read -r root prefix <<< "$t"
  python3 /workspace/ctd_v713_hw/hardware_holdout713.py $root ${prefix}holdout
  python3 /workspace/ctd_v713_hw/hardware_coldfinal713.py $root ${prefix}cold
  python3 $r/hardware_key5715.py cold $root ${prefix}k5cold
done
python3 /workspace/ctd_v78_hw/hardware_stress79.py $c stress
python3 /workspace/ctd_v78_hw/hardware_bias78.py $c bias
python3 /workspace/ctd_v78_hw/hardware_re78.py $c edge
python3 $r/hardware_edges715.py strict $c stripes
