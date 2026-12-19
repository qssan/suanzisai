set -e
source /usr/local/Ascend/cann-9.1.0/set_env.sh
export PATH=/usr/local/python3.12.13/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/python3.12.13/lib:${LD_LIBRARY_PATH:-}
export PYTHONPATH=/workspace/ctd_v78_hw
r=/workspace/ctd_v716_hw
b=$r/b3/base
c=$r/b3/lean
mkdir -p "$b" "$c"
ln -s /workspace/ctd_v714_hw/work/final/code "$b/code"
ln -s "$r/work/lean/code" "$c/code"
npu-smi info | grep 910
w=/workspace/ctd_v78_hw
v=/workspace/ctd_v713_hw
python3 $v/hardware_all11_713.py $c all11
python3 $w/hardware500.py $b a
python3 $w/hardware500.py $c a
python3 $w/hardware500.py $c b
python3 $w/hardware500.py $b b
python3 focus.py cold $b focus
python3 focus.py cold $c focus
python3 $v/hardware_holdout713.py $b hold
python3 $v/hardware_holdout713.py $c hold
python3 focus.py strict $c target
python3 /workspace/ctd_v715_hw/hardware_key5715.py strict $c key5
python3 $w/hardware_re78.py $c edge
python3 $w/hardware_bias78.py $c bias
