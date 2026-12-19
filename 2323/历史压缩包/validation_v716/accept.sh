set -e
source /usr/local/Ascend/cann-9.1.0/set_env.sh
export PATH=/usr/local/python3.12.13/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/python3.12.13/lib:${LD_LIBRARY_PATH:-}
export PYTHONPATH=/workspace/ctd_v78_hw
r=/workspace/ctd_v716_hw
b=/workspace/ctd_v714_hw/work/final
t=${1:-lean}
c=$r/work/$t
s=v716$t
while [ ! -f measure-$t.exit ]; do sleep 2; done
test "$(cat measure-$t.exit)" = 0
python3 focus.py strict $c target
python3 focus.py cold $b ${s}focus
python3 focus.py cold $c focus
python3 /workspace/ctd_v713_hw/hardware_holdout713.py $b ${s}hold
python3 /workspace/ctd_v713_hw/hardware_holdout713.py $c hold
python3 /workspace/ctd_v715_hw/hardware_key5715.py strict $c key5
