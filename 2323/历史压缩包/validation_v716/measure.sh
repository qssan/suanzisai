set -e
source /usr/local/Ascend/cann-9.1.0/set_env.sh
export PATH=/usr/local/python3.12.13/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/python3.12.13/lib:${LD_LIBRARY_PATH:-}
export PYTHONPATH=/workspace/ctd_v78_hw
r=/workspace/ctd_v716_hw
b=/workspace/ctd_v714_hw/work/final
t=${1:-trial}
c=$r/work/$t
while [ ! -e "$t-build.exit" ]; do sleep 2; done
test "$(cat "$t-build.exit")" = 0
v=/workspace/ctd_v713_hw
w=/workspace/ctd_v78_hw
s=v716$t
python3 $v/hardware_all11_713.py $c all11
python3 $w/hardware500.py $b ${s}a
python3 $w/hardware500.py $c a
python3 $w/hardware500.py $c b
python3 $w/hardware500.py $b ${s}b
python3 $v/hardware_coldfinal713.py $b ${s}cold
python3 $v/hardware_coldfinal713.py $c cold
python3 /workspace/ctd_v710_hw/hardware_byte710.py $c byte
python3 $w/hardware_stress79.py $c stress
python3 $w/hardware_bias78.py $c bias
python3 $w/hardware_re78.py $c edge
