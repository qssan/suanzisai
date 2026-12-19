set -e
source /usr/local/Ascend/cann-9.1.0/set_env.sh
export PATH=/usr/local/python3.12.13/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/python3.12.13/lib:${LD_LIBRARY_PATH:-}
export PYTHONPATH=/workspace/ctd_v78_hw
while [ ! -f /workspace/ctd_v713_hw/final-build.exit ]; do sleep 2; done
test "$(cat /workspace/ctd_v713_hw/final-build.exit)" = 0
python3 /workspace/ctd_v713_hw/hardware_all11_713.py /workspace/ctd_v713_hw/final all11
python3 /workspace/ctd_v713_hw/hardware_coldfinal713.py /workspace/ctd_v712_hw/selected final713ca
python3 /workspace/ctd_v713_hw/hardware_coldfinal713.py /workspace/ctd_v713_hw/final cold_a
python3 /workspace/ctd_v713_hw/hardware_coldfinal713.py /workspace/ctd_v713_hw/final cold_b
python3 /workspace/ctd_v713_hw/hardware_coldfinal713.py /workspace/ctd_v712_hw/selected final713cb
python3 /workspace/ctd_v713_hw/hardware_coldfinal713.py /workspace/ctd_v712_hw/selected final713cc
python3 /workspace/ctd_v713_hw/hardware_coldfinal713.py /workspace/ctd_v713_hw/final cold_c
python3 /workspace/ctd_v78_hw/hardware500.py /workspace/ctd_v78_hw/v79final final713a
python3 /workspace/ctd_v78_hw/hardware500.py /workspace/ctd_v712_hw/selected final713a
python3 /workspace/ctd_v78_hw/hardware500.py /workspace/ctd_v713_hw/final a
python3 /workspace/ctd_v78_hw/hardware500.py /workspace/ctd_v713_hw/final b
python3 /workspace/ctd_v78_hw/hardware500.py /workspace/ctd_v712_hw/selected final713b
python3 /workspace/ctd_v78_hw/hardware500.py /workspace/ctd_v78_hw/v79final final713b
python3 /workspace/ctd_v713_hw/hardware_holdout713.py /workspace/ctd_v712_hw/selected final713hold
python3 /workspace/ctd_v713_hw/hardware_holdout713.py /workspace/ctd_v713_hw/final holdout
python3 /workspace/ctd_v713_hw/hardware_stratified713.py /workspace/ctd_v713_hw/final strat
python3 /workspace/ctd_v713_hw/hardware_cube713.py /workspace/ctd_v713_hw/final cube
python3 /workspace/ctd_v78_hw/hardware_stress79.py /workspace/ctd_v713_hw/final stress
python3 /workspace/ctd_v78_hw/hardware_bias78.py /workspace/ctd_v713_hw/final bias
python3 /workspace/ctd_v78_hw/hardware_re78.py /workspace/ctd_v713_hw/final edges
python3 /workspace/ctd_v78_hw/hardware_narrow79.py /workspace/ctd_v713_hw/final narrow
python3 /workspace/ctd_v710_hw/hardware_byte710.py /workspace/ctd_v713_hw/final bytes
python3 /workspace/ctd_v711_hw/hardware_batch711.py /workspace/ctd_v713_hw/final batch
