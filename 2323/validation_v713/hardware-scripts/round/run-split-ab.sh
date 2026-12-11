set -e
source /usr/local/Ascend/cann-9.1.0/set_env.sh
export PATH=/usr/local/python3.12.13/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/python3.12.13/lib:${LD_LIBRARY_PATH:-}
export PYTHONPATH=/workspace/ctd_v78_hw
while [ ! -f /workspace/ctd_v713_hw/dtype-run.exit ]; do sleep 2; done
test "$(cat /workspace/ctd_v713_hw/dtype-run.exit)" = 0
test "$(cat /workspace/ctd_v713_hw/build-ab.exit)" = 0
python3 /workspace/ctd_v713_hw/hardware_cold713.py /workspace/ctd_v713_hw/p1_lean a_cold
python3 /workspace/ctd_v713_hw/hardware_cold713.py /workspace/ctd_v713_hw/p2_split a_cold
python3 /workspace/ctd_v713_hw/hardware_cold713.py /workspace/ctd_v713_hw/p2_split b_cold
python3 /workspace/ctd_v713_hw/hardware_cold713.py /workspace/ctd_v713_hw/p1_lean b_cold
python3 /workspace/ctd_v78_hw/hardware500.py /workspace/ctd_v78_hw/v79final split713a
python3 /workspace/ctd_v78_hw/hardware500.py /workspace/ctd_v713_hw/p1_lean a
python3 /workspace/ctd_v78_hw/hardware500.py /workspace/ctd_v713_hw/p2_split a
python3 /workspace/ctd_v78_hw/hardware500.py /workspace/ctd_v713_hw/p2_split b
python3 /workspace/ctd_v78_hw/hardware500.py /workspace/ctd_v713_hw/p1_lean b
python3 /workspace/ctd_v78_hw/hardware500.py /workspace/ctd_v78_hw/v79final split713b
python3 /workspace/ctd_v713_hw/hardware_stratified713.py /workspace/ctd_v713_hw/p1_lean strat
python3 /workspace/ctd_v713_hw/hardware_stratified713.py /workspace/ctd_v713_hw/p2_split strat
