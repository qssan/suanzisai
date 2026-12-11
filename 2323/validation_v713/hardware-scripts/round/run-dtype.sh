set -e
source /usr/local/Ascend/cann-9.1.0/set_env.sh
export PATH=/usr/local/python3.12.13/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/python3.12.13/lib:${LD_LIBRARY_PATH:-}
export PYTHONPATH=/workspace/ctd_v78_hw
while [ ! -f /workspace/ctd_v713_hw/dtype-build.exit ]; do sleep 2; done
test "$(cat /workspace/ctd_v713_hw/dtype-build.exit)" = 0
python3 /workspace/ctd_v713_hw/hardware_cold713.py /workspace/ctd_v713_hw/dtype a_cold
python3 /workspace/ctd_v713_hw/hardware_cold713.py /workspace/ctd_v712_hw/selected dtype713ca
python3 /workspace/ctd_v713_hw/hardware_cold713.py /workspace/ctd_v712_hw/selected dtype713cb
python3 /workspace/ctd_v713_hw/hardware_cold713.py /workspace/ctd_v713_hw/dtype b_cold
python3 /workspace/ctd_v78_hw/hardware500.py /workspace/ctd_v712_hw/selected dtype713a
python3 /workspace/ctd_v78_hw/hardware500.py /workspace/ctd_v713_hw/dtype a
python3 /workspace/ctd_v78_hw/hardware500.py /workspace/ctd_v713_hw/dtype b
python3 /workspace/ctd_v78_hw/hardware500.py /workspace/ctd_v712_hw/selected dtype713b
python3 /workspace/ctd_v713_hw/hardware_stratified713.py /workspace/ctd_v712_hw/selected dtype713strat
python3 /workspace/ctd_v713_hw/hardware_stratified713.py /workspace/ctd_v713_hw/dtype strat
