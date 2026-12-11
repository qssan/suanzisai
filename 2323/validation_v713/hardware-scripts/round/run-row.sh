set -e
source /usr/local/Ascend/cann-9.1.0/set_env.sh
export PATH=/usr/local/python3.12.13/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/python3.12.13/lib:${LD_LIBRARY_PATH:-}
while [ ! -f /workspace/ctd_v713_hw/later-run.exit ]; do sleep 2; done
test "$(cat /workspace/ctd_v713_hw/later-run.exit)" = 0
test "$(cat /workspace/ctd_v713_hw/p8_row-build.exit)" = 0
python3 /workspace/ctd_v713_hw/hardware_cold713.py /workspace/ctd_v713_hw/p8_row a_cold
python3 /workspace/ctd_v78_hw/hardware500.py /workspace/ctd_v713_hw/p8_row a
python3 /workspace/ctd_v78_hw/hardware500.py /workspace/ctd_v713_hw/p8_row b
