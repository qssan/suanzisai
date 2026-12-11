set -e
source /usr/local/Ascend/cann-9.1.0/set_env.sh
export PATH=/usr/local/python3.12.13/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/python3.12.13/lib:${LD_LIBRARY_PATH:-}
export PYTHONPATH=/workspace/ctd_v78_hw
while [ ! -f /workspace/ctd_v713_hw/build-tiny.exit ]; do sleep 2; done
test "$(cat /workspace/ctd_v713_hw/build-tiny.exit)" = 0
test "$(cat /workspace/ctd_v713_hw/split-run.exit)" = 0
python3 /workspace/ctd_v713_hw/hardware_rawsmoke713.py /workspace/ctd_v713_hw/p5_raw smoke
python3 /workspace/ctd_v713_hw/hardware_cold713.py /workspace/ctd_v713_hw/p4_tiny a_cold
python3 /workspace/ctd_v713_hw/hardware_cold713.py /workspace/ctd_v713_hw/p5_raw a_cold
python3 /workspace/ctd_v713_hw/hardware_cold713.py /workspace/ctd_v713_hw/p5_raw b_cold
python3 /workspace/ctd_v713_hw/hardware_cold713.py /workspace/ctd_v713_hw/p4_tiny b_cold
python3 /workspace/ctd_v713_hw/hardware_tiny713.py /workspace/ctd_v712_hw/selected raw713tiny
python3 /workspace/ctd_v713_hw/hardware_tiny713.py /workspace/ctd_v713_hw/p4_tiny tiny
python3 /workspace/ctd_v713_hw/hardware_tiny713.py /workspace/ctd_v713_hw/p5_raw tiny
python3 /workspace/ctd_v78_hw/hardware500.py /workspace/ctd_v713_hw/p5_raw a
python3 /workspace/ctd_v78_hw/hardware500.py /workspace/ctd_v713_hw/p5_raw b
