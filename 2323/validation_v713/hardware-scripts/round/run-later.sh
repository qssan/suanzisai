set -e
source /usr/local/Ascend/cann-9.1.0/set_env.sh
export PATH=/usr/local/python3.12.13/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/python3.12.13/lib:${LD_LIBRARY_PATH:-}
export PYTHONPATH=/workspace/ctd_v78_hw
while [ ! -f /workspace/ctd_v713_hw/p6_rawfast-build.exit ]; do sleep 2; done
test "$(cat /workspace/ctd_v713_hw/p6_rawfast-build.exit)" = 0
test "$(cat /workspace/ctd_v713_hw/tiny-run.exit)" = 0
python3 /workspace/ctd_v713_hw/hardware_rawsmoke713.py /workspace/ctd_v713_hw/p6_rawfast smoke
python3 /workspace/ctd_v713_hw/hardware_cold713.py /workspace/ctd_v713_hw/p6_rawfast a_cold
python3 /workspace/ctd_v713_hw/hardware_cube713.py /workspace/ctd_v712_hw/selected cube713
python3 /workspace/ctd_v713_hw/hardware_cube713.py /workspace/ctd_v713_hw/p6_rawfast cube
python3 /workspace/ctd_v78_hw/hardware500.py /workspace/ctd_v713_hw/p6_rawfast a
while [ ! -f /workspace/ctd_v713_hw/p7_noinline-build.exit ]; do sleep 2; done
test "$(cat /workspace/ctd_v713_hw/p7_noinline-build.exit)" = 0
python3 /workspace/ctd_v713_hw/hardware_cold713.py /workspace/ctd_v713_hw/p7_noinline a_cold
python3 /workspace/ctd_v78_hw/hardware500.py /workspace/ctd_v713_hw/p7_noinline a
python3 /workspace/ctd_v78_hw/hardware500.py /workspace/ctd_v713_hw/p7_noinline b
