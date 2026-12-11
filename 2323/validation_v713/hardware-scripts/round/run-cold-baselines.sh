set -e
source /usr/local/Ascend/cann-9.1.0/set_env.sh
export PATH=/usr/local/python3.12.13/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/python3.12.13/lib:${LD_LIBRARY_PATH:-}
python3 /workspace/ctd_v713_hw/hardware_cold713.py /workspace/ctd_v78_hw/v79final cold713a
python3 /workspace/ctd_v713_hw/hardware_cold713.py /workspace/ctd_v712_hw/selected cold713a
python3 /workspace/ctd_v713_hw/hardware_cold713.py /workspace/ctd_v712_hw/selected cold713b
python3 /workspace/ctd_v713_hw/hardware_cold713.py /workspace/ctd_v78_hw/v79final cold713b
