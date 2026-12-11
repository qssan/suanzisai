set -e
source /usr/local/Ascend/cann-9.1.0/set_env.sh
for tag in p4_tiny p5_raw; do
 cd /workspace/ctd_v713_hw/$tag/code
 bash build.sh -j4 > /workspace/ctd_v713_hw/$tag-build.log 2>&1
done
