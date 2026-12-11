set -e
source /usr/local/Ascend/cann-9.1.0/set_env.sh
for variant in p1_lean p2_split; do
 cd /workspace/ctd_v713_hw/$variant/code
 bash build.sh -j4 > /workspace/ctd_v713_hw/$variant-build.log 2>&1
done
