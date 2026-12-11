source /usr/local/Ascend/cann-9.1.0/set_env.sh
for tag in p6_rawfast p7_noinline; do
 cd /workspace/ctd_v713_hw/$tag/code
 bash build.sh -j4 > /workspace/ctd_v713_hw/$tag-build.log 2>&1
 result=$?; echo $result > /workspace/ctd_v713_hw/$tag-build.exit
 if [ $result != 0 ]; then exit $result; fi
done
