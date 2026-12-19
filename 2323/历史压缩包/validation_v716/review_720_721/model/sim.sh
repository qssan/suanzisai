set -e
t=$1
export ASCEND_CUSTOM_OPP_PATH="$r/$t/code/build/packages/vendors/confusion_transpose_d_custom"
export LD_LIBRARY_PATH="$ASCEND_CUSTOM_OPP_PATH/op_api/lib:$LD_LIBRARY_PATH"
python3 models.py "$t"
msprof op simulator --soc-version=Ascend910B3 --output="$r/prof_$t" --application="$r/base/verify_a/build/sample $r/model_$t/suite.txt 1"
python3 models.py "$t" check
