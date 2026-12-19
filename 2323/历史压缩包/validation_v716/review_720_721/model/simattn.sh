set -e
t=$1
export ASCEND_CUSTOM_OPP_PATH="$r/$t/code/build/packages/vendors/confusion_transpose_d_custom"
export LD_LIBRARY_PATH="$ASCEND_CUSTOM_OPP_PATH/op_api/lib:$LD_LIBRARY_PATH"
i="attn_$t"
python3 modelsattn.py "$i"
msprof op simulator --soc-version=Ascend910B3 --output="$r/prof_$i" --application="$r/base/verify_a/build/sample $r/model_$i/suite.txt 1"
python3 modelsattn.py "$i" check
