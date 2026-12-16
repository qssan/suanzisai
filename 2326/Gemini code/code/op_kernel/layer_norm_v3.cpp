#include "layer_norm_v3.h"

template<uint32_t schMode>
__global__ __aicore__ void layer_norm_v3(GM_ADDR x, GM_ADDR gamma, GM_ADDR beta, GM_ADDR y,
                                          GM_ADDR mean, GM_ADDR rstd, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(LayerNormV3TilingData);
    GET_TILING_DATA_WITH_STRUCT(LayerNormV3TilingData, p, tiling);
    if constexpr (schMode == LAYERNORMV3_TPL_SCH_MODE_1) {
        NsLayerNormV3::LayerNormV3<float> op;
        op.RunFast(x, gamma, beta, y, mean, rstd, workspace, &p);
    } else if constexpr (schMode == LAYERNORMV3_TPL_SCH_MODE_2) {
        NsLayerNormV3::LayerNormV3<half> op;
        op.RunFast(x, gamma, beta, y, mean, rstd, workspace, &p);
    } else if constexpr (schMode == LAYERNORMV3_TPL_SCH_MODE_3) {
        NsLayerNormV3::LayerNormV3<uint16_t> op;
        op.RunFast(x, gamma, beta, y, mean, rstd, workspace, &p);
    } else if constexpr (schMode == LAYERNORMV3_TPL_SCH_MODE_4) {
        NsLayerNormV3::LayerNormV3<float> op;
        op.Run(x, gamma, beta, y, mean, rstd, workspace, &p);
    } else if (p.bf16) {
        NsLayerNormV3::LayerNormV3<uint16_t> op;
        op.Run(x, gamma, beta, y, mean, rstd, workspace, &p);
    } else {
        NsLayerNormV3::LayerNormV3<half> op;
        op.Run(x, gamma, beta, y, mean, rstd, workspace, &p);
    }
}
