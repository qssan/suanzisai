#include "layer_norm_v3.h"

__aicore__ static inline void LoadFastTiling64(LayerNormV3FastTilingData& dst, GM_ADDR tiling)
{
    const __gm__ uint64_t* src = reinterpret_cast<const __gm__ uint64_t*>(tiling);
    uint64_t* out = reinterpret_cast<uint64_t*>(&dst);
    for (uint32_t i = 0; i < 8U; ++i) {
        out[i] = src[i];
    }
}

__aicore__ static inline void LoadFastTilingHeader(LayerNormV3FastTilingData& dst, GM_ADDR tiling)
{
    const __gm__ uint64_t* src = reinterpret_cast<const __gm__ uint64_t*>(tiling);
    uint64_t* out = reinterpret_cast<uint64_t*>(&dst);
    for (uint32_t i = 0; i < sizeof(LayerNormV3FastTilingData) / sizeof(uint64_t); ++i) {
        out[i] = src[i];
    }
}

__aicore__ static inline void LoadColdTilingTail(LayerNormV3TilingData& dst, GM_ADDR tiling)
{
    const __gm__ uint64_t* src = reinterpret_cast<const __gm__ uint64_t*>(tiling);
    uint64_t* out = reinterpret_cast<uint64_t*>(&dst);
    constexpr uint32_t headWords = sizeof(LayerNormV3FastTilingData) / sizeof(uint64_t);
    constexpr uint32_t totalWords = sizeof(LayerNormV3TilingData) / sizeof(uint64_t);
    for (uint32_t i = headWords; i < totalWords; ++i) {
        out[i] = src[i];
    }
}

template<uint32_t schMode>
__global__ __aicore__ void layer_norm_v3(GM_ADDR x, GM_ADDR gamma, GM_ADDR beta, GM_ADDR y,
                                          GM_ADDR mean, GM_ADDR rstd, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(LayerNormV3TilingData);
    if constexpr (schMode == LAYERNORMV3_TPL_SCH_MODE_5) {
        LayerNormV3FastTilingData p;
        LoadFastTiling64(p, tiling);
        NsLayerNormV3::LayerNormV3Tiny<float> op;
        op.RunTiny(x, gamma, beta, y, mean, rstd, &p);
    } else if constexpr (schMode == LAYERNORMV3_TPL_SCH_MODE_6) {
        LayerNormV3FastTilingData p;
        LoadFastTiling64(p, tiling);
        NsLayerNormV3::LayerNormV3Tiny<half> op;
        op.RunTiny(x, gamma, beta, y, mean, rstd, &p);
    } else if constexpr (schMode == LAYERNORMV3_TPL_SCH_MODE_7) {
        LayerNormV3FastTilingData p;
        LoadFastTiling64(p, tiling);
        NsLayerNormV3::LayerNormV3TinyBf16 op;
        op.RunTinyBf16(x, gamma, beta, y, mean, rstd, &p);
    } else if constexpr (schMode == LAYERNORMV3_TPL_SCH_MODE_8) {
        LayerNormV3FastTilingData p;
        LoadFastTiling64(p, tiling);
        NsLayerNormV3::MixedTiny<half> op;
        op.RunTiny(x, gamma, beta, y, mean, rstd, &p);
    } else if constexpr (schMode == LAYERNORMV3_TPL_SCH_MODE_9) {
        LayerNormV3FastTilingData p;
        LoadFastTiling64(p, tiling);
        NsLayerNormV3::MixedTinyBf16 op;
        op.RunTinyBf16(x, gamma, beta, y, mean, rstd, &p);
    } else if constexpr (schMode == LAYERNORMV3_TPL_SCH_MODE_10) {
        LayerNormV3TilingData p;
        LoadFastTilingHeader(p, tiling);
        NsLayerNormV3::LayerNormV3<half> op;
        op.RunHalfSplit(x, gamma, beta, y, mean, rstd, workspace, &p);
    } else if constexpr (schMode == LAYERNORMV3_TPL_SCH_MODE_11) {
        LayerNormV3FastTilingData p;
        LoadFastTiling64(p, tiling);
#if !defined(ASCENDC_CPU_DEBUG) || ASCENDC_CPU_DEBUG != 1
        NsLayerNormV3::RawFold<false>(x, gamma, beta, y, mean, rstd, p);
#else
        NsLayerNormV3::LayerNormV3TinyBf16 op;
        op.RunTinyBf16(x, gamma, beta, y, mean, rstd, &p);
#endif
    } else if constexpr (schMode == LAYERNORMV3_TPL_SCH_MODE_12) {
        LayerNormV3FastTilingData p;
        LoadFastTiling64(p, tiling);
#if !defined(ASCENDC_CPU_DEBUG) || ASCENDC_CPU_DEBUG != 1
        NsLayerNormV3::RawFold<true>(x, gamma, beta, y, mean, rstd, p);
#else
        NsLayerNormV3::MixedTinyBf16 op;
        op.RunTinyBf16(x, gamma, beta, y, mean, rstd, &p);
#endif
    } else if constexpr (schMode == LAYERNORMV3_TPL_SCH_MODE_1) {
        LayerNormV3FastTilingData p;
        LoadFastTilingHeader(p, tiling);
        NsLayerNormV3::LayerNormV3<float> op;
        op.RunFast<0>(x, gamma, beta, y, mean, rstd, workspace, &p);
    } else if constexpr (schMode == LAYERNORMV3_TPL_SCH_MODE_2) {
        LayerNormV3FastTilingData p;
        LoadFastTilingHeader(p, tiling);
        NsLayerNormV3::LayerNormV3<half> op;
        op.RunFast<0>(x, gamma, beta, y, mean, rstd, workspace, &p);
    } else if constexpr (schMode == LAYERNORMV3_TPL_SCH_MODE_3) {
        LayerNormV3FastTilingData p;
        LoadFastTilingHeader(p, tiling);
        NsLayerNormV3::LayerNormV3<uint16_t> op;
        op.RunFast<1>(x, gamma, beta, y, mean, rstd, workspace, &p);
    } else {
        LayerNormV3TilingData p;
        LoadFastTilingHeader(p, tiling);
        if (p.expanded || p.rowBroadcastParams == 1U || (p.rowBroadcastParams == 0U && (!p.width || (p.gammaPeriod != 1ULL && p.gammaPeriod != p.width) || (p.betaPeriod != 1ULL && p.betaPeriod != p.width)))) {
            LoadColdTilingTail(p, tiling);
        }
        if constexpr (schMode == LAYERNORMV3_TPL_SCH_MODE_4) {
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
}
