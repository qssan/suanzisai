#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "multilabel_margin_loss_tiling_data.h"
#include "multilabel_margin_loss_tiling_key.h"
using namespace AscendC;
// Transfer-floor experiment only. p.tile carries element bytes in this clone.
template<uint32_t schMode>
__global__ __aicore__ void multilabel_margin_loss(GM_ADDR xp, GM_ADDR tp, GM_ADDR yp,
    GM_ADDR cp, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(MultilabelMarginLossTilingData);
    GET_TILING_DATA_WITH_STRUCT(MultilabelMarginLossTilingData, p, tiling);
#if !defined(ASCENDC_CPU_DEBUG) || ASCENDC_CPU_DEBUG != 1
    if (GetBlockIdx() != 0U || !p.rows || !p.classes || p.classes != p.labels ||
        p.rows > 16ULL || p.classes > 128ULL || p.rows * p.classes > 512ULL ||
        (p.tile != 2ULL && p.tile != 4ULL)) return;
    const uint32_t ne = static_cast<uint32_t>(p.rows * p.classes);
    const uint32_t nx = ne * static_cast<uint32_t>(p.tile);
    const uint32_t ny = static_cast<uint32_t>((p.reduction ? 1ULL : p.rows) * p.tile);
    auto x = (__ubuf__ uint8_t*)uint64_t(256U);
    auto labels = (__ubuf__ uint8_t*)uint64_t(2304U);
    copy_gm_to_ubuf_align_b8(x, (__gm__ uint8_t*)xp, 0, 1, nx, 0, 0, 0, 0);
    copy_gm_to_ubuf_align_b8(labels, (__gm__ uint8_t*)tp, 0, 1, ne * 4U, 0, 0, 0, 0);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0); wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    ((__ubuf__ int32_t*)labels)[0] = 0;
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm_align_b8((__gm__ uint8_t*)cp, labels, 0, 1, ne * 4U, 0, 0, 0, 0);
    copy_ubuf_to_gm_align_b8((__gm__ uint8_t*)yp, x, 0, 1, ny, 0, 0, 0, 0);
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0); wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
#endif
}
