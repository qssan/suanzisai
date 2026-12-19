#include "multilabel_margin_loss.h"

template<uint32_t schMode>
__global__ __aicore__ void multilabel_margin_loss(GM_ADDR x, GM_ADDR target, GM_ADDR y,
                                                   GM_ADDR is_target, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(MultilabelMarginLossTilingData);
    GET_TILING_DATA_WITH_STRUCT(MultilabelMarginLossTilingData, p, tiling);
    AscendC::TPipe pipe;
    if constexpr (schMode == MULTILABELMARGINLOSS_TPL_SCH_MODE_3) {
        NsMultilabelMarginLoss::SmallTinyLoss<float> op;
        op.Run(x, target, y, is_target, &p, &pipe);
    } else if constexpr (schMode == MULTILABELMARGINLOSS_TPL_SCH_MODE_4) {
        NsMultilabelMarginLoss::SmallTinyLoss<half> op;
        op.Run(x, target, y, is_target, &p, &pipe);
    } else if constexpr (schMode == MULTILABELMARGINLOSS_TPL_SCH_MODE_5) {
        NsMultilabelMarginLoss::SmallTinyLoss<uint16_t> op;
        op.Run(x, target, y, is_target, &p, &pipe);
    } else if constexpr (schMode == MULTILABELMARGINLOSS_TPL_SCH_MODE_6) {
        NsMultilabelMarginLoss::MultilabelMarginLoss<float, 1U> op;
        op.Run(x, target, y, is_target, workspace, &p, &pipe);
    } else if constexpr (schMode == MULTILABELMARGINLOSS_TPL_SCH_MODE_7) {
        NsMultilabelMarginLoss::MultilabelMarginLoss<half, 1U> op;
        op.Run(x, target, y, is_target, workspace, &p, &pipe);
    } else if constexpr (schMode == MULTILABELMARGINLOSS_TPL_SCH_MODE_8) {
        NsMultilabelMarginLoss::MultilabelMarginLoss<uint16_t, 1U> op;
        op.Run(x, target, y, is_target, workspace, &p, &pipe);
    } else if constexpr (schMode == MULTILABELMARGINLOSS_TPL_SCH_MODE_9) {
        NsMultilabelMarginLoss::MultilabelMarginLoss<float, 2U> op;
        op.Run(x, target, y, is_target, workspace, &p, &pipe);
    } else if constexpr (schMode == MULTILABELMARGINLOSS_TPL_SCH_MODE_10) {
        NsMultilabelMarginLoss::MultilabelMarginLoss<half, 2U> op;
        op.Run(x, target, y, is_target, workspace, &p, &pipe);
    } else if constexpr (schMode == MULTILABELMARGINLOSS_TPL_SCH_MODE_11) {
        NsMultilabelMarginLoss::MultilabelMarginLoss<uint16_t, 2U> op;
        op.Run(x, target, y, is_target, workspace, &p, &pipe);
    } else if constexpr (schMode == MULTILABELMARGINLOSS_TPL_SCH_MODE_1) {
        NsMultilabelMarginLoss::MultilabelMarginLoss<float, 0U> op;
        op.Run(x, target, y, is_target, workspace, &p, &pipe);
    } else if constexpr (schMode == MULTILABELMARGINLOSS_TPL_SCH_MODE_2) {
        NsMultilabelMarginLoss::MultilabelMarginLoss<uint16_t, 0U> op;
        op.Run(x, target, y, is_target, workspace, &p, &pipe);
    } else {
        NsMultilabelMarginLoss::MultilabelMarginLoss<half, 0U> op;
        op.Run(x, target, y, is_target, workspace, &p, &pipe);
    }
}
