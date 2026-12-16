#include "multilabel_margin_loss.h"

template<uint32_t schMode>
__global__ __aicore__ void multilabel_margin_loss(GM_ADDR x, GM_ADDR target, GM_ADDR y,
                                                   GM_ADDR is_target, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(MultilabelMarginLossTilingData);
    GET_TILING_DATA_WITH_STRUCT(MultilabelMarginLossTilingData, p, tiling);
    if constexpr (schMode == MULTILABELMARGINLOSS_TPL_SCH_MODE_3) {
        NsMultilabelMarginLoss::SmallTinyLoss<float> op;
        op.Run(x, target, y, is_target, &p);
    } else if constexpr (schMode == MULTILABELMARGINLOSS_TPL_SCH_MODE_4) {
        NsMultilabelMarginLoss::SmallTinyLoss<half> op;
        op.Run(x, target, y, is_target, &p);
    } else if constexpr (schMode == MULTILABELMARGINLOSS_TPL_SCH_MODE_5) {
        NsMultilabelMarginLoss::SmallTinyLoss<uint16_t> op;
        op.Run(x, target, y, is_target, &p);
    } else if constexpr (schMode == MULTILABELMARGINLOSS_TPL_SCH_MODE_1) {
        NsMultilabelMarginLoss::MultilabelMarginLoss<float> op;
        op.Run(x, target, y, is_target, workspace, &p);
    } else if constexpr (schMode == MULTILABELMARGINLOSS_TPL_SCH_MODE_2) {
        NsMultilabelMarginLoss::MultilabelMarginLoss<uint16_t> op;
        op.Run(x, target, y, is_target, workspace, &p);
    } else {
        NsMultilabelMarginLoss::MultilabelMarginLoss<half> op;
        op.Run(x, target, y, is_target, workspace, &p);
    }
}
