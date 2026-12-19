#include "multilabel_margin_loss.h"

template<uint32_t schMode>
__global__ __aicore__ void multilabel_margin_loss(GM_ADDR x, GM_ADDR target, GM_ADDR y,
                                                   GM_ADDR is_target, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(MultilabelMarginLossTilingData);
    GET_TILING_DATA_WITH_STRUCT(MultilabelMarginLossTilingData, p, tiling);
    if constexpr (schMode == MULTILABELMARGINLOSS_TPL_SCH_MODE_3) {
        if (p.classes <= 16ULL && p.rows <= 64ULL && p.rows * p.classes <= 512ULL && p.rows * p.labels <= 512ULL) {
            NsMultilabelMarginLoss::StageTiny<float>(x, target, y, is_target, p);
        } else {
            AscendC::TPipe pipe;
            NsMultilabelMarginLoss::SmallTinyLoss<float> op;
            op.Run(x, target, y, is_target, &p, &pipe);
        }
    } else if constexpr (schMode == MULTILABELMARGINLOSS_TPL_SCH_MODE_4) {
        if (p.classes <= 16ULL && p.rows <= 64ULL && p.rows * p.classes <= 512ULL && p.rows * p.labels <= 512ULL) {
            NsMultilabelMarginLoss::StageTiny<half>(x, target, y, is_target, p);
        } else {
            AscendC::TPipe pipe;
            NsMultilabelMarginLoss::SmallTinyLoss<half> op;
            op.Run(x, target, y, is_target, &p, &pipe);
        }
    } else if constexpr (schMode == MULTILABELMARGINLOSS_TPL_SCH_MODE_5) {
        if (p.classes <= 16ULL && p.rows <= 64ULL && p.rows * p.classes <= 512ULL && p.rows * p.labels <= 512ULL) {
            NsMultilabelMarginLoss::StageTiny<uint16_t>(x, target, y, is_target, p);
        } else {
            AscendC::TPipe pipe;
            NsMultilabelMarginLoss::SmallTinyLoss<uint16_t> op;
            op.Run(x, target, y, is_target, &p, &pipe);
        }
    } else if constexpr (schMode == MULTILABELMARGINLOSS_TPL_SCH_MODE_6) {
        AscendC::TPipe pipe;
        NsMultilabelMarginLoss::MultilabelMarginLoss<float, 1U> op;
        op.Run(x, target, y, is_target, workspace, &p, &pipe);
    } else if constexpr (schMode == MULTILABELMARGINLOSS_TPL_SCH_MODE_7) {
        AscendC::TPipe pipe;
        NsMultilabelMarginLoss::MultilabelMarginLoss<half, 1U> op;
        op.Run(x, target, y, is_target, workspace, &p, &pipe);
    } else if constexpr (schMode == MULTILABELMARGINLOSS_TPL_SCH_MODE_8) {
        AscendC::TPipe pipe;
        NsMultilabelMarginLoss::MultilabelMarginLoss<uint16_t, 1U> op;
        op.Run(x, target, y, is_target, workspace, &p, &pipe);
    } else if constexpr (schMode == MULTILABELMARGINLOSS_TPL_SCH_MODE_9) {
        AscendC::TPipe pipe;
        NsMultilabelMarginLoss::MultilabelMarginLoss<float, 2U> op;
        op.Run(x, target, y, is_target, workspace, &p, &pipe);
    } else if constexpr (schMode == MULTILABELMARGINLOSS_TPL_SCH_MODE_10) {
        AscendC::TPipe pipe;
        NsMultilabelMarginLoss::MultilabelMarginLoss<half, 2U> op;
        op.Run(x, target, y, is_target, workspace, &p, &pipe);
    } else if constexpr (schMode == MULTILABELMARGINLOSS_TPL_SCH_MODE_11) {
        AscendC::TPipe pipe;
        NsMultilabelMarginLoss::MultilabelMarginLoss<uint16_t, 2U> op;
        op.Run(x, target, y, is_target, workspace, &p, &pipe);
    } else if constexpr (schMode == MULTILABELMARGINLOSS_TPL_SCH_MODE_1) {
        AscendC::TPipe pipe;
        NsMultilabelMarginLoss::MultilabelMarginLoss<float, 0U> op;
        op.Run(x, target, y, is_target, workspace, &p, &pipe);
    } else if constexpr (schMode == MULTILABELMARGINLOSS_TPL_SCH_MODE_2) {
        AscendC::TPipe pipe;
        NsMultilabelMarginLoss::MultilabelMarginLoss<uint16_t, 0U> op;
        op.Run(x, target, y, is_target, workspace, &p, &pipe);
    } else {
        AscendC::TPipe pipe;
        NsMultilabelMarginLoss::MultilabelMarginLoss<half, 0U> op;
        op.Run(x, target, y, is_target, workspace, &p, &pipe);
    }
}
