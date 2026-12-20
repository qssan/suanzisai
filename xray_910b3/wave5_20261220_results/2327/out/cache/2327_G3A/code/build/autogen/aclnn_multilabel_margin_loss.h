
/*
 * calution: this file was generated automaticlly donot change it.
*/

#ifndef ACLNN_MULTILABEL_MARGIN_LOSS_H_
#define ACLNN_MULTILABEL_MARGIN_LOSS_H_

#include "aclnn/acl_meta.h"

#ifdef __cplusplus
extern "C" {
#endif

/* funtion: aclnnMultilabelMarginLossGetWorkspaceSize
 * parameters :
 * x : required
 * target : required
 * reductionOptional : optional
 * yOut : required
 * isTargetOut : required
 * workspaceSize : size of workspace(output).
 * executor : executor context(output).
 */
__attribute__((visibility("default")))
aclnnStatus aclnnMultilabelMarginLossGetWorkspaceSize(
    const aclTensor *x,
    const aclTensor *target,
    char *reductionOptional,
    const aclTensor *yOut,
    const aclTensor *isTargetOut,
    uint64_t *workspaceSize,
    aclOpExecutor **executor);

/* funtion: aclnnMultilabelMarginLoss
 * parameters :
 * workspace : workspace memory addr(input).
 * workspaceSize : size of workspace(input).
 * executor : executor context(input).
 * stream : acl stream.
 */
__attribute__((visibility("default")))
aclnnStatus aclnnMultilabelMarginLoss(
    void *workspace,
    uint64_t workspaceSize,
    aclOpExecutor *executor,
    aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif
