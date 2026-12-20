#include <cstring>
#include <gtest/gtest.h>
#include "tiling_case_executor.h"
#include "infershape_case_executor.h"
#include "confusion_transpose_d_tiling_data.h"
#include "confusion_transpose_d_tiling_key.h"

namespace {
using Args = gert::TilingContextPara;
using Infer = gert::InfershapeContextPara;
using Value = Ops::Math::AnyValue;
using Dims = std::vector<int64_t>;

template<class Context>
std::vector<typename Context::OpAttr> Attrs(const Dims& perm, const Dims& shape, bool first)
{
    return {{"perm", Value::CreateFrom<Dims>(perm)}, {"shape", Value::CreateFrom<Dims>(shape)},
            {"transpose_first", Value::CreateFrom<bool>(first)}};
}

template<class Context>
typename Context::TensorDescription Tensor(std::initializer_list<int64_t> dims, ge::DataType type = ge::DT_FLOAT)
{
    return {gert::StorageShape{dims, dims}, type, ge::FORMAT_ND};
}

Args Public(bool first, const Args::TensorDescription& y)
{
    return Args("ConfusionTransposeD", {Tensor<Args>({2, 3, 4, 5})}, {y},
                Attrs<Args>({0, 2, 1, 3}, {2, 4, 3, 5}, first), nullptr, 64, 262144, 4096);
}

TEST(ConfusionTransposeDHost, PublicTilingAndReverseOrder)
{
    for (const bool first : {true, false}) {
        const auto output = first ? Tensor<Args>({2, 4, 3, 5}) : Tensor<Args>({2, 3, 4, 5});
        TilingInfo info;
        ASSERT_TRUE(ExecuteTiling(Public(first, output), info));
        ASSERT_EQ(info.tilingDataSize, sizeof(CTDSmall));
        CTDSmall plan{};
        std::memcpy(&plan, info.tilingData.get(), sizeof(plan));
        EXPECT_EQ(info.tilingKey, GET_TPL_TILING_KEY(CTD_SMALL));
        EXPECT_EQ(info.workspaceSizes, std::vector<int64_t>({0}));
        EXPECT_EQ(info.blockNum, 1U);
        EXPECT_EQ(plan.total, 480U);
        EXPECT_EQ(plan.tile, 768U);
        EXPECT_EQ(plan.run, 20U);
        EXPECT_EQ(plan.groups, 2U);
        EXPECT_EQ(plan.lines, 3U);
        EXPECT_EQ(plan.blocks, 4U);
        EXPECT_EQ(plan.srcGap, first ? 0U : 40U);
        EXPECT_EQ(plan.srcLine, first ? 80U : 20U);
        EXPECT_EQ(plan.ubLine, first ? 32U : 128U);
        EXPECT_EQ(plan.ubStride, first ? 2U : 0U);
    }
}

TEST(ConfusionTransposeDHost, CompactMatrixPlan)
{
    Args args("ConfusionTransposeD", {Tensor<Args>({64, 64})}, {Tensor<Args>({64, 64})},
              Attrs<Args>({1, 0}, {64, 64}, true), nullptr, 32, 196608, 4096);
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(args, info));
    ASSERT_EQ(info.tilingDataSize, sizeof(CTDCompact));
    EXPECT_EQ(info.tilingKey, GET_TPL_TILING_KEY(CTD_COMPACT));
    CTDCompact plan{};
    std::memcpy(&plan, info.tilingData.get(), sizeof(plan));
    EXPECT_EQ(plan.totalBytes, 16384U);
    EXPECT_EQ(plan.runBytes, 4U);
    ASSERT_EQ(plan.axisCount, 2U);
    EXPECT_EQ(plan.extent[0], 64U);
    EXPECT_EQ(plan.extent[1], 64U);
    EXPECT_EQ(plan.srcStride[0], 4U);
    EXPECT_EQ(plan.srcStride[1], 256U);
}

TEST(ConfusionTransposeDHost, RejectsWrongOutputAndWrongType)
{
    TilingInfo info;
    EXPECT_FALSE(ExecuteTiling(Public(false, Tensor<Args>({2, 4, 3, 5})), info));
    EXPECT_FALSE(ExecuteTiling(Public(true, Tensor<Args>({2, 4, 3, 5}, ge::DT_INT32)), info));
}

TEST(ConfusionTransposeDHost, RankChangeNegativeAxesAndInvalidAttributes)
{
    Infer first("ConfusionTransposeD", {Tensor<Infer>({2, 3, 4})}, {Tensor<Infer>({4, 6})},
                Attrs<Infer>({1, -1, 0}, {4, -1}, true));
    ExecuteTestCase(first, ge::GRAPH_SUCCESS, {{4, 6}});
    Infer last("ConfusionTransposeD", {Tensor<Infer>({2, 3, 4})}, {Tensor<Infer>({6, 4})},
               Attrs<Infer>({-1, -2}, {4, -1}, false));
    ExecuteTestCase(last, ge::GRAPH_SUCCESS, {{6, 4}});
    Infer bad("ConfusionTransposeD", {Tensor<Infer>({2, 3})}, {Tensor<Infer>({6})},
              Attrs<Infer>({0, -2}, {6}, true));
    ExecuteTestCase(bad, ge::GRAPH_FAILED);
}
}  // namespace
