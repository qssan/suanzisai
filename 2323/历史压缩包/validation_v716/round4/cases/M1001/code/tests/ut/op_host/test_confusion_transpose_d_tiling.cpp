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

TEST(ConfusionTransposeDHost, PublicTilingRoutesToIntegerRow)
{
    for (const bool first : {true, false}) {
        const auto output = first ? Tensor<Args>({2, 4, 3, 5}) : Tensor<Args>({2, 3, 4, 5});
        TilingInfo info;
        ASSERT_TRUE(ExecuteTiling(Public(first, output), info));
        ASSERT_EQ(info.tilingDataSize, sizeof(CTDFlat));
        CTDFlat plan{};
        std::memcpy(&plan, info.tilingData.get(), sizeof(plan));
        EXPECT_EQ(info.tilingKey, GET_TPL_TILING_KEY(CTD_ROW));
        EXPECT_EQ(info.workspaceSizes, std::vector<int64_t>({0}));
        EXPECT_EQ(info.blockNum, 1U);
        EXPECT_EQ(plan.totalBytes, 480U);
        EXPECT_EQ(plan.wordBytes, 4U);
        EXPECT_EQ(plan.rank, 3U);
        EXPECT_EQ(plan.kind, 1U);
    }
}

TEST(ConfusionTransposeDHost, SmallDmaAndSmallGatherIsolation)
{
    // 32B-aligned feature run stays on CTD_SMALL DMA path.
    {
        Args args("ConfusionTransposeD", {Tensor<Args>({2, 3, 4, 8})}, {Tensor<Args>({2, 4, 3, 8})},
                  Attrs<Args>({0, 2, 1, 3}, {2, 4, 3, 8}, true), nullptr, 32, 196608, 4096);
        TilingInfo info;
        ASSERT_TRUE(ExecuteTiling(args, info));
        ASSERT_EQ(info.tilingDataSize, sizeof(CTDSmall));
        EXPECT_EQ(info.tilingKey, GET_TPL_TILING_KEY(CTD_SMALL));
    }
    // 20x64 FP32 routes to isolated CTD_SMALL_GATHER.
    {
        Args args("ConfusionTransposeD", {Tensor<Args>({20, 64})}, {Tensor<Args>({64, 20})},
                  Attrs<Args>({1, 0}, {64, 20}, true), nullptr, 32, 196608, 4096);
        TilingInfo info;
        ASSERT_TRUE(ExecuteTiling(args, info));
        ASSERT_EQ(info.tilingDataSize, sizeof(CTDSmall));
        EXPECT_EQ(info.tilingKey, GET_TPL_TILING_KEY(CTD_SMALL_GATHER));
    }
}

TEST(ConfusionTransposeDHost, HostSolvedGridAndCompactFallback)
{
    // 64x64 FP32 routes to CTD_GRID with host-solved Grid metadata.
    {
        Args args("ConfusionTransposeD", {Tensor<Args>({64, 64})}, {Tensor<Args>({64, 64})},
                  Attrs<Args>({1, 0}, {64, 64}, true), nullptr, 32, 196608, 4096);
        TilingInfo info;
        ASSERT_TRUE(ExecuteTiling(args, info));
        ASSERT_EQ(info.tilingDataSize, sizeof(CTDGrid));
        EXPECT_EQ(info.tilingKey, GET_TPL_TILING_KEY(CTD_GRID));
        CTDGrid gt{};
        std::memcpy(&gt, info.tilingData.get(), sizeof(gt));
        EXPECT_EQ(gt.plan.totalBytes, 16384U);
        EXPECT_EQ(gt.plan.runBytes, 4U);
        EXPECT_EQ(gt.plan.axisCount, 2U);
        EXPECT_GT(gt.grid.span, 0U);
        EXPECT_GT(gt.grid.jobs, 0U);
    }
    // Odd 257x131 uint8 fails SelectGridHost and routes cleanly to CTD_COMPACT (64B ABI).
    {
        Args args("ConfusionTransposeD", {Tensor<Args>({257, 131}, ge::DT_UINT8)},
                  {Tensor<Args>({131, 257}, ge::DT_UINT8)},
                  Attrs<Args>({1, 0}, {131, 257}, true), nullptr, 32, 196608, 4096);
        TilingInfo info;
        ASSERT_TRUE(ExecuteTiling(args, info));
        ASSERT_EQ(info.tilingDataSize, sizeof(CTDCompact));
        EXPECT_EQ(info.tilingKey, GET_TPL_TILING_KEY(CTD_COMPACT));
    }
}

TEST(ConfusionTransposeDHost, FragmentedSmallReadUsesRawGather)
{
    Args args("ConfusionTransposeD", {Tensor<Args>({4, 16, 4, 8})}, {Tensor<Args>({4, 4, 16, 8})},
              Attrs<Args>({0, 2, 1, 3}, {4, 4, 16, 8}, true), nullptr, 32, 196608, 4096);
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(args, info));
    ASSERT_EQ(info.tilingDataSize, sizeof(CTDFlat));
    EXPECT_EQ(info.tilingKey, GET_TPL_TILING_KEY(CTD_SEED));
    EXPECT_EQ(info.blockNum, 1U);
    CTDFlat plan{};
    std::memcpy(&plan, info.tilingData.get(), sizeof(plan));
    EXPECT_EQ(plan.wordBytes, 4U);
    EXPECT_EQ(plan.runBytes, 32U);
}

TEST(ConfusionTransposeDHost, RejectsWrongOutputAndWrongType)
{
    TilingInfo info;
    EXPECT_FALSE(ExecuteTiling(Public(false, Tensor<Args>({2, 4, 3, 5})), info));
    EXPECT_FALSE(ExecuteTiling(Public(true, Tensor<Args>({2, 4, 3, 5}, ge::DT_INT32)), info));
}

TEST(ConfusionTransposeDHost, OddByteMatrixUsesIsolatedCastGather)
{
    Args args("ConfusionTransposeD", {Tensor<Args>({13, 65}, ge::DT_UINT8)},
              {Tensor<Args>({65, 13}, ge::DT_UINT8)},
              Attrs<Args>({1, 0}, {65, 13}, true), nullptr, 32, 196608, 4096);
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(args, info));
    ASSERT_EQ(info.tilingDataSize, sizeof(CTDFlat));
    EXPECT_EQ(info.tilingKey, GET_TPL_TILING_KEY(CTD_BYTE));
    EXPECT_EQ(info.blockNum, 1U);
    CTDFlat plan{};
    std::memcpy(&plan, info.tilingData.get(), sizeof(plan));
    EXPECT_EQ(plan.totalBytes, 845U);
    EXPECT_EQ(plan.wordBytes, 1U);
    EXPECT_EQ(plan.rank, 2U);
}

TEST(ConfusionTransposeDHost, WideFeatureOnlyUsesIntegerGather)
{
    Args args("ConfusionTransposeD", {Tensor<Args>({2, 7, 11, 80}, ge::DT_UINT8)},
              {Tensor<Args>({2, 11, 7, 80}, ge::DT_UINT8)},
              Attrs<Args>({0, 2, 1, 3}, {2, 11, 7, 80}, true), nullptr, 32, 196608, 4096);
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(args, info));
    ASSERT_EQ(info.tilingDataSize, sizeof(CTDFlat));
    EXPECT_EQ(info.tilingKey, GET_TPL_TILING_KEY(CTD_ROW));
    CTDFlat plan{};
    std::memcpy(&plan, info.tilingData.get(), sizeof(plan));
    EXPECT_EQ(plan.kind, 1U);
    EXPECT_EQ(plan.runBytes, 80U);
    Args large("ConfusionTransposeD", {Tensor<Args>({2, 7, 11, 100})},
               {Tensor<Args>({2, 11, 7, 100})},
               Attrs<Args>({0, 2, 1, 3}, {2, 11, 7, 100}, true), nullptr, 32, 196608, 4096);
    ASSERT_TRUE(ExecuteTiling(large, info));
    EXPECT_EQ(info.tilingKey, GET_TPL_TILING_KEY(CTD_COMPACT));
}

TEST(ConfusionTransposeDHost, IndependentShortBatchesUseSeparateCores)
{
    Args args("ConfusionTransposeD", {Tensor<Args>({7, 20, 64})}, {Tensor<Args>({7, 64, 20})},
              Attrs<Args>({0, 2, 1}, {7, 64, 20}, true), nullptr, 32, 196608, 4096);
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(args, info));
    ASSERT_EQ(info.tilingDataSize, sizeof(CTDSmall));
    EXPECT_EQ(info.tilingKey, GET_TPL_TILING_KEY(CTD_BATCH));
    EXPECT_EQ(info.blockNum, 7U);
    CTDSmall plan{};
    std::memcpy(&plan, info.tilingData.get(), sizeof(plan));
    EXPECT_EQ(plan.total, 5120U);
    EXPECT_EQ(plan.ubStride, 7U);
    EXPECT_EQ(plan.srcGap, 40U);
    EXPECT_EQ(plan.srcLine, 2U);
    EXPECT_EQ(plan.ubLine, 4U);
    EXPECT_EQ(plan.groups, 7U);
    EXPECT_LE(plan.groups * plan.total * 3U, 184U * 1024U);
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


TEST(ConfusionTransposeDHost, LargeBatchesUseIsolatedAlignmentFallback)
{
    Args args("ConfusionTransposeD", {Tensor<Args>({48, 20, 64}, ge::DT_FLOAT16)},
              {Tensor<Args>({48, 64, 20}, ge::DT_FLOAT16)},
              Attrs<Args>({0, 2, 1}, {48, 64, 20}, true), nullptr, 48, 196608, 4096);
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(args, info));
    EXPECT_EQ(info.tilingKey, GET_TPL_TILING_KEY(CTD_BATCH_LARGE));
    EXPECT_EQ(info.tilingDataSize, sizeof(CTDSmall));
    EXPECT_EQ(info.blockNum, 48U);
}
