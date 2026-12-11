#include "confusion_transpose_d_tiling.h"
#include "../../../op_kernel/confusion_transpose_d.cpp"
#include <gtest/gtest.h>
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <new>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
class GmBuffer {
public:
    explicit GmBuffer(size_t size) : ptr(static_cast<uint8_t*>(AscendC::GmAlloc(std::max<size_t>(size, 32))))
    {
        if (ptr == nullptr) throw std::bad_alloc();
    }
    ~GmBuffer() { AscendC::GmFree(ptr); }
    GmBuffer(const GmBuffer&) = delete;
    GmBuffer& operator=(const GmBuffer&) = delete;
    uint8_t* ptr;
};

std::vector<uint8_t> Read(const std::string& path, size_t bytes)
{
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file || file.tellg() != static_cast<std::streamoff>(bytes)) throw std::runtime_error(path);
    file.seekg(0);
    std::vector<uint8_t> result(bytes);
    if (bytes && !file.read(reinterpret_cast<char*>(result.data()), bytes)) throw std::runtime_error(path);
    return result;
}

template<uint32_t key, class Plan>
void Run(const std::vector<uint8_t>& input, const Plan& plan,
         const std::vector<uint8_t>& golden, std::vector<uint8_t>& actual)
{
    ASSERT_EQ(input.size(), golden.size());
    uint32_t blocks = 1;
    if constexpr (key == CTD_BATCH) {
        blocks = plan.small.ubStride;
        ASSERT_EQ(input.size(), uint64_t(plan.small.total) * blocks);
    } else if constexpr (key == CTD_SMALL || key == CTD_SMALL_GATHER) {
        ASSERT_EQ(input.size(), uint64_t(plan.total) * blocks);
    } else if constexpr (key == CTD_FLAT || key == CTD_ROW || key == CTD_SEED || key == CTD_BYTE) {
        ASSERT_EQ(input.size(), plan.totalBytes);
    } else if constexpr (key == CTD_GRID) {
        ASSERT_EQ(input.size(), plan.plan.totalBytes);
        blocks = plan.plan.blockCount;
    } else {
        ASSERT_EQ(input.size(), plan.totalBytes);
        blocks = plan.blockCount;
    }
    GmBuffer x(input.size()), y(golden.size() + 64), tile(sizeof(plan)), workspace(32);
    std::memcpy(tile.ptr, &plan, sizeof(plan));
    if (!input.empty()) std::memcpy(x.ptr, input.data(), input.size());
    std::memset(y.ptr, 0xb5, golden.size() + 64);
    ICPU_SET_TILING_KEY(key);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF((confusion_transpose_d<key>), blocks, x.ptr, y.ptr + 32, workspace.ptr, tile.ptr);
    actual.assign(y.ptr + 32, y.ptr + 32 + golden.size());
    EXPECT_EQ(actual, golden);
    const auto guard = [](uint8_t v) { return v == 0xb5; };
    EXPECT_TRUE(std::all_of(y.ptr, y.ptr + 32, guard));
    EXPECT_TRUE(std::all_of(y.ptr + 32 + golden.size(), y.ptr + 64 + golden.size(), guard));
}

TEST(ConfusionTransposeDKernel, PublicFloat32AllIsolatedPaths)
{
    ASSERT_NE(std::getenv("SAMPLE_DIR"), nullptr);
    const std::string root = std::getenv("SAMPLE_DIR");
    const auto x = Read(root + "/input/x.bin", 480);
    const auto golden = Read(root + "/golden/y.bin", 480);
    const ConfusionTransposeDTilingData plan{480, 20, 3, 480, 1, 3, {2, 4, 3}, {240, 20, 80}};
    std::vector<uint8_t> actual;
    Run<CTD_SPANS>(x, plan, golden, actual);
    Run<CTD_STRIDED>(x, plan, golden, actual);
    const CTDFlat flat{480, 4, 3, 120, {60, -220, 160}, {1.0f/5, 1.0f/15, 1.0f/60}};
    Run<CTD_FLAT>(x, flat, golden, actual);
    CTDFlat row{};
    row.totalBytes = 480; row.wordBytes = 4; row.tileWords = 128;
    row.kind = 1; row.rank = 3; row.runBytes = 20;
    row.extent[0] = 2; row.extent[1] = 4; row.extent[2] = 3;
    row.srcStride[0] = 240; row.srcStride[1] = 20; row.srcStride[2] = 80;
    Run<CTD_ROW>(x, row, golden, actual);
    const CTDSmall small{480, 768, 20, 0, 80, 32, 2, 3, 4, 2};
    Run<CTD_SMALL>(x, small, golden, actual);
    std::ofstream file(root + "/output/y.bin", std::ios::binary);
    ASSERT_TRUE(file.write(reinterpret_cast<const char*>(actual.data()), actual.size()));
}

TEST(ConfusionTransposeDKernel, OddByteMatrixOverMultipleCores)
{
    constexpr uint32_t rows = 257, cols = 131;
    std::vector<uint8_t> x(rows * cols), golden(x.size()), actual;
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t c = 0; c < cols; ++c) {
            x[r * cols + c] = static_cast<uint8_t>(r * 73 + c * 11);
            golden[c * rows + r] = x[r * cols + c];
        }
    }
    const ConfusionTransposeDTilingData plan{x.size(), 1, 2, 1024, 3, 32, {cols, rows}, {1, cols}};
    Run<CTD_SPANS>(x, plan, golden, actual);
    Run<CTD_STRIDED>(x, plan, golden, actual);
}

TEST(ConfusionTransposeDKernel, BatchedSmallGatherUnalignedOwnershipFallback)
{
    constexpr uint32_t batches = 7, rows = 20, cols = 64, word = 4;
    std::vector<uint8_t> x(batches * rows * cols * word), golden(x.size()), actual;
    for (uint32_t i = 0; i < x.size(); ++i) x[i] = static_cast<uint8_t>(i * 73 + i / 256);
    for (uint32_t b = 0; b < batches; ++b)
        for (uint32_t r = 0; r < rows; ++r)
            for (uint32_t c = 0; c < cols; ++c)
                std::memcpy(golden.data() + ((b * cols + c) * rows + r) * word,
                            x.data() + ((b * rows + r) * cols + c) * word, word);
    CTDBatch plan{};
    plan.small = CTDSmall{rows * cols * word, 188 * 1024, word, 0, 0, 0,
                          1, rows, cols, batches};
    plan.fallback.totalBytes = x.size(); plan.fallback.wordBytes = word;
    plan.fallback.kind = 1; plan.fallback.rank = 3; plan.fallback.runBytes = word;
    plan.fallback.extent[0] = batches; plan.fallback.extent[1] = cols; plan.fallback.extent[2] = rows;
    plan.fallback.srcStride[0] = rows * cols * word;
    plan.fallback.srcStride[1] = word; plan.fallback.srcStride[2] = cols * word;
    Run<CTD_BATCH>(x, plan, golden, actual);
}

TEST(ConfusionTransposeDKernel, ByteGatherPreservesEveryPayloadValue)
{
    constexpr uint32_t rows = 13, cols = 65;
    std::vector<uint8_t> x(rows * cols), golden(x.size()), actual;
    for (uint32_t i = 0; i < x.size(); ++i) x[i] = static_cast<uint8_t>(i);
    for (uint32_t r = 0; r < rows; ++r)
        for (uint32_t c = 0; c < cols; ++c) golden[c * rows + r] = x[r * cols + c];
    CTDFlat plan{};
    plan.totalBytes = rows * cols; plan.wordBytes = 1; plan.tileWords = rows * cols;
    plan.axisCount = 2; plan.coefficient[0] = 128; plan.coefficient[1] = -1688;
    plan.inverse[0] = 1.0f; plan.inverse[1] = 1.0f / rows;
    plan.rank = 2; plan.runBytes = 1;
    plan.extent[0] = cols; plan.extent[1] = rows;
    plan.srcStride[0] = 1; plan.srcStride[1] = cols;
    Run<CTD_BYTE>(x, plan, golden, actual);
}

TEST(ConfusionTransposeDKernel, CompactByteTilesWithTailAndGridFallback)
{
    constexpr uint32_t rows = 73, cols = 97;
    std::vector<uint8_t> x(rows * cols), golden(x.size()), actual;
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t c = 0; c < cols; ++c) {
            x[r * cols + c] = static_cast<uint8_t>(r * 43 + c * 19);
            golden[c * rows + r] = x[r * cols + c];
        }
    }
    const CTDCompact plan{rows * cols, 1, 2, 16384, 1, rows, 4, 0, {cols, rows}, {1, cols}};
    Run<CTD_COMPACT>(x, plan, golden, actual);

    // Multi-core CTD_GRID with y + 32 (non-512B-aligned) exercises RunCompactFallback safely.
    constexpr uint32_t gRows = 128, gCols = 128;
    std::vector<uint8_t> gx(gRows * gCols * 2), gGolden(gx.size()), gActual;
    for (uint32_t r = 0; r < gRows; ++r) {
        for (uint32_t c = 0; c < gCols; ++c) {
            gx[(r * gCols + c) * 2] = static_cast<uint8_t>(r * 17 + c);
            gx[(r * gCols + c) * 2 + 1] = static_cast<uint8_t>(r + c * 23);
            gGolden[(c * gRows + r) * 2] = gx[(r * gCols + c) * 2];
            gGolden[(c * gRows + r) * 2 + 1] = gx[(r * gCols + c) * 2 + 1];
        }
    }
    const CTDCompact gPlan{static_cast<uint32_t>(gx.size()), 2, 2, 32768, 2, 128, 4, 0,
                           {gCols, gRows}, {2, gCols * 2}};
    const CTDGridMeta gMeta{128, 64, 128, 128, 2, 2, 256, 1, 32, 1};
    Run<CTD_GRID>(gx, CTDGrid{gPlan, gMeta}, gGolden, gActual);
}
}  // namespace

