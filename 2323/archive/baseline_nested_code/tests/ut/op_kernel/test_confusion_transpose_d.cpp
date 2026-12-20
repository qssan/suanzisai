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
    if constexpr (key == CTD_SMALL) {
        ASSERT_EQ(input.size(), plan.total);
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

TEST(ConfusionTransposeDKernel, PublicFloat32BothKernels)
{
    ASSERT_NE(std::getenv("SAMPLE_DIR"), nullptr);
    const std::string root = std::getenv("SAMPLE_DIR");
    const auto x = Read(root + "/input/x.bin", 480);
    const auto golden = Read(root + "/golden/y.bin", 480);
    const ConfusionTransposeDTilingData plan{480, 20, 3, 480, 1, 3, {2, 4, 3}, {240, 20, 80}};
    std::vector<uint8_t> actual;
    Run<CTD_SPANS>(x, plan, golden, actual);
    Run<CTD_STRIDED>(x, plan, golden, actual);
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
TEST(ConfusionTransposeDKernel, CompactByteTilesWithTail)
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
}
}  // namespace
