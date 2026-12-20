// Native Ascend 910B ACLNN benchmark + alignment-stress + BF16 precision probe for 2326 LayerNormV3
// Build against op build_out via run_910b_bench.sh
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "acl/acl.h"
#include "aclnnop/aclnn_layer_norm_v3.h"

#define ACL_CHECK(expr)                                                                 \
    do {                                                                                \
        aclError _st = (expr);                                                          \
        if (_st != ACL_SUCCESS) {                                                       \
            fprintf(stderr, "ACL ERROR %d at %s:%d: %s\n", (int)_st, __FILE__, __LINE__, #expr); \
            throw std::runtime_error("ACL call failed");                                \
        }                                                                               \
    } while (0)

struct BenchCase {
    std::string name;
    std::vector<int64_t> xShape;
    std::vector<int64_t> gShape;
    std::vector<int64_t> bShape;
    int64_t normAxis;
    int64_t paramAxis;
    aclDataType dtype;
    size_t gmBiasBytes; // 0 = 512B aligned, 2/4/16/32 = unaligned pointer stress
};

static size_t ElemSize(aclDataType dt) {
    return (dt == ACL_FLOAT) ? 4 : 2;
}

static uint16_t FloatToBf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    uint32_t r = u + 0x7fffU + ((u >> 16) & 1U);
    return static_cast<uint16_t>(r >> 16);
}

static float Bf16ToFloat(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

static float RoundBf16(float f) {
    return Bf16ToFloat(FloatToBf16(f));
}

static std::vector<int64_t> CalcStrides(const std::vector<int64_t>& shape) {
    std::vector<int64_t> st(shape.size(), 1);
    for (int i = static_cast<int>(shape.size()) - 2; i >= 0; --i) {
        st[i] = st[i + 1] * shape[i + 1];
    }
    return st;
}

static int64_t Numel(const std::vector<int64_t>& shape) {
    int64_t n = 1;
    for (auto d : shape) n *= d;
    return n;
}

static aclTensor* MakeTensor(const std::vector<int64_t>& shape, aclDataType dt, void* devPtr) {
    auto st = CalcStrides(shape);
    return aclCreateTensor(shape.data(), shape.size(), dt, st.data(), 0, ACL_FORMAT_ND,
                           shape.data(), shape.size(), devPtr);
}

static void RunOneCase(const BenchCase& tc, aclrtStream stream, int warmup, int iters, bool filterMsprof) {
    if (filterMsprof) {
        warmup = 2;
        iters = 3;
    }
    const size_t es = ElemSize(tc.dtype);
    const int64_t xN = Numel(tc.xShape);
    const int64_t gN = Numel(tc.gShape);
    const int64_t bN = Numel(tc.bShape);

    std::vector<int64_t> statShape = tc.xShape;
    for (size_t i = static_cast<size_t>(tc.normAxis); i < statShape.size(); ++i) statShape[i] = 1;
    const int64_t sN = Numel(statShape);

    std::mt19937 rng(2326);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);

    std::vector<uint8_t> hX(xN * es), hG(gN * es), hB(bN * es);
    for (int64_t i = 0; i < xN; ++i) {
        float v = dist(rng);
        if (tc.dtype == ACL_FLOAT) std::memcpy(hX.data() + i * 4, &v, 4);
        else { uint16_t u = (tc.dtype == ACL_BF16) ? FloatToBf16(v) : static_cast<uint16_t>(0x3c00); std::memcpy(hX.data() + i * 2, &u, 2); }
    }
    for (int64_t i = 0; i < gN; ++i) {
        float v = 0.5f + 0.5f * dist(rng);
        if (tc.dtype == ACL_FLOAT) std::memcpy(hG.data() + i * 4, &v, 4);
        else { uint16_t u = (tc.dtype == ACL_BF16) ? FloatToBf16(v) : static_cast<uint16_t>(0x3c00); std::memcpy(hG.data() + i * 2, &u, 2); }
    }
    for (int64_t i = 0; i < bN; ++i) {
        float v = 0.1f * dist(rng);
        if (tc.dtype == ACL_FLOAT) std::memcpy(hB.data() + i * 4, &v, 4);
        else { uint16_t u = (tc.dtype == ACL_BF16) ? FloatToBf16(v) : static_cast<uint16_t>(0x0000); std::memcpy(hB.data() + i * 2, &u, 2); }
    }

    const size_t pad = tc.gmBiasBytes + 64;
    void *rawX = nullptr, *rawG = nullptr, *rawB = nullptr, *rawY = nullptr, *rawM = nullptr, *rawR = nullptr;
    ACL_CHECK(aclrtMalloc(&rawX, xN * es + pad, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc(&rawG, gN * es + pad, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc(&rawB, bN * es + pad, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc(&rawY, xN * es + pad, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc(&rawM, sN * es + pad, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc(&rawR, sN * es + pad, ACL_MEM_MALLOC_HUGE_FIRST));

    auto* dX = static_cast<uint8_t*>(rawX) + tc.gmBiasBytes;
    auto* dG = static_cast<uint8_t*>(rawG) + tc.gmBiasBytes;
    auto* dB = static_cast<uint8_t*>(rawB) + tc.gmBiasBytes;
    auto* dY = static_cast<uint8_t*>(rawY) + tc.gmBiasBytes;
    auto* dM = static_cast<uint8_t*>(rawM) + tc.gmBiasBytes;
    auto* dR = static_cast<uint8_t*>(rawR) + tc.gmBiasBytes;

    ACL_CHECK(aclrtMemcpy(dX, xN * es, hX.data(), xN * es, ACL_MEMCPY_HOST_TO_DEVICE));
    ACL_CHECK(aclrtMemcpy(dG, gN * es, hG.data(), gN * es, ACL_MEMCPY_HOST_TO_DEVICE));
    ACL_CHECK(aclrtMemcpy(dB, bN * es, hB.data(), bN * es, ACL_MEMCPY_HOST_TO_DEVICE));

    aclTensor* tX = MakeTensor(tc.xShape, tc.dtype, dX);
    aclTensor* tG = MakeTensor(tc.gShape, tc.dtype, dG);
    aclTensor* tB = MakeTensor(tc.bShape, tc.dtype, dB);
    aclTensor* tY = MakeTensor(tc.xShape, tc.dtype, dY);
    aclTensor* tM = MakeTensor(statShape, tc.dtype, dM);
    aclTensor* tR = MakeTensor(statShape, tc.dtype, dR);

    uint64_t wsSize = 0;
    aclOpExecutor* exec = nullptr;
    ACL_CHECK(aclnnLayerNormV3GetWorkspaceSize(tX, tG, tB, tc.normAxis, tc.paramAxis, 1e-5, tY, tM, tR, &wsSize, &exec));
    void* ws = nullptr;
    if (wsSize > 0) ACL_CHECK(aclrtMalloc(&ws, wsSize, ACL_MEM_MALLOC_HUGE_FIRST));

    for (int i = 0; i < warmup; ++i) {
        uint64_t s2 = 0;
        aclOpExecutor* e2 = nullptr;
        ACL_CHECK(aclnnLayerNormV3GetWorkspaceSize(tX, tG, tB, tc.normAxis, tc.paramAxis, 1e-5, tY, tM, tR, &s2, &e2));
        ACL_CHECK(aclnnLayerNormV3(ws, wsSize, e2, stream));
    }
    ACL_CHECK(aclrtSynchronizeStream(stream));

    aclrtEvent evStart, evEnd;
    ACL_CHECK(aclrtCreateEvent(&evStart));
    ACL_CHECK(aclrtCreateEvent(&evEnd));

    std::vector<float> timesUs;
    timesUs.reserve(iters);
    for (int i = 0; i < iters; ++i) {
        uint64_t s2 = 0;
        aclOpExecutor* e2 = nullptr;
        ACL_CHECK(aclnnLayerNormV3GetWorkspaceSize(tX, tG, tB, tc.normAxis, tc.paramAxis, 1e-5, tY, tM, tR, &s2, &e2));
        ACL_CHECK(aclrtRecordEvent(evStart, stream));
        ACL_CHECK(aclnnLayerNormV3(ws, wsSize, e2, stream));
        ACL_CHECK(aclrtRecordEvent(evEnd, stream));
        ACL_CHECK(aclrtSynchronizeEvent(evEnd));
        float ms = 0.0f;
        ACL_CHECK(aclrtEventElapsedTime(&ms, evStart, evEnd));
        timesUs.push_back(ms * 1000.0f);
    }
    std::sort(timesUs.begin(), timesUs.end());
    float medUs = timesUs[timesUs.size() / 2];

    double bf16SeqErr = -1.0, bf16Fp32Err = -1.0;
    if (tc.dtype == ACL_BF16 && xN <= 4096) {
        std::vector<uint8_t> hY(xN * 2);
        ACL_CHECK(aclrtMemcpy(hY.data(), xN * 2, dY, xN * 2, ACL_MEMCPY_DEVICE_TO_HOST));
        int64_t rows = sN, width = xN / sN;
        bf16SeqErr = 0.0;
        bf16Fp32Err = 0.0;
        for (int64_t r = 0; r < rows; ++r) {
            float seqSum = 0.0f, f32Sum = 0.0f;
            for (int64_t c = 0; c < width; ++c) {
                uint16_t u; std::memcpy(&u, hX.data() + (r * width + c) * 2, 2);
                float v = Bf16ToFloat(u);
                seqSum = RoundBf16(seqSum + v);
                f32Sum += v;
            }
            float mSeq = RoundBf16(seqSum / float(width));
            float mF32 = f32Sum / float(width);
            float vSeq = 0.0f, vF32 = 0.0f;
            for (int64_t c = 0; c < width; ++c) {
                uint16_t u; std::memcpy(&u, hX.data() + (r * width + c) * 2, 2);
                float v = Bf16ToFloat(u);
                float dS = RoundBf16(v - mSeq);
                vSeq = RoundBf16(vSeq + RoundBf16(dS * dS));
                float dF = v - mF32;
                vF32 += dF * dF;
            }
            float rSeq = 1.0f / std::sqrt(RoundBf16(vSeq / float(width)) + 1e-5f);
            float rF32 = 1.0f / std::sqrt(vF32 / float(width) + 1e-5f);
            for (int64_t c = 0; c < width; ++c) {
                uint16_t ux, ug, ub, uy;
                std::memcpy(&ux, hX.data() + (r * width + c) * 2, 2);
                std::memcpy(&ug, hG.data() + ((gN == 1) ? 0 : c) * 2, 2);
                std::memcpy(&ub, hB.data() + ((bN == 1) ? 0 : c) * 2, 2);
                std::memcpy(&uy, hY.data() + (r * width + c) * 2, 2);
                float vx = Bf16ToFloat(ux), vg = Bf16ToFloat(ug), vb = Bf16ToFloat(ub), vy = Bf16ToFloat(uy);
                float ySeq = RoundBf16(RoundBf16(vx - mSeq) * rSeq * vg + vb);
                float yF32 = RoundBf16((vx - mF32) * rF32 * vg + vb);
                bf16SeqErr = std::max(bf16SeqErr, double(std::fabs(vy - ySeq)));
                bf16Fp32Err = std::max(bf16Fp32Err, double(std::fabs(vy - yF32)));
            }
        }
    }

    if (bf16SeqErr >= 0.0) {
        printf("%-28s | bias=%2zuB | med=%8.2f us | min=%7.2f us | bf16_seq=%.2e bf16_f32=%.2e | OK\n",
               tc.name.c_str(), tc.gmBiasBytes, medUs, timesUs.front(), bf16SeqErr, bf16Fp32Err);
    } else {
        printf("%-28s | bias=%2zuB | med=%8.2f us | min=%7.2f us | OK\n",
               tc.name.c_str(), tc.gmBiasBytes, medUs, timesUs.front());
    }
    fflush(stdout);

    aclrtDestroyEvent(evStart);
    aclrtDestroyEvent(evEnd);
    if (ws) aclrtFree(ws);
    aclDestroyTensor(tX); aclDestroyTensor(tG); aclDestroyTensor(tB);
    aclDestroyTensor(tY); aclDestroyTensor(tM); aclDestroyTensor(tR);
    aclrtFree(rawX); aclrtFree(rawG); aclrtFree(rawB);
    aclrtFree(rawY); aclrtFree(rawM); aclrtFree(rawR);
}

int main(int argc, char** argv) {
    std::string filter = (argc > 1) ? argv[1] : "";
    bool msprofMode = (argc > 2 && std::string(argv[2]) == "--msprof");

    ACL_CHECK(aclInit(nullptr));
    ACL_CHECK(aclrtSetDevice(0));
    aclrtStream stream;
    ACL_CHECK(aclrtCreateStream(&stream));

    std::vector<BenchCase> cases = {
        // 1. Public T1-T5 exact shapes
        {"T1_4x6x8_fp32",            {4, 6, 8},     {6, 8},    {6, 8},    1, 1, ACL_FLOAT,   0},
        {"T2_4x6x8_fp16",            {4, 6, 8},     {6, 8},    {6, 8},    1, 1, ACL_FLOAT16, 0},
        {"T3_4x6x8_bf16",            {4, 6, 8},     {6, 8},    {6, 8},    1, 1, ACL_BF16,    0},
        {"T4_4x6x8_fp32_scalar",     {4, 6, 8},     {1},       {1},       1, 1, ACL_FLOAT,   0},
        {"T5_4x6x8_bf16_scalar",     {4, 6, 8},     {1},       {1},       1, 1, ACL_BF16,    0},
        // 2. LOW_CORES routing anomalies discovered in grid audit
        {"A1_16x2048_fp32",          {16, 2048},    {2048},    {2048},    1, 1, ACL_FLOAT,   0},
        {"A2_32x1024_fp32",          {32, 1024},    {1024},    {1024},    1, 1, ACL_FLOAT,   0},
        {"A3_32x2048_fp16",          {32, 2048},    {2048},    {2048},    1, 1, ACL_FLOAT16, 0},
        {"A4_64x1024_fp16",          {64, 1024},    {1024},    {1024},    1, 1, ACL_FLOAT16, 0},
        // 3. Medium & odd/unaligned width hidden shapes (DataCopyPad & H18 targets)
        {"H1_256x255_fp32",          {256, 255},    {255},     {255},     1, 1, ACL_FLOAT,   0},
        {"H2_256x255_fp16",          {256, 255},    {255},     {255},     1, 1, ACL_FLOAT16, 0},
        {"H3_128x300_fp32",          {128, 300},    {300},     {300},     1, 1, ACL_FLOAT,   0},
        {"H4_256x500_fp16",          {256, 500},    {500},     {500},     1, 1, ACL_FLOAT16, 0},
        {"H5_256x199_bf16",          {256, 199},    {199},     {199},     1, 1, ACL_BF16,    0},
        {"H18_128x700_fp32",         {128, 700},    {700},     {700},     1, 1, ACL_FLOAT,   0},
        {"M5_512x768_fp16",          {512, 768},    {768},     {768},     1, 1, ACL_FLOAT16, 0},
        {"M6_1024x128_bf16",         {1024, 128},   {128},     {128},     1, 1, ACL_BF16,    0},
        {"M7_256x768_fp32",          {256, 768},    {768},     {768},     1, 1, ACL_FLOAT,   0},
        // 4. Wide & Split-Reduction-D shapes
        {"W1_4x4096_fp32",           {4, 4096},     {4096},    {4096},    1, 1, ACL_FLOAT,   0},
        {"W2_4x4096_fp16",           {4, 4096},     {4096},    {4096},    1, 1, ACL_FLOAT16, 0},
        {"W3_4x4096_bf16",           {4, 4096},     {4096},    {4096},    1, 1, ACL_BF16,    0},
        {"SR1_16x65536_fp16",        {16, 65536},   {65536},   {65536},   1, 1, ACL_FLOAT16, 0},
        {"SR2_4x32768_fp32",         {4, 32768},    {32768},   {32768},   1, 1, ACL_FLOAT,   0},
        {"WT1_48x40000_fp32",        {48, 40000},   {40000},   {40000},   1, 1, ACL_FLOAT,   0},
        {"WT2_48x40000_fp16",        {48, 40000},   {40000},   {40000},   1, 1, ACL_FLOAT16, 0},
        {"WT3_48x16384_bf16",        {48, 16384},   {16384},   {16384},   1, 1, ACL_BF16,    0},
        // 5. Unaligned GM pointer offset stress tests (0 ACL error verification!)
        {"U1_256x256_fp32_bias4",    {256, 256},    {256},     {256},     1, 1, ACL_FLOAT,   4},
        {"U2_256x256_fp16_bias2",    {256, 256},    {256},     {256},     1, 1, ACL_FLOAT16, 2},
        {"U3_256x256_fp16_bias32",   {256, 256},    {256},     {256},     1, 1, ACL_FLOAT16, 32},
        {"U4_64x48_bf16_bias2",      {64, 48},      {48},      {48},      1, 1, ACL_BF16,    2},
        {"U5_16x8192_fp32_bias4",    {16, 8192},    {8192},    {8192},    1, 1, ACL_FLOAT,   4},
    };

    for (const auto& tc : cases) {
        if (!filter.empty() && tc.name.find(filter) == std::string::npos) continue;
        RunOneCase(tc, stream, 5, 20, msprofMode);
    }

    ACL_CHECK(aclrtDestroyStream(stream));
    ACL_CHECK(aclrtResetDevice(0));
    ACL_CHECK(aclFinalize());
    return 0;
}
