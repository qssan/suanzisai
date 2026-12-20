#include <acl/acl.h>
#include <aclnn/aclnn_base.h>
#include "aclnn_layer_norm_v3.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

static inline void check_rc(int rc, const char* expr) {
    if (rc == 0) return;
    const char* msg = aclGetRecentErrMsg();
    throw std::runtime_error(std::string(expr) + " failed rc=" + std::to_string(rc) +
                             (msg && *msg ? std::string(" | ") + msg : ""));
}
#define ACL_CHECK(expr) check_rc((expr), #expr)

static inline uint16_t f32_to_bf16(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    if ((u & 0x7F800000U) == 0x7F800000U) {
        return (u & 0x007FFFFFU) ? static_cast<uint16_t>((u >> 16) | 0x0040U)
                                 : static_cast<uint16_t>(u >> 16);
    }
    return static_cast<uint16_t>((u + 0x7FFFU + ((u >> 16) & 1U)) >> 16);
}
static inline float bf16_to_f32(uint16_t h) {
    uint32_t u = static_cast<uint32_t>(h) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}
static inline float bf16_rne(float v) { return bf16_to_f32(f32_to_bf16(v)); }

static inline uint16_t f32_to_f16(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    uint32_t sign = (u >> 16) & 0x8000U;
    int exp = static_cast<int>((u >> 23) & 0xFFU) - 127 + 15;
    uint32_t mant = u & 0x007FFFFFU;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x00800000U;
        uint32_t shift = static_cast<uint32_t>(14 - exp);
        uint32_t half_bit = 1U << (shift - 1U);
        uint32_t m = mant >> shift;
        uint32_t rem = mant & ((1U << shift) - 1U);
        if (rem > half_bit || (rem == half_bit && (m & 1U))) m += 1U;
        return static_cast<uint16_t>(sign | m);
    }
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00U | (mant ? 0x0200U : 0U));
    uint32_t rem = mant & 0x1FFFU;
    uint32_t m = mant >> 13;
    if (rem > 0x1000U || (rem == 0x1000U && (m & 1U))) {
        m += 1U;
        if (m == 0x0400U) { m = 0; exp += 1; if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00U); }
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | m);
}
static inline float f16_to_f32(uint16_t h) {
    uint32_t sign = static_cast<uint32_t>(h & 0x8000U) << 16;
    uint32_t exp = (h >> 10) & 0x1FU;
    uint32_t mant = h & 0x03FFU;
    uint32_t u = 0;
    if (exp == 0) {
        if (mant == 0) u = sign;
        else { float f = static_cast<float>(mant) * (1.0f / 16777216.0f); return sign ? -f : f; }
    } else if (exp == 31) {
        u = sign | 0x7F800000U | (mant << 13);
    } else {
        u = sign | ((exp + 112U) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

enum class DType { FP32, FP16, BF16 };

static const char* dtype_name(DType dt) {
    switch (dt) {
        case DType::FP32: return "fp32";
        case DType::FP16: return "fp16";
        case DType::BF16: return "bf16";
    }
    return "unk";
}
static aclDataType to_acl_dtype(DType dt) {
    switch (dt) {
        case DType::FP32: return ACL_FLOAT;
        case DType::FP16: return ACL_FLOAT16;
        case DType::BF16: return ACL_BF16;
    }
    return ACL_FLOAT;
}
static size_t dtype_bytes(DType dt) { return dt == DType::FP32 ? 4 : 2; }

struct BenchCase {
    std::string name;
    std::vector<int64_t> xShape;
    int64_t beginNormAxis;
    int64_t beginParamsAxis;
    DType xType;
    DType pType;
    bool scalarParams = false;
    bool statsOn = true;
    size_t addrBiasBytes = 0;
    double eps = 1e-5;
};

struct DevBuf {
    void* base = nullptr;
    void* ptr = nullptr;
    aclTensor* tensor = nullptr;
    size_t bytes = 0;
    DevBuf(const std::vector<int64_t>& shape, aclDataType dt, const void* initHost,
           size_t nBytes, size_t biasBytes = 0)
        : bytes(nBytes) {
        size_t alloc = std::max<size_t>(32, bytes + biasBytes + 64);
        ACL_CHECK(aclrtMalloc(&base, alloc, ACL_MEM_MALLOC_HUGE_FIRST));
        ptr = static_cast<char*>(base) + biasBytes;
        if (initHost && bytes) {
            ACL_CHECK(aclrtMemcpy(ptr, bytes, initHost, bytes, ACL_MEMCPY_HOST_TO_DEVICE));
        }
        std::vector<int64_t> strides(shape.size(), 1);
        for (size_t i = shape.size(); i > 1; --i) {
            strides[i - 2] = strides[i - 1] * shape[i - 1];
        }
        tensor = aclCreateTensor(shape.data(), shape.size(), dt, strides.data(), 0, ACL_FORMAT_ND,
                                 shape.data(), shape.size(), ptr);
        if (!tensor) throw std::runtime_error("aclCreateTensor failed");
    }
    ~DevBuf() {
        if (tensor) aclDestroyTensor(tensor);
        if (base) aclrtFree(base);
    }
};

static std::vector<char> pack_from_f32(const std::vector<float>& src, DType dt) {
    std::vector<char> out(src.size() * dtype_bytes(dt));
    if (dt == DType::FP32) {
        std::memcpy(out.data(), src.data(), out.size());
    } else if (dt == DType::FP16) {
        auto* dst = reinterpret_cast<uint16_t*>(out.data());
        for (size_t i = 0; i < src.size(); ++i) dst[i] = f32_to_f16(src[i]);
    } else {
        auto* dst = reinterpret_cast<uint16_t*>(out.data());
        for (size_t i = 0; i < src.size(); ++i) dst[i] = f32_to_bf16(src[i]);
    }
    return out;
}

static std::vector<float> unpack_to_f32(const std::vector<char>& src, DType dt) {
    size_t n = src.size() / dtype_bytes(dt);
    std::vector<float> out(n);
    if (dt == DType::FP32) {
        std::memcpy(out.data(), src.data(), src.size());
    } else if (dt == DType::FP16) {
        const auto* p = reinterpret_cast<const uint16_t*>(src.data());
        for (size_t i = 0; i < n; ++i) out[i] = f16_to_f32(p[i]);
    } else {
        const auto* p = reinterpret_cast<const uint16_t*>(src.data());
        for (size_t i = 0; i < n; ++i) out[i] = bf16_to_f32(p[i]);
    }
    return out;
}

struct CaseResult {
    std::string name;
    std::string dtype;
    std::string ptype;
    int64_t rows;
    int64_t width;
    double median_us;
    double mean_us;
    double max_err;
    int64_t bf16_bit_diff;
    bool pass;
};

static CaseResult run_case(const BenchCase& bc, aclrtStream stream, int warmup, int iters) {
    int64_t rows = 1, width = 1;
    std::vector<int64_t> statShape = bc.xShape;
    std::vector<int64_t> paramShape;
    for (size_t i = 0; i < bc.xShape.size(); ++i) {
        if (static_cast<int64_t>(i) < bc.beginNormAxis) {
            rows *= bc.xShape[i];
        } else {
            width *= bc.xShape[i];
            statShape[i] = 1;
        }
        if (static_cast<int64_t>(i) >= bc.beginParamsAxis) {
            paramShape.push_back(bc.scalarParams ? 1 : bc.xShape[i]);
        }
    }
    if (bc.scalarParams) paramShape = {1};
    else if (paramShape.empty()) paramShape.push_back(1);
    int64_t pElems = 1;
    for (auto d : paramShape) pElems *= d;

    std::mt19937 rng(2326 + static_cast<uint32_t>(rows * 31 + width));
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    std::vector<float> xF32(static_cast<size_t>(rows * width));
    std::vector<float> gF32(static_cast<size_t>(pElems));
    std::vector<float> bF32(static_cast<size_t>(pElems));
    for (auto& v : xF32) v = dist(rng);
    for (auto& v : gF32) v = 0.75f + 0.25f * dist(rng);
    for (auto& v : bF32) v = 0.125f * dist(rng);

    auto xRaw = pack_from_f32(xF32, bc.xType);
    auto gRaw = pack_from_f32(gF32, bc.pType);
    auto bRaw = pack_from_f32(bF32, bc.pType);
    auto xQ = unpack_to_f32(xRaw, bc.xType);
    auto gQ = unpack_to_f32(gRaw, bc.pType);
    auto bQ = unpack_to_f32(bRaw, bc.pType);

    size_t yBytes = static_cast<size_t>(rows * width) * dtype_bytes(bc.xType);
    size_t statBytes = static_cast<size_t>(rows) * dtype_bytes(bc.xType);

    DevBuf dX(bc.xShape, to_acl_dtype(bc.xType), xRaw.data(), xRaw.size(), bc.addrBiasBytes);
    DevBuf dG(paramShape, to_acl_dtype(bc.pType), gRaw.data(), gRaw.size(), 0);
    DevBuf dB(paramShape, to_acl_dtype(bc.pType), bRaw.data(), bRaw.size(), 0);
    DevBuf dY(bc.xShape, to_acl_dtype(bc.xType), nullptr, yBytes, bc.addrBiasBytes);
    DevBuf dM(statShape, to_acl_dtype(bc.xType), nullptr, statBytes, 0);
    DevBuf dR(statShape, to_acl_dtype(bc.xType), nullptr, statBytes, 0);

    aclTensor* mTen = bc.statsOn ? dM.tensor : nullptr;
    aclTensor* rTen = bc.statsOn ? dR.tensor : nullptr;

    uint64_t wsSize = 0;
    aclOpExecutor* executor = nullptr;
    ACL_CHECK(aclnnLayerNormV3GetWorkspaceSize(
        dX.tensor, dG.tensor, dB.tensor, bc.beginNormAxis, bc.beginParamsAxis, bc.eps,
        dY.tensor, mTen, rTen, &wsSize, &executor));

    void* workspace = nullptr;
    if (wsSize) ACL_CHECK(aclrtMalloc(&workspace, wsSize, ACL_MEM_MALLOC_HUGE_FIRST));

    ACL_CHECK(aclnnLayerNormV3(workspace, wsSize, executor, stream));
    ACL_CHECK(aclrtSynchronizeStream(stream));

    for (int w = 1; w < warmup; ++w) {
        uint64_t ws2 = 0;
        aclOpExecutor* ex2 = nullptr;
        ACL_CHECK(aclnnLayerNormV3GetWorkspaceSize(
            dX.tensor, dG.tensor, dB.tensor, bc.beginNormAxis, bc.beginParamsAxis, bc.eps,
            dY.tensor, mTen, rTen, &ws2, &ex2));
        ACL_CHECK(aclnnLayerNormV3(workspace, wsSize, ex2, stream));
        ACL_CHECK(aclrtSynchronizeStream(stream));
    }

    aclrtEvent evStart = nullptr, evEnd = nullptr;
    ACL_CHECK(aclrtCreateEvent(&evStart));
    ACL_CHECK(aclrtCreateEvent(&evEnd));

    std::vector<double> timesUs;
    timesUs.reserve(iters);
    for (int it = 0; it < iters; ++it) {
        uint64_t ws2 = 0;
        aclOpExecutor* ex2 = nullptr;
        ACL_CHECK(aclnnLayerNormV3GetWorkspaceSize(
            dX.tensor, dG.tensor, dB.tensor, bc.beginNormAxis, bc.beginParamsAxis, bc.eps,
            dY.tensor, mTen, rTen, &ws2, &ex2));
        ACL_CHECK(aclrtRecordEvent(evStart, stream));
        ACL_CHECK(aclnnLayerNormV3(workspace, wsSize, ex2, stream));
        ACL_CHECK(aclrtRecordEvent(evEnd, stream));
        ACL_CHECK(aclrtSynchronizeEvent(evEnd));
        float ms = 0.0f;
        ACL_CHECK(aclrtEventElapsedTime(&ms, evStart, evEnd));
        timesUs.push_back(static_cast<double>(ms) * 1000.0);
    }

    ACL_CHECK(aclrtDestroyEvent(evStart));
    ACL_CHECK(aclrtDestroyEvent(evEnd));
    if (workspace) ACL_CHECK(aclrtFree(workspace));

    std::vector<char> yOutRaw(yBytes);
    ACL_CHECK(aclrtMemcpy(yOutRaw.data(), yBytes, dY.ptr, yBytes, ACL_MEMCPY_DEVICE_TO_HOST));
    auto yGot = unpack_to_f32(yOutRaw, bc.xType);

    int64_t checkRows = std::min<int64_t>(rows, 32);
    double maxErr = 0.0;
    int64_t bf16Diffs = 0;
    for (int64_t r = 0; r < checkRows; ++r) {
        int64_t rowIdx = (r < 16) ? r : (rows - (checkRows - r));
        if (bc.xType == DType::BF16) {
            float sum = xQ[rowIdx * width];
            for (int64_t c = 1; c < width; ++c) sum = bf16_rne(sum + xQ[rowIdx * width + c]);
            float mu = bf16_rne(sum * (1.0f / static_cast<float>(width)));
            float vsum = 0.0f;
            for (int64_t c = 0; c < width; ++c) {
                float d = bf16_rne(xQ[rowIdx * width + c] - mu);
                float sq = bf16_rne(d * d);
                vsum = (c == 0) ? sq : bf16_rne(vsum + sq);
            }
            float var = bf16_rne(vsum * (1.0f / static_cast<float>(width)));
            float rstd = 1.0f / std::sqrt(var + static_cast<float>(bc.eps));
            const auto* gotU16 = reinterpret_cast<const uint16_t*>(yOutRaw.data());
            for (int64_t c = 0; c < width; ++c) {
                float d = bf16_rne(xQ[rowIdx * width + c] - mu);
                float gv = gQ[bc.scalarParams ? 0 : c];
                float bv = bQ[bc.scalarParams ? 0 : c];
                float ref = (bc.scalarParams ? (d * (rstd * gv)) : (d * rstd * gv)) + bv;
                uint16_t refU16 = f32_to_bf16(ref);
                if (gotU16[rowIdx * width + c] != refU16) bf16Diffs++;
                maxErr = std::max(maxErr, std::abs(double(yGot[rowIdx * width + c]) - double(bf16_to_f32(refU16))));
            }
        } else {
            double s = 0.0;
            for (int64_t c = 0; c < width; ++c) s += xQ[rowIdx * width + c];
            double mu = s / width;
            if (bc.xType == DType::FP16) mu = f16_to_f32(f32_to_f16(static_cast<float>(mu)));
            double v = 0.0;
            for (int64_t c = 0; c < width; ++c) {
                double d = xQ[rowIdx * width + c] - mu;
                v += d * d;
            }
            double rstd = 1.0 / std::sqrt(v / width + bc.eps);
            for (int64_t c = 0; c < width; ++c) {
                double gv = gQ[bc.scalarParams ? 0 : c];
                double bv = bQ[bc.scalarParams ? 0 : c];
                double ref = (xQ[rowIdx * width + c] - mu) * rstd * gv + bv;
                maxErr = std::max(maxErr, std::abs(double(yGot[rowIdx * width + c]) - ref));
            }
        }
    }

    std::sort(timesUs.begin(), timesUs.end());
    double med = timesUs[timesUs.size() / 2];
    double mean = 0.0;
    for (double t : timesUs) mean += t;
    mean /= static_cast<double>(timesUs.size());

    bool pass = (bc.xType == DType::FP32) ? (maxErr < 1e-3)
              : (bc.xType == DType::FP16) ? (maxErr < 2e-2)
                                          : (maxErr < 5e-2);
    return {bc.name, dtype_name(bc.xType), dtype_name(bc.pType), rows, width, med, mean, maxErr, bf16Diffs, pass};
}

int main(int argc, char** argv) {
    int device = 0, warmup = 5, iters = 20;
    bool reverse = false;
    std::string filter, csvPath;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--device" && i + 1 < argc) device = std::stoi(argv[++i]);
        else if (a == "--warmup" && i + 1 < argc) warmup = std::stoi(argv[++i]);
        else if (a == "--iters" && i + 1 < argc) iters = std::stoi(argv[++i]);
        else if (a == "--filter" && i + 1 < argc) filter = argv[++i];
        else if (a == "--csv" && i + 1 < argc) csvPath = argv[++i];
        else if (a == "--reverse") reverse = true;
    }

    std::vector<BenchCase> cases = {
        {"T1_4x6x8_fp32",             {4, 6, 8},    1, 1, DType::FP32, DType::FP32, false, true},
        {"T2_4x6x8_fp16",             {4, 6, 8},    1, 1, DType::FP16, DType::FP16, false, true},
        {"T3_4x6x8_bf16",             {4, 6, 8},    1, 1, DType::BF16, DType::BF16, false, true},
        {"T4_4x6x8_fp32_scalar",      {4, 6, 8},    1, 1, DType::FP32, DType::FP32, true,  true},
        {"T5_4x6x8_bf16_scalar",      {4, 6, 8},    1, 1, DType::BF16, DType::BF16, true,  true},

        {"HT1_4x6x8_fp16_mix",        {4, 6, 8},    1, 1, DType::FP16, DType::FP32, false, true},
        {"HT2_4x6x8_bf16_mix",        {4, 6, 8},    1, 1, DType::BF16, DType::FP32, false, true},
        {"HT3_4x6x8_bf16_nostats",    {4, 6, 8},    1, 1, DType::BF16, DType::BF16, false, false},

        {"A1_16x2048_fp32",           {16, 2048},   1, 1, DType::FP32, DType::FP32},
        {"A2_32x1024_fp32",           {32, 1024},   1, 1, DType::FP32, DType::FP32},
        {"A3_32x2048_fp16",           {32, 2048},   1, 1, DType::FP16, DType::FP16},
        {"A4_64x1024_fp16",           {64, 1024},   1, 1, DType::FP16, DType::FP16},

        {"H3_128x300_fp32",           {128, 300},   1, 1, DType::FP32, DType::FP32},
        {"H5_256x199_bf16",           {256, 199},   1, 1, DType::BF16, DType::BF16},
        {"M5_512x768_fp16",           {512, 768},   1, 1, DType::FP16, DType::FP16},
        {"M6_1024x128_bf16",          {1024, 128},  1, 1, DType::BF16, DType::BF16},
        {"B1_512x1024_fp32",          {512, 1024},  1, 1, DType::FP32, DType::FP32},
        {"B2_1024x1024_fp16",         {1024, 1024}, 1, 1, DType::FP16, DType::FP16},
        {"B3_1024x1024_fp16_mix",     {1024, 1024}, 1, 1, DType::FP16, DType::FP32},
        {"B4_512x2048_fp16",          {512, 2048},  1, 1, DType::FP16, DType::FP16},
        {"B5_256x2048_fp32",          {256, 2048},  1, 1, DType::FP32, DType::FP32},

        {"W1_4x4096_fp32",            {4, 4096},    1, 1, DType::FP32, DType::FP32},
        {"W2_4x4096_fp16",            {4, 4096},    1, 1, DType::FP16, DType::FP16},
        {"W3_4x4096_bf16",            {4, 4096},    1, 1, DType::BF16, DType::BF16},
        {"TR1_512x768_bf16",          {512, 768},   1, 1, DType::BF16, DType::BF16},
        {"TR2_512x768_bf16_mix",      {512, 768},   1, 1, DType::BF16, DType::FP32},
        {"TR3_512x4096_bf16",         {512, 4096},  1, 1, DType::BF16, DType::BF16},
        {"TR4_256x4096_bf16_mix",     {256, 4096},  1, 1, DType::BF16, DType::FP32},

        {"SR1_16x65536_fp16",         {16, 65536},  1, 1, DType::FP16, DType::FP16},
        {"SR2_4x32768_fp32",          {4, 32768},   1, 1, DType::FP32, DType::FP32},
        {"WT1_48x40000_fp32",         {48, 40000},  1, 1, DType::FP32, DType::FP32},
        {"WT2_48x40000_fp16",         {48, 40000},  1, 1, DType::FP16, DType::FP16},
        {"WT3_48x16384_bf16",         {48, 16384},  1, 1, DType::BF16, DType::BF16},

        {"U1_256x256_fp32_bias4",     {256, 256},   1, 1, DType::FP32, DType::FP32, false, true, 4},
        {"U2_256x256_fp16_bias2",     {256, 256},   1, 1, DType::FP16, DType::FP16, false, true, 2},
    };

    if (reverse) std::reverse(cases.begin(), cases.end());

    try {
        ACL_CHECK(aclInit(nullptr));
        ACL_CHECK(aclrtSetDevice(device));
        aclrtStream stream = nullptr;
        ACL_CHECK(aclrtCreateStream(&stream));

        std::ofstream csv;
        if (!csvPath.empty()) {
            csv.open(csvPath);
            csv << "case,dtype,ptype,rows,width,median_us,mean_us,max_err,bf16_bit_diff,status\n";
        }

        std::printf("%-24s %-5s %-5s %6s %6s %10s %10s %10s %8s %s\n",
                    "CASE", "X", "P", "ROWS", "WIDTH", "MED_US", "MEAN_US", "MAX_ERR", "BF_DIFF", "STATUS");
        int failed = 0;
        for (const auto& bc : cases) {
            if (!filter.empty() && bc.name.find(filter) == std::string::npos) continue;
            auto res = run_case(bc, stream, warmup, iters);
            if (!res.pass) failed++;
            std::printf("%-24s %-5s %-5s %6lld %6lld %10.2f %10.2f %10.2e %8lld %s\n",
                        res.name.c_str(), res.dtype.c_str(), res.ptype.c_str(),
                        static_cast<long long>(res.rows), static_cast<long long>(res.width),
                        res.median_us, res.mean_us, res.max_err,
                        static_cast<long long>(res.bf16_bit_diff), res.pass ? "PASS" : "FAIL");
            std::fflush(stdout);
            if (csv.is_open()) {
                csv << res.name << "," << res.dtype << "," << res.ptype << ","
                    << res.rows << "," << res.width << ","
                    << res.median_us << "," << res.mean_us << ","
                    << res.max_err << "," << res.bf16_bit_diff << ","
                    << (res.pass ? "PASS" : "FAIL") << "\n";
                csv.flush();
            }
        }

        ACL_CHECK(aclrtDestroyStream(stream));
        ACL_CHECK(aclrtResetDevice(device));
        ACL_CHECK(aclFinalize());
        return failed ? 1 : 0;
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << std::endl;
        return 2;
    }
}
