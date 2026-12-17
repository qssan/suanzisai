#include <acl/acl.h>
#include <aclnn/aclnn_base.h>
#include "aclnn_confusion_transpose_d.h"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr size_t kCanaryBytes = 512;
constexpr uint8_t kCanaryVal = 0xA5;

inline void CheckAcl(int rc, const char* what)
{
    if (rc != 0) {
        std::ostringstream oss;
        oss << "ACL_ERROR(" << what << "): rc=" << rc;
        throw std::runtime_error(oss.str());
    }
}

struct DtypeInfo {
    aclDataType aclType;
    size_t elemBytes;
};

DtypeInfo ParseDtype(const std::string& s)
{
    if (s == "float16" || s == "fp16") return {ACL_FLOAT16, 2};
    if (s == "float32" || s == "fp32" || s == "float") return {ACL_FLOAT, 4};
    if (s == "bfloat16" || s == "bf16") return {ACL_BF16, 2};
    if (s == "int8") return {ACL_INT8, 1};
    if (s == "int16") return {ACL_INT16, 2};
    if (s == "int32") return {ACL_INT32, 4};
    if (s == "int64") return {ACL_INT64, 8};
    if (s == "uint8") return {ACL_UINT8, 1};
    if (s == "uint16") return {ACL_UINT16, 2};
    if (s == "uint32") return {ACL_UINT32, 4};
    if (s == "uint64") return {ACL_UINT64, 8};
    throw std::runtime_error("Unsupported dtype: " + s);
}

struct CaseSpec {
    std::string name;
    std::vector<int64_t> shape;
    std::vector<int64_t> perm;
    std::vector<int64_t> attrShape;
    bool transposeFirst = true;
    std::string dtype = "float32";
    size_t yBias = 0;
};

std::string ExtractString(const std::string& obj, const std::string& key, const std::string& def = "")
{
    const std::string pat = "\"" + key + "\"";
    auto p = obj.find(pat);
    if (p == std::string::npos) return def;
    p = obj.find(':', p + pat.size());
    if (p == std::string::npos) return def;
    auto q1 = obj.find('"', p + 1);
    auto q2 = obj.find('"', q1 + 1);
    if (q1 == std::string::npos || q2 == std::string::npos) return def;
    return obj.substr(q1 + 1, q2 - q1 - 1);
}

bool ExtractBool(const std::string& obj, const std::string& key, bool def)
{
    const std::string pat = "\"" + key + "\"";
    auto p = obj.find(pat);
    if (p == std::string::npos) return def;
    p = obj.find(':', p + pat.size());
    if (p == std::string::npos) return def;
    while (++p < obj.size() && std::isspace(static_cast<unsigned char>(obj[p]))) {}
    if (obj.compare(p, 4, "true") == 0) return true;
    if (obj.compare(p, 5, "false") == 0) return false;
    return def;
}

int64_t ExtractInt(const std::string& obj, const std::string& key, int64_t def)
{
    const std::string pat = "\"" + key + "\"";
    auto p = obj.find(pat);
    if (p == std::string::npos) return def;
    p = obj.find(':', p + pat.size());
    if (p == std::string::npos) return def;
    return std::stoll(obj.substr(p + 1));
}

std::vector<int64_t> ExtractIntList(const std::string& obj, const std::string& key)
{
    std::vector<int64_t> out;
    const std::string pat = "\"" + key + "\"";
    auto p = obj.find(pat);
    if (p == std::string::npos) return out;
    auto lb = obj.find('[', p + pat.size());
    auto rb = obj.find(']', lb);
    if (lb == std::string::npos || rb == std::string::npos) return out;
    std::string inner = obj.substr(lb + 1, rb - lb - 1);
    for (char& ch : inner) {
        if (ch == ',') ch = ' ';
    }
    std::istringstream iss(inner);
    int64_t v = 0;
    while (iss >> v) out.push_back(v);
    return out;
}

std::vector<CaseSpec> LoadCases(const std::string& path)
{
    std::ifstream f(path);
    if (!f) throw std::runtime_error("Cannot open cases json: " + path);
    std::ostringstream ss;
    ss << f.rdbuf();
    const std::string txt = ss.str();

    std::vector<CaseSpec> res;
    size_t pos = 0;
    while ((pos = txt.find('{', pos)) != std::string::npos) {
        auto end = txt.find('}', pos);
        if (end == std::string::npos) break;
        std::string obj = txt.substr(pos, end - pos + 1);
        pos = end + 1;
        CaseSpec c;
        c.name = ExtractString(obj, "name", "case_" + std::to_string(res.size()));
        c.shape = ExtractIntList(obj, "shape");
        c.perm = ExtractIntList(obj, "perm");
        c.attrShape = ExtractIntList(obj, "attr_shape");
        c.transposeFirst = ExtractBool(obj, "tf", true);
        c.dtype = ExtractString(obj, "dtype", "float32");
        c.yBias = static_cast<size_t>(ExtractInt(obj, "yBias", 0));
        if (c.shape.empty() || c.perm.empty()) continue;
        res.push_back(std::move(c));
    }
    return res;
}

std::vector<int64_t> MakeContiguousStrides(const std::vector<int64_t>& shape)
{
    std::vector<int64_t> strides(shape.size(), 1);
    for (size_t i = shape.size(); i > 1; --i) {
        strides[i - 2] = strides[i - 1] * shape[i - 1];
    }
    return strides;
}

void CpuConfusionTransposeRef(const uint8_t* src, uint8_t* dst,
                              const std::vector<int64_t>& permInputShape,
                              const std::vector<int64_t>& perm,
                              size_t elemBytes)
{
    const size_t rank = permInputShape.size();
    std::vector<size_t> inStrides(rank, 1);
    for (size_t i = rank; i > 1; --i) {
        inStrides[i - 2] = inStrides[i - 1] * static_cast<size_t>(permInputShape[i - 1]);
    }
    std::vector<size_t> outDims(rank), mappedSrcStrides(rank);
    size_t totalElems = 1;
    for (size_t d = 0; d < rank; ++d) {
        const size_t ax = static_cast<size_t>(perm[d] < 0 ? perm[d] + static_cast<int64_t>(rank) : perm[d]);
        outDims[d] = static_cast<size_t>(permInputShape[ax]);
        mappedSrcStrides[d] = inStrides[ax];
        totalElems *= outDims[d];
    }
    if (totalElems == 0) return;

    std::vector<size_t> coord(rank, 0);
    size_t srcElem = 0;
    for (size_t outElem = 0; outElem < totalElems; ++outElem) {
        std::memcpy(dst + outElem * elemBytes, src + srcElem * elemBytes, elemBytes);
        for (size_t d = rank; d-- > 0;) {
            if (++coord[d] < outDims[d]) {
                srcElem += mappedSrcStrides[d];
                break;
            }
            srcElem -= (outDims[d] - 1) * mappedSrcStrides[d];
            coord[d] = 0;
        }
    }
}

void RunCase(const CaseSpec& c, const std::string& mode, int iters, aclrtStream stream)
{
    const DtypeInfo dt = ParseDtype(c.dtype);
    int64_t totalElems = 1;
    for (int64_t d : c.shape) totalElems *= d;
    const size_t totalBytes = static_cast<size_t>(totalElems) * dt.elemBytes;

    std::vector<int64_t> permInputShape;
    std::vector<int64_t> attrShape = c.attrShape;
    std::vector<int64_t> outShape;
    if (c.transposeFirst) {
        permInputShape = c.shape;
        if (attrShape.empty()) {
            attrShape.resize(c.perm.size());
            for (size_t i = 0; i < c.perm.size(); ++i) attrShape[i] = c.shape[static_cast<size_t>(c.perm[i])];
        }
        outShape = attrShape;
    } else {
        if (attrShape.empty()) attrShape = c.shape;
        permInputShape = attrShape;
        outShape.resize(c.perm.size());
        for (size_t i = 0; i < c.perm.size(); ++i) outShape[i] = attrShape[static_cast<size_t>(c.perm[i])];
    }

    std::vector<uint8_t> hX(totalBytes);
    for (size_t i = 0; i < totalBytes; ++i) {
        hX[i] = static_cast<uint8_t>((i * 131u + (i >> 8) * 17u + 37u) & 0xFFu);
    }

    void* dX = nullptr;
    void* dYRaw = nullptr;
    const size_t yAllocBytes = std::max<size_t>(1, totalBytes + 2 * kCanaryBytes + 1024);
    CheckAcl(aclrtMalloc(&dX, std::max<size_t>(1, totalBytes), ACL_MEM_MALLOC_HUGE_FIRST), "malloc X");
    CheckAcl(aclrtMalloc(&dYRaw, yAllocBytes, ACL_MEM_MALLOC_HUGE_FIRST), "malloc Y");

    if (totalBytes) {
        CheckAcl(aclrtMemcpy(dX, totalBytes, hX.data(), totalBytes, ACL_MEMCPY_HOST_TO_DEVICE), "H2D X");
    }

    const uintptr_t rawAddr = reinterpret_cast<uintptr_t>(dYRaw);
    const uintptr_t base512 = (rawAddr + kCanaryBytes + 511u) & ~uintptr_t(511u);
    const uintptr_t yAddr = base512 + (c.yBias & 511u);
    void* dY = reinterpret_cast<void*>(yAddr);
    const size_t headOffset = static_cast<size_t>(yAddr - rawAddr);
    const size_t checkTotal = headOffset + totalBytes + kCanaryBytes;

    if (mode == "verify") {
        std::vector<uint8_t> canaryInit(checkTotal, kCanaryVal);
        CheckAcl(aclrtMemcpy(dYRaw, checkTotal, canaryInit.data(), checkTotal, ACL_MEMCPY_HOST_TO_DEVICE), "init Y canary");
    }

    auto xStrides = MakeContiguousStrides(c.shape);
    auto yStrides = MakeContiguousStrides(outShape);
    aclTensor* xTensor = aclCreateTensor(c.shape.data(), c.shape.size(), dt.aclType,
                                         xStrides.data(), 0, ACL_FORMAT_ND,
                                         c.shape.data(), c.shape.size(), dX);
    aclTensor* yTensor = aclCreateTensor(outShape.data(), outShape.size(), dt.aclType,
                                         yStrides.data(), 0, ACL_FORMAT_ND,
                                         outShape.data(), outShape.size(), dY);
    aclIntArray* permArr = aclCreateIntArray(c.perm.data(), c.perm.size());
    aclIntArray* shapeArr = aclCreateIntArray(attrShape.data(), attrShape.size());
    if (!xTensor || !yTensor || !permArr || !shapeArr) {
        throw std::runtime_error("Failed to create aclTensor / aclIntArray");
    }

    const int runIters = (mode == "bench") ? std::max(1, iters) : 1;
    void* workspace = nullptr;
    uint64_t wsCap = 0;

    for (int it = 0; it < runIters; ++it) {
        uint64_t wsSize = 0;
        aclOpExecutor* executor = nullptr;
        CheckAcl(aclnnConfusionTransposeDGetWorkspaceSize(
                     xTensor, permArr, shapeArr, c.transposeFirst, yTensor, &wsSize, &executor),
                 "GetWorkspaceSize");
        if (wsSize > wsCap) {
            if (workspace) CheckAcl(aclrtFree(workspace), "free old ws");
            CheckAcl(aclrtMalloc(&workspace, wsSize, ACL_MEM_MALLOC_HUGE_FIRST), "malloc ws");
            wsCap = wsSize;
        }
        CheckAcl(aclnnConfusionTransposeD(workspace, wsSize, executor, stream), "aclnnRun");
    }
    CheckAcl(aclrtSynchronizeStream(stream), "SynchronizeStream");

    if (mode == "verify") {
        std::vector<uint8_t> hYRaw(checkTotal, 0);
        CheckAcl(aclrtMemcpy(hYRaw.data(), checkTotal, dYRaw, checkTotal, ACL_MEMCPY_DEVICE_TO_HOST), "D2H Y");

        for (size_t i = 0; i < headOffset; ++i) {
            if (hYRaw[i] != kCanaryVal) {
                std::cerr << "MISMATCH [" << c.name << "] HEAD_CANARY_CORRUPTED at -"
                          << (headOffset - i) << "B (got 0x" << std::hex << int(hYRaw[i]) << std::dec << ")\n";
                throw std::runtime_error("Head canary corrupted");
            }
        }
        for (size_t i = headOffset + totalBytes; i < checkTotal; ++i) {
            if (hYRaw[i] != kCanaryVal) {
                std::cerr << "MISMATCH [" << c.name << "] TAIL_CANARY_CORRUPTED at +"
                          << (i - headOffset - totalBytes) << "B (got 0x" << std::hex << int(hYRaw[i]) << std::dec << ")\n";
                throw std::runtime_error("Tail canary corrupted");
            }
        }

        std::vector<uint8_t> hRef(totalBytes, 0);
        CpuConfusionTransposeRef(hX.data(), hRef.data(), permInputShape, c.perm, dt.elemBytes);
        const uint8_t* hY = hYRaw.data() + headOffset;
        size_t mismatchCount = 0;
        size_t firstBad = 0;
        for (size_t i = 0; i < totalBytes; ++i) {
            if (hY[i] != hRef[i]) {
                if (mismatchCount == 0) firstBad = i;
                ++mismatchCount;
            }
        }
        if (mismatchCount > 0) {
            std::cerr << "MISMATCH [" << c.name << "] bytes=" << mismatchCount << "/" << totalBytes
                      << " firstByte=" << firstBad << " got=0x" << std::hex << int(hY[firstBad])
                      << " expect=0x" << int(hRef[firstBad]) << std::dec << "\n";
            throw std::runtime_error("Output mismatch");
        }
        std::cout << "PASS [" << c.name << "] bytes=" << totalBytes << " yBias=" << (yAddr & 511u) << "\n";
    }

    if (workspace) aclrtFree(workspace);
    aclDestroyIntArray(permArr);
    aclDestroyIntArray(shapeArr);
    aclDestroyTensor(xTensor);
    aclDestroyTensor(yTensor);
    aclrtFree(dX);
    aclrtFree(dYRaw);
}

}  // namespace

int main(int argc, char** argv)
{
    std::string mode = "verify";
    std::string casesPath;
    int iters = 1;
    int deviceId = 0;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (arg == "--cases" && i + 1 < argc) casesPath = argv[++i];
        else if (arg == "--iters" && i + 1 < argc) iters = std::stoi(argv[++i]);
        else if (arg == "--device" && i + 1 < argc) deviceId = std::stoi(argv[++i]);
    }
    if (casesPath.empty()) {
        std::cerr << "Usage: run_ctd_910b3 --mode verify|bench --cases <json> [--iters N] [--device 0]\n";
        return 2;
    }

    try {
        auto cases = LoadCases(casesPath);
        CheckAcl(aclInit(nullptr), "aclInit");
        CheckAcl(aclrtSetDevice(deviceId), "aclrtSetDevice");
        aclrtStream stream = nullptr;
        CheckAcl(aclrtCreateStream(&stream), "aclrtCreateStream");

        for (const auto& c : cases) {
            RunCase(c, mode, iters, stream);
        }

        CheckAcl(aclrtDestroyStream(stream), "aclrtDestroyStream");
        CheckAcl(aclrtResetDevice(deviceId), "aclrtResetDevice");
        CheckAcl(aclFinalize(), "aclFinalize");
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[FATAL] " << e.what() << "\n";
        return 1;
    }
}
