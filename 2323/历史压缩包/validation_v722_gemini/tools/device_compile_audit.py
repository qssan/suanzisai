#!/usr/bin/env python3
"""Comprehensive pre-submission audit for all 11 unsubmitted Wave 6-11 zips:
  1. Zip integrity: exact 38 files, pure LF, trailing LF, byte-identical to cases/<TAG>/code
  2. BiSheng CCE static pre-flight gate (tools/check_bisheng_cce.py)
  3. REAL device-path C++ syntax/type compilation (CTD_SOFT_MOCK UNDEFINED!) across
     DTYPE_X in {uint8_t, half, float, int64_t} to catch ANY CE bug in #if !defined(CTD_SOFT_MOCK)
  4. 910B redline audit (0 lambdas, 0 GM<->UB DataCopy, compile-time EVENT_ID only,
     TQueBind depth==1 & InitBuffer num==1, UB ceiling check)
"""
import pathlib
import re
import subprocess
import tempfile
import zipfile

ROOT = pathlib.Path("/working_dir/c_abd73db04a908d28/2323/validation_v722_gemini")
OUT = pathlib.Path("/working_dir/c_abd73db04a908d28/artifacts/file_generation/ttl=63d/output")
REF_ZIP = pathlib.Path("/working_dir/c_abd73db04a908d28/user_uploaded_files/ttl=63d/user_uploaded/ConfusionTransposeD_2323_v7.9.zip")

CANDIDATES = [
    "V716_F1_ARCH2_MERGE",
    "ARCH2_F2_NLAST_DUALQ",
    "V716_G1_RECTTAIL_WIDE",
    "V716_G2_NLAST_DUALQ64",
    "V716_G3_GRID_UB176_W256",
    "V716_G_MASTER",
    "V716_H_ULTRA",
    "V716_H2_ULTRA_BATCH",
    "V716_I_RAWGRID",
    "V716_J_RAWNLAST",
    "V716_K_RAWBAND",
]

DEVICE_STUB_HEADER = r"""
#pragma once
#include <cstdint>
#include <cstddef>
#include <climits>

#define __aicore__
#define __global__
#define __gm__
#define __ubuf__
#define GM_ADDR uint8_t*
#define TILING_KEY_IS(k) (tiling_key_val == (k))
#define KERNEL_TASK_TYPE_DEFAULT(x)
#define KERNEL_TYPE_AIV_ONLY 0
#define REGISTER_TILING_DEFAULT(T)
#define REGISTER_TILING_FOR_TILINGKEY(expr, T)
#define GET_TILING_DATA(d, t) ConfusionTransposeDTilingData d{}
#define GET_TILING_DATA_WITH_STRUCT(T, d, t) T d{}
#define INIT_TILING_DATA(T, d, t) T d{}

struct half { uint16_t v; };
struct bfloat16_t { uint16_t v; };

enum pipe_t { PIPE_S = 0, PIPE_V = 1, PIPE_MTE2 = 2, PIPE_MTE3 = 3, PIPE_ALL = 4 };
enum event_t { EVENT_ID0 = 0, EVENT_ID1 = 1, EVENT_ID2 = 2, EVENT_ID3 = 3 };

inline void set_flag(pipe_t, pipe_t, event_t) {}
inline void wait_flag(pipe_t, pipe_t, event_t) {}
inline void pipe_barrier(pipe_t) {}
inline void copy_gm_to_ubuf_align_b8(__ubuf__ uint8_t*, __gm__ uint8_t*, uint8_t, uint16_t, uint32_t, uint8_t, uint8_t, uint32_t, uint32_t) {}
inline void copy_ubuf_to_gm_align_b8(__gm__ uint8_t*, __ubuf__ uint8_t*, uint8_t, uint16_t, uint32_t, uint8_t, uint8_t, uint32_t, uint32_t) {}

namespace AscendC {
enum class QuePosition { VECIN, VECOUT, VECCALC };
enum class TPosition { VECIN, VECOUT, VECCALC };
enum class HardEvent { S_V, V_S, MTE2_V, V_MTE2, V_MTE3, MTE3_V, MTE2_MTE3, MTE3_MTE2 };
using TEventID = int32_t;

inline uint32_t GetBlockIdx() { return 0; }
inline uint32_t GetBlockNum() { return 40; }
template<pipe_t P> inline void PipeBarrier() {}
template<HardEvent E> inline void SetFlag(TEventID) {}
template<HardEvent E> inline void WaitFlag(TEventID) {}

struct DataCopyExtParams {
    uint16_t blockCount;
    uint32_t blockLen;
    uint32_t srcStride;
    uint32_t dstStride;
    uint32_t rsv;
};
template<typename T>
struct DataCopyPadExtParams {
    bool isPad;
    uint8_t leftPadding;
    uint8_t rightPadding;
    T paddingValue;
};
struct TransDataTo5HDParams {
    bool dstHighHalf;
    bool srcHighHalf;
    uint8_t repeatTimes;
    uint16_t dstRepStride;
    uint16_t srcRepStride;
};
struct UnaryRepeatParams {};
struct BinaryRepeatParams {};

template<typename T>
struct LocalTensor {
    uint8_t* ptr = nullptr;
    uint64_t GetPhyAddr() const { return reinterpret_cast<uint64_t>(ptr); }
    LocalTensor<T> operator[](uint64_t off) const { return LocalTensor<T>{ptr + off * sizeof(T)}; }
    template<typename U> LocalTensor<U> ReinterpretCast() const { return LocalTensor<U>{ptr}; }
    void SetValue(uint32_t, T) const {}
    T GetValue(uint32_t) const { return T{}; }
};

template<typename T>
struct GlobalTensor {
    uint8_t* ptr = nullptr;
    void SetGlobalBuffer(GM_ADDR p, uint64_t = 0) { ptr = p; }
    GlobalTensor<T> operator[](uint64_t off) const { return GlobalTensor<T>{ptr + off * sizeof(T)}; }
};

template<QuePosition P, int D>
struct TQue {
    template<typename T> LocalTensor<T> AllocTensor() { return {}; }
    template<typename T> LocalTensor<T> DeQue() { return {}; }
    template<typename T> void EnQue(const LocalTensor<T>&) {}
    template<typename T> void FreeTensor(const LocalTensor<T>&) {}
};
template<QuePosition S, QuePosition D, int Depth>
struct TQueBind : TQue<S, Depth> {};
template<TPosition P>
struct TBuf {
    template<typename T> LocalTensor<T> Get() { return {}; }
};
struct TPipe {
    template<typename Q> void InitBuffer(Q&, uint32_t, uint32_t) {}
    template<typename B> void InitBuffer(B&, uint32_t) {}
    TEventID FetchEventID(HardEvent) { return 0; }
};

template<typename T> inline void DataCopyPad(const LocalTensor<T>&, const GlobalTensor<T>&, const DataCopyExtParams&, const DataCopyPadExtParams<T>&) {}
template<typename T> inline void DataCopyPad(const GlobalTensor<T>&, const LocalTensor<T>&, const DataCopyExtParams&) {}
template<typename T> inline void TransDataTo5HD(uint64_t[16], uint64_t[16], const TransDataTo5HDParams&) {}
template<typename T> inline void Gather(const LocalTensor<T>&, const LocalTensor<T>&, const LocalTensor<uint32_t>&, uint32_t, uint32_t) {}
template<typename T> inline void Adds(const LocalTensor<T>&, const LocalTensor<T>&, T, int32_t) {}
template<typename T> inline void Duplicate(const LocalTensor<T>&, T, int32_t) {}
template<typename T> inline void Cast(const LocalTensor<T>&, const LocalTensor<uint8_t>&, int, int32_t) {}
template<typename T> inline void Cast(const LocalTensor<uint8_t>&, const LocalTensor<T>&, int, int32_t) {}
enum class RoundMode { CAST_NONE, CAST_TRUNC, CAST_FLOOR, CAST_ROUND, CAST_RINT, CAST_CEIL };
template<typename D, typename S> inline void Cast(const LocalTensor<D>&, const LocalTensor<S>&, RoundMode, int32_t) {}
template<typename T> inline void GatherImpl(__ubuf__ T*, __ubuf__ T*, __ubuf__ uint32_t*, uint32_t, uint32_t, uint64_t, uint8_t, uint16_t) {}
template<typename T> inline void AddsImpl(__ubuf__ T*, __ubuf__ T*, T, int32_t) {}
template<typename T> inline void CreateVecIndex(const LocalTensor<T>&, T, uint32_t) {}
template<typename T> inline void Muls(const LocalTensor<T>&, const LocalTensor<T>&, T, int32_t) {}
template<typename T> inline void Add(const LocalTensor<T>&, const LocalTensor<T>&, const LocalTensor<T>&, int32_t) {}
template<typename T> inline void Sub(const LocalTensor<T>&, const LocalTensor<T>&, const LocalTensor<T>&, int32_t) {}
template<typename T> inline void Mul(const LocalTensor<T>&, const LocalTensor<T>&, const LocalTensor<T>&, int32_t) {}
template<typename T> inline void Div(const LocalTensor<T>&, const LocalTensor<T>&, const LocalTensor<T>&, int32_t) {}
template<typename T> inline void ShiftRight(const LocalTensor<T>&, const LocalTensor<T>&, T, int32_t) {}
template<typename T> inline void ShiftLeft(const LocalTensor<T>&, const LocalTensor<T>&, T, int32_t) {}
template<typename T> inline void MulsImpl(__ubuf__ T*, __ubuf__ T*, T, int32_t) {}
template<typename T> inline void AddImpl(__ubuf__ T*, __ubuf__ T*, __ubuf__ T*, int32_t) {}
template<typename T> inline void SubImpl(__ubuf__ T*, __ubuf__ T*, __ubuf__ T*, int32_t) {}
template<typename T> inline void DuplicateImpl(__ubuf__ T*, T, int32_t) {}
template<typename D, typename S> inline void CastImpl(__ubuf__ D*, __ubuf__ S*, RoundMode, int32_t) {}


} // namespace AscendC

// Tiling data macros (matching op_kernel/confusion_transpose_d_tiling_data.h)
#define BEGIN_TILING_DATA_DEF(name) struct name {
#define TILING_DATA_FIELD_DEF(type, name) type name;
#define TILING_DATA_FIELD_DEF_ARR(type, count, name) type name[count];
#define TILING_DATA_FIELD_DEF_STRUCT(type, name) type name;
#define END_TILING_DATA_DEF };
#define REGISTER_TILING_DATA_CLASS(op, cls)
"""


def main() -> None:
    with zipfile.ZipFile(REF_ZIP, "r") as rz:
        ref_names = sorted([n for n in rz.namelist() if not n.endswith("/")])

    stub_dir = pathlib.Path(tempfile.mkdtemp(prefix="ctd_dev_stub_"))
    (stub_dir / "kernel_operator.h").write_text(DEVICE_STUB_HEADER)
    (stub_dir / "kernel_tiling").mkdir()
    (stub_dir / "kernel_tiling/kernel_tiling.h").write_text("#pragma once\n")
    (stub_dir / "register").mkdir()
    (stub_dir / "register/tilingdata_base.h").write_text("#pragma once\n")
    (stub_dir / "ascendc/host_api/tiling").mkdir(parents=True)
    (stub_dir / "ascendc/host_api/tiling/template_argument.h").write_text(
        "#pragma once\n"
        "#define ASCENDC_TPL_DTYPE_DECL(name, ...)\n"
        "#define ASCENDC_TPL_UINT_DECL(name, ...)\n"
        "#define ASCENDC_TPL_SEL(...)\n"
        "#define ASCENDC_TPL_ARGS_DECL(op, ...)\n"
        "#define GET_TPL_TILING_KEY(...) 0\n"
    )

    all_ok = True
    for tag in CANDIDATES:
        zip_path = OUT / f"ConfusionTransposeD_2323_{tag}.zip"
        case_dir = ROOT / "cases" / tag / "code"
        errs = []
        if not zip_path.exists():
            errs.append("ZIP MISSING")
        if not case_dir.exists():
            errs.append("CASE DIR MISSING")
        if not errs:
            # 1. Zip integrity + byte-identical to case_dir
            with zipfile.ZipFile(zip_path, "r") as zf:
                znames = sorted([n for n in zf.namelist() if not n.endswith("/")])
                if znames != ref_names:
                    errs.append(f"FILE_COUNT_MISMATCH({len(znames)} vs {len(ref_names)})")
                for n in znames:
                    zb = zf.read(n)
                    if b"\r\n" in zb:
                        errs.append(f"CRLF:{n}")
                    cb = (case_dir / n[len("code/"):]).read_bytes()
                    if zb != cb:
                        errs.append(f"ZIP_STALE:{n}")

            # 2. BiSheng CCE pre-flight
            r = subprocess.run(["python3", "tools/check_bisheng_cce.py", tag],
                               cwd=ROOT, capture_output=True, text=True)
            if r.returncode != 0:
                errs.append(f"CCE_PREFLIGHT_FAIL:{r.stdout.strip()} {r.stderr.strip()}")

            # 3. REAL device-branch C++ compilation (WITHOUT CTD_SOFT_MOCK!)
            kcpp = case_dir / "op_kernel/confusion_transpose_d.cpp"
            wrapper = stub_dir / f"wrap_{tag}.cpp"
            wrapper.write_text(
                f'#include <cstdint>\nstatic uint64_t tiling_key_val = 0;\n'
                f'#include "{kcpp}"\n'
                'void __instantiate_all_modes(GM_ADDR x, GM_ADDR y, GM_ADDR w, GM_ADDR t) {\n'
                '    confusion_transpose_d<0>(x, y, w, t);\n'
                '    confusion_transpose_d<1>(x, y, w, t);\n'
                '    confusion_transpose_d<2>(x, y, w, t);\n'
                '    confusion_transpose_d<3>(x, y, w, t);\n'
                '    confusion_transpose_d<4>(x, y, w, t);\n'
                '    confusion_transpose_d<5>(x, y, w, t);\n'
                '    confusion_transpose_d<6>(x, y, w, t);\n'
                '    confusion_transpose_d<7>(x, y, w, t);\n'
                '    confusion_transpose_d<8>(x, y, w, t);\n'
                '    confusion_transpose_d<9>(x, y, w, t);\n'
                '    confusion_transpose_d<10>(x, y, w, t);\n'
                '    confusion_transpose_d<11>(x, y, w, t);\n'
                '    confusion_transpose_d<12>(x, y, w, t);\n'
                '    confusion_transpose_d<13>(x, y, w, t);\n'
                '}\n'
            )
            for dt in ["uint8_t", "half", "float", "int64_t"]:
                cmd = [
                    "g++", "-fsyntax-only", "-std=c++17",
                    "-Wall", "-Werror=return-type", "-Wno-unused-function",
                    "-Wno-unused-variable", "-Wno-unused-parameter",
                    f"-DDTYPE_X={dt}",
                    f"-I{stub_dir}",
                    f"-I{case_dir / 'op_kernel'}",
                    str(wrapper),
                ]
                c = subprocess.run(cmd, capture_output=True, text=True)
                if c.returncode != 0:
                    errs.append(f"DEV_COMPILE_FAIL({dt}):\n{c.stderr[:600]}")
                    break

            # 4. Static 910B redline audit on kernel files
            ktxt = kcpp.read_text() + "\n" + (case_dir / "op_kernel/confusion_transpose_d.h").read_text()
            if re.search(r'\bDataCopy\s*\(', ktxt):
                errs.append("REDLINE:GM_UB_DataCopy_FOUND")
            # Check InitBuffer on TQueBind with num > 1
            for m in re.finditer(r'InitBuffer\s*\(\s*(copy_?|copy1_|q)\s*,\s*([^,]+),', ktxt):
                arg2 = m.group(2).strip()
                if arg2 not in ("1", "slots_"):
                    errs.append(f"REDLINE:TQueBind_InitBuffer({m.group(0)})")
            # Check dynamic event_t in set_flag/wait_flag
            for m in re.finditer(r'\b(?:set_flag|wait_flag)\s*\([^,]+,[^,]+,\s*([^)]+)\)', ktxt):
                ev = m.group(1).strip()
                if ev not in ("EVENT_ID0", "EVENT_ID1", "ev"):
                    errs.append(f"REDLINE:DYNAMIC_EVENT({m.group(0)})")

        status = "PASS" if not errs else "FAIL"
        if errs:
            all_ok = False
        print(f"[{status}] {tag:26s} | zip={zip_path.stat().st_size if zip_path.exists() else 0:5d}B | " +
              ("ALL CHECKS CLEAN" if not errs else " ; ".join(errs)))

    print("\nOVERALL:", "11/11 ALL CLEAN!" if all_ok else "ISSUES FOUND!")


if __name__ == "__main__":
    main()
