from pathlib import Path
import zipfile, io, re, sys, subprocess, hashlib, difflib
sys.dont_write_bytecode = True

D = Path(__file__).resolve().parent
ROOT = D.parents[1]
S3A = D.parent / 'stage3_v64' / '2326_S3A_MIXED_KEYS_CLEAN38.zip'
H = 'code/op_kernel/layer_norm_v3.h'
OUT_ZIP = D / '2326_G1A_HYBRID_REG_RNE_CLEAN38.zip'

HELPERS = r'''
__aicore__ static inline float FastRneFinite(float x) {
    FloatBits f;
    f.value = x;
    f.bits = (f.bits + 0x7FFFU + ((f.bits >> 16) & 1U)) & 0xFFFF0000U;
    return f.value;
}

__aicore__ static inline bool IsNonFinite(float x) {
    FloatBits f;
    f.value = x;
    return (f.bits & 0x7F800000U) == 0x7F800000U;
}

static __aicore__ __attribute__((noinline)) float ExactFoldRowBf16(
    LocalTensor<float> src, uint32_t base, uint32_t width, float init) {
    float s = init;
    for (uint32_t c = 0; c < width; ++c) {
        s = Number<uint16_t>::Read(Number<uint16_t>::Write(s + src.GetValue(base + c)));
    }
    return s;
}

__aicore__ static inline void FastFoldRowsBf16(
    LocalTensor<float> dst, LocalTensor<float> src,
    uint32_t rows, uint32_t width, uint32_t rowStride) {
#if !defined(ASCENDC_CPU_DEBUG) || ASCENDC_CPU_DEBUG != 1
    auto sp = reinterpret_cast<const __ubuf__ float*>(src.GetPhyAddr());
    auto dp = reinterpret_cast<__ubuf__ float*>(dst.GetPhyAddr());
#endif
    uint32_t r = 0U;
    for (; r + 4U <= rows; r += 4U) {
        const uint32_t b0 = r * rowStride;
        const uint32_t b1 = b0 + rowStride;
        const uint32_t b2 = b1 + rowStride;
        const uint32_t b3 = b2 + rowStride;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        for (uint32_t c = 0; c < width; ++c) {
#if !defined(ASCENDC_CPU_DEBUG) || ASCENDC_CPU_DEBUG != 1
            s0 = FastRneFinite(s0 + sp[b0 + c]);
            s1 = FastRneFinite(s1 + sp[b1 + c]);
            s2 = FastRneFinite(s2 + sp[b2 + c]);
            s3 = FastRneFinite(s3 + sp[b3 + c]);
#else
            s0 = FastRneFinite(s0 + src.GetValue(b0 + c));
            s1 = FastRneFinite(s1 + src.GetValue(b1 + c));
            s2 = FastRneFinite(s2 + src.GetValue(b2 + c));
            s3 = FastRneFinite(s3 + src.GetValue(b3 + c));
#endif
        }
        if (IsNonFinite(s0)) s0 = ExactFoldRowBf16(src, b0, width, 0.0f);
        if (IsNonFinite(s1)) s1 = ExactFoldRowBf16(src, b1, width, 0.0f);
        if (IsNonFinite(s2)) s2 = ExactFoldRowBf16(src, b2, width, 0.0f);
        if (IsNonFinite(s3)) s3 = ExactFoldRowBf16(src, b3, width, 0.0f);
#if !defined(ASCENDC_CPU_DEBUG) || ASCENDC_CPU_DEBUG != 1
        dp[r + 0U] = s0;
        dp[r + 1U] = s1;
        dp[r + 2U] = s2;
        dp[r + 3U] = s3;
#else
        dst.SetValue(r + 0U, s0);
        dst.SetValue(r + 1U, s1);
        dst.SetValue(r + 2U, s2);
        dst.SetValue(r + 3U, s3);
#endif
    }
    for (; r < rows; ++r) {
        const uint32_t b = r * rowStride;
        float s = 0.0f;
        uint32_t c = 0U;
        for (; c + 4U <= width; c += 4U) {
#if !defined(ASCENDC_CPU_DEBUG) || ASCENDC_CPU_DEBUG != 1
            const float v0 = sp[b + c + 0U];
            const float v1 = sp[b + c + 1U];
            const float v2 = sp[b + c + 2U];
            const float v3 = sp[b + c + 3U];
#else
            const float v0 = src.GetValue(b + c + 0U);
            const float v1 = src.GetValue(b + c + 1U);
            const float v2 = src.GetValue(b + c + 2U);
            const float v3 = src.GetValue(b + c + 3U);
#endif
            s = FastRneFinite(s + v0);
            s = FastRneFinite(s + v1);
            s = FastRneFinite(s + v2);
            s = FastRneFinite(s + v3);
        }
        for (; c < width; ++c) {
#if !defined(ASCENDC_CPU_DEBUG) || ASCENDC_CPU_DEBUG != 1
            s = FastRneFinite(s + sp[b + c]);
#else
            s = FastRneFinite(s + src.GetValue(b + c));
#endif
        }
        if (IsNonFinite(s)) s = ExactFoldRowBf16(src, b, width, 0.0f);
#if !defined(ASCENDC_CPU_DEBUG) || ASCENDC_CPU_DEBUG != 1
        dp[r] = s;
#else
        dst.SetValue(r, s);
#endif
    }
}

__aicore__ static inline float FastFoldTileBf16(float init, LocalTensor<float> src, uint32_t n) {
    if (IsNonFinite(init)) return ExactFoldRowBf16(src, 0U, n, init);
#if !defined(ASCENDC_CPU_DEBUG) || ASCENDC_CPU_DEBUG != 1
    auto sp = reinterpret_cast<const __ubuf__ float*>(src.GetPhyAddr());
#endif
    float s = init;
    uint32_t i = 0U;
    for (; i + 4U <= n; i += 4U) {
#if !defined(ASCENDC_CPU_DEBUG) || ASCENDC_CPU_DEBUG != 1
        const float v0 = sp[i + 0U];
        const float v1 = sp[i + 1U];
        const float v2 = sp[i + 2U];
        const float v3 = sp[i + 3U];
#else
        const float v0 = src.GetValue(i + 0U);
        const float v1 = src.GetValue(i + 1U);
        const float v2 = src.GetValue(i + 2U);
        const float v3 = src.GetValue(i + 3U);
#endif
        s = FastRneFinite(s + v0);
        s = FastRneFinite(s + v1);
        s = FastRneFinite(s + v2);
        s = FastRneFinite(s + v3);
    }
    for (; i < n; ++i) {
#if !defined(ASCENDC_CPU_DEBUG) || ASCENDC_CPU_DEBUG != 1
        s = FastRneFinite(s + sp[i]);
#else
        s = FastRneFinite(s + src.GetValue(i));
#endif
    }
    if (IsNonFinite(s)) return ExactFoldRowBf16(src, 0U, n, init);
    return s;
}
'''

def sub1(s, old, new):
    c = s.count(old)
    assert c == 1, f'Expected 1 occurrence, got {c} for:\n{old[:120]}'
    return s.replace(old, new)

def build():
    with zipfile.ZipFile(S3A) as z:
        files = {n: z.read(n) for n in z.namelist()}
    h = files[H].decode('utf-8')

    # 1. Insert branchless RNE helpers right after Number<uint16_t>
    anchor_helper = '// One dependent left fold across columns.'
    h = sub1(h, anchor_helper, HELPERS + '\n' + anchor_helper)

    # 2. Patch LayerNormV3TinyBf16: skip oTrans/oIdx + idxI32 + Gather + 288 PipeBarriers when rows <= 16U
    # Also fix gScalar/bScalar HBM stall by loading via Load1D(..., 1U) in parallel with input DMA!
    t_start = h.index('class LayerNormV3TinyBf16 {')
    t_end = h.index('template<class T>\nclass MixedTiny {', t_start)
    tb = h[t_start:t_end]

    tb = sub1(tb,
        '        const uint32_t bTrans = rowsPad * width * sizeof(float);',
        '        const bool useRegFold = (rows <= 16U);\n'
        '        const uint32_t bTrans = useRegFold ? 0U : (rowsPad * width * sizeof(float));')
    tb = sub1(tb,
        '        const uint32_t oG = off; if (!gScalar) off += bParam;\n'
        '        const uint32_t oB = off; if (!bScalar) off += bParam;',
        '        const uint32_t oG = off; off += gScalar ? 32U : bParam;\n'
        '        const uint32_t oB = off; off += bScalar ? 32U : bParam;')
    tb = sub1(tb,
        '        LocalTensor<uint16_t> scales, biases;\n'
        '        LocalTensor<float> g32, b32;\n'
        '        if (!gScalar) {\n'
        '            scales = slab[oG].template ReinterpretCast<uint16_t>();\n'
        '            g32 = slab[oG32].template ReinterpretCast<float>();\n'
        '        }\n'
        '        if (!bScalar) {\n'
        '            biases = slab[oB].template ReinterpretCast<uint16_t>();\n'
        '            b32 = slab[oB32].template ReinterpretCast<float>();\n'
        '        }',
        '        auto scales = slab[oG].template ReinterpretCast<uint16_t>();\n'
        '        auto biases = slab[oB].template ReinterpretCast<uint16_t>();\n'
        '        LocalTensor<float> g32, b32;\n'
        '        if (!gScalar) g32 = slab[oG32].template ReinterpretCast<float>();\n'
        '        if (!bScalar) b32 = slab[oB32].template ReinterpretCast<float>();')
    tb = sub1(tb,
        '        if (!gScalar) {\n'
        '            if (gAl) DataCopy(scales, gamma, width);\n'
        '            else Load1D(scales, gamma, width);\n'
        '        }\n'
        '        if (!bScalar) {\n'
        '            if (bAl) DataCopy(biases, beta, width);\n'
        '            else Load1D(biases, beta, width);\n'
        '        }',
        '        if (gAl) DataCopy(scales, gamma, width);\n'
        '        else Load1D(scales, gamma, gScalar ? 1U : width);\n'
        '        if (bAl) DataCopy(biases, beta, width);\n'
        '        else Load1D(biases, beta, bScalar ? 1U : width);')
    tb = sub1(tb,
        '        Duplicate(ones, 1.0f, rows);\n'
        '        const float g0 = gScalar ? Number<uint16_t>::Read(gamma.GetValue(0)) : 1.0f;\n'
        '        const float b0 = bScalar ? Number<uint16_t>::Read(beta.GetValue(0)) : 0.0f;\n'
        '        for (uint32_t r = 0; r < rowsPad; ++r) {\n'
        '            idxI32.SetValue(r, static_cast<int32_t>(((r < rows ? r : 0U) * rowStride) * 4U));\n'
        '        }\n'
        '        Sync<HardEvent::S_V>();\n'
        '        for (uint32_t c = 1U; c < width; c *= 2U) {\n'
        '            const uint32_t more = (width - c < c) ? (width - c) : c;\n'
        '            Adds(idxI32[c * rowsPad], idxI32, static_cast<int32_t>(c * 4U), static_cast<int32_t>(more * rowsPad));\n'
        '            if (c * 2U < width) PipeBarrier<PIPE_V>();\n'
        '        }\n'
        '        Sync<HardEvent::MTE2_V>();',
        '        Duplicate(ones, 1.0f, rows);\n'
        '        if (!useRegFold) {\n'
        '            for (uint32_t r = 0; r < rowsPad; ++r) {\n'
        '                idxI32.SetValue(r, static_cast<int32_t>(((r < rows ? r : 0U) * rowStride) * 4U));\n'
        '            }\n'
        '            Sync<HardEvent::S_V>();\n'
        '            for (uint32_t c = 1U; c < width; c *= 2U) {\n'
        '                const uint32_t more = (width - c < c) ? (width - c) : c;\n'
        '                Adds(idxI32[c * rowsPad], idxI32, static_cast<int32_t>(c * 4U), static_cast<int32_t>(more * rowsPad));\n'
        '                if (c * 2U < width) PipeBarrier<PIPE_V>();\n'
        '            }\n'
        '        }\n'
        '        Sync<HardEvent::MTE2_V>();\n'
        '        float g0 = 1.0f, b0 = 0.0f;\n'
        '        if (gScalar || bScalar) {\n'
        '            Sync<HardEvent::MTE2_S>();\n'
        '            if (gScalar) g0 = Number<uint16_t>::Read(scales.GetValue(0));\n'
        '            if (bScalar) b0 = Number<uint16_t>::Read(biases.GetValue(0));\n'
        '        }')

    # Pass 1 mean fold in TinyBf16
    p1_old_start = tb.index('        Gather(transU32, x32.template ReinterpretCast<uint32_t>()')
    p1_old_end = tb.index('        Muls(mean32, mean32, p->invWidth, rows);', p1_old_start)
    p1_old = tb[p1_old_start:p1_old_end]
    p1_new = (
        '        if (useRegFold) {\n'
        '            Sync<HardEvent::V_S>();\n'
        '            FastFoldRowsBf16(mean32, x32, rows, width, rowStride);\n'
        '            Sync<HardEvent::S_V>();\n'
        '        } else {\n'
        + p1_old +
        '        }\n'
    )
    tb = tb[:p1_old_start] + p1_new + tb[p1_old_end:]

    # Pass 2 var fold in TinyBf16
    p2_old_start = tb.index('        Gather(transU32, y32.template ReinterpretCast<uint32_t>()')
    p2_old_end = tb.index('        Muls(rstd32, rstd32, p->invWidth, rows);', p2_old_start)
    p2_old = tb[p2_old_start:p2_old_end]
    p2_new = (
        '        if (useRegFold) {\n'
        '            Sync<HardEvent::V_S>();\n'
        '            FastFoldRowsBf16(rstd32, y32, rows, width, rowStride);\n'
        '            Sync<HardEvent::S_V>();\n'
        '        } else {\n'
        '            uint32_t cStart = 0U;\n'
        + p2_old +
        '        }\n'
    )
    tb = tb[:p2_old_start] + p2_new + tb[p2_old_end:]
    h = h[:t_start] + tb + h[t_end:]

    # 3. Patch MixedTinyBf16 identically!
    m_start = h.index('class MixedTinyBf16 {')
    m_end = h.index('template<class T>\nclass LayerNormV3 {', m_start)
    mb = h[m_start:m_end]

    mb = sub1(mb,
        '        const uint32_t bTrans = rowsPad * width * sizeof(float);',
        '        const bool useRegFold = (rows <= 16U);\n'
        '        const uint32_t bTrans = useRegFold ? 0U : (rowsPad * width * sizeof(float));')
    idx_start = mb.index('        for (uint32_t r = 0; r < rowsPad; ++r) {')
    idx_end = mb.index('        Sync<HardEvent::MTE2_V>();', idx_start)
    idx_old = mb[idx_start:idx_end]
    mb = mb[:idx_start] + '        if (!useRegFold) {\n' + idx_old + '        }\n' + mb[idx_end:]

    mp1_start = mb.index('        Gather(transU32, x32.template ReinterpretCast<uint32_t>()')
    mp1_end = mb.index('        Muls(mean32, mean32, p->invWidth, rows);', mp1_start)
    mp1_old = mb[mp1_start:mp1_end]
    mb = mb[:mp1_start] + (
        '        if (useRegFold) {\n'
        '            Sync<HardEvent::V_S>();\n'
        '            FastFoldRowsBf16(mean32, x32, rows, width, rowStride);\n'
        '            Sync<HardEvent::S_V>();\n'
        '        } else {\n'
        + mp1_old +
        '        }\n'
    ) + mb[mp1_end:]

    mp2_start = mb.index('        Gather(transU32, y32.template ReinterpretCast<uint32_t>()')
    mp2_end = mb.index('        Muls(rstd32, rstd32, p->invWidth, rows);', mp2_start)
    mp2_old = mb[mp2_start:mp2_end]
    mb = mb[:mp2_start] + (
        '        if (useRegFold) {\n'
        '            Sync<HardEvent::V_S>();\n'
        '            FastFoldRowsBf16(rstd32, y32, rows, width, rowStride);\n'
        '            Sync<HardEvent::S_V>();\n'
        '        } else {\n'
        '            uint32_t cStart = 0U;\n'
        + mp2_old +
        '        }\n'
    ) + mb[mp2_end:]
    h = h[:m_start] + mb + h[m_end:]

    # 4. Patch WideTiled BF16 scalar fold (lines 2232 & 2261 -> FastFoldTileBf16!)
    h = sub1(h,
        '                    for (uint32_t i = 0; i < n; ++i) totalSum = Round(totalSum + x32.GetValue(i));',
        '                    totalSum = FastFoldTileBf16(totalSum, x32, n);')
    h = sub1(h,
        '                    for (uint32_t i = 0; i < n; ++i) varSum = Round(varSum + y32.GetValue(i));',
        '                    varSum = FastFoldTileBf16(varSum, y32, n);')

    # Static guards
    assert not re.search(r'(?m)^__aicore__\s+__attribute__\(\(noinline\)\)', h), 'Non-static free noinline found!'
    for bad_kw in ('sqrtf(', 'fabsf(', 'Rsqrt(', 'Reciprocal(', 'TransDataTo5HD', 'EVENT_ID0'):
        assert bad_kw not in h, f'Banned keyword found: {bad_kw}'

    files[H] = h.encode('utf-8')
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w') as z:
        for n, data in sorted(files.items()):
            assert b'\r' not in data, f'CR found in {n}'
            z.writestr(zipfile.ZipInfo(n), data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    OUT_ZIP.write_bytes(buf.getvalue())

    with zipfile.ZipFile(OUT_ZIP) as z:
        assert z.testzip() is None and len(z.namelist()) == 38
        assert sum(z.read(n).count(b'REGISTER_TILING_DEFAULT(') for n in z.namelist()) == 1
        out_dir = D / 'G1A'
        z.extractall(out_dir)

    print(f'BUILT: {OUT_ZIP.name} ({OUT_ZIP.stat().st_size} B) sha256={hashlib.sha256(OUT_ZIP.read_bytes()).hexdigest()}')
    chk = ROOT / '2323' / '历史压缩包' / 'validation_v722_gemini' / 'check_bisheng_cce.py'
    subprocess.run([sys.executable, '-X', 'utf8', str(chk), str(out_dir / 'code')], check=True)

if __name__ == '__main__':
    build()
