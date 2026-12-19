from pathlib import Path
import difflib, hashlib, re, subprocess, sys, tempfile, zipfile

D = Path(__file__).resolve().parent
P = D.parent / '历史压缩包'
Z = P / 'LayerNormV3_2326_V57A_TINY_W512_BRS_910B3_PASS.zip'
H = 'code/op_kernel/layer_norm_v3.h'
K = 'code/op_kernel/layer_norm_v3.cpp'
T = 'code/op_host/layer_norm_v3_tiling.cpp'

with zipfile.ZipFile(Z) as z:
    base = {n: z.read(n) for n in z.namelist()}
assert len(base) == 38

def inc(n): return (D / n).read_text(encoding='utf8')
def L(a, b): return ''.join(base[H].decode().splitlines(True)[a - 1:b])
def sub(s, a, b):
    assert s.count(a) == 1, a
    return s.replace(a, b)
def between(s, a, b):
    i = s.index(a)
    return s[i:s.index(b, i + len(a))]

def build_s2d():
    files = base.copy()
    t = base[T].decode().replace('\r', '')
    # 1. Cold metadata fix for hunt_bf16_row / hunt_fp16_row (fixes 507035 crash) + mixed fp32 weights into Tiny/TinyBf16
    t = sub(t, '(p.expanded != 0U) || (p.rowBroadcastParams == 1U)',
            'p.expanded || p.rowBroadcastParams == 1U || (!simpleParams && !denseRowVarying)')
    t = sub(t, 'const bool tinyFast = fastSimple', 'const bool tinyFast = simpleParams')
    t = sub(t, 'const bool tinyBf16 = fastSimple', 'const bool tinyBf16 = simpleParams')
    t = sub(t, '} else if (fastSimple) {', '} else if (tinyFast || tinyBf16 || fastSimple) {')

    k = base[K].decode().replace('\r', '').replace('LoadFastTiling64(p, tiling);', 'LoadFastTilingHeader(p, tiling);')
    k = sub(k, 'p.expanded || p.rowBroadcastParams == 1U',
            'p.expanded || p.rowBroadcastParams == 1U || (p.rowBroadcastParams == 0U && (!p.width || (p.gammaPeriod != 1ULL && p.gammaPeriod != p.width) || (p.betaPeriod != 1ULL && p.betaPeriod != p.width)))')

    tiny = L(30, 622).replace('\r', '')
    head = L(1, 29).replace('\r', '')
    body = L(623, 9999).replace('\r', '')

    # 2. Keep mixed weight loader noinline so non-mixed T1-T5 hot code stays slim
    for typ in ('T', 'uint16_t'):
        decl = '    GlobalTensor<' + typ + '> x, gamma, beta, y, mean, rstd;'
        tiny = sub(tiny, decl, decl + '''
    GlobalTensor<float> fg, fb;
    __aicore__ __attribute__((noinline)) void Weight(LocalTensor<float> dst, GlobalTensor<float> src, uint32_t n) {
        const DataCopyExtParams copy{1, n * 4U, 0, 0, 0};
        const DataCopyPadExtParams<float> pad{false, 0, 0, 0};
        DataCopyPad(dst, src, copy, pad);
    }''')
    tiny = tiny.replace('        const bool wantM =', '''        const bool mixed = p->floatParams != 0U;
        if (mixed) {
            fg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(gammaAddr));
            fb.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(betaAddr));
        }
        const bool wantM =''')
    tiny = sub(tiny, L(179, 182).replace('\r', ''), '''        if (mixed) {
            if (!gScalar) Weight(g32, fg, width);
            if (!bScalar) Weight(b32, fb, width);
        } else {
''' + L(179, 182).replace('\r', '') + '        }\n')
    tiny = tiny.replace('g0 = Number<T>::Read(scales.GetValue(0))', 'g0 = mixed ? fg.GetValue(0) : Number<T>::Read(scales.GetValue(0))')
    tiny = tiny.replace('b0 = Number<T>::Read(biases.GetValue(0))', 'b0 = mixed ? fb.GetValue(0) : Number<T>::Read(biases.GetValue(0))')
    tiny = tiny.replace('if (!gScalar) Cast(g32', 'if (!mixed && !gScalar) Cast(g32')
    tiny = tiny.replace('if (!bScalar) Cast(b32', 'if (!mixed && !bScalar) Cast(b32')
    a = between(tiny, '        if (!gScalar) {\n            if (gAl)', '        if (xAl)')
    tiny = sub(tiny, a, '''        if (mixed) {
            if (!gScalar) Weight(g32, fg, width);
            if (!bScalar) Weight(b32, fb, width);
        } else {
''' + a + '        }\n')
    tiny = tiny.replace('gScalar ? Number<uint16_t>::Read(gamma.GetValue(0))', 'gScalar ? (mixed ? fg.GetValue(0) : Number<uint16_t>::Read(gamma.GetValue(0)))')
    tiny = tiny.replace('bScalar ? Number<uint16_t>::Read(beta.GetValue(0))', 'bScalar ? (mixed ? fb.GetValue(0) : Number<uint16_t>::Read(beta.GetValue(0)))')
    tiny = tiny.replace('ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, rowStride);', 'ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, width);')

    # 3. CRITICAL 910B3 FIX: keep V57A's scalar path for myRows <= 2 (fixes +86% wide_bf16_8192/32768 regression!)
    #    Only enter cross-row vectorized WideTiledBf16 when worker has >= 3 rows (reChk >= rsChk + 3).
    body = sub(body, 'if (reChk > rsChk + 1ULL) {', 'if (reChk >= rsChk + 3ULL) {')

    # 4. Keep S2B's proven 2.40x transformer_bf16_768 multi-row batch scaling + raw CCE OrderedStep!
    body = body.replace('(myRows > 8ULL) ? 16U', '(myRows > 16ULL) ? 16U')
    body = sub(body, 'const uint32_t bf16CapDyn = (width <= 1024U) ? 10240U : batchCapBf16;',
               'const uint32_t bf16CapDyn = (width <= 1024U) ? 12288U : batchCapBf16;')
    body = sub(body, '((2048U / rowsPadElems) >= 64U ? (2048U / rowsPadElems) : 64U)', '(2048U / rowsPadElems)')

    step = inc('step.inc').replace('\r', '')
    h = head + step + tiny + body
    pattern = r'Add\((mean32|rstd32), \1, transF32\[c \* (\w+)\], rows\);\s+PipeBarrier<PIPE_V>\(\);\s+Cast\((means16|invs16).template ReinterpretCast<bfloat16_t>\(\), \1, RoundMode::CAST_RINT, \w+\);\s+PipeBarrier<PIPE_V>\(\);\s+Cast\(\1, \3.template ReinterpretCast<bfloat16_t>\(\), RoundMode::CAST_NONE, \w+\);\s+PipeBarrier<PIPE_V>\(\);'
    h, n = re.subn(pattern, r'OrderedStep(\1, transF32[c * \2], \3.template ReinterpretCast<bfloat16_t>(), rows);', h)
    assert n == 8, n

    for name, s in [(K, k), (T, t), (H, h)]:
        files[name] = s.encode()
    return files

def main():
    f = build_s2d()
    n = '2326_S2D_VEC_MULTIROW_AND_MIXED_CLEAN38.zip'
    dest = D / n
    with tempfile.TemporaryDirectory(dir=D) as td:
        path = Path(td) / n
        with zipfile.ZipFile(path, 'w') as z:
            for key in sorted(f):
                z.writestr(zipfile.ZipInfo(key), f[key], zipfile.ZIP_DEFLATED, compresslevel=9)
        with zipfile.ZipFile(path) as z:
            assert len(z.infolist()) == 38 and z.testzip() is None
            assert all(key.startswith('code/') and b'\r' not in z.read(key) and f[key] == z.read(key) for key in z.namelist())
            assert sum(x.count(b'REGISTER_TILING_DEFAULT(') for x in f.values()) == 1
            z.extractall(td)
        subprocess.run([sys.executable, '-X', 'utf8', D.parents[1] / '2323/历史压缩包/validation_v722_gemini/check_bisheng_cce.py', Path(td) / 'code'], check=True)
        if '--publish' in sys.argv:
            dest.write_bytes(path.read_bytes())
        print(n, path.stat().st_size, hashlib.sha256(path.read_bytes()).hexdigest())

if __name__ == '__main__':
    main()
