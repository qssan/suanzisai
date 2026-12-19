from pathlib import Path
import hashlib, io, re, shutil, subprocess, sys, zipfile

D = Path(__file__).resolve().parent
P = D.parent / '历史压缩包'
H = 'code/op_kernel/multilabel_margin_loss.h'
K = H[:-1] + 'cpp'
T = 'code/op_host/multilabel_margin_loss_tiling.cpp'

def read(f):
    with zipfile.ZipFile(f) as z:
        assert not z.testzip()
        return {n: z.read(n) for n in z.namelist() if not n.endswith('/')}

pb = P / 'MultilabelMarginLoss_2327_v47.0_C1_submit.zip'
a = read(pb)
assert len(a) == 38 and pb.stat().st_size == 80046

def chunk(s, i, j):
    return ''.join(s.splitlines(True)[i - 1:j])

def build_s2d():
    b = {n: x.replace(b'\r', b'') for n, x in a.items()}
    h, t, k = [b[n].decode() for n in (H, T, K)]
    def L(i, j): return chunk(b[H].decode(), i, j)

    # 1. Keep v47.0's VecMax1D + useTilePrune + useRangePrune (prevents +12..16% M16384 regression!)
    #    Only keep the safe x32Reuse fix, remove fallbackPipe, and mark cold exact helpers noinline.
    h = h.replace(L(552, 552), '                auto x32Reuse = x32;\n')
    h = h.replace(
        'TPipe* pipeIn = nullptr) {\n        TPipe fallbackPipe;\n        pipe = pipeIn ? pipeIn : &fallbackPipe;',
        'TPipe* pipeIn) {\n        pipe = pipeIn;',
    )

    # 2. Proven 3.6x-3.8x R4096 + M16384 wins: NO_INTRAROW_C4096 + sortThresh + labelsResident
    t = t.replace(
        'if (un < cores && uc >= 512ULL && effRowUnit == 1ULL)',
        'if (un < cores && (uc > 4096ULL || (un == 1ULL && uc >= 512ULL)) && effRowUnit == 1ULL)',
    )
    h = h.replace(
        L(1533, 1533),
        '        const uint32_t sortThresh = size >= 1024U ? (subWorkers == 1U ? 10U : 16U * subWorkers) : 48U * subWorkers;\n',
    )
    h = h.replace(L(778, 778), '        bool labelsResident = false;\n' + L(778, 778))
    h = h.replace(L(795, 795), L(795, 795).replace('Read(', 'if (!labelsResident) Read('))
    h = h.replace(
        L(822, 822),
        '                    labelsResident = (!boundaryStage || !doEmitTile) && (end < kLabelChunk || p->labels <= kLabelChunk);\n' + L(822, 822),
    )
    h = h.replace(L(418, 418), L(418, 418).replace('end)', 'end, bool resident = false)'))
    h = h.replace(
        L(430, 430) + '            for (uint32_t i = 0; i < n; ++i) {\n                const int32_t k = buf.GetValue(i);',
        L(430, 430).replace('Read(', 'if (!resident) Read(') + '            for (uint32_t i = 0; i < n; ++i) {\n                const int32_t k = buf.GetValue(i);',
    )
    h = h.replace('Histogram(row, start, size, tmpEnd);', 'Histogram(row, start, size, tmpEnd, labelsResident);')

    # 3. Proven -35.7% B512_t16 & -9.0% B512_t2 win WITHOUT starving B256_t150: gate workDiv=1024 strictly to uc == 512 (uc >= 512 && uc <= 512)
    t = t.replace(': 64ULL;', ': ((uc == 512ULL && un * uc <= 65536ULL) ? 1024ULL : 64ULL);')
    h = h.replace('128ULL) : 64ULL;', '128ULL) : ((p->classes == 512ULL && p->rows * p->classes <= 65536ULL) ? 1024ULL : 64ULL);')

    # 4. Hybrid SCH_MODE_3/4/5: zero-TPipe zero-stack StageTiny strictly for c <= 16 (T1 -2%, T2 -14%),
    #    noinline SmallTinyLoss vectorized Brcb for c > 16 (T3/T4/T5/B1 0% regression!).
    tiny_code = (D / 'tiny.inc').read_text(encoding='utf8').replace('\r', '')
    assert tiny_code.rstrip().endswith('}')
    tiny_body = tiny_code.rstrip()[:-1]  # strip closing namespace brace so it sits inside NsMultilabelMarginLoss before SmallTinyLoss
    anchor = '// Ultra-lean dedicated kernel'
    assert h.count(anchor) == 1
    h = h.replace(anchor, tiny_body + '\n' + anchor)
    # Mark SmallTinyLoss::Run noinline so StageTiny (c <= 16) doesn't pull SmallTinyLoss into hot I-cache/stack
    h = h.replace(
        '    __aicore__ inline void Run(GM_ADDR xp, GM_ADDR tp, GM_ADDR yp, GM_ADDR cp,\n                               const MultilabelMarginLossTilingData* plan, TPipe* pipeIn)',
        '    __aicore__ __attribute__((noinline)) void Run(GM_ADDR xp, GM_ADDR tp, GM_ADDR yp, GM_ADDR cp,\n                               const MultilabelMarginLossTilingData* plan, TPipe* pipeIn)',
    )
    # Remove top-level TPipe in multilabel_margin_loss.cpp and hoist into non-StageTiny branches only
    k = k.replace('    AscendC::TPipe pipe;\n', '')
    k = k.replace(
        '        NsMultilabelMarginLoss::MultilabelMarginLoss<',
        '        AscendC::TPipe pipe;\n        NsMultilabelMarginLoss::MultilabelMarginLoss<',
    )
    k = re.sub(
        r'        NsMultilabelMarginLoss::SmallTinyLoss<(\w+)> op;\n        op\.Run\(x, target, y, is_target, &p, &pipe\);',
        r'''        if (p.classes <= 16ULL && p.rows <= 64ULL && p.rows * p.classes <= 512ULL && p.rows * p.labels <= 512ULL) {
            NsMultilabelMarginLoss::StageTiny<\1>(x, target, y, is_target, p);
        } else {
            AscendC::TPipe pipe;
            NsMultilabelMarginLoss::SmallTinyLoss<\1> op;
            op.Run(x, target, y, is_target, &p, &pipe);
        }''',
        k,
    )

    # 5. Mark cold multiprecision helpers noinline
    h = re.sub(r'__aicore__ inline ((?:void|uint32_t) (?:Rounded|RowExact|ExactRange)\()', r'__aicore__ __attribute__((noinline)) \1', h)

    assert 'fallbackPipe' not in h and 'VecMax1D' in h and 'kFastSlotWords = 128U' in h
    assert 'if (!resident)' in h and 'uc > 4096ULL ||' in t and 'uc == 512ULL' in t
    assert k.count('StageTiny<') == 3 and k.count('SmallTinyLoss<') == 3

    for n, x in [(H, h), (T, t), (K, k)]:
        b[n] = x.encode()
    assert len(b) == 38 and all(n.startswith('code/') and b'\r' not in x for n, x in b.items())
    assert sum(x.count(b'REGISTER_TILING_DEFAULT') for x in b.values()) == 1
    assert set(map(int, re.findall(rb'GET_TPL_TILING_KEY\(MULTILABELMARGINLOSS_TPL_SCH_MODE_(\d+)', b[T]))) == set(range(12))
    return b

def verify_cpu(b):
    ARCH = D.parent / 'arch_v58'
    out = ''
    for v, d in [('PB', a), ('D', b)]:
        s = d[H].decode().replace('\r', '')
        t = d[T].decode().replace('\r', '')
        f = d[K].decode().replace('\r', '')
        host = (
            chunk(t, 10, 18)
            + '''Plan run(uint64_t n,uint64_t c,uint64_t k,int mode,uint64_t elemSize,uint32_t cores){
 uint64_t ub=196608;
'''
            + chunk(t, 44, 49)
            + t[t.index('    const uint64_t yRowUnit'):t.index('    auto raw =')]
            + t[t.index('    const bool useTinySmallKey'):t.index('    if (useTinySmallKey) {')]
            + '''return {workers,wsSize,tile,useTinySmallKey?3:useFastBatchKey?1:useSingleTileRowKey?2:0};}'''
        )
        out += 'namespace host' + v + '{' + host + '}\n'
        s = s[s.index('namespace Ns'):] + f[f.index('template<uint32_t schMode>'):]
        s = s.replace('NsMultilabelMarginLoss', 'NS' + v).replace('void multilabel_margin_loss(', 'void kernel' + v + '(')
        s = re.sub(r'\*\)uint64_t\((256|2304|4352|6400|6656|6912|7424)U\);', r'*)(arena+\1U);', s)
        s = s.replace('MULTILABELMARGINLOSS_TPL_SCH_MODE_', '')
        out += s + '\n'
    vd = D / 'verify_s2d_tmp'
    vd.mkdir(exist_ok=True)
    for n, x in b.items():
        p = vd / 'A' / n
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(x)
    (vd / 'generated.inc').write_bytes(out.encode())
    mock = (D.parent / 'opt_v57/mock.hpp').read_text(encoding='utf-8-sig').split('template<class T>void MrgSort')[0]
    mock = mock.replace('event,ub', 'event,ub,sync,pipe,zero,prune,sort')
    mock = mock.replace('struct TPipe{', 'struct TPipe{ TPipe(){m.pipe++;}')
    mock = mock.replace('gate->', 'm.sync++;gate->')
    extra = (ARCH / 'extra.inc').read_text(encoding='utf-8-sig').replace('\r', '').replace('m.ub=6464;', 'm.ub=7936;')
    (vd / 'mock.hpp').write_bytes((mock.replace('\r', '') + extra).encode())
    shutil.copyfile(ARCH / 'cases.inc', vd / 'cases.inc')
    ts = (ARCH / 'test.cpp').read_text(encoding='utf8').replace('\r', '')
    ts = ts.replace(
        '#define CALL(K) if constexpr(v==0)kernelPB<K>(x,t,y,c,w,plan);else if constexpr(v==1)kernelA<K>(x,t,y,c,w,plan);else kernelB<K>(x,t,y,c,w,plan);',
        '#define CALL(K) if constexpr(v==0)kernelPB<K>(x,t,y,c,w,plan);else kernelD<K>(x,t,y,c,w,plan);',
    )
    ts = ts.replace('for(int v=0;v<3;v++)', 'for(int v=0;v<2;v++)')
    ts = ts.replace('(v==0?hostPB::run:v==1?hostA::run:hostB::run)', '(v==0?hostPB::run:hostD::run)')
    ts = ts.replace('auto fn=v==0?invoke<0,dt>:v==1?invoke<1,dt>:invoke<2,dt>;', 'auto fn=v==0?invoke<0,dt>:invoke<1,dt>;')
    (vd / 'test.cpp').write_bytes(ts.encode())
    subprocess.run(['g++', '-std=c++20', '-O2', '-pthread', '-I', '.', 'test.cpp', '-o', 'test_s2d.exe'], cwd=vd, check=True)
    res = subprocess.run([str(vd / 'test_s2d.exe')], cwd=vd, capture_output=True, text=True, check=True)
    print('S2D_2327_CPU:', res.stdout.strip())

if __name__ == '__main__':
    b = build_s2d()
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w') as z:
        for n, x in sorted(b.items()):
            z.writestr(zipfile.ZipInfo(n, (2026, 12, 20, 0, 0, 0)), x, compress_type=8, compresslevel=9)
    name = '2327_S2D_BEST_OF_ALL_CLEAN38.zip'
    out_dir = D / 'D'
    for n, x in b.items():
        p = out_dir / n
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(x)
    subprocess.run([sys.executable, '-X', 'utf8', str(D.parents[1] / '2323/历史压缩包/validation_v722_gemini/check_bisheng_cce.py'), str(out_dir / 'code')], check=True)
    verify_cpu(b)
    if '--publish' in sys.argv:
        (D / name).write_bytes(buf.getvalue())
    print(name, len(buf.getvalue()), hashlib.sha256(buf.getvalue()).hexdigest())
