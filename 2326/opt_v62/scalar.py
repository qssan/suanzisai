from build import *
from package import validator
from bounds import scan
NAME='LayerNormV3_2326_V62C_SCALAR_BF16_CODEX_CLEAN38.zip'
eligibility="""
__aicore__ inline bool ScalarEligible(const LayerNormV3FastTilingData* p, GM_ADDR x, GM_ADDR g,
                                      GM_ADDR b, GM_ADDR y) {
    return x && g && b && y && p->cores == 1U && p->rows > 0ULL && p->rows <= 32ULL &&
           p->width > 0ULL && p->width <= 64ULL && p->rows * p->width <= 256ULL &&
           (p->gammaPeriod == 1ULL || p->gammaPeriod == p->width) &&
           (p->betaPeriod == 1ULL || p->betaPeriod == p->width);
}
"""
helpers="""
    __aicore__ inline float RoundScalarBf16(float x) {
        return Number<uint16_t>::Read(Number<uint16_t>::Write(x));
    }

    // Interleave independent rows. Never combine two partial sums from one row.
    __aicore__ inline void OrderedRows(LocalTensor<float> stat, LocalTensor<uint16_t> src,
                                       uint32_t rows, uint32_t width, uint32_t stride,
                                       uint32_t padded, float invWidth) {
        uint32_t r = 0U;
        for (; r + 4U <= rows; r += 4U) {
            const uint32_t a = r * stride, b = a + stride, c = b + stride, d = c + stride;
            float sa = Number<uint16_t>::Read(src.GetValue(a));
            float sb = Number<uint16_t>::Read(src.GetValue(b));
            float sc = Number<uint16_t>::Read(src.GetValue(c));
            float sd = Number<uint16_t>::Read(src.GetValue(d));
            for (uint32_t j = 1U; j < width; ++j) {
                const float xa = Number<uint16_t>::Read(src.GetValue(a + j));
                const float xb = Number<uint16_t>::Read(src.GetValue(b + j));
                const float xc = Number<uint16_t>::Read(src.GetValue(c + j));
                const float xd = Number<uint16_t>::Read(src.GetValue(d + j));
                sa = RoundScalarBf16(sa + xa);
                sb = RoundScalarBf16(sb + xb);
                sc = RoundScalarBf16(sc + xc);
                sd = RoundScalarBf16(sd + xd);
            }
            if (width == 1U) {
                sa += 0.0f;
                sb += 0.0f;
                sc += 0.0f;
                sd += 0.0f;
            }
            stat.SetValue(r, RoundScalarBf16(sa * invWidth));
            stat.SetValue(r + 1U, RoundScalarBf16(sb * invWidth));
            stat.SetValue(r + 2U, RoundScalarBf16(sc * invWidth));
            stat.SetValue(r + 3U, RoundScalarBf16(sd * invWidth));
        }
        for (; r < rows; ++r) {
            const uint32_t at = r * stride;
            float s = Number<uint16_t>::Read(src.GetValue(at));
            if (width == 1U) s += 0.0f;
            for (uint32_t j = 1U; j < width; ++j) {
                s = RoundScalarBf16(s + Number<uint16_t>::Read(src.GetValue(at + j)));
            }
            stat.SetValue(r, RoundScalarBf16(s * invWidth));
        }
        for (; r < padded; ++r) stat.SetValue(r, 0.0f);
    }
"""
def candidate():
    s=helpers+L(383,384).replace('RunTinyBf16','RunScalarBf16')+'''        if (GetBlockIdx()) return;
        const uint64_t rowStart = 0ULL;
        const uint32_t rows = static_cast<uint32_t>(p->rows);
'''+L(402,431)+L(434,448).replace('if (!gScalar) ','').replace('if (!bScalar) ','')+L(452,465)+'''        auto scales = slab[oG].template ReinterpretCast<uint16_t>();
        auto biases = slab[oB].template ReinterpretCast<uint16_t>();
        auto g32 = slab[oG32].template ReinterpretCast<float>();
        auto b32 = slab[oB32].template ReinterpretCast<float>();

        if (xAl) DataCopy(input, x[rowElemOff], elems);
        else LoadRows(input, x[rowElemOff], rows, width, rowStride);
        if (gAl) DataCopy(scales, gamma, width);
        else Load1D(scales, gamma, gScalar ? 1U : width);
        if (bAl) DataCopy(biases, beta, width);
        else Load1D(biases, beta, bScalar ? 1U : width);
        Duplicate(ones, 1.0f, rowsPad);
        Sync<HardEvent::MTE2_V>();
'''+L(506,508)+'''        Sync<HardEvent::MTE2_S>();
        const float g0 = gScalar ? Number<uint16_t>::Read(scales.GetValue(0)) : 1.0f;
        const float b0 = bScalar ? Number<uint16_t>::Read(biases.GetValue(0)) : 0.0f;
        OrderedRows(mean32, input, rows, width, rowStride, rowsPad, p->invWidth);
        Sync<HardEvent::S_V>();
        if (wantM) Cast(means16.template ReinterpretCast<bfloat16_t>(), mean32, RoundMode::CAST_RINT, rowsPad);
        PipeBarrier<PIPE_V>();
'''+L(542,557)+'''        // output aliases input. Read the rounded squares only after the vector cast.
        Sync<HardEvent::V_S>();
        OrderedRows(rstd32, output, rows, width, rowStride, rowsPad, p->invWidth);
        Sync<HardEvent::S_V>();
'''+L(591,621).replace('Muls(sumWork, rstd32, g0, rows);','Muls(sumWork, rstd32, g0, rowsPad);')
    return s
def make():
    a=base.copy()
    a[H]=(L(1,29)+eligibility+L(30,382)+candidate()+L(383,99999)).encode()
    key='        op.RunTinyBf16('
    assert a[K].decode().count(key)==1
    a[K]=a[K].decode().replace(key,'''        if (NsLayerNormV3::ScalarEligible(&p, x, gamma, beta, y)) {
            op.RunScalarBf16(x, gamma, beta, y, mean, rstd, &p);
            return;
        }
'''+key).encode()
    for n,b in a.items():
        if b and not b.endswith(b'\n'):a[n]+=b'\n'
    return a
def audit(a):
    body=candidate()
    assert L(30,382).encode() in a[H] and a[H].endswith(L(383,99999).encode())
    assert [n for n in base if base[n].rstrip(b'\n')!=a[n].rstrip(b'\n')]==[K,H]
    assert not re.search(r'Gather\(|TransDataTo5HD|sqrtf|fabsf|Reciprocal|Rsqrt|static_cast<float>',body)
    assert body.count('Sqrt(')==body.count('Div(')==1
    assert 'PipeBarrier' not in helpers
    for call in ['Sync<HardEvent::MTE2_V>();','Sync<HardEvent::MTE2_S>();','Sync<HardEvent::S_V>();','Sync<HardEvent::V_S>();','Sync<HardEvent::V_MTE3>();','Sqrt(sumWork, rstd32, rows);','Div(rstd32, ones, sumWork, rows);','Number<uint16_t>::Read(','SetValue(','GetValue(']:
        assert call in body and call in base[H].decode(),call
    assert body.count('Sync<HardEvent::')==6
    scan(a)
    peak=forced=0
    for r in range(1,33):
        for w in range(1,65):
            q=(r+7)//8*8;s=(w+15)//16*16
            parts=[4*q]*4+[32*q,2*r*s,4*r*s,4*r*s,2*s,2*s,4*s,4*s]+[(q*2+31)//32*32]*2
            assert all(u%32==0 for u in parts) and sum(parts)<=184320 and 1<=s//8<=8
            assert 0<r<=255 and (r-1)*s+w<=r*s and r<=q
            forced=max(forced,sum(parts))
            if r*w<=256:peak=max(peak,sum(parts))
    print('C peak guarded/forced',peak,forced)
def check(a,d):
    audit(a)
    subprocess.run([sys.executable,validator,d/'code'],check=True)
    h=a[H].decode()
    tiny=h[h.index('namespace NsLayerNormV3'):h.index('template<class T>\nclass LayerNormV3 {')]+'\n}\n'
    va=read(next(P.glob('*V62A*CLEAN38.zip')))[H].decode()
    tiny+=va[va.index('namespace NsLayerNormV3'):va.index('template<class T>\nclass LayerNormV3 {')].replace('namespace NsLayerNormV3','namespace VersionA')+'\n}\n'
    cpp=instrument(tiny)+(D/'scalar_test.cpp').read_text(encoding='utf-8-sig')
    (d/'scalar.cpp').write_bytes(cpp.encode())
    subprocess.run(['g++','-O2','-std=c++17','-fno-strict-aliasing','-ffp-contract=off','-I',d/'code/op_kernel',d/'scalar.cpp','-o',d/'scalar.exe'],check=True)
    subprocess.run([d/'scalar.exe'],check=True)
def instrument(tiny):
    s=(D/'mock.cpp').read_text(encoding='utf-8-sig')
    s=s.replace('MTE2_S,V_MTE3,S_V','MTE2_S,V_MTE3,S_V,V_S').replace('event[5]','event[6]').replace('event[4]','event[5]')
    s=s.replace('static int event','static int vectors;\nstatic int event')
    s=re.sub(r'(void (?:Duplicate|Adds|Muls|Sqrt|Div|Add|Mul|name|Brcb|Cast|Gather|TransDataTo5HD)\([^\n{]+\)\{)',r'\1++vectors;',s)
    return s.replace('// KERNEL',tiny)
def main():
    out=P/NAME;a=make()
    (D/'V62C.diff').write_bytes(''.join(''.join(difflib.unified_diff(base[n].decode().splitlines(True),a[n].decode().splitlines(True),'a/'+n,'b/'+n)) for n in (H,K)).encode())
    with tempfile.TemporaryDirectory() as tmp:
        d=Path(tmp);zpath=d/NAME
        with zipfile.ZipFile(zpath,'x') as z:
            for n in sorted(a):z.writestr(zipfile.ZipInfo(n),a[n],zipfile.ZIP_DEFLATED,compresslevel=9)
        if out.exists():
            assert out.read_bytes()==zpath.read_bytes()
            zpath=out
        b=read(zpath)
        assert a==b and all(n.startswith('code/') and '..' not in n and not n.endswith(('/','.orig','.rej')) and b'\r' not in t and (not t or t.endswith(b'\n')) for n,t in b.items())
        with zipfile.ZipFile(zpath) as z:z.extractall(d)
        check(b,d)
        if '--build' in sys.argv and not out.exists():
            with out.open('xb') as f:f.write(zpath.read_bytes())
        print(zpath.name,zpath.stat().st_size,hashlib.sha256(zpath.read_bytes()).hexdigest(),'38 code/ CR=0 orig/rej=0 CRC OK')
if __name__=='__main__':main()
