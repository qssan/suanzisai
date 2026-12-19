from build import *
import concurrent.futures
def make(h):
    mock=(D.parent/'opt_v62/mock.cpp').read_text(encoding='utf-8-sig')
    mock=mock.replace('180*1024','190*1024').replace('VECCALC};','VECCALC,VECOUT};').replace('MTE2_S,V_MTE3,S_V','MTE2_S,V_MTE3,S_V,V_MTE2,V_S,MTE3_V,MTE3_MTE2,MTE2_MTE3,MTE3_S,S_MTE2,S_MTE3').replace('event[5]','event[32]')
    mock=mock.replace('struct TBuf{template','struct TBuf{unsigned off=0;template').replace('return {(T*)ub};','return {(T*)(ub+off)};')
    mock=mock.replace('struct TPipe {','struct TPipe { unsigned used=0;').replace('InitBuffer(B&,unsigned n){assert(n<=sizeof ub&&n%32==0);allocSize=n;peak=std::max(peak,(int)n);memset(ub,0,n);','InitBuffer(B& buf,unsigned n){buf.off=used;used+=n;assert(used<=sizeof ub&&n%32==0);allocSize=used;peak=std::max(peak,(int)used);memset(ub+buf.off,0,n);')
    mock=mock.replace('idx,unsigned,int n','idx,unsigned bias,int n').replace('idx.a[i]/4','(idx.a[i]+bias)/4')
    mock=mock.replace('void Mul(F a,F b,F c,int n)', 'void Sub(F a,F b,F c,int n){for(int i=0;i<n;i++)a.a[i]=b.a[i]-c.a[i];}\nvoid Mul(F a,F b,F c,int n)')
    mock=mock.replace('// KERNEL','''namespace AscendC{
template<class T>void AddImpl(T*a,T*b,T*c,int n){Add({a},{b},{c},n);}
template<class T,class U>void CastImpl(T*a,U*b,RoundMode m,int n){Cast(LocalTensor<T>{a},LocalTensor<U>{b},m,n);}
void pipe_barrier(int){barriers++;}
}
''')
    tiny=between(h,'namespace NsLayerNormV3','template<class T>\nclass LayerNormV3 {')
    main=between(h,'template<class T>\nclass LayerNormV3 {','    __aicore__ inline void Expanded(').replace('class LayerNormV3 {','struct LayerNormV3 {')
    main+=L(811,914)+L(1051,1112)
    main+='''void FinishWorkspaceStats(uint32_t,LocalTensor<T>,LocalTensor<T>,uint32_t,uint32_t){assert(false);}
template<class... A>void VecRowSum(A...){assert(false);}
'''
    main+=between(h,'    // Batched PIPE_V Gather path for wide','    // Fast tiled vectorized path for ultra-wide')
    main+=between(h,'    // Unified zero-stall vectorized Batches','    // 48-core 512B-aligned Split-Reduction')
    return mock+tiny+main+'};\n}\n'+inc('check.cpp')
def work(v):
    with tempfile.TemporaryDirectory(dir=D) as td:
        p=Path(td)
        if '--draft' in sys.argv:files=build(v)
        else:
            with zipfile.ZipFile(D/names['ABC'.index(v)]) as z:
                files={k:z.read(k) for k in (H,F,T,K)}
        assert 'p.width <= 512ULL' in files[T].decode() and 'BlockReduceSum(' in files[H].decode().split('class LayerNormV3TinyBf16')[0]
        assert '(!simpleParams && !denseRowVarying)' in files[T].decode() and '!p.gammaPeriod' not in files[K].decode()
        assert 'p.gammaPeriod != p.width' in files[K].decode() and 'slab(TPosition' not in files[H].decode()
        (p/'layer_norm_v3_tiling_data.h').write_bytes(files[F])
        (p/'run.cpp').write_bytes(make(files[H].decode()).encode())
        for cmd in [['g++','-O2','-std=c++17','-fno-strict-aliasing','-ffp-contract=off','run.cpp','-o','check.exe'],[str(p/'check.exe')]]:
            r=subprocess.run(cmd,cwd=p,capture_output=True)
            if r.returncode:raise RuntimeError(r.stdout[-450:].decode(errors='replace')+r.stderr[:2000].decode(errors='replace'))
        print(v,r.stdout.decode().strip())
if __name__=='__main__':
    with concurrent.futures.ThreadPoolExecutor(3) as pool:list(pool.map(work,'ABC' if '--one' not in sys.argv else 'C'))
