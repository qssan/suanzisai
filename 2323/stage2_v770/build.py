from pathlib import Path
import zipfile,sys,subprocess,hashlib,difflib,tempfile
D=Path(__file__).resolve().parent
P=D.parent/'历史压缩包'
K='code/op_kernel/confusion_transpose_d.cpp'
T='code/op_host/confusion_transpose_d_tiling.cpp'
def get(name):
    with zipfile.ZipFile(P/('ConfusionTransposeD_2323_'+name+'.zip')) as z:
        assert z.testzip() is None
        return {n:z.read(n) for n in z.namelist() if not n.endswith('/')}
base=get('V736_V731_NLAST_GRAIN2048')
fast=get('V767_RE_GUARDED_COMBO_CODEX_CLEAN38')
pad=get('V753_V736_BANKPAD_SAFE')
def change(s,a,b):
    assert s.count(a)==1,a
    return s.replace(a,b)
def segment(s,a,b):
    i=s.index(a)
    return s[i:s.index(b,i+len(a))]
def inc(n):return (D/n).read_text(encoding='utf8')
def build(v):
    files=base.copy()
    assert set(base)==set(fast)==set(pad) and len(base)==38
    assert {n for n in base if base[n]!=fast[n]}=={K,T}
    assert {n for n in base if base[n]!=pad[n]}=={K}
    k=fast[K].decode()
    assert 'RawNonLast' not in k and 'RawByteGather' in k and 'HalfGrid' in k
    if v!='A':
        k=change(k,'p.blockCount > 1 && reinterpret_cast<uint64_t>(y) % 512','p.blockCount > 1 && reinterpret_cast<uint64_t>(y) % 32')
        mark='template<class Plan>\n__aicore__ inline void GridTranspose'
        k=change(k,mark,inc('band.inc')+mark)
        k=change(k,'g.step <= 65535U && !(reinterpret_cast<uint64_t>(y) & 511ULL)','g.step <= 65535U && !(reinterpret_cast<uint64_t>(y) & 31ULL)')
        k=change(k,'    if (id >= g.jobs) return;', '''    const uint32_t bias = static_cast<uint32_t>(reinterpret_cast<uint64_t>(y) & 511ULL);
    const bool shifted = p.blockCount > 1U && bias != 0U;
    if (id >= p.blockCount || (!shifted && id >= g.jobs)) return;
    const uint32_t total = static_cast<uint32_t>(p.totalBytes);
    const uint32_t lo = shifted ? PhysicalCut(id, p.blockCount, total, g.step, bias) : 0U;
    const uint32_t hi = shifted ? PhysicalCut(id + 1U, p.blockCount, total, g.step, bias) : total;
    if (shifted && lo >= hi) return;''')
        k=change(k,segment(k,'    for (uint64_t j = id; j < g.jobs;', '        for (uint32_t part ='),inc('loop.inc'))
        k=change(k,'            DataCopyPad(dst[dstAt], b, write);','''            if (shifted) {
                WriteBand(dst, b[back * block], dstAt + back * g.step, block, g.step, owned, lo, hi);
            } else {
                DataCopyPad(dst[dstAt], b, write);
            }''')
        k=change(k,'data.plan.blockCount > 1 && (reinterpret_cast<uint64_t>(y) & 511U)','data.plan.blockCount > 1 && (reinterpret_cast<uint64_t>(y) & 31U)')
    if v=='C':
        bank=pad[K].decode()
        start='    const uint32_t rawPitch ='
        body=segment(bank,start,'    const uint32_t id = GetBlockIdx();')
        defs=segment(bank,'__aicore__ inline uint32_t GridBudget(', 'template<class Plan>\n__aicore__ inline void GridTranspose')
        k=change(k,mark,defs+mark)
        k=change(k,'    const uint32_t pitch = g.width * run, block = g.span * run, size = g.width * block;\n',body)
        k=change(k,'2ULL * g.depth * size <=','uint64_t(g.depth) * (inSize + outSize) <=')
        k=change(k,'pipe.InitBuffer(in, g.depth, size);','pipe.InitBuffer(in, g.depth, inSize);')
        k=change(k,'pipe.InitBuffer(out, g.depth, size);','pipe.InitBuffer(out, g.depth, outSize);')
        t=base[T].decode()
        mark='    if (BatchGatherPlan(plan, ub, cores, batch, wordHint)) {'
        t=change(t,mark,'''    // Short dense matrices: use the existing DMA-only specialization before LUT planning.
    if (useSmall && small.total && small.total <= 512U && small.run <= 32U &&
        small.groups <= small.blocks && uint32_t(small.groups) * small.lines <= 16U) {
        context->SetBlockDim(1);
        if (!Store(context, small)) return ge::GRAPH_FAILED;
        context->SetTilingKey(GET_TPL_TILING_KEY(CTD_SMALL));
    } else if (BatchGatherPlan(plan, ub, cores, batch, wordHint)) {''')
        files[T]=t.encode()
    files[K]=k.encode()
    return files
names=['2323_S2A_V736_HALFG_CLEAN38.zip','2323_S2B_OFF32_FAST_CLEAN38.zip','2323_S2C_FULL_COMBO_CLEAN38.zip']
def main():
    for v,name in zip('ABC',names):
        files=build(v)
        with tempfile.TemporaryDirectory(dir=D) as td:
            tmp=Path(td)/name
            with zipfile.ZipFile(tmp,'x') as z:
                for n in sorted(files):z.writestr(zipfile.ZipInfo(n),files[n],zipfile.ZIP_DEFLATED,compresslevel=9)
            dest=D/name
            if dest.exists():assert dest.read_bytes()==tmp.read_bytes()
            else:dest=tmp
            with zipfile.ZipFile(dest) as z:
                assert not z.testzip() and len(z.infolist())==38
                assert all(n.startswith('code/') and not n.endswith(('.orig','.rej','/')) and z.read(n)==files[n] and b'\r' not in z.read(n) for n in z.namelist())
                assert sum(x.count(b'REGISTER_TILING_DEFAULT(') for x in files.values())==1
                if v!='C':assert base[T]==z.read(T)
                z.extractall(td)
            subprocess.run([sys.executable,'-X','utf8',P/'validation_v722_gemini/check_bisheng_cce.py',Path(td)/'code'],check=True)
            if '--publish' in sys.argv and dest==tmp:
                with (D/name).open('xb') as f:f.write(tmp.read_bytes())
            print(name,dest.stat().st_size,hashlib.sha256(dest.read_bytes()).hexdigest())
            (D/(v+'.diff')).write_bytes(''.join(''.join(difflib.unified_diff(base[n].decode().splitlines(True),files[n].decode().splitlines(True),'v736/'+n,v+'/'+n)) for n in (K,T)).encode())
if __name__=='__main__':main()
