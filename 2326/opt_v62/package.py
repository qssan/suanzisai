from build import *
from verify import run
from bounds import scan

root=D.parents[1]
validator=root/'2323/历史压缩包/validation_v722_gemini/check_bisheng_cce.py'
def evidence(a,v):
    z=next((root/'2323/历史压缩包').glob('*2323_V765*CLEAN38.zip'))
    k=read(z)['code/op_kernel/confusion_transpose_d.cpp'].decode()
    for call in ['TransDataTo5HD<uint16_t>(to, from, prm);','copy_gm_to_ubuf_align_b8(', 'copy_ubuf_to_gm_align_b8(', 'set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);','wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);','.GetPhyAddr()']:
        assert call in k and call in a[H].decode()
    known=base[H].decode()+'\n'+k
    funcs=r'\b([A-Za-z_]\w*)\s*(?:<[^;(){}]+>)?\('
    added=set(re.findall(funcs,common+routine(True)+(routine(False) if v=='B' else '')))
    assert not (added-set(re.findall(funcs,known))-{'TinyRead','TinyWrite','TinyEligible','TinyTranspose','RawTinyBf16','RawTiny','return'}),added-set(re.findall(funcs,known))
    assert [n for n in base if base[n].rstrip(b"\n")!=a[n].rstrip(b"\n")]==[K,H]
    assert a[H].endswith(L(383,99999).encode())
    if v=='A':assert L(30,382).encode() in a[H]
    assert b'Gather(' not in routine(True).encode() and 'idxI32' not in routine(True)
    print('PASS source provenance / unchanged fallback',v)
def submit(v,create):
    name='LayerNormV3_2326_V62'+v+'_RAWTINY_'+('BF16' if v=='A' else 'ALL')+'_CODEX_CLEAN38.zip'
    out=P/name
    expected=generate(v)
    with tempfile.TemporaryDirectory() as tmp:
        d=Path(tmp)
        zpath=d/name
        with zipfile.ZipFile(zpath,'x') as z:
            for n in sorted(expected):
                z.writestr(zipfile.ZipInfo(n),expected[n],zipfile.ZIP_DEFLATED,compresslevel=9)
        if not create:assert out.is_file()
        if out.exists():
            assert out.read_bytes()==zpath.read_bytes(),'Refusing to replace existing archive'
            zpath=out
        a=read(zpath)
        assert a==expected and all(n.startswith('code/') and '..' not in n and not n.endswith(('/','.orig','.rej')) and b'\r' not in b and (not b or b.endswith(b'\n')) for n,b in a.items())
        evidence(a,v)
        with zipfile.ZipFile(zpath) as z:z.extractall(d)
        subprocess.run([sys.executable,validator,d/'code'],check=True)
        scan(a)
        run(a,v)
        if not out.exists() and create:
            with out.open('xb') as dest:dest.write(zpath.read_bytes())
        if out.exists():assert read(out)==expected
        print(name,zpath.stat().st_size,hashlib.sha256(zpath.read_bytes()).hexdigest(),'38 code/ CR=0 orig/rej=0 CRC OK')
if __name__=='__main__':
    for v in 'AB':submit(v,'--build' in sys.argv)
