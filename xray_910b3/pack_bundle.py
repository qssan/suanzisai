from bundle import D,Z,source
import hashlib,tarfile,zipfile,io,gzip

def sha(b):return hashlib.sha256(b).hexdigest()
def main():
    sources=sorted(p for p in D.iterdir() if p.suffix in {'.py','.cpp','.h','.sh','.md'})
    files={p.name:p.read_bytes() for p in sources}
    assert {'README.md','run_xray_all.sh','probe.cpp','parse_xray.py','audit_elf.py','run.py','bench.h','test_local_parsers.py'}<=files.keys()
    for k,x in files.items():
        assert b'\r' not in x and not x.startswith(b'\xef\xbb\xbf'),k
        x.decode('utf8')
    print('LF PASS',len(files),'text files')
    for k,n in Z.items():
        data=source(k).read_bytes()
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            assert z.testzip() is None and 'code/build.sh' in z.namelist()
        files['baselines/'+n]=data
        print(k,len(data),sha(data))
    assert len(files)==len(sources)+6
    files['SHA256SUMS']=''.join(sha(x)+'  '+n+'\n' for n,x in files.items()).encode()
    dest=D/'xray_910b3_upload.tar.gz'
    buf=io.BytesIO()
    with tarfile.open(fileobj=buf,mode='w') as tar:
        for n,x in files.items():
            t=tarfile.TarInfo('xray_910b3/'+n)
            t.mode=0o755 if n.endswith('.sh') else 0o644
            t.size=len(x)
            tar.addfile(t,io.BytesIO(x))
    payload=gzip.compress(buf.getvalue(),compresslevel=9,mtime=0)
    assert len(payload)<1000000
    dest.write_bytes(payload)
    assert gzip.decompress(dest.read_bytes())==buf.getvalue()
    with tarfile.open(dest,'r:gz') as tar:
        assert tar.getnames()==['xray_910b3/'+n for n in files]
        for n,x in files.items():assert tar.extractfile('xray_910b3/'+n).read()==x
    for k,n in Z.items():assert source(k).read_bytes()==files['baselines/'+n]
    print('TAR PASS',dest.name,len(files),'members',len(payload),'bytes',sha(payload))
if __name__=='__main__':main()
