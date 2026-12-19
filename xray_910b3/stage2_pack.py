import gzip, hashlib, io, tarfile, zipfile
from pathlib import Path
import run_stage2

D = Path(__file__).resolve().parent


def sha(b):
    return hashlib.sha256(b).hexdigest()


def main():
    text_names = [
        'README.md',
        'audit_elf.py',
        'bench.h',
        'bench_2323_xray.cpp',
        'bench_2326_xray.cpp',
        'bench_2327_xray.cpp',
        'bundle.py',
        'parse_xray.py',
        'run_stage2.py',
        'run_stage2.sh',
    ]
    files = {}
    for name in text_names:
        p = D / name
        data = p.read_bytes().replace(b'\r\n', b'\n').replace(b'\r', b'\n')
        assert not data.startswith(b'\xef\xbb\xbf'), name
        data.decode('utf8')
        # Keep workspace file pure LF too
        if p.read_bytes() != data:
            p.write_bytes(data)
        files[name] = data
    print('LF PASS', len(files), 'text files')

    for k, (sub, zname, _) in run_stage2.VARIANTS.items():
        zpath = run_stage2.zip_source(k)
        assert zpath.is_file(), f'missing {zpath}'
        data = zpath.read_bytes()
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            assert z.testzip() is None, zname
            names = [n for n in z.namelist() if not n.endswith('/')]
            assert len(names) == 38, (zname, len(names))
            assert 'code/build.sh' in names, zname
            if sub in ('stage2', 'stage3'):
                for n in names:
                    assert b'\r' not in z.read(n), (zname, n)
        files[f'{sub}/{zname}'] = data
        print(f'{k:12s} {sub:9s} {len(data):6d} B  {sha(data)[:16]}')

    files['SHA256SUMS_STAGE2'] = ''.join(f'{sha(x)}  {n}\n' for n, x in sorted(files.items())).encode()
    dest = D / 'stage2_910b3_upload.tar.gz'
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode='w') as tar:
        for n in sorted(files):
            x = files[n]
            t = tarfile.TarInfo('xray_910b3/' + n)
            t.mode = 0o755 if n.endswith('.sh') else 0o644
            t.size = len(x)
            tar.addfile(t, io.BytesIO(x))
    payload = gzip.compress(buf.getvalue(), compresslevel=9, mtime=0)
    dest.write_bytes(payload)
    assert gzip.decompress(dest.read_bytes()) == buf.getvalue()
    with tarfile.open(dest, 'r:gz') as tar:
        members = tar.getnames()
        assert len(members) == len(files)
    print(f'TAR PASS {dest.name} members={len(files)} size={len(payload)} B sha256={sha(payload)[:16]}')


if __name__ == '__main__':
    main()
