from pathlib import Path
import zipfile, hashlib

D=Path(__file__).resolve().parent
S3=D.parent/'stage3_v64/2326_S3A_MIXED_KEYS_CLEAN38.zip'
S4=D.parent/'stage4_v65/2326_S4A_CLEAN_PIPE_BF16_CLEAN38.zip'
H='code/op_kernel/layer_norm_v3.h'
with zipfile.ZipFile(S3) as z: f={n:z.read(n) for n in z.namelist()}
with zipfile.ZipFile(S4) as z: s4={n:z.read(n) for n in z.namelist()}

def span(s,a,b):
    i=s.index(a); j=s.index(b,i+len(a)); return s[i:j]

base=f[H].decode()
other=s4[H].decode()
classes=['template<class T>\nclass LayerNormV3Tiny {',
         'class LayerNormV3TinyBf16 {',
         'template<class T>\nclass MixedTiny {',
         'class MixedTinyBf16 {']
for idx in (0,2):
    start=classes[idx]; end=classes[idx+1]
    replacement=span(other,start,end).replace('const auto id = EVENT_ID0;', 'const auto id = pipe.FetchEventID(event);')
    base=base.replace(span(base,start,end),replacement,1)
assert base.count('ColdTiny(')>=2
f[H]=base.encode()
for name in ('code/op_host/layer_norm_v3_tiling.cpp',
             'code/op_kernel/layer_norm_v3.cpp',
             'code/op_kernel/layer_norm_v3_tiling_key.h'):
    f[name]=s4[name]
forbidden=(b'TransDataTo5HD',b'PackColumns',b'EVENT_ID0')
print('forbidden counts',[(w.decode(),sum(x.count(w) for x in f.values())) for w in forbidden])
assert all(sum(x.count(w) for x in f.values())==0 for w in forbidden)
assert len(f)==38
out=D/'2326_S5C_CLEAN_SAFE_PB_V2_CLEAN38.zip'
assert not out.exists()
with zipfile.ZipFile(out,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
    for n,x in sorted(f.items()):z.writestr(n,x)
print(out.name,out.stat().st_size,hashlib.sha256(out.read_bytes()).hexdigest())
