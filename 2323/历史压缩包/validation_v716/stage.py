import hashlib,zlib,json,sys
from pathlib import Path
tag,base,delta,target=json.loads(zlib.decompress(Path(sys.argv[1]).read_bytes()))
root=Path('/workspace/ctd_v714_hw/work/final/code')
dst=Path('work')/tag/'code'
sha=lambda b:hashlib.sha256(b).hexdigest()
assert len(base)==38
out={}
for n,h in base.items():
 b=(root/n).read_bytes();assert sha(b)==h,n
 lines=b.decode().splitlines(True)
 for i,j,val in reversed(delta.get(n,[])):lines[i:j]=[val]
 p=dst/n;p.parent.mkdir(exist_ok=True,parents=True);p.write_bytes(''.join(lines).encode())
 out[n]=sha(p.read_bytes())
assert sha(json.dumps(out,sort_keys=True,separators=(',',':')).encode())==target
Path(tag+'-manifest.json').write_text(json.dumps(out))
print('verified',tag,target[:16])
