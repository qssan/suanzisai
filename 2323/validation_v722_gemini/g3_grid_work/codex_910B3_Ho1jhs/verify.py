from pathlib import Path
import hashlib
def sig(d):
 a=sorted((x.relative_to(d).as_posix(),hashlib.sha256(x.read_bytes()).hexdigest()) for x in Path(d).rglob('*') if x.is_file() and 'build' not in x.relative_to(d).parts)
 print(d,len(a),hashlib.sha256(str(a).encode()).hexdigest())
sig('code')
