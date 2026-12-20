from pathlib import Path
import sys
root=Path.cwd()
v=sys.argv[1]
src=(root/'2327/gemini_g1/verify_g1.py').read_text(encoding='utf8')
src=src.replace("D = Path(__file__).resolve().parent","D = root/'2327/gemini_g1'").split("if '--one'")[0]
exec(src)
vd=root/'verify_local_tmp'/v
vd.mkdir(exist_ok=True)
path=vd.with_suffix('.zip')
name=path.name
out=io.BytesIO(path.read_bytes())
orig="from build import *\nparent=False\nbold=False\n"+orig[orig.index('with zipfile.ZipFile(path if'):]
orig=orig.replace('make(False)[T]','b[T]').replace('extractall(vd/','extractall(vd/')
exec(orig)
