from pathlib import Path
import zipfile,sys,subprocess,hashlib,tempfile,io
D=Path(__file__).resolve().parent
P=D.parent/'历史压缩包'
S=D.parent/'stage2_v770'
K='code/op_kernel/confusion_transpose_d.cpp'
names=['2323_S3A_BATCH_ONLY_CLEAN38.zip']
def inc(n):return (S/n).read_text(encoding='utf8')
def segment(s,a,b):
 i=s.index(a);return s[i:s.index(b,i+len(a))]
def read(v):
 with zipfile.ZipFile(next(S.glob('*_S2'+v+'_*.zip'))) as z:
  assert z.testzip() is None
  return {n:z.read(n) for n in z.namelist()}
def build(v):
 b=read('A');d=read('D')
 assert [n for n in b if b[n]!=d[n]]==[K]
 h=b[K].decode()
 guard=segment(h,'    const bool useHalf5HD','    const uint32_t id')
 assert h.replace(guard,'')==d[K].decode().replace(segment(d[K].decode(),'    const bool useHalf5HD','    const uint32_t id'),'')
 # Admit only contiguous batches of identical dense 2D matrices.
 g=guard.replace('p.axisCount == 2U','(p.axisCount == 2U || p.axisCount == 3U)').replace('p.srcStride[0] == 2U && p.srcStride[1] == 2ULL * g.rows && p.srcStride[1] <= 65535U', '''p.srcStride[p.axisCount - 2U] == 2U && p.srcStride[p.axisCount - 1U] == 2ULL * g.rows &&
        p.srcStride[p.axisCount - 1U] <= 65535U &&
        (p.axisCount == 2U || (p.srcStride[0] == uint64_t(g.rows) * g.step &&
         p.extent[1] == g.rows && 2ULL * p.extent[2] == g.step))''')
 b[K]=h.replace(guard,g).encode()
 T='code/op_host/confusion_transpose_d_tiling.cpp'
 t=b[T].decode()
 anchor='            CTDGrid gt{t, grid};'
 assert t.count(anchor)==1
 t=t.replace(anchor,'''            // Retile only standalone dense matrix batches. Never increase UB demand.
            if (t.axisCount == 3U && t.runBytes == 2U && t.srcStride[1] == 2U &&
                t.srcStride[2] == 2ULL * grid.rows && t.srcStride[2] <= 65535U &&
                t.srcStride[0] == uint64_t(grid.rows) * grid.step && grid.step <= 65535U &&
                grid.inner == grid.span && grid.width >= 16U && !(grid.width % 16U) &&
                grid.rows % grid.width && !(grid.rows % 16U) && grid.pack == 1U &&
                grid.step == grid.span * 2U && !(grid.step % 512U)) {
                uint32_t w = grid.width;
                while (w >= 16U && grid.rows % w) w -= 16U;
                if (w >= 16U) {
                    grid.width = w;
                    grid.jobs = (grid.jobs / grid.planes) * (grid.rows / w);
                    grid.planes = grid.rows / w;
                    if (grid.tableRows > w) grid.tableRows = w;
                }
            }
'''+anchor)
 b[T]=t.encode()
 return b
if __name__=='__main__':
 b=build('A');buf=io.BytesIO()
 with zipfile.ZipFile(buf,'w') as z:
  for n,x in sorted(b.items()):z.writestr(zipfile.ZipInfo(n),x,zipfile.ZIP_DEFLATED,compresslevel=9)
 p=D/names[0]
 with zipfile.ZipFile(p if p.exists() and '--refresh' not in sys.argv else buf) as z:
  assert len(z.infolist())==38 and z.testzip() is None and all(n.startswith('code/') and z.read(n)==b[n] and b'\r' not in b[n] for n in z.namelist())
  assert sum(x.count(b'REGISTER_TILING_DEFAULT(') for x in b.values())==1
  z.extractall(D/'candidate')
 subprocess.run([sys.executable,'-X','utf8',P/'validation_v722_gemini/check_bisheng_cce.py',D/'candidate/code'],check=True)
 if not p.exists() or '--refresh' in sys.argv:
  tmp=p.with_suffix('.tmp');tmp.write_bytes(buf.getvalue());tmp.replace(p)
 print(p.name,p.stat().st_size,hashlib.sha256(p.read_bytes()).hexdigest())
