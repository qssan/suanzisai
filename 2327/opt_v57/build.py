from originals import *
import subprocess,sys
def L(v,i,j):return ''.join((D/(v+'.h')).read_text(encoding='utf8').splitlines(True)[i-1:j])
def swap(s,i,j,new):
 old=L('510',i,j)
 assert s.count(old)==1,(i,s.count(old))
 return s.replace(old,new)
base=src('510')
assert all(src(v)[T]==base[T] for v in ['49','51'])
ref=swap(swap(base[H].decode(),3153,3156,L('49',3078,3078)),3168,3170,L('49',3090,3092))
a=swap(ref,4562,4565,L('510',4562,4563).replace(' = nullptr','')+'        pipe = pipeIn;\n')
b=swap(swap(a,4584,4593,L('56',4588,4598)),4758,4775,L('56',4763,4784))
b=swap(b,4942,4942,'                auto brcS = rawU8[offBrc].template ReinterpretCast<float>();\n')
b=swap(b,4916,4916,'''            // Equal-length wide rows: disjoint Adds, one contiguous clamp and sum.
            bool grouped = rows >= 2U && rows <= 8U && cStride > 64U && maxNumT <= 16U;
            for (uint32_t r = 0; grouped && r < rows; ++r) grouped = rowNumT[r] == maxNumT;
            if (grouped) {
                int32_t weights[8];
                for (uint32_t t = 0; t < maxNumT; ++t) {
                    bool weighted = false;
                    for (uint32_t r = 0; r < rows; ++r) {
                        const uint32_t u = uniq[rowOff[r] + t];
                        const uint32_t xbase = r * cStride;
                        const float score = x32.GetValue(xbase + u);
                        if (!Finite(score)) finiteRows[r] = false;
                        weights[r] = cnt.GetValue(r * classes + u);
                        if (weights[r] != 1) weighted = true;
                        Adds(work[xbase], shifted[xbase], Finite(score) ? -score : 0.0f, cStride);
                    }
                    PipeBarrier<PIPE_V>();
                    if (t == 0U && !weighted) {
                        Maxs(acc, work, 0.0f, totalStride);
                        PipeBarrier<PIPE_V>();
                        continue;
                    }
                    Maxs(work, work, 0.0f, totalStride);
                    PipeBarrier<PIPE_V>();
                    if (weighted) {
                        for (uint32_t r = 0; r < rows; ++r) {
                            if (weights[r] == 1) continue;
                            const uint32_t xbase = r * cStride;
                            Muls(work[xbase], work[xbase], static_cast<float>(weights[r]), cStride);
                        }
                        PipeBarrier<PIPE_V>();
                    }
                    Add(acc, acc, work, totalStride);
                    PipeBarrier<PIPE_V>();
                }
            } else if (rows == 1U || cStride > 64U || maxNumT > 64U) {
''')
for i,test,args in [(4930,'wu == 1','acc[xbase], work[xbase], 0.0f, classes'),(4984,'allW1[t]','acc, work, 0.0f, totalStride')]:
 old=L('510',i,i);pad=old[:len(old)-len(old.lstrip())]
 b=swap(b,i-1,i,L('510',i-1,i-1)+''.join(pad+s+'\n' for s in ['if (t == 0U && '+test+') {','    Maxs('+args+');','    PipeBarrier<PIPE_V>();','    continue;','}'])+old)
b=b.replace('register scalar path (4 tiny InitBuffers)','scalar path (one aligned allocation)').replace('16 <= C <= 64, N*C <= 1024','16 <= C <= 256, N*C <= 2048')
def files(s):return {**base,H:s.encode()}
for name,x,y in [('510-ref',base,files(ref)),('ref-A',files(ref),files(a)),('A-B',files(a),files(b))]:
 (D/(name+'.diff')).write_bytes(diff(x,y).encode())
(D/'ref.h').write_bytes(ref.encode())
for key,name,s in [('A','01_V47_SAFE_RECOVERY',a),('B','02_FAST_SMALLTINY',b)]:
 path=P/('MultilabelMarginLoss_2327_v57_'+name+'_CODEX_CLEAN38.zip')
 buf=io.BytesIO()
 with zipfile.ZipFile(buf,'w',zipfile.ZIP_DEFLATED,compresslevel=9) as z:
  for n,v in files(s).items():
   z.writestr(zipfile.ZipInfo(n,(2026,12,19,0,0,0)),v,compress_type=8,compresslevel=9)
 data=buf.getvalue()
 if not path.exists():
  with path.open('xb') as f:f.write(data)
 assert path.read_bytes()==data
 with zipfile.ZipFile(path) as z:
  assert len(z.namelist())==38 and z.testzip() is None
  z.extractall(D/key)
 d=read(path)
 assert len(d)==38 and all(n.startswith('code/') and not n.endswith(('.orig','.rej')) and b'\r' not in v for n,v in d.items())
 assert sum(v.count(b'REGISTER_TILING_DEFAULT') for v in d.values())==1
 print(key,len(data),hashlib.sha256(data).hexdigest())
 subprocess.run([sys.executable,str(R/'2323/历史压缩包/validation_v722_gemini/check_bisheng_cce.py'),str(D/key/'code')],check=True)

