from pathlib import Path
import sys,tempfile,subprocess,zipfile,hashlib,re,io
D=Path(__file__).resolve().parent
S=D.parent/'stage2_v63'
sys.dont_write_bytecode=True
sys.path.insert(0,str(S))
import build_s2d as old
from build_s2d import H,K,T,L,between,base
F='code/op_kernel/layer_norm_v3_tiling_data.h'
KEY=F.replace('_data','_key')
names=['2326_S3A_MIXED_KEYS_CLEAN38.zip','2326_P_BF16_FP32_DIAGNOSTIC_CLEAN38.zip']
def inc(n):
 s=(S/n).read_text(encoding='utf8')
 if n=='check.cpp':
  s=s.replace('LayerNormV3TinyBf16 op;', 'conditional_t<is_same_v<T,P>,LayerNormV3TinyBf16,MixedTinyBf16> op;').replace('LayerNormV3Tiny<T> op;', 'conditional_t<is_same_v<T,P>,LayerNormV3Tiny<T>,MixedTiny<T>> op;')
 return s
from refine import refine
names.append('2326_S3B_ZERO_TPIPE_BF16_TINY_CLEAN38.zip')
def make(raw=False):
 f=old.build_s2d()
 h,k,t,key=[f[n].decode() for n in [H,K,T,KEY]]
 start='template<class T>\nclass LayerNormV3Tiny {'
 end='template<class T>\nclass LayerNormV3 {'
 tiny=between(h,start,end)
 mix=tiny.replace('LayerNormV3Tiny','MixedTiny').replace('const bool mixed = p->floatParams != 0U;', 'constexpr bool mixed = true;').replace('if (mixed)', 'if constexpr (mixed)')
 # Ordinary keys keep V57A's exact instruction source, including public Add/Cast.
 pb=between(base[H].decode(),start,end)
 h=h.replace(tiny,pb+mix)
 assert 'floatParams' not in mix and 'mixed' not in pb
 a='    } else if constexpr (schMode == LAYERNORMV3_TPL_SCH_MODE_6)'
 c=a.replace('_6)','_1)')
 dup=between(k,a,c).replace('_6)', '_8)').replace('_7)','_9)').replace('LayerNormV3Tiny','MixedTiny')
 k=k.replace(c,dup+c)
 k=k.replace('LoadFastTilingHeader(p, tiling);','LoadFastTiling64(p, tiling);',5)
 key=key.replace('schMode, 3,','schMode, 4,').replace('#define LAYERNORMV3_TPL_SCH_MODE_7 7','#define LAYERNORMV3_TPL_SCH_MODE_7 7\n#define LAYERNORMV3_TPL_SCH_MODE_8 8\n#define LAYERNORMV3_TPL_SCH_MODE_9 9').replace('LAYERNORMV3_TPL_SCH_MODE_7)', 'LAYERNORMV3_TPL_SCH_MODE_7,\n        LAYERNORMV3_TPL_SCH_MODE_8, LAYERNORMV3_TPL_SCH_MODE_9)')
 t=t.replace('        if (tinyFast) tKey', '''        if (tinyFast && p.floatParams) tKey = GET_TPL_TILING_KEY(LAYERNORMV3_TPL_SCH_MODE_8);
        else if (tinyBf16 && p.floatParams) tKey = GET_TPL_TILING_KEY(LAYERNORMV3_TPL_SCH_MODE_9);
        else if (tinyFast) tKey''')
 assert k.count('LoadFastTiling64(p, tiling);')==5 and 'rsChk + 3ULL' in h
 for i in range(10):
  tag='LAYERNORMV3_TPL_SCH_MODE_'+str(i)
  assert key.count(tag)==3 and tag in t and (i==0 or tag in k)
 for n,x in [(H,h),(K,k),(T,t),(KEY,key)]:f[n]=x.encode()
 return refine(f,H,K,T,KEY,raw)
def probe():
 f=base.copy()
 h=f[H].decode()
 for i,j,d,s in [(511,534,'mean32','x32'),(562,584,'rstd32','y32')]:
  h=h.replace(L(i,j),f'''        WholeReduceSum({d}, {s}, static_cast<int32_t>(width), static_cast<int32_t>(rows), 1, 1, static_cast<int32_t>(rowStride >> 3));
        PipeBarrier<PIPE_V>();
''')
 assert h.count('WholeReduceSum(')==base[H].count(b'WholeReduceSum(')+2
 f[H]=h.encode()
 return f
def save(i,f):
 p=D/names[i]
 buf=io.BytesIO()
 with zipfile.ZipFile(buf,'w') as z:
  for n,x in sorted(f.items()):z.writestr(zipfile.ZipInfo(n),x,zipfile.ZIP_DEFLATED,compresslevel=9)
 with zipfile.ZipFile(p if p.exists() and '--publish' not in sys.argv else buf) as z:
  assert z.testzip() is None and len(z.infolist())==38
  assert all(n.startswith('code/') and b'\r' not in z.read(n) and z.read(n)==f[n] for n in z.namelist())
  assert sum(x.count(b'REGISTER_TILING_DEFAULT(') for x in f.values())==1
  tree=D/['candidate','probe','scalar'][i]
  z.extractall(tree)
 subprocess.run([sys.executable,'-X','utf8',D.parents[1]/'2323/历史压缩包/validation_v722_gemini/check_bisheng_cce.py',tree/'code'],check=True)
 if '--publish' in sys.argv:
  tmp=p.with_suffix('.tmp');tmp.write_bytes(buf.getvalue());tmp.replace(p)
 print(p.name,len(buf.getvalue()),hashlib.sha256(buf.getvalue()).hexdigest())
if __name__=='__main__':
 save(0,make());save(2,make(True))
