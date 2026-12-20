from pathlib import Path
s=Path('verify_local_tmp/six.py').read_text()
exec(s[:s.index('def run(v)')])
def alt(v):
 with zipfile.ZipFile(root/'verify_local_tmp'/'6G5B.zip') as z:f={n:z.read(n) for n in z.namelist()}
 if v=='V57':
  h=base[H].decode()
  helper=between(parent[H].decode(),'__aicore__ inline void OrderedStep','// Ultra-light standalone')+between(parent[H].decode(),'template<class T>\nclass MixedTiny {','template<class T>\nclass LayerNormV3 {')
  f[H]=h.replace('template<class T>\nclass LayerNormV3 {',helper+'template<class T>\nclass LayerNormV3 {').encode()
  f[F]=base[F]
 return f
for v in ['V57','dispatch']:
 try:
  f=alt(v)
  if v=='dispatch':
   orig=inc
   def inc(n):
    return orig(n).replace('else op.template Batches<P,1,false>', 'else if constexpr(bf){if(w>=512 && (rows/workers)>((w<=1024?12288:9216)/((w+15)/16*16)))op.template WideTiledBf16<P>(i,ag,ab);else op.template Batches<P,1,false>(i,ag,ab);} else op.template Batches<P,1,false>').replace('fclose(record);','for(int w:{512,768,1024,1536,2048})trial<uint16_t,float>(64,w,0,1);fclose(record);')
  test(v,f)
 except:traceback.print_exc()

