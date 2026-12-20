from pathlib import Path as P
import zipfile as z,re,difflib,hashlib,subprocess,sys,json
D=P('verify_local_tmp')
pb=dict(zip('367',[next(P(a).glob(b)) for a,b in [('2323/stage3_v771','2323_S3A*.zip'),('2326/stage3_v64','2326_S3A*.zip'),('2327/stage4_v61','2327_S4A*V2*.zip')]]))
report={}
for p in sorted(D.glob('*.zip')):
 v=p.stem
 if v in ('3W5','72327'):continue
 out=D/'audit'/v;out.mkdir(parents=True,exist_ok=True)
 f=z.ZipFile(p);base=z.ZipFile(pb[v[0]])
 assert f.testzip()==None and len(f.namelist())==38 and set(f.namelist())==set(base.namelist())
 dif=[];reg=cr=0;bad=[];ni=[]
 for n in f.namelist():
  b=f.read(n);cr+=b.count(b'\r');assert n.startswith('code/') and not n.endswith(('.orig','.rej','/'))
  dif.extend(difflib.unified_diff(base.read(n).decode().splitlines(),b.decode().splitlines(),n,n,n=2))
  if not n.startswith('code/op_kernel/') or not n.endswith(('.h','.cpp','.hpp')):continue
  s=re.sub(r'//[^\n]*|/\*.*?\*/','',b.decode(),flags=re.S)
  reg+=len(re.findall(r'\bREGISTER_TILING_DEFAULT\s*\(',s))
  level=0;cls=[]
  for i,l in enumerate(s.splitlines(),1):
   if re.search(r'\b(sqrtf|fabsf|Rsqrt|Reciprocal)\s*[(<]|(?:=|return)\s*\[[^]]*\]\s*\(',l) and '__aicore__' not in l:bad.append(l)
   if 'noinline' in l and 'static ' not in l and not cls:ni.append(l.strip())
   if re.search(r'\b(class|struct)\s+\w+.*\{',l) and not 'template<class ' in l:cls.append(level)
   level+=l.count('{')-l.count('}')
   while cls and level<=cls[-1]:cls.pop()
 f.extractall(out)
 r=subprocess.run([sys.executable,'-B','-X','utf8','2323/历史压缩包/validation_v722_gemini/check_bisheng_cce.py',out/'code'],capture_output=True)
 (out/'cce.log').write_bytes(r.stdout+r.stderr)
 (out/'pb.diff').write_bytes(('\n'.join(dif)+'\n').encode())
 a,d=[sum(l.startswith(c) and not l.startswith(c*3) for l in dif) for c in '+-']
 report[v]=dict(sha=hashlib.sha256(p.read_bytes()).hexdigest(),cr=cr,reg=reg,bad=bad,ni=ni,cce=r.returncode,plus=a,minus=d)
 print(v,a,d,cr,reg,bad[:1],len(ni),ni[:1],r.returncode,flush=True)
(D/'result.json').write_text(json.dumps(report))
