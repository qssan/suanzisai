from pathlib import Path
import sys,concurrent.futures,traceback
root=Path.cwd()
sys.path.insert(0,str(root/'2326/stage4_v65'))
s=(root/'2326/stage4_v65/verify.py').read_text(encoding='utf8').split("if __name__")[0]
s=s.replace('w=D/d',"w=root/'verify_local_tmp'/d").replace("'-O2'","'-O1'")
exec(s)
D=root/'2326/stage4_v65'
old=inc
def inc(n):
 x=old(n)
 return x.replace('long long tested=0;', 'long long tested=0; double mx[3]={};').replace('tested++;','int di=bf?2:sizeof(T)==4?0:1;mx[di]=max(mx[di],double(abs(val(got)-ref)));tested++;').replace('fclose(record);','fclose(record);printf("err %g %g %g\\n",mx[0],mx[1],mx[2]);')
def run(v):
 try:
  if v=='6PB':f=parent
  else:
   with zipfile.ZipFile(root/'verify_local_tmp'/(v+'.zip')) as z:f={n:z.read(n) for n in z.namelist()}
  test(v,f)
 except:traceback.print_exc()
with concurrent.futures.ThreadPoolExecutor(3) as ex:list(ex.map(run,sys.argv[1:]))
