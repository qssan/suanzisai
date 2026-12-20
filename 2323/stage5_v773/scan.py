from pathlib import Path
import subprocess,zipfile,shutil,sys,itertools,collections,csv,math
D=Path(__file__).resolve().parent
P=D.parent/'历史压缩包'
mock=P/'validation_v716/round4/work'
src=D.parent/'stage3_v771/2323_S3A_BATCH_ONLY_CLEAN38.zip'
def cases():
 for rank in range(2,7):
  for w in [17,63,64,96,127,128,255,256,257,300,512,768,1024]:
   s=[2]*(rank-2)+[256,w]
   a=list(range(rank))
   for i,p in enumerate([a[:-2]+a[-2:][::-1],a[::-1],a[1:]+a[:1],a[::2]+a[1::2]]):
    if p==a:continue
    yield f'r{rank}w{w}p{i}',s,p
def vec(a):return '{'+','.join(map(str,a))+'}'
def prepare(w,p):
 with zipfile.ZipFile(p) as z:z.extractall(w)
 shutil.copytree(mock/'mock_inc',w/'inc',dirs_exist_ok=True)
 shutil.copyfile(mock/'mock_ascend.hpp',w/'mock_ascend.hpp')
def run(w,s):
 (w/'test.cpp').write_bytes(s.encode())
 subprocess.run(['g++','-O2','-std=c++17','-DCTD_SOFT_MOCK','-I.','-Iinc','-Icode','test.cpp','-o','test.exe'],cwd=w,check=True)
 return subprocess.check_output([str(w/'test.exe')],cwd=w).decode().splitlines()
def scan(p,tag):
 w=D/('scan'+tag)
 prepare(w,p)
 s=(mock/'regression.cpp').read_text(encoding='utf8').split('    if (forced >= 0)')[0]
 s+='''
 std::cout<<ctx.tilingKey<<","<<ctx.blockDim<<",";bool shift=false;
 if(ctx.tilingKey==6){CTDGrid g;memcpy(&g,ctx.raw.buf.data(),sizeof g);
 // SHIFT
 }
 std::cout<<shift<<std::endl;return true;}
 int main(){for(int dt:{4,1,27,0})for(int tf:{0,1}){
 '''
 for n,x,a in cases():
  s+=f'std::cout<<"{n},"<<dt<<","<<tf<<",";RunCTDCase({vec(x)},{vec(a)},tf?std::vector<int64_t>{vec([x[i] for i in a])}:std::vector<int64_t>{vec(x)},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);\n'
 if tag=='B':
  k=(w/'code/op_kernel/confusion_transpose_d.cpp').read_text(encoding='utf8')
  s=s.replace('// SHIFT','shift='+k.split('// BAND_GATE\n')[1].split(';')[0].strip().replace('const bool band = ','').replace('data.','g.')+';')
 lines=run(w,s+'}}')
 (D/(tag+'routes.csv')).write_bytes(('tag,dt,tf,key,cores,band32\n'+'\n'.join(lines)+'\n').encode())
 print(tag,len(lines),collections.Counter((l.split(',')[3],l.split(',')[5],int(l.split(',')[4])>1) for l in lines))
if __name__=='__main__':scan(src,'PB')
