"""Compile the device body per payload width. Replay archived V7.15 shapes on the V7.14 and candidate hosts."""
from pathlib import Path
from collections import Counter
import json,lzma,subprocess,sys
import validate716 as v
R=v.R;W=v.W
specs=json.loads(lzma.decompress((R.parent/'validation_v715/specs.json.xz').read_bytes()))
def make():
 src=(R.parent/'validation_v715/routes715.cpp').read_text().replace('c.tilingKey==5','c.tilingKey==5 || c.tilingKey==13 || c.tilingKey==9 || c.tilingKey==8 || c.tilingKey==10')
 (R/'route716.cpp').write_text(src,encoding='utf8',newline='\n')
 for tag in ['base','lean']:
  subprocess.run([v.g,'-O3','-std=c++17','-DCTD_SOFT_MOCK','-I'+tag+'/code','-I.','-Imock_inc','../route716.cpp','-o',tag+'-routes.exe'],cwd=W,env=v.env,check=True)
 maps={}
 for ds in ('500','hold','340','cold'):
  items=specs[ds]
  mapped={}
  for tag in ['base','lean']:
   data=subprocess.run([str(W/(tag+'-routes.exe'))],input='\n'.join(items.values())+'\n',capture_output=True,text=True,check=True,env=v.env)
   lines=data.stdout.splitlines();assert len(lines)==len(items)
   for n,line in zip(items,lines):
    k,b,t,s,w=map(int,line.split())
    mapped.setdefault(n,{})[tag]=[k,b,t,s,w]
  for n,p in mapped.items():
   a,b=p['base'],p['lean']
   if a!=b:assert a[0]==8 and b[0]==13 and b[1]==1
   if ds=='340':assert b[0]==5 and b[1]==1
  maps[ds]=mapped
  print(ds,dict(Counter(p['lean'][0] for p in mapped.values())),flush=True)
 (R/'routes716.json').write_text(json.dumps(maps,indent=1)+'\n',encoding='utf8',newline='\n')
 parts=[]
 for label in ('500','hold','340'):
  for n,t in specs[label].items():
   parts.append(' '.join(t.split()))
 (W/'replay.txt').write_text('\n'.join(parts)+'\n',encoding='utf8',newline='\n')
def test(tag,width):
 v.tag=tag
 s=(R/(tag+'_direct.cpp')).read_text().split('int main(int argc')[0]
 s+=r'''
static std::vector<int64_t> shapeIn(std::ifstream& f) {
    uint32_t n=0;f>>n;assert(n>0 && n<=25);std::vector<int64_t> dims(n);
    for(auto &x:dims)f>>x;
    return dims;
}
int main() {
    std::ifstream f("replay.txt");assert(f);
    int dt,bias,tf;
    uint32_t seq=0,executions=0,skips=0;
    while (f>>dt>>bias>>tf) {
        auto dims=shapeIn(f),perm=shapeIn(f),shape=shapeIn(f),out=shapeIn(f);
        auto type=static_cast<ge::DataType>(dt);
        if(ElemBytes(type)!=sizeof(DTYPE_X))continue;
        ++seq;
        for(unsigned i=0;i<3;++i) {
            auto r=RunCase(dims,perm,shape,bool(tf),type,i==0?0:i==1?32:511,
                           i==0?bias:i==1?511:0,196608,1417u+seq*7u+i);
            if(r.executed)++executions;else ++skips;
        }
    }
    std::cout<<"width "<<sizeof(DTYPE_X)<<" cases "<<seq<<" exact "<<executions<<" skipped "<<skips<<"\n";
    for(int k=0;k<16;++k)if(executedByKey[k])std::cout<<k<<" "<<executedByKey[k]<<"\n";
}'''
 source=R/(tag+'_replay.cpp');source.write_text(s,encoding='utf8',newline='\n')
 v.run('replay'+str(width),source,['-DRAW_BODY_INC="'+tag+'_body.inc"','-DDTYPE_X=uint'+str(width*8)+'_t'])
if __name__=='__main__':
 make()
 for width in (1,2,4,8):test('lean',width)
