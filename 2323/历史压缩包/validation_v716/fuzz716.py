import sys
from pathlib import Path
import validate716 as v
tag=sys.argv[1];v.tag=tag
s=Path(tag+'_direct.cpp').read_text().split('int main(')[0]
s+=r'''
int main(){
  std::mt19937 rnd(20261212);
  const size_t biases[]={0,1,2,4,31,32,508,510,511};
  for(int t:{0,1,27,2,4,6,7,3,8,9,10}){
    auto dt=static_cast<ge::DataType>(t);
    for(int64_t h:{3,5,7,9,11,13,15,16,17,18,19,23,31,32,33,35}){
      for(int64_t w:{63,119,127,128,129,131,135,136,137,143,144,145,191,239,241,251,255,256,257,511,513,819,820}){
        for(uint32_t ub:{32768,196608}){
          bool tf=(rnd()&1)!=0;
          std::vector<int64_t> inp=tf?std::vector<int64_t>{h,w}:std::vector<int64_t>{h*w};
          auto c=RunCase(inp,{1,0},tf?std::vector<int64_t>{w,h}:std::vector<int64_t>{h,w},tf,dt,biases[rnd()%9],biases[rnd()%9],ub,rnd());
          if (c.key==13) {
            assert(c.flat.rank==2 && c.flat.kind==3 && c.flat.seedWords<=288);
            assert(c.cnt.dma_write_blocks==1 && c.cnt.vec_gather_elems*c.flat.wordBytes==c.flat.totalBytes);
          }
        }
      }
    }
    for(int i=0;i<320;++i){
      std::vector<int64_t>d(2+rnd()%8);size_t n=1;
      for(auto& x:d){ x=1+rnd()%7; if(x*n>16384)x=1; n*=x;}
      std::vector<int64_t>p(d.size()),shape;
      std::iota(p.begin(),p.end(),0);std::shuffle(p.begin(),p.end(),rnd);
      for(auto a:p)shape.push_back(d[a]);
      RunCase(d,p,shape,true,dt,biases[rnd()%9],biases[rnd()%9],196608,rnd());
    }
  }
  size_t ran=0,checked=0;
  for(int i=0;i<16;++i){ran+=executedByKey[i];checked+=routedByKey[i];
    if(routedByKey[i])std::cout<<"K"<<i<<"="<<executedByKey[i]<<"/"<<routedByKey[i]<<" ";}
  std::cout<<"\nchecked="<<checked<<" executed="<<ran<<" k10ub="<<key10PeakUb<<" k8ub="<<key8PeakUb<<"\n";
}
'''
src=Path(tag+'_extra.cpp');src.write_text(s,encoding='utf-8',newline='\n')
v.run('extra',src,['-DRAW_BODY_INC="'+tag+'_body.inc"'])
