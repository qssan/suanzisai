#include "bench.h"
#ifndef XRAY_LOCAL
#include "aclnn_confusion_transpose_d.h"
#endif
void one(string id,string bucket,bool core,DT t,Shape s,Shape perm,Shape shape,bool first=true,int off=0){
 if(!selectCase(id,bucket,core))return;
 try{
 Shape a=first?s:shape,z;
 for(auto i:perm)z.push_back(a.at(i));
 req(prod(s)==prod(shape)&&prod(z)==prod(s),"shape");
 Tensor x(s,t),y(first?shape:z,t,off);Arr p(perm),r(shape);
 B input(x.n);uint32_t u=17;for(auto& q:input){u=u*1664525+1013904223;q=u>>24;}x.put(input);
 cout<<" y_mod512="<<(uintptr_t(y.p)%512);
 run(x.n+y.n,[&](auto n,auto e){return aclnnConfusionTransposeDGetWorkspaceSize(x.a,p.a,r.a,first,y.a,n,e);},aclnnConfusionTransposeD);
 if(verify){
 #ifdef XRAY_LOCAL
 B out(y.n);
 #else
 B out=y.get();
 #endif
 Shape stride(a.size(),1);for(int i=int(a.size())-2;i>=0;i--)stride[i]=stride[i+1]*a[i+1];
 for(size_t i=0;i<prod(z);++i){size_t j=0,k=i;
 for(int l=int(z.size())-1;l>=0;l--){j+=(k%z[l])*stride[perm[l]];k/=z[l];}
 #ifdef XRAY_LOCAL
 req(j<prod(a),"index");memcpy(&out[i*sz(t)],&input[j*sz(t)],sz(t));
 #endif
 req(!memcmp(&input[j*sz(t)],&out[i*sz(t)],sz(t)),"transpose");}}
 done();}catch(const exception& e){failCase(e);}}
void cases(){
 one("T1","public_proxy",true,f,{2,3,4,5},{0,2,1,3},{2,4,3,5});
 one("T2","public_proxy",true,h,{2,3,4,5},{0,2,1,3},{2,4,3,5},false);
 one("T3","public_proxy",true,b,{3,4,5},{0,2,1},{3,5,4});
 one("T4","public_proxy",false,ACL_UINT8,{3,4,5},{0,2,1},{3,5,4},false);
 one("T5","public_proxy",false,f,{2,3},{1,0},{3,2});
 one("reshape5","reshape",false,h,{2,3,4,5,8},{0,2,4,1,3},{8,120});
 one("reshape4","reshape",false,f,{24,32},{0,2,1,3},{2,3,4,32},false);
 for(DT t:{f,h,ACL_UINT8,b})for(int bytes:{65536,65568,81920,98304,130944,131072}){
 int k=bytes/sz(t);
 one("RE_"+name(t)+"_"+to_string(bytes),"RE",t==h&&bytes==65568,t,{2,4,k/8},{1,0,2},{4,2,k/8});
 one("unit_"+name(t)+"_"+to_string(bytes),"RE_unit",t==f&&bytes==131072,t,{2,2,k},{1,0,2},{2,2,k});}
 for(auto s:vector<Shape>{{512,512},{256,1024},{1024,512}})for(int off:{0,32})
 one("grid_"+to_string(s[0])+"x"+to_string(s[1])+(off?"_off32":"_aligned"),"alignment",true,s[0]==256?h:f,s,{1,0},{s[1],s[0]},true,off);
 one("grid5HD","5HD",true,h,{1024,2048},{1,0},{2048,1024});
 one("batch5HD_3d","5HD",true,h,{8,256,512},{0,2,1},{8,512,256});
 one("batch5HD_4d","5HD",true,h,{4,16,32,64},{0,3,1,2},{4,64,16,32});
 one("NLAST","NLAST",true,f,{4,64,128,32},{0,2,1,3},{4,128,64,32});
}
