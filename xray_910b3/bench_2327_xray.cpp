#include "bench.h"
#if !defined(XRAY_LOCAL) && !defined(OFFICIAL)
#include "aclnn_multilabel_margin_loss.h"
#endif
void one(string id,string bucket,bool core,int n,int c,DT dt,int t,int mode){
 if(!selectCase(id,bucket,core))return;
 try{
 int ny=mode?1:n;Tensor x({n,c},dt),l({n,c},ACL_INT32),y({ny},dt),m({n,c},ACL_INT32);
 F a=datax(n*c),loss(ny);vector<int32_t> labels(n*c,-1),counts(n*c);
 for(auto& v:a)v=rnd(v,dt);
 for(int i=0;i<n;i++)for(int j=0;j<t;j++){
 int k=id=="dup_oob"?(j==2?c+1:1):(i*7+j*17)%c;labels[i*c+j]=k;if(k<c)counts[i*c+k]++;}
 B lab(l.n);memcpy(lab.data(),labels.data(),l.n);l.put(lab);B in=pack(a,dt);x.put(in);
 string red=mode==0?"none":mode==1?"mean":"sum";
 cout<<" reduction="<<red<<" positives="<<t;
 #ifdef OFFICIAL
 req(id!="dup_oob","official_invalid_labels_skipped");
 using Prep=int(*)(const aclTensor*,const aclTensor*,int64_t,aclTensor*,aclTensor*,uint64_t*,aclOpExecutor**);
 auto prep=sym<Prep>("aclnnMultilabelMarginLossGetWorkspaceSize");
 auto exec=sym<Launch>("aclnnMultilabelMarginLoss");
 run(x.n+l.n+y.n+m.n,[&](auto z,auto e){return prep(x.a,l.a,mode,y.a,m.a,z,e);},exec);
 #else
 run(x.n+l.n+y.n+m.n,[&](auto z,auto e){return aclnnMultilabelMarginLossGetWorkspaceSize(x.a,l.a,red.data(),y.a,m.a,z,e);},aclnnMultilabelMarginLoss);
 #endif
 if(verify){
 #ifdef XRAY_PROBE
 fill_n(lab.begin(),4,0);in.resize(y.n);
 req(m.result(lab)==lab&&y.result(in)==in,"probe transfer");cout<<" semantics=DMA_ONLY";
 #else
 B mask(m.n);memcpy(mask.data(),counts.data(),m.n);auto got=m.result(mask);req(!memcmp(got.data(),counts.data(),m.n),"is_target");
 for(int i=0;i<n;i++){double row=0;
 for(int j=0;j<t;j++)for(int k=0;k<c;k++)if(labels[i*c+j]<c&&!counts[i*c+k])
 row+=max(0.f,1.f-a[i*c+labels[i*c+j]]+a[i*c+k]);
 loss[mode?0:i]+=row/c/(mode==1?n:1);}
 compare(y.result(pack(loss,dt)),loss,dt);
 #endif
 }
 done();}catch(const exception& e){failCase(e);}}
void cases(){
 one("T1","T_public",true,4,6,f,2,1);one("T2","T_public",true,1,16,f,2,1);
 one("T3","T_public",true,2,64,h,2,2);one("T4","T_public",true,4,96,f,2,0);one("T5","T_public",true,4,128,b,2,1);
 one("E2_allneg","T_public",true,8,64,f,0,1);one("B1","T_public",true,16,32,f,2,1);
 #ifndef XRAY_PROBE
 one("dup_oob","T_public",false,4,16,f,3,0);
 struct Case{int c,t;DT dt;bool core;};
 for(auto u:vector<Case>{
 {64,1,f,false},{128,2,h,false},{256,4,b,false},{300,8,f,false},{512,2,f,true},
 {1024,1,h,false},{2048,8,b,false},{4096,4,f,true},{8192,2,h,false},{16384,1,f,true},
 {64,16,h,false},{256,32,f,false},{512,16,b,true},{1024,32,f,false},{4096,16,h,false},
 {8192,32,b,false},{16384,16,f,true},
 {128,64,f,false},{256,150,h,true},{300,200,f,false},{512,64,b,false},{2048,150,h,false},
 {4096,200,f,true},{8192,64,b,false},{16384,200,f,false}}){
 int c=u.c,t=u.t;
 one(string(c<=512?"B":c<=4096?"R":"M")+to_string(c)+"_t"+to_string(t)+"_"+name(u.dt),
 t<=8?"SPARSE":t<=32?"MID":"DENSE",u.core,c<=512?32:c<=4096?8:2,c,u.dt,t,1);}
 #endif
}
