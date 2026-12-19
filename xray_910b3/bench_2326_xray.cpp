#include "bench.h"
#if !defined(XRAY_LOCAL) && !defined(OFFICIAL)
#include "aclnn_layer_norm_v3.h"
#endif
void one(string id,string bucket,bool core,Shape s,int axis,DT dt,DT wt,string style,int params=-1){
 if(!selectCase(id,bucket,core))return;
 try{
 Shape norm(s.begin()+axis,s.end()),stats=s;
 fill(stats.begin()+axis,stats.end(),1);
 int w=prod(norm),n=prod(stats);
 bool scalar=style=="scalar";
 if(params<0)params=axis;
 Shape param=scalar?Shape{1}:Shape(s.begin()+params,s.end());
 if(style=="row")param={4,1,8};
 if(style=="partial")param={6,1};
 bool statsOn=style!="no_stats";
 DT stat=dt;
 #ifdef OFFICIAL
 stat=f;
 #endif
 Tensor x(s,dt),y(s,dt),g(param,wt),bias(param,wt),m(stats,stat),r(stats,stat);
 F a=datax(n*w),scale(prod(param)),shift(prod(param));
 for(int i=0;i<int(scale.size());i++){scale[i]=.75f+(i%7)*.125f;shift[i]=(i%5-2)*.0625f;}
 for(auto& v:a)v=rnd(v,dt);
 for(auto& v:scale)v=rnd(v,wt);
 for(auto& v:shift)v=rnd(v,wt);
 x.put(pack(a,dt));g.put(pack(scale,wt));bias.put(pack(shift,wt));
 auto ga=g.a;auto be=bias.a;
 size_t bytes=x.n+y.n+(statsOn?m.n+r.n:0)+g.n+bias.n;
 double eps=1e-5;
 cout<<" width="<<w<<" axis="<<axis<<" params="<<params<<" weights="<<style;
 #ifdef OFFICIAL
 req(param==norm&&statsOn,"official_shape_unsupported");
 Arr ns(norm);
 using Prep=int(*)(const aclTensor*,const aclIntArray*,const aclTensor*,const aclTensor*,double,aclTensor*,aclTensor*,aclTensor*,uint64_t*,aclOpExecutor**);
 auto prep=sym<Prep>("aclnnLayerNormGetWorkspaceSize");
 auto exec=sym<Launch>("aclnnLayerNorm");
 run(bytes,[&](auto z,auto e){return prep(x.a,ns.a,ga,be,eps,y.a,m.a,r.a,z,e);},exec);
 #else
 run(bytes,[&](auto z,auto e){return aclnnLayerNormV3GetWorkspaceSize(x.a,ga,be,axis,params,eps,y.a,statsOn?m.a:nullptr,statsOn?r.a:nullptr,z,e);},aclnnLayerNormV3);
 #endif
 if(verify){
 bool strict=dt==b;F mean(n),inv(n),out(n*w);
 auto q=[&](float v){return strict?rnd(v):v;};
 for(int i=0;i<n;i++){
 float sum=0,v=0;int k=i*w;
 for(int j=0;j<w;j++)sum=q(sum+a[k+j]);
 float mu=mean[i]=q(sum*(1.f/w));
 for(int j=0;j<w;j++){float d=out[k+j]=q(a[k+j]-mu);v=q(v+q(d*d));}
 float z=inv[i]=1.f/sqrt(q(v*(1.f/w))+float(eps));
 for(int j=0;j<w;j++){int l=0,index=k+j,stride=1;
 for(int u=int(param.size())-1;u>=0;--u){int dim=s[s.size()-param.size()+u];
 if(param[u]!=1)l+=(index%dim)*stride;
 index/=dim;stride*=param[u];}
 float p=scale[l];
 out[k+j]=(scalar?out[k+j]*(z*p):out[k+j]*z*p)+shift[l];}}
 if(statsOn){compare(m.result(pack(mean,stat)),mean,stat);compare(r.result(pack(inv,stat)),inv,stat);}
 compare(y.result(pack(out,dt)),out,dt);}
 done();}catch(const exception& e){failCase(e);}}
void cases(){
 one("T1","public",true,{4,6,8},1,f,f,"full");one("T2","public",true,{4,6,8},1,h,h,"full");
 one("T3","public",true,{4,6,8},1,b,b,"full");one("T4","public",true,{4,6,8},1,f,f,"scalar");one("T5","public",true,{4,6,8},1,b,b,"scalar");
 for(DT t:{b,h}){
 string id="hunt_"+name(t)+"_";
 one(id+"mixed","hunter",true,{4,6,8},1,t,f,"full",1);
 one(id+"cross","hunter",true,{4,6,8},1,t,f,"cross",2);
 one(id+"row","hunter",t==b,{4,6,8},1,t,t,"row",0);
 one(id+"partial","hunter",t==b,{4,6,8},1,t,t,"partial",1);
 one(id+"scalar","hunter",false,{4,6,8},1,t,f,"scalar",2);
 one(id+"nostats","hunter",t==b,{4,6,8},1,t,t,"no_stats",1);
 }
 int j=0;
 for(int d:{6,7,8,12,15,24,48,64,96,128}){
 int ax=j++%3;
 Shape shape=ax==0?Shape{1,2,d/2}:ax==1?Shape{4,1,d}:Shape{4,6,d};
 one("hunt_D"+to_string(d)+"_a"+to_string(ax),"hunter",false,shape,ax,b,d%2?f:b,d==7||d==64?"no_stats":"full",ax);}
 for(DT t:{b,h,f}){
 for(int w:{4096,8192,32768})one("wide_"+name(t)+"_"+to_string(w),"wide",w==8192,{8,w},1,t,t,"full");
 for(int w:{768,4096})one("transformer_"+name(t)+"_"+to_string(w),"transformer",false,{512,w},1,t,t,"full");}
}
