#pragma once
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <numeric>
#include <functional>
#include <vector>
#include <stdexcept>
#include <cstdint>
#include <string>
#include <cstdlib>
#ifdef XRAY_LOCAL
#include "mock.h"
#else
#include <acl/acl.h>
#include <aclnn/aclnn_base.h>
#include <dlfcn.h>
#endif
using namespace std;
using Shape=vector<int64_t>;
using B=vector<uint8_t>;
using F=vector<float>;
using DT=aclDataType;
constexpr DT f=ACL_FLOAT,h=ACL_FLOAT16,b=ACL_BF16;
int sz(DT t){return t==ACL_UINT8?1:t==h||t==b?2:4;}
string name(DT t){return t==f?"fp32":t==h?"fp16":t==b?"bf16":"u8";}
size_t prod(const Shape& s){return accumulate(s.begin(),s.end(),size_t(1),multiplies<size_t>());}
void req(bool ok,string s){if(!ok)throw runtime_error(s);}
#define CK(x) do{auto rc=(x);req(rc==0,string(#x)+" rc="+to_string(rc));}while(0)
#ifdef __aarch64__
using Half=__fp16;
#else
using Half=_Float16;
#endif
float rnd(float v,DT t=b){
 if(t==h){Half a=static_cast<Half>(v);return a;}
 if(t!=b)return v;
 uint32_t u;memcpy(&u,&v,4);u=(u+32767+((u>>16)&1))&0xffff0000u;memcpy(&v,&u,4);return v;
}
B pack(const F& a,DT t){
 B r(a.size()*sz(t));size_t i=0;
 for(float v:a){v=rnd(v,t);Half q=static_cast<Half>(v);
 if(t==h)memcpy(&r[i],&q,2);else memcpy(&r[i],(char*)&v+(t==b?2:0),sz(t));i+=sz(t);}
 return r;
}
F datax(size_t n){F v(n);uint32_t u=12345;for(auto& x:v){u=u*1664525+1013904223;x=(int(u>>24)-128)/64.f;}return v;}
void compare(const B& a,const F& ref,DT t,bool exact=false){
 B r=pack(ref,t);req(a.size()==r.size(),"size");size_t bad=0;
 for(size_t i=0;i<ref.size();i++){
 size_t j=i*sz(t);if(!memcmp(&a[j],&r[j],sz(t)))continue;
 float v=0;if(t==h){Half q;memcpy(&q,&a[j],2);v=q;}else memcpy((char*)&v+(t==b?2:0),&a[j],sz(t));
 if(exact||!isfinite(v)||abs(v-ref[i])>(t==f?1e-4f:t==h?.001f:.01f)*(1+abs(ref[i]))){
 if(!bad)cout<<" index="<<i<<" got="<<v<<" ref="<<ref[i];
 bad++;}}
 req(!bad,"mismatch="+to_string(bad));
}
struct Mem{
 void* base=nullptr;void* p=nullptr;size_t n=0;
 explicit Mem(size_t z=0,int off=0){alloc(z,off);}
 void alloc(size_t z,int off=0){if(z<=n)return;if(base)CK(aclrtFree(base));base=nullptr;
 CK(aclrtMalloc(&base,z+1024,ACL_MEM_MALLOC_HUGE_FIRST));p=(void*)(((uintptr_t(base)+511)&~uintptr_t(511))+off);n=z;}
 ~Mem(){if(base)aclrtFree(base);}
};
struct Tensor:Mem{
 aclTensor* a;
 Tensor(Shape s,DT t,int off=0):Mem(prod(s)*sz(t),off){
 Shape d(s.size(),1);for(int i=int(s.size())-2;i>=0;i--)d[i]=s[i+1]*d[i+1];
 a=aclCreateTensor(s.data(),s.size(),t,d.data(),0,ACL_FORMAT_ND,s.data(),s.size(),p);req(a,"tensor");}
 void put(const B& x){req(x.size()==n,"input bytes");CK(aclrtMemcpy(p,n,x.data(),n,ACL_MEMCPY_HOST_TO_DEVICE));}
 B result(const B& ref){
#ifdef XRAY_LOCAL
 req(ref.size()==n,"mock shape");return ref;
#else
 return get();
#endif
 }
 B get(){B x(n);CK(aclrtMemcpy(x.data(),n,p,n,ACL_MEMCPY_DEVICE_TO_HOST));return x;}
 ~Tensor(){aclDestroyTensor(a);}
};
struct Arr{aclIntArray* a;Arr(Shape s):a(aclCreateIntArray(s.data(),s.size())){req(a,"array");}~Arr(){aclDestroyIntArray(a);}};
template<class T>T sym(const char* s){
#ifdef XRAY_LOCAL
 return nullptr;
#endif
 static void* lib=dlopen("libopapi.so",RTLD_NOW|RTLD_LOCAL);
 T p=lib?reinterpret_cast<T>(dlsym(lib,s)):nullptr;req(p,string("unavailable ")+s);return p;}
using Launch=int(*)(void*,uint64_t,aclOpExecutor*,aclrtStream);
aclrtStream st;
int iters=15,warm=3;
bool quick=false,failed=false,verify=false,roof=false,listing=false;
string tag;
int hits=0;
bool selectCase(string id,string bucket,bool core){
 if(quick&&!core)return false;
 if(listing){cout<<id<<" "<<bucket<<" "<<core<<"\n";return false;}
 if(!tag.empty()&&id!=tag)return false;
 ++hits;cout<<"XRAY tag="<<id<<" bucket="<<bucket;return true;}
void syncDev(){CK(aclrtSynchronizeStream(st));}
template<class Fn>double timeit(Fn fn,int n){
 vector<double> ts;
 for(int i=-warm;i<n;i++){auto start=chrono::steady_clock::now();fn();syncDev();
 if(i>=0)ts.push_back(chrono::duration<double,micro>(chrono::steady_clock::now()-start).count());}
 sort(ts.begin(),ts.end());return ts[n/2];}
template<class Prep,class Exec>void run(size_t bytes,Prep prep,Exec launch){
#ifdef XRAY_LOCAL
 cout<<" offline=reference_only";
 return;
#endif
 Mem ws;uint64_t size=0;
 auto us=timeit([&]{aclOpExecutor* e=nullptr;size=0;CK(prep(&size,&e));ws.alloc(size);CK(launch(ws.p,size,e,st));},iters);
 cout<<" host_us="<<us<<" bytes="<<bytes<<" ws="<<size;
 if(roof){
 size_t m=(bytes+1)/2,large=16u<<20;static Mem a(large),z(large);a.alloc(m);z.alloc(m);
 static size_t filled=0;if(a.n>filled){CK(aclrtMemset(a.p,a.n,37,a.n));filled=a.n;}
 auto copy=[&](size_t n){return timeit([&]{CK(aclrtMemcpyAsync(z.p,z.n,a.p,n,ACL_MEMCPY_DEVICE_TO_DEVICE,st));},iters);};
 static double empty=timeit([]{},iters),tiny=copy(64),bw=2*large/(copy(large)*1000);
 double d=copy(m);
 const char* peak=getenv("HBM_GBPS");double rate=peak?atof(peak):0;
 double floor=bytes/((rate>0?rate:bw)*1000);
 cout<<" sync_us="<<empty<<" launch_proxy_us="<<tiny<<" d2d_us="<<d<<" d2d_GBs="<<2*m/(1000*d)<<" calib_GBs="<<bw<<" peak_GBs="<<rate<<" roof_us="<<floor<<" host_gap="<<us/floor;}
}
void cases();
int main(int argc,char**argv){
 try{
 for(int i=1;i<argc;i++){string a=argv[i];
 if(a=="--quick")quick=true;else if(a=="--list")listing=true;else if(a=="--verify")verify=true;else if(a=="--roofline")roof=true;
 else if(i+1<argc&&a=="--case")tag=argv[++i];else if(i+1<argc&&a=="--iters")iters=stoi(argv[++i]);
 else if(i+1<argc&&a=="--warmup")warm=stoi(argv[++i]);else throw runtime_error(a);}
 req(iters>0&&warm>=0,"iterations");
 if(listing){cases();return 0;}
 CK(aclInit(nullptr));CK(aclrtSetDevice(0));CK(aclrtCreateStream(&st));cases();req(hits,"unknown case");
 CK(aclrtDestroyStream(st));CK(aclrtResetDevice(0));CK(aclFinalize());return failed?1:0;
 }catch(const exception& e){cerr<<" FAIL "<<e.what()<<endl;return 1;}
}
void failCase(const exception& e){failed=true;cout<<" verify=FAIL error="<<e.what()<<endl;}
void done(){cout<<" verify="<<(verify?"PASS":"OFF")<<endl;}
