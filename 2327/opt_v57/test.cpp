#include "mock.hpp"
using namespace std;
int calls[5],peak;double worst[3];
template<class T>T encode(float x){
 if constexpr(is_same_v<T,uint16_t>){auto b=bit_cast<uint32_t>(x);return (b+32767+((b>>16)&1))>>16;}
 else return T(x);
}
template<class T>float decode(T x){
 if constexpr(is_same_v<T,uint16_t>)return bit_cast<float>(uint32_t(x)<<16);
 else return float(x);
}
void metrics(const char* v){cout<<v<<" "<<m.init<<" "<<m.dma<<" "<<m.vec<<" "<<m.bar<<" "<<m.cast<<" "<<m.get<<" "<<m.set<<" "<<m.event<<" "<<m.ub<<endl;}
template<class T>void test(int n,int c,int red,int kind,int path,bool log=false,int k=0,bool multi=false){
 if(!k)k=c;
 constexpr int dt=is_same_v<T,float>?0:is_same_v<T,half>?1:2;
 auto p=hostref::run(n,c,k,red,sizeof(T),48);
 if(!multi)p.w=1;else path=p.path;
 calls[path==3&&c<16?4:path]++;
 vector<T>x(n*c),y(red?1:n),z(y.size());
 vector<int>l(n*k,-1),cnt(n*c,-1),gold(n*c);
 vector<double>expected(y.size());
 for(int i=0;i<n*c;i++)x[i]=encode<T>((int((i*71+kind*13)%61)-30)*0.125f);
 for(int r=0;r<n;r++){
  auto a=l.data()+r*k;
  int v[]={c,0,0,INT_MAX,c-1,-1,1};
  for(int j=0;j<k;j++){
   if(kind==1&&j<2)a[j]=(j+r)%c;
   if(kind==2&&j<7)a[j]=v[j];
   if(kind==3&&j<4)a[j]=j==1?-7:j%c;
   if(kind==4&&j<c/2)a[j]=j;
   if(kind==5&&j<=r%4)a[j]=j%c;
   if(kind==6&&j<16)a[j]=j%c;
   if(kind==7)a[j]=j%c;
  }
  auto b=gold.data()+r*c;
  for(int j=0;j<k&&a[j]>=0;j++)if(a[j]<c)b[a[j]]++;
  double total=0;
  for(int t=0;t<c;t++)if(b[t])for(int j=0;j<c;j++)if(!b[j])total+=b[t]*max(0.f,1.f+decode(x[r*c+j])-decode(x[r*c+t]));
  expected[red?0:r]+=total/c/(red==1?n:1);
 }
 MultilabelMarginLossTilingData plan{unsigned(n),unsigned(c),unsigned(k),unsigned(red),dt==2,p.tile,p.w};
 auto X=(GM_ADDR)x.data(),L=(GM_ADDR)l.data(),Y=(GM_ADDR)y.data(),C=(GM_ADDR)cnt.data();
 if(path==3){
 #define RUN(V) {m={};AscendC::TPipe pipe;fill(y.begin(),y.end(),encode<T>(-1));fill(cnt.begin(),cnt.end(),-1);NS##V::SmallTinyLoss<T> op;op.Run(X,L,Y,C,&plan,&pipe);assert(cnt==gold&&AscendC::pending==-1);if(log)metrics(#V);}
 RUN(ref) z=y;RUN(A) assert(!memcmp(Y,z.data(),y.size()*sizeof(T)));if(log){RUN(56)}RUN(B)assert(!memcmp(Y,z.data(),y.size()*sizeof(T)));
 }else{
  vector<uint8_t>ws(p.ws+64);auto W=p.ws?(GM_ADDR)((uintptr_t(ws.data())+31)&~uintptr_t(31)):nullptr;
  barrier sync(p.w);gate=&sync;
  auto worker=[&](int id){
   core=id;m={};AscendC::TPipe pipe;
   #define PATH(I) {NSref::MultilabelMarginLoss<T,I> op;op.Run(X,L,Y,C,W,&plan,&pipe);}
   if(path==1)PATH(1)else if(path==2)PATH(2)else PATH(0)
   assert(AscendC::pending==-1);
  };
  if(p.w==1)worker(0);else{vector<thread>th;for(unsigned i=0;i<p.w;i++)th.emplace_back(worker,i);for(auto&t:th)t.join();}
  if(cnt!=gold){cerr<<"count error "<<n<<" "<<c<<" "<<kind<<" "<<path<<" "<<dt<<endl;exit(1);}
 }
 peak=max(peak,m.ub);
 for(int i=0;i<int(y.size());i++){
  double err=abs(decode(y[i])-expected[i])/max(1.,abs(expected[i]));
  if(!(err<=(dt==0?2e-6:dt==1?0.0005:0.004))){cerr<<"loss error "<<n<<" "<<c<<" "<<kind<<" "<<path<<" "<<dt<<" "<<red<<" "<<i<<" "<<decode(y[i])<<" "<<expected[i]<<endl;exit(1);}
  worst[dt]=max(worst[dt],err);
 }
}
template<class T>void suite(){
 for(int red=0;red<3;red++){
 for(int c=1;c<=4096;c++){
  int n=c<=256?min(2048/c,1+c%8):1;
  test<T>(n,c,red,c%4,c<=256?3:c<=2048?1:2);
 }
 for(int n=1;n<=64;n++)for(int c:{1,6,15,16,17,31,32,63,64,65,95,96,127,128,191,256})if(n*c<=2048)
 for(int h=0;h<8;h++)test<T>(n,c,red,h,3);
 for(int h=0;h<4;h++){
 test<T>(65,64,red,h,1);test<T>(8,511,red,h,1);test<T>(3,1023,red,h,2);test<T>(2,4096,red,h,2);
 test<T>(2,4097,red,h,0);test<T>(1,8193,red,h,0);
 test<T>(4,96,red,h,3,false,7);
 }
 for(int c:{512,1024,4096,4097}) test<T>(2,c,red,1,0,false,c,true);
 }}

template<class T>void stress(){
 mt19937 rng(5719);
 for(int rep=0;rep<4096;rep++){
  int n=1+rng()%8,c=16+rng()%241,k=c,red=rep%3;
  vector<T>x(n*c),y(red?1:n),z(y.size());
  vector<int>l(n*k,-1),cnt(n*c,-1),gold(n*c);
  for(auto &v:x)v=encode<T>(float(int(rng()%100001)-50000)/137.0f);
  int u=1+rng()%17;
  for(int r=0;r<n;r++){
   int start=rng()%c;
   for(int j=0;j<min(u,k);j++){
    int id=(start+j)%c;
    l[r*k+j]=id;gold[r*c+id]++;
   }
   if((rep%2)&&u<k){l[r*k+u]=start;gold[r*c+start]++;}
  }
  if(rep%5==0)x[rep%2?l[0]:rng()%x.size()]=encode<T>(rep%3==0?NAN:rep%3==1?INFINITY:-INFINITY);
  MultilabelMarginLossTilingData plan{unsigned(n),unsigned(c),unsigned(k),unsigned(red),is_same_v<T,uint16_t>,unsigned((c+7)&~7),1};
  auto X=(GM_ADDR)x.data(),L=(GM_ADDR)l.data(),Y=(GM_ADDR)y.data(),C=(GM_ADDR)cnt.data();
  bool log=false;
  RUN(ref)z=y;RUN(A)assert(!memcmp(Y,z.data(),y.size()*sizeof(T)));RUN(B)assert(!memcmp(Y,z.data(),y.size()*sizeof(T)));
 }
}
int main(){
 cout<<"version init DMA vec barrier cast get set events UB"<<endl;
 test<float>(4,6,1,1,3,true);test<float>(1,16,1,1,3,true);test<half>(2,64,2,1,3,true);test<float>(4,96,0,1,3,true);test<uint16_t>(4,128,1,1,3,true);
 suite<float>();suite<half>();suite<uint16_t>();
 stress<float>();stress<half>();stress<uint16_t>();cout<<"stress 12288 PASS"<<endl;
 cout<<"PASS multiTile/batch/row/tinyB/tinyA ";for(int i:calls)cout<<i<<" ";cout<<"peak "<<peak<<" worst ";for(double w:worst)cout<<w<<" ";cout<<endl;
}

