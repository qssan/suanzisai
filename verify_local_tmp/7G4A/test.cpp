#include "mock.hpp"
using namespace std;
template<class T>T encode(float x){
 if constexpr(is_same_v<T,uint16_t>){auto b=bit_cast<uint32_t>(x);return (b+32767+((b>>16)&1))>>16;}
 else return T(x);
}
template<class T>float decode(T x){
 if constexpr(is_same_v<T,uint16_t>)return bit_cast<float>(uint32_t(x)<<16);
 else return float(x);
}
ofstream csv("metrics.csv");
long long cases,counts,losses,diffbits,zero,prune,sorts,raw;
int peak;
double worst[3];
template<int v,int dtype>void invoke(int path,GM_ADDR x,GM_ADDR t,GM_ADDR y,GM_ADDR c,GM_ADDR w,GM_ADDR plan){
#define CALL(K) if constexpr(v==0)kernelPB<K>(x,t,y,c,w,plan);else kernelD<K>(x,t,y,c,w,plan);
 if(path==3){if constexpr(v==0)kernelPB<3+dtype>(x,t,y,c,w,plan);else {
 auto *q=(MultilabelMarginLossTilingData*)plan;
 auto un=q->rows,uc=q->classes,uk=q->labels;
 if (uc <= 16ULL || (uc <= 64ULL && uk <= 8ULL && un * uc <= 512ULL && un * uc * uk <= 2048ULL)){q->tile=dtype?2:4;kernelD<3>(x,t,y,c,w,plan);}
 else if constexpr(dtype==0) kernelD<4>(x,t,y,c,w,plan);else kernelD<5>(x,t,y,c,w,plan);}}else if(path==1){CALL(6+dtype)}else if(path==2){CALL(9+dtype)}else{CALL(dtype==0?1:dtype==1?0:2)}
}
template<class T>void test(string name,int n,int c,int red,int kind,int density,bool log=false,int k=0){
 if(!k)k=c;
 constexpr int dt=is_same_v<T,float>?0:is_same_v<T,half>?1:2;
 vector<T>x(n*c),ys(n+32);span<T>y((T*)((uintptr_t(ys.data())+31)&~uintptr_t(31))+(kind==3?1:0),red?1:n);vector<T>z(y.size());vector<int>l(n*k,-1),storage(n*c+32,-1),gold(n*c);span<int>cnt((int*)((uintptr_t(storage.data())+31)&~uintptr_t(31))+(kind==3?1:0),n*c);
 for(int i=0;i<n*c;i++)x[i]=encode<T>((int((i*71+kind*13)%61)-30)*0.125f);
 for(int r=0;r<n;r++){
  auto a=l.data()+r*k;
  int vals[]={c,0,0,INT_MAX,c-1,-1,1};
  for(int j=0;j<k;j++){
   if(kind==2&&j<7)a[j]=vals[j];
   if(kind==3&&j<4)a[j]=j==1?-7:j%c;
   if(kind!=0&&kind!=2&&kind!=3&&j<density)a[j]=(j+r)%c;
  }
  if(kind==11||kind==12){
   mt19937 gen(1957+r);
   for(int j=0;j<min(k,density);j++)a[j]=gen()%c;
   if(kind==12){a[0]=c+1;a[8]=-1;}
  }
  if(kind==13){a[0]=1;a[1]=1;a[2]=c+1;}
  if(kind==14){for(int j=0;j<k;j++)a[j]=j<(r%6)?(r+j*3)%c:-1;}
  if(kind==15){for(int j=0;j<k;j++)a[j]=j<density?(r*7+j*17)%c:-1;}
  if(kind==16){for(int j=0;j<k;j++)a[j]=j<density?(r*7+j*7919)%c:-1;}
  auto b=gold.data()+r*c;
  for(int j=0;j<k&&a[j]>=0;j++)if(a[j]<c)b[a[j]]++;
  if(kind==4||kind==5){
   for(int j=0;j<c;j++)x[r*c+j]=encode<T>(b[j]?4.f:1.f);
   if(kind==5)x[r*c+a[density/2]]=encode<T>(0.25f);
  }
  if(kind>=6&&kind<=10)x[r*c+(kind%2?c-1:0)]=encode<T>(kind==6?NAN:kind==7?INFINITY:kind==8?-INFINITY:kind==9?1e30f:1e-38f);
 }
 for(int v=0;v<2;v++){
  fill(y.begin(),y.end(),encode<T>(-1));fill(cnt.begin(),cnt.end(),-1);
  auto p=(v==0?hostPB::run:hostD::run)(n,c,k,red,sizeof(T),40);
  MultilabelMarginLossTilingData plan{unsigned(n),unsigned(c),unsigned(k),unsigned(red),dt==2,p.tile,p.w};
  vector<uint8_t>ws(p.ws+128,0x37);auto W=p.ws?(GM_ADDR)((uintptr_t(ws.data())+63)&~uintptr_t(31)):nullptr;
  barrier sync(p.w);gate=&sync;vector<Stats>stat(p.w);
  auto worker=[&](int id){
   core=id;m={};
   auto fn=v==0?invoke<0,dt>:invoke<1,dt>;
   fn(p.path,(GM_ADDR)x.data(),(GM_ADDR)l.data(),(GM_ADDR)y.data(),(GM_ADDR)cnt.data(),W,(GM_ADDR)&plan);
   assert(AscendC::pending==-1&&ev==-1);stat[id]=m;
  };
  if(p.w==1)worker(0);else{vector<thread>th;for(unsigned i=0;i<p.w;i++)th.emplace_back(worker,i);for(auto&t:th)t.join();}
  if(W)for(int i=0;i<32;i++)assert(W[p.ws+i]==0x37&&W[-1-i]==0x37);
  if(!equal(cnt.begin(),cnt.end(),gold.begin())){cerr<<"counts error "<<name<<" "<<n<<" "<<c<<" "<<kind<<" "<<v<<" "<<dt<<" "<<red<<" "<<(mismatch(cnt.begin(),cnt.end(),gold.begin()).first-cnt.begin())<<endl;exit(1);}
  Stats all={};for(auto q:stat){
   peak=max(peak,q.ub);zero+=q.zero;prune+=q.prune;sorts+=q.sort;raw+=!q.pipe;
   all.sort+=q.sort;all.ub=max(all.ub,q.ub);all.sync=max(all.sync,q.sync);
   all.pipe+=q.pipe;all.init+=q.init;all.vec+=q.vec;all.get+=q.get;all.set+=q.set;all.dma+=q.dma;all.bar+=q.bar;
  }
  if(log)csv<<name<<","<<v<<","<<p.path<<","<<p.w<<","<<p.ws<<","<<all.pipe<<","<<all.init<<","<<all.sync<<","<<all.vec<<","<<all.get+all.set<<","<<all.dma<<","<<all.bar<<","<<all.ub<<","<<all.sort<<endl;
  if(kind>=13){
    vector<double> exact(y.size(),0.0);
    for(int r=0;r<n;r++){
      double row=0;
      for(int j=0;j<k&&l[r*k+j]>=0;j++){
        int u=l[r*k+j];if(u>=c)continue;
        for(int q=0;q<c;q++)if(!gold[r*c+q])
          row+=max(0.f,(1.f+decode(x[r*c+q]))-decode(x[r*c+u]));
      }
      exact[red?0:r]+=row/c/(red==1?n:1);
    }
    for(size_t idx=0;idx<y.size();idx++){
      double g=exact[idx],f=decode(y[idx]);
      if(dt==1 && g>=65520.0){
        cout<<setprecision(17)<<"fp16 overflow "<<name<<" N="<<n<<" C="<<c<<" dtype=fp16 reduction="<<red<<" v="<<v<<" f="<<f<<" g="<<g<<endl;
        assert(isfinite(g)&&isinf(f)&&f>0&&isinf(decode(encode<T>(float(g)))));continue;
      }
      if(!(abs(f-g)<=max(1.,abs(g))*(dt==0?1.e-5:dt==1?0.001:0.008)))cerr<<setprecision(17)<<"FAIL "<<name<<" N="<<n<<" C="<<c<<" dtype="<<dt<<" reduction="<<red<<" v="<<v<<" f="<<f<<" g="<<g<<endl;
      assert(abs(f-g)<=max(1.,abs(g))*(dt==0?1.e-5:dt==1?0.001:0.008));
    }
  }
  if(!v){copy(y.begin(),y.end(),z.begin());continue;}
  counts+=cnt.size();losses+=y.size();
  for(size_t i=0;i<y.size();i++){
   float f=decode(y[i]),g=decode(z[i]);
   if(kind==4&&f!=0){cerr<<"zero failed "<<name<<" "<<v<<" "<<f<<endl;exit(2);}
   if(memcmp(&y[i],&z[i],sizeof(T))==0)continue;
   if(dt==0&&kind==9&&(name=="batch"||name=="row")){
    long double ideal=static_cast<long double>(decode(x[c-1]))*density/c*(red==2?n:1);
    assert(fabsl((f-ideal)/ideal)<3e-7L&&fabsl((g-ideal)/ideal)<3e-7L);
   }
   diffbits++;cerr<<"ULP "<<abs(int64_t(bit_cast<uint32_t>(f))-int64_t(bit_cast<uint32_t>(g)))<<" ";cerr<<"DIFF "<<name<<" "<<n<<" "<<c<<" "<<red<<" "<<kind<<" "<<dt<<" "<<v<<" "<<i<<" "<<f<<" "<<g<<endl;
   if(isnan(f)&&isnan(g))continue;
   double err=abs(double(f)-g)/max(1.,abs(double(g)));
   if(!(err<=(dt==0?1e-5:dt==1?0.001:0.008))){cerr<<"loss error "<<name<<" "<<n<<" "<<c<<" kind "<<kind<<" v "<<v<<" dt "<<dt<<" red "<<red<<" i "<<i<<" new "<<f<<" pb "<<g<<endl;exit(1);}
   worst[dt]=max(worst[dt],err);
  }
 }
 cases++;
}
template<class T>void suite(){
 for(int r=0;r<3;r++){
  for(int c=1;c<=256;c++)test<T>("tiny",min(4,512/c),c,r,c%4,2);
  for(int c:{6,16,64,95,128,255,300,512,1024,4095,4096,4097,8193}){
   for(int h=0;h<=10;h++)test<T>("edge",c<=128?4:1,c,r,h,h==4||h==5?min(64,c/2):2);
  }
  for(int h:{0,1,2,3,4,5,6,7,8,9,10}){
   test<T>("batch",16,64,r,h,28);
   test<T>("row",2,1024,r,h,32);
  }
  if(r)for(int h:{6,7,8})test<T>("denseSpecial",64,256,r,h,40);
  for(int h:{1,11,12}){
   for(int c:{32,64,96,128})for(int k:{15,16,17})test<T>("raw-limit",4,c,r,h,k);
   test<T>("b3",64,128,r,h,36);
   test<T>("b4",64,300,r,h,150);
   test<T>("b5",64,256,r,h,160);
   test<T>("b6",32,512,r,h,180);
   test<T>("odd",9,510,r,h,74);
   test<T>("vary",16,128,r,h,98,false,130);
  }
  for(int h:{4,5}){
   test<T>("prune",2,1024,r,h,8);
   test<T>("pruneTile",1,8193,r,h,128,false,256);
  }
  for(int c:{5,16,17,32,64,96,127,128,129,256})for(int h:{0,1,2,6,7,8}) test<T>("extra",min(16,512/c),c,r,h,min(23,c));
  for(int h:{2,3,6,7,8,11,12})test<T>("density_guard",64,256,r,h,160,false,201);
  test<T>("E2_allneg",8,64,r,0,0,true);
  test<T>("B512_t2",32,512,r,1,2,true);
  test<T>("B256_t150",64,256,r,1,150,true);
  test<T>("DENSE_17K",2,16385,r,1,520,true,600);
  test<T>("DENSE_32K",2,32768,r,1,520,true,600);
  for(int c=1;c<=64;c++)for(int kind:{0,1,2,3,6,7,8,11,14})
    test<T>("thin",4,c,r,kind,3,false,4);
  for(int c:{16,32,64,96,128})for(int n:{2,4,8,16})if(n*c<=512)
    test<T>("ragged",n,c,r,14,5,true);
  test<T>("dup_oob",4,16,r,13,3,true);
  test<T>("none_direct",96,256,r,15,4,true);
  test<T>("none_direct16",192,256,r,15,4,true);
  test<T>("none_offset",96,256,r,3,4,true);
  test<T>("B512_sparse",32,512,r,15,2,true);
  test<T>("B256_real",32,256,r,15,150,true);
  test<T>("B512_real",32,512,r,15,16,true);
  test<T>("R4096",8,4096,r,15,200,true);
  test<T>("M16384",2,16384,r,15,200,true);
  test<T>("Mscatter",2,16384,r,16,200,true);
  for(auto dims:vector<pair<int,int>>{{1024,64},{2048,128},{512,256},{1024,512},{256,1024},{64,4096},{32,256},{64,256}}){
    for(int t:{2,16,min(150,dims.second*3/4)}){
      string tag="proxy_"+to_string(dims.first)+"x"+to_string(dims.second)+"_"+to_string(t)+"_"+to_string(r)+"_"+to_string(is_same_v<T,float>?0:is_same_v<T,half>?1:2);
      test<T>(tag,dims.first,dims.second,r,15,t,true);
    }
  }
  test<T>("k7",4,96,r,2,2,false,7);
 }
}
int main(){
 csv<<"name,version,path,workers,workspace,pipe,init,syncMax,vec,getset,dma,bar,peakUB,sortCalls"<<endl;
#include "cases.inc"
 suite<float>();suite<half>();suite<uint16_t>();
 cout<<"PASS cases "<<cases<<" counts "<<counts<<" y "<<losses<<" diffbits "<<diffbits<<" worst "<<worst[0]<<" "<<worst[1]<<" "<<worst[2]<<" zero "<<zero<<" prune "<<prune<<" sorts "<<sorts<<" raw "<<raw<<" peak "<<peak<<endl;
}
