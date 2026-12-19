using namespace NsLayerNormV3;
using namespace AscendC;
using namespace std;
long long tested=0;
int cases=0;
float ex(uint16_t x){return fp(unsigned(x)<<16);}
float q(float x){return ex(narrow(x));}
template<class T>T enc(float x){if constexpr(is_same_v<T,uint16_t>)return narrow(x);else return T(x);}
template<class T>float val(T x){if constexpr(is_same_v<T,uint16_t>)return ex(x);else return float(x);}
template<class T,class P>void trial(int rows,int w,int kind,int workers){
    // kind 0 full, 1 scalar, 2 row-varying 4x1x8, 3 partial 6x1.
    const bool bf=is_same_v<T,uint16_t>;
    int n=rows*w,ng=kind==1?1:kind==2?32:kind==3?6:w;
    LayerNormV3TilingData p{};
    p.rows=rows;p.width=w;p.cores=workers;p.rowUnit=rows/workers;p.bf16=bf;
    p.floatParams=!is_same_v<T,P>;p.gammaPeriod=p.betaPeriod=kind>=2?0:ng;
    p.gammaElems=p.betaElems=ng;p.rowBroadcastParams=kind==3?1:0;
    p.rank=3;p.shape[0]=4;p.shape[1]=6;p.shape[2]=8;p.gammaStride[1]=p.betaStride[1]=1;
    p.invWidth=1.f/w;p.widthAsFloat=w;p.epsilon=1e-5f;p.wEps=w*p.epsilon;p.sqrtWidth=sqrt(float(w));
    vector<T> a(n),out(n+2*rows);vector<P> g(ng),b(ng);
    unsigned u=34589;
    for(auto& x:a){u=u*1664525+1013904223;x=enc<T>((int(u>>20)-2048)/1024.f);}
    for(int i=0;i<ng;i++){g[i]=enc<P>(.75f+(i%7)*.125f);b[i]=enc<P>((i%5-2)*.0625f);}
    auto X=(GM_ADDR)a.data(),Y=(GM_ADDR)out.data(),G=(GM_ADDR)g.data(),B=(GM_ADDR)b.data();
    auto M=(GM_ADDR)(out.data()+n),R=(GM_ADDR)(out.data()+n+rows);
    if(kind==2){
        p.gammaStride[0]=p.betaStride[0]=8;
        p.gammaStride[1]=p.betaStride[1]=0;
        p.gammaStride[2]=p.betaStride[2]=1;
        LayerNormV3<T> op{};op.plan=&p;op.fullPlan=&p;op.workers=workers;
        op.wantMean=op.wantRstd=true;op.x.SetGlobalBuffer(a.data());op.y.SetGlobalBuffer(out.data());
        op.mean.SetGlobalBuffer(out.data()+n);op.rstd.SetGlobalBuffer(out.data()+n+rows);
        if constexpr(is_same_v<P,T>){op.gamma.SetGlobalBuffer(g.data());op.beta.SetGlobalBuffer(b.data());}
        else if constexpr(is_same_v<P,float>){op.gamma32.SetGlobalBuffer(g.data());op.beta32.SetGlobalBuffer(b.data());}
        op.pipe.InitBuffer(op.sumWorkBuf,18016U);op.pipe.InitBuffer(op.root,32);
        op.pipe.InitBuffer(op.stage,256*sizeof(T));
        for(int i=0;i<rows;i++)op.Row(i);
    }else if(w<=64&&kind!=3){
        if constexpr(is_same_v<T,uint16_t>){LayerNormV3TinyBf16 op;op.RunTinyBf16(X,G,B,Y,M,R,&p);}
        else {LayerNormV3Tiny<T> op;op.RunTiny(X,G,B,Y,M,R,&p);}
    }else{
        for(int i=0;i<workers;i++){
            LayerNormV3<T> op{};op.plan=&p;op.fullPlan=&p;op.workers=workers;
            op.wantMean=op.wantRstd=true;op.x.SetGlobalBuffer(a.data());op.y.SetGlobalBuffer(out.data());
            op.mean.SetGlobalBuffer(out.data()+n);op.rstd.SetGlobalBuffer(out.data()+n+rows);
            GlobalTensor<P> ag,ab;ag.SetGlobalBuffer(g.data());ab.SetGlobalBuffer(b.data());
            if(w>2048)op.WideTiledBf16(i,ag,ab);
            else op.template Batches<P,1,false>(i,ag,ab);
        }
    }
    for(int i=0;i<rows;i++){
        int k=i*w; float m=0,v=0;
        for(int j=0;j<w;j++){float t=m+val(a[k+j]);m=bf?q(t):t;}
        m=bf?q(m/float(w)):val(enc<T>(m/w));
        for(int j=0;j<w;j++){float d=val(a[k+j])-m;if(bf)d=q(d);v=bf?q(v+q(d*d)):v+d*d;}
        float inv=1.f/sqrt((bf?q(v/float(w)):v/w)+p.epsilon);
        for(int j=-2;j<w;j++){
            float ref;
            if(j<0)ref=j==-2?m:inv;
            else{
                int l=kind==0?j:kind==1?0:kind==2?i*8+j%8:j/8;
                float d=val(a[k+j])-m;
                ref=(bf?q(d):d)*inv*val(g[l])+val(b[l]);
            }
            auto got=out[j<0?n+(j+2)*rows+i:k+j];
            if((bf&&got!=enc<T>(ref))||(!bf&&abs(val(got)-ref)>(sizeof(T)==4?1.e-4f:.001f)*(1+abs(ref)))){
                fprintf(stderr,"FAIL r=%d w=%d kind=%d i=%d j=%d got=%g ref=%g\n",rows,w,kind,i,j,val(got),val(enc<T>(ref)));abort();}
            tested++;
        }
    }
    for(int e:event)assert(!e);
    cases++;
}
int main(){
 trial<float,float>(4,48,0,1);trial<float,float>(4,48,1,1);
 trial<half,half>(4,48,0,1);trial<half,float>(4,48,0,1);
 for(int kind:{0,1,2,3}){trial<uint16_t,uint16_t>(4,48,kind,1);trial<uint16_t,float>(4,48,kind,1);}
 for(int w:{7,15,48,64,96,128,768,4096,8192,32768}){
   trial<uint16_t,uint16_t>(w>=4096?8:4,w,0,w>=4096?8:1);
   trial<uint16_t,float>(w>=4096?8:4,w,0,w>=4096?8:1);}
 for(int w:{768,4096})trial<uint16_t,uint16_t>(512,w,0,32);
 printf("PASS cases=%d values=%lld peak=%d mismatch=0\n",cases,tested,peak);
}
