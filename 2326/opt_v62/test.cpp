#include <random>
using namespace AscendC;
using namespace NsLayerNormV3;
std::mt19937 rng(2326);
template<class T>T encode(float x){
    if constexpr(std::is_same_v<T,uint16_t>)return narrow(x);
    else return T(x);
}
float expand(uint16_t x){return fp(uint32_t(x)<<16);}
float roundbf(float x){return expand(Number<uint16_t>::Write(x));}
void oracle(const uint16_t* x,const uint16_t* g,const uint16_t* b,const uint16_t* y,
            const LayerNormV3FastTilingData& p,int mode){
    int w=p.width,r=p.rows;
    for(int i=0;i<r;i++){
        float m=expand(x[i*w]);
        if(w==1)m+=0.f;
        for(int j=1;j<w;j++)m=roundbf(m+expand(x[i*w+j]));
        m=roundbf(m*p.invWidth);
        float v=0.f,d[64];
        for(int j=0;j<w;j++){
            d[j]=roundbf(expand(x[i*w+j])-m);
            v=roundbf(v+roundbf(d[j]*d[j]));
        }
        float inv=1.f/std::sqrt(roundbf(v*p.invWidth)+p.epsilon);
        if(mode!=5&&mode!=6)assert(narrow(m)==y[r*w+i]);
        if(mode!=6&&mode!=7)assert(narrow(inv)==y[r*w+r+i]);
        for(int j=0;j<w;j++){
            float t=p.gammaPeriod==1?d[j]*(inv*expand(g[0])):(d[j]*inv)*expand(g[j]);
            assert(narrow(t+expand(b[p.betaPeriod==1?0:j]))==y[i*w+j]);
        }
    }
}
template<class T>void test(const char* label){
    int calls=0,hits=0;long long elems=0;peak=0;
    for(int r=1;r<=64;r++)for(int w=1;w<=64;w++)for(int mode=0;mode<16;mode++){
        LayerNormV3FastTilingData p{};
        p.cores=1;p.rows=r;p.width=w;p.gammaPeriod=(mode&1)?1:w;p.betaPeriod=(mode&2)?1:w;
        p.epsilon=1e-5f;p.widthAsFloat=w;p.invWidth=1.f/w;p.wEps=w*p.epsilon;p.sqrtWidth=std::sqrt(float(w));
        std::vector<T>x(r*w),g(p.gammaPeriod),b(p.betaPeriod),out(r*w+2*r),ref(out.size());
        for(int i=0;i<r*w;i++){
            float f=(int(rng()%20001)-10000)*0.0003f;
            switch(mode<8?mode:(mode>=12?1:0)){
                case 1:f=4096+32*(i%3);break;
                case 2:f=i%2?-100.f:100.f;break;
                case 3:f=std::is_same_v<T,half>?float(i%3)*0x1p-24f:fp((i%64)<<16);break;
                case 4:f=-std::abs(f);break;
                case 5:f=std::is_same_v<T,half>?f*1000.f:f*1e15f;break;
                case 6:f=-0.25f;break;
                case 7:f=i%2?-0.f:0.f;break;
            }
            x[i]=encode<T>(f);
        }
        for(auto&v:g)v=encode<T>(mode==4?1.f:(int(rng()%51)-25)*0.125f);
        for(auto&v:b)v=encode<T>(mode==4?0.f:(int(rng()%23)-11)*0.0625f);
        auto X=(GM_ADDR)x.data(),G=(GM_ADDR)g.data(),B=(GM_ADDR)b.data();
        bool fast=TinyEligible(&p,X,G,B,X);
        for(int cand=0;cand<2;cand++){
            T* y=(cand?out:ref).data();
            auto Y=(GM_ADDR)y,M=(GM_ADDR)(y+w*r),R=(GM_ADDR)(y+w*r+r);
            if(mode==5||mode==6)M=nullptr;
            if(mode==6||mode==7)R=nullptr;
            barriers=transposes=gathers=0;
            if constexpr(std::is_same_v<T,uint16_t>){
                LayerNormV3TinyBf16 op;
                if(cand&&fast)op.RawTinyBf16(X,G,B,Y,M,R,&p);else op.RunTinyBf16(X,G,B,Y,M,R,&p);
                if(cand&&fast)assert(transposes==2 && !gathers);
                if(r==4&&w==48&&(mode==0||mode==3))printf("BF16 4x48 mode=%d fast=%d UB=%d barriers=%d 5HD=%d Gather=%d\n",mode,cand,allocSize,barriers,transposes,gathers);
            }else{
                LayerNormV3Tiny<T> op;
#ifdef ALL_TYPES
                if(cand&&fast)op.RawTiny(X,G,B,Y,M,R,&p);else
#endif
                op.RunTiny(X,G,B,Y,M,R,&p);
            }
            for(int e:event)assert(!e);
        }
        if(memcmp(out.data(),ref.data(),out.size()*sizeof(T))){printf("FAIL %s %d %d %d\n",label,r,w,mode);exit(2);}
        if constexpr(std::is_same_v<T,uint16_t>)oracle(x.data(),g.data(),b.data(),out.data(),p,mode);
        ++calls;hits+=fast;elems+=r*w+((mode==5||mode==6)?0:r)+((mode==6||mode==7)?0:r);
    }
    printf("%s routes=%d fast=%d compared=%lld mismatch=0 peakModel=%d\n",label,calls,hits,elems,peak);
}
int main(){
    assert(narrow(fp(0x3f808000))==0x3f80&&narrow(fp(0x3f818000))==0x3f82);
    test<uint16_t>("bf16");
#ifdef ALL_TYPES
    test<float>("fp32");test<half>("fp16");
#endif
}
