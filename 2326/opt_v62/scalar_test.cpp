#include <random>
using namespace AscendC;
using namespace NsLayerNormV3;
int main(){
    std::mt19937 rng(62032326);
    long long compared=0,matched=0,entered=0;
    for(uint32_t hi=0;hi<65536;hi++)for(uint32_t lo:{0U,1U,32767U,32768U,32769U,65535U}){
        float f=fp((hi<<16)|lo);
        assert(Number<uint16_t>::Write(f)==narrow(f));
    }
    for(int r=1;r<=32;r++)for(int w=1;w<=64;w++)for(int kind=0;kind<14;kind++)for(int mask=0;mask<4;mask++){
        LayerNormV3FastTilingData p{};
        p.cores=1;p.rows=r;p.width=w;p.gammaPeriod=(mask&1)?1:w;p.betaPeriod=(mask&2)?1:w;
        p.epsilon=1e-5f;p.invWidth=1.f/w;p.widthAsFloat=float(w);
        std::vector<uint16_t>x(r*w),g(p.gammaPeriod),b(p.betaPeriod),ref(r*w+2*r+16,0xabcd),out(ref);
        for(int i=0;i<w*r;i++){
            float f=(int(rng()%20001)-10000)*0.001f;
            switch(kind){
                case 1:f=65536+512*(i%3);break;
                case 2:f=fp(((i%127)+1)<<16);break;
                case 3:f=i%2?-0.f:0.f;break;
                case 4:f=i%2?-1e18f:1e18f;break;
                case 5:f=-std::abs(f);break;
                case 6:f=1.f;break;
                case 7:f=i%2?fp(0xff7f0000):fp(0x7f7f0000);break;
                case 8:f=fp(0x00800000+(i%13)*65536);break;
                case 9:f=fp(0x80010000);break;
            }
            x[i]=narrow(f);
            if(kind>=10 && i%w==w/2)x[i]=kind==10?0x7f80:kind==11?0xff80:kind==12?0x7fc5:0x7f81;
        }
        for(auto&v:g)v=narrow((int(rng()%51)-25)*0.125f);
        for(auto&v:b)v=narrow((int(rng()%23)-11)*0.0625f);
        auto X=(GM_ADDR)x.data(),G=(GM_ADDR)g.data(),B=(GM_ADDR)b.data();
        bool fast=ScalarEligible(&p,X,G,B,(GM_ADDR)out.data());
        assert(fast==(r*w<=256));
        bool report=r==4&&w==48&&kind==0&&(mask==0||mask==3);
        for(int cand=0;cand<(report?3:2);cand++){
            uint16_t* y=(cand?out:ref).data();
            auto Y=(GM_ADDR)y,M=(GM_ADDR)(y+w*r),R=(GM_ADDR)(y+w*r+r);
            if(kind==5||kind==6)M=nullptr;
            if(kind==6||kind==9)R=nullptr;
            barriers=transposes=gathers=vectors=0;
            LayerNormV3TinyBf16 op;
            if(cand==0)op.RunTinyBf16(X,G,B,Y,M,R,&p);
            if(cand==1){
                // Directly test even inactive shapes independently of the production cutoff.
                op.RunScalarBf16(X,G,B,Y,M,R,&p);
                assert(!transposes&&!gathers&&barriers==13);
            }
            if(cand==2){
                VersionA::LayerNormV3TinyBf16 a;
                a.RawTinyBf16(X,G,B,Y,M,R,&p);
            }
            if(report)printf("%s mask=%d UB=%d barrier=%d 5HD=%d gather=%d vectorCalls=%d\n",cand==0?"V61A":cand==1?"V62C":"V62A",mask,allocSize,barriers,transposes,gathers,vectors);
            for(int e:event)assert(e==0);
            if(cand&&out!=ref){
                for(size_t i=0;i<ref.size();i++)if(ref[i]!=out[i]){
                    printf("MISMATCH r=%d w=%d kind=%d mask=%d at=%llu ref=%04x got=%04x\n",r,w,kind,mask,(unsigned long long)i,ref[i],out[i]);return 1;
                }
            }
        }
        ++matched;entered+=fast;compared+=r*w+((kind==5||kind==6)?0:r)+((kind==6||kind==9)?0:r);
    }
    printf("PASS RNE=393216 BF16 direct cases=%lld eligible=%lld compared=%lld mismatch=0\n",matched,entered,compared);
}
