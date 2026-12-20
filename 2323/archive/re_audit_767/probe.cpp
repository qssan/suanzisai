#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstring>
#include <vector>
#include "op_kernel/confusion_transpose_d_tiling_data.h"
using namespace std;
using GM_ADDR=uint8_t*;
using event_t=int;
enum {PIPE_MTE2,PIPE_MTE3,PIPE_S};
enum {EVENT_ID0,EVENT_ID1,EVENT_ID2,EVENT_ID3};
static int evs[3][3][4],id;
static uint8_t ubuf[196608],*X,*Y;
static unsigned total,peak,burst;
int GetBlockIdx(){return id;}
uint64_t Minimum(uint64_t a,uint64_t b){return min(a,b);}
unsigned Align32(unsigned a){return (a+31)&~31U;}
void set_flag(int a,int b,int i){assert(!evs[a][b][i]++);}
void wait_flag(int a,int b,int i){assert(evs[a][b][i]--==1);}
void dma(GM_ADDR u, GM_ADDR g,unsigned n,unsigned len,unsigned gs,unsigned us,bool load){
    assert(n && n<=4095 && len && len<2097152 && us<=65535);
    burst=max(burst,len);
    for(unsigned i=0;i<n;i++){
        assert(u>=ubuf && (u-ubuf)%32==0 && u+Align32(len)<=ubuf+sizeof ubuf);
        peak=max(peak,unsigned(u-ubuf)+Align32(len));
        auto base=load?X:Y;
        assert(g>=base && g+len<=base+total);
        if(load) memcpy(u,g,len);else memcpy(g,u,len);
        if(i+1<n){g+=len+gs;u+=Align32(len)+32*us;}
    }
}
void copy_gm_to_ubuf_align_b8(GM_ADDR u,GM_ADDR g,int,unsigned n,unsigned l,int,int,unsigned gs,unsigned us){dma(u,g,n,l,gs,us,true);}
void copy_ubuf_to_gm_align_b8(GM_ADDR g,GM_ADDR u,int,unsigned n,unsigned l,int,int,unsigned us,unsigned gs){dma(u,g,n,l,gs,us,false);}
// SOURCE
void trial(unsigned r,unsigned c,unsigned run,unsigned bias,bool orig){
    total=r*c*run;
    vector<uint8_t> x(total),y(total+1024,0xAB);
    X=x.data();Y=y.data()+((512-uintptr_t(y.data())%512)%512)+bias;
    for(unsigned i=0;i<total;i++) X[i]=uint8_t(i*73^(i>>8)^(i>>15));
    CTDCompact p{};
    p.totalBytes=total;p.runBytes=run;p.axisCount=2;p.extent[0]=c;p.extent[1]=r;
    p.srcStride[0]=run;p.srcStride[1]=c*run;
    p.slots=QueueSlots(run,r);
    p.tileBytes=min(65536U,(orig?192512U:184064U)/p.slots);
    p.batchRuns=max(1U,min({4095U,r,p.tileBytes/Align32(run)}));
    p.blockCount=min(48U,1+(total-1)/(run<=2048?2048U:min(16384U,(run+511)/512*512)));
    peak=burst=0;
    for(id=0;unsigned(id)<p.blockCount;id++){
        RawNonLast(X,Y,p);
        for(auto &a:evs)for(auto &b:a)for(auto e:b)assert(e==0);
    }
    for(unsigned i=0;i<r;i++)for(unsigned j=0;j<c;j++)
        assert(memcmp(X+(i*c+j)*run,Y+(j*r+i)*run,run)==0);
    if(!orig)assert(peak<=184320);
    if(r==752||run==65536)printf("original DMA model %ux%ux%u bias=%u peak=%u burst=%u\n",r,c,run,bias,peak,burst);
}
int main(){
    trial(752,1024,32,0,true);assert(peak==192768);
    trial(64,64,65536,0,true);assert(burst==65536);
    for(auto r:{2U,7U,31U,4096U})for(auto run:{1U,3U,31U,32U,33U,64U,96U,513U}){
        unsigned c=r==4096?3:4097;
        for(auto b:{0,1,31,32,511})trial(r,c,run,b,true);
    }
    unsigned ranks=0,batches=0;
    for(unsigned rank:{1,2,4,6,8,16,25})for(unsigned w:{1,2,4,8})for(unsigned lead:{0,1,2,3,255,4096,65536,134217728}){
        ConfusionTransposeDTilingData a{}; a.runBytes=w;
        a.axisCount=rank;uint64_t stride=w;
        for(unsigned i=0;i<rank;i++){
            a.extent[i]=i+1==rank?lead:2;
            a.srcStride[i]=stride;stride*=a.extent[i];
        }
        a.totalBytes=stride;
        if(!stride)continue;
        uint64_t off=0;
        for(unsigned i=0;i<rank;i++)off+=(a.extent[i]-1)*a.srcStride[i];
        assert(off+w==stride);
        CTDFlat f{};
        bool ok=BytePlan(a,196608,nullptr,f);
        if(rank>16||rank<2||stride>16384||w!=1)assert(!ok);
        if(ok)for(unsigned i=0;i<stride;i++){
            int actual=2*i;
            for(unsigned j=0;j<f.axisCount;j++)actual+=int((float(i)+0.5f)*f.inverse[j])*f.coefficient[j];
            uint64_t ref=0,q=i;
            for(unsigned j=rank;j-->0;){ref+=q%a.extent[j]*a.srcStride[j];q/=a.extent[j];}
            assert(actual==2*ref);
        }
        ++ranks;
    }
    for(unsigned b:{2,3,16,47,48,49,65536})for(unsigned r:{4,8,16,31,32})for(unsigned c:{8,32,64,128,256,512,1024})
    for(unsigned w:{2,4,8}){
        ConfusionTransposeDTilingData a{};a.axisCount=3;a.runBytes=w;a.totalBytes=uint64_t(b)*r*c*w;
        a.extent[0]=b;a.extent[1]=c;a.extent[2]=r;a.srcStride[0]=r*c*w;a.srcStride[1]=w;a.srcStride[2]=c*w;
        CTDSmall u{};
        if(BatchGatherPlan(a,196608,48,u,min(w,4U))){
            assert(u.ubStride<=48 && u.ubStride==b && u.groups && u.total%512==0);
            assert(256+u.groups*(2*u.total+u.total/u.ubLine*4)<=184320);
            ++batches;
        }
    }
    printf("PASS rank plans=%u batches=%u\n",ranks,batches);
    unsigned grids=0,halfCount=0,bytes=0,flat=0;
    for(unsigned run=1;run<=30;run++)for(unsigned rows:{2,7,16,31,32,63,64,127,128,129,255,256,512,1024,2048,4095,4096,65536,1048576})
    for(unsigned inner:{2,3,7,8,16,24,32,48,64,96,128,256,512,1024,2048,4096,65536}){
        uint64_t sz=uint64_t(run)*rows*inner;
        if(sz>UINT32_MAX)continue;
        CTDCompact p{};p.totalBytes=sz;p.runBytes=run;p.axisCount=2;p.extent[0]=rows;p.extent[1]=inner;
        p.srcStride[0]=run;p.srcStride[1]=rows*run;p.slots=QueueSlots(run,inner);
        p.tileBytes=min(65536U,184064U/p.slots);
        ConfusionTransposeDTilingData a{};a.totalBytes=sz;a.runBytes=run;a.axisCount=2;
        a.extent[0]=rows;a.extent[1]=inner;a.srcStride[0]=run;a.srcStride[1]=run*rows;
        CTDFlat f{};
        if(BytePlan(a,196608,nullptr,f)){
            ++bytes;
            assert(256+2*Align32(sz)+2*Align32(2*sz)+Align32(4*sz)+(f.kind==2?0:12288)<=184320);
            for(unsigned i=0;i<sz;i++){
                int off=2*i;
                for(unsigned j=0;j<f.axisCount;j++)off+=int((float(i)+0.5f)*f.inverse[j])*f.coefficient[j];
                assert(off==int(2*((i/run%inner)*rows*run+i/(run*inner)*run+i%run)));
            }
        }
        for(unsigned w:{2U,4U}){
            if(w==4 && run%4)continue;
            f={};
            if(FlatPlan(a,196608,nullptr,f,w)){
                ++flat;
                assert(256+Align32(sz)+Align32(f.tileWords*w)+Align32(4*f.tileWords)+(f.kind?0:12288)<=184320);
            }
        }
        for(unsigned cores:{1,2,17,48}){
            p.blockCount=cores;
            CTDGridMeta g{};
            if(!SelectGridHost(p,g))continue;
            ++grids;
            unsigned word=run==1?1:run%4?2:4;
            unsigned lut=run==1?0:g.tableRows*g.span*run/word*4;
            assert(2*g.depth*g.width*g.span*run+lut<=184064);
            assert(g.width*run%32==0 && g.span*run%32==0 && g.jobs && g.tableRows);
            assert(g.step%(g.pack*g.span*run)==0);
            assert(uint64_t(g.planes-1)*g.width<rows && g.planes*g.width>=rows);
            if(run==2){
                ++halfCount;
                assert(g.span%16==0 && g.span/16<=32 && g.width%16==0 && g.width<=128);
                auto active=rows-(g.planes-1)*g.width;
                assert(Align32(active*2)<=g.width*2);
            }
        }
    }
    printf("PASS DMA=162 grid=%u half=%u byte=%u flat=%u\n",grids,halfCount,bytes,flat);
}
