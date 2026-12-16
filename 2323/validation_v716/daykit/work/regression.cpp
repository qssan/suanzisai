#include "mock_ascend.hpp"
#include <cassert>
#include <chrono>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <vector>

#include "op_host/confusion_transpose_d_tiling.cpp"
#include "op_kernel/confusion_transpose_d.cpp"

static gert::StorageShape MakeS(const std::vector<int64_t>& d) {
    gert::StorageShape s; s.origin.dims = d; s.storage.dims = d; return s;
}

static uint32_t ElemBytes(ge::DataType t) {
    return ctd::ElementBytes(t);
}

static uint64_t bytePathCases=0;
static uint64_t keyCases[16]{};
static bool byteRamp=false;
static bool RunCTDCase(
    const std::vector<int64_t>& inDims,
    const std::vector<int64_t>& perm,
    const std::vector<int64_t>& shapeAttr,
    bool transposeFirst,
    ge::DataType dtype,
    size_t yAlignBias,
    double* hostUs, double* simUs, AscendC::SimStats* outStats,
    uint32_t* outBlocks, uint64_t* outKey, int iters = 1, uint64_t ubCap = 196608, uint32_t coreCap = 48, int forced = -1, int dayInputBias = -1)
{
    gert::TilingContext ctx;
    ctx.raw.buf.assign(4096, 0);
    ctx.platform.cores = coreCap;
    ctx.platform.ubBytes = ubCap;
    ctx.attrs.hasListInts[0] = true; ctx.attrs.listInts[0].data = perm;
    ctx.attrs.hasListInts[1] = true; ctx.attrs.listInts[1].data = shapeAttr;
    ctx.attrs.hasBools = {false, false, true};
    ctx.attrs.bools = {false, false, transposeFirst};

    ctd::Layout lay;
    gert::Shape inSh; inSh.dims = inDims;
    assert(ctd::Resolve(inSh, &ctx.attrs, lay));

    ctx.inShapes.push_back(MakeS(inDims));
    ctx.inDescs.push_back({dtype, ge::FORMAT_ND});
    ctx.outShapes.push_back(MakeS(lay.output.dims));
    ctx.outDescs.push_back({dtype, ge::FORMAT_ND});

    assert(optiling::ConfusionTransposeDTilingFunc(&ctx) == ge::GRAPH_SUCCESS);

    if (forced >= 0) {
        assert((forced == 12 && (ctx.tilingKey == 2 || ctx.tilingKey == 12)) ||
               (forced == 13 && (ctx.tilingKey == 6 || ctx.tilingKey == 13)));
        ctx.tilingKey = forced;
    }
    assert(ctx.tilingKey < 16); ++keyCases[ctx.tilingKey];
    if(ctx.tilingKey==10) ++bytePathCases;
    uint32_t eb = ElemBytes(dtype);
    uint64_t elems = static_cast<uint64_t>(lay.elements);
    uint64_t totalBytes = elems * eb;
    std::vector<uint8_t> xRaw(totalBytes + 2048, 0), yRaw(totalBytes + 2048, 0xA5);
    uint8_t* xPtr = reinterpret_cast<uint8_t*>(((reinterpret_cast<uintptr_t>(xRaw.data()) + 511ULL) & ~511ULL) + (dayInputBias<0 ? yAlignBias : size_t(dayInputBias)));
    uint8_t* yPtr = reinterpret_cast<uint8_t*>(((reinterpret_cast<uintptr_t>(yRaw.data()) + 511ULL) & ~511ULL) + yAlignBias);
    std::mt19937 rng(77 + totalBytes);
    for (size_t i = 0; i < totalBytes; ++i) xPtr[i] = static_cast<uint8_t>((rng() + i) & 0xff);

    if(byteRamp) for(size_t i=0;i<totalBytes;++i) xPtr[i]=static_cast<uint8_t>(i);
    // Reference transpose
    std::vector<uint8_t> ref(totalBytes, 0);
    if (totalBytes > 0) {
        size_t R = lay.permInput.dims.size();
        std::vector<uint64_t> srcStr(R, eb);
        for (int i = static_cast<int>(R) - 2; i >= 0; --i) srcStr[i] = srcStr[i + 1] * lay.permInput.dims[i + 1];
        std::vector<int64_t> permOutDims(R);
        for (size_t i = 0; i < R; ++i) permOutDims[i] = lay.permInput.dims[lay.axes[i]];
        std::vector<uint64_t> dstStr(R, eb);
        for (int i = static_cast<int>(R) - 2; i >= 0; --i) dstStr[i] = dstStr[i + 1] * permOutDims[i + 1];
        for (uint64_t idx = 0; idx < elems; ++idx) {
            uint64_t rem = idx, dOff = 0, sOff = 0;
            for (int d = static_cast<int>(R) - 1; d >= 0; --d) {
                uint64_t coord = rem % permOutDims[d];
                rem /= permOutDims[d];
                dOff += coord * dstStr[d];
                sOff += coord * srcStr[lay.axes[d]];
            }
            std::memcpy(ref.data() + dOff, xPtr + sOff, eb);
        }
    }

    AscendC::g_checkedOutput=yPtr;AscendC::g_checkedOutputBytes=totalBytes;
    AscendC::g_outputOwners.assign((totalBytes+(reinterpret_cast<uintptr_t>(yPtr)&511)+511)/512,-1);
    const std::vector<uint8_t> originalInput=xRaw;
    AscendC::SimStats totalStats{};
    auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < iters; ++it) {
        for (uint32_t b = 0; b < ctx.blockDim; ++b) {
            AscendC::g_blockIdx = b;
            AscendC::g_stats = {};
            AscendC::g_curUbBytes = 0; AscendC::g_pipeConstructions=0;
            if (ctx.tilingKey == 0) confusion_transpose_d<0>(xPtr, yPtr, nullptr, ctx.raw.buf.data());
            else if (ctx.tilingKey == 1) confusion_transpose_d<1>(xPtr, yPtr, nullptr, ctx.raw.buf.data());
            else if (ctx.tilingKey == 2) confusion_transpose_d<2>(xPtr, yPtr, nullptr, ctx.raw.buf.data());
            else if(ctx.tilingKey==3) confusion_transpose_d<3>(xPtr,yPtr,nullptr,ctx.raw.buf.data());
            else if(ctx.tilingKey==4) confusion_transpose_d<4>(xPtr,yPtr,nullptr,ctx.raw.buf.data());
            else if(ctx.tilingKey==5) confusion_transpose_d<5>(xPtr,yPtr,nullptr,ctx.raw.buf.data());
            else if(ctx.tilingKey==6) confusion_transpose_d<6>(xPtr,yPtr,nullptr,ctx.raw.buf.data());
            else if(ctx.tilingKey==7) confusion_transpose_d<7>(xPtr,yPtr,nullptr,ctx.raw.buf.data());
            else if(ctx.tilingKey==8) confusion_transpose_d<8>(xPtr,yPtr,nullptr,ctx.raw.buf.data());
            else if(ctx.tilingKey==9) confusion_transpose_d<9>(xPtr,yPtr,nullptr,ctx.raw.buf.data());
            else if(ctx.tilingKey==10) confusion_transpose_d<10>(xPtr,yPtr,nullptr,ctx.raw.buf.data());
            else if(ctx.tilingKey==11) confusion_transpose_d<11>(xPtr,yPtr,nullptr,ctx.raw.buf.data());
            #ifdef CTD_MERGED_ROWS
            else if(ctx.tilingKey==13) confusion_transpose_d<13>(xPtr,yPtr,nullptr,ctx.raw.buf.data());
            #endif
            #ifdef CTD_PADDED
            else if(ctx.tilingKey==CTD_PADDED) confusion_transpose_d<CTD_PADDED>(xPtr,yPtr,nullptr,ctx.raw.buf.data());
            #endif
            #ifdef CTD_BATCH_LARGE
            else if(ctx.tilingKey==CTD_BATCH_LARGE) confusion_transpose_d<CTD_BATCH_LARGE>(xPtr,yPtr,nullptr,ctx.raw.buf.data());
            #endif
            #ifdef CTD_RECT
            else if(ctx.tilingKey==12) confusion_transpose_d<12>(xPtr,yPtr,nullptr,ctx.raw.buf.data());
            else if(ctx.tilingKey==13) confusion_transpose_d<13>(xPtr,yPtr,nullptr,ctx.raw.buf.data());
#endif
            #ifdef CTD_TINY
            else if(ctx.tilingKey==CTD_TINY) confusion_transpose_d<CTD_TINY>(xPtr,yPtr,nullptr,ctx.raw.buf.data());
#endif
            #ifdef CTD_RAW
            else if(ctx.tilingKey==CTD_RAW) confusion_transpose_d<CTD_RAW>(xPtr,yPtr,nullptr,ctx.raw.buf.data());
#endif
            else throw std::runtime_error("unregistered tiling key");
            assert(AscendC::g_pipeConstructions <= 1);
            if (it == 0) {
                const auto& snap=AscendC::g_stats;
                totalStats.dayRead+=snap.dayRead; totalStats.dayWrite+=snap.dayWrite;
                totalStats.dayShortRead+=snap.dayShortRead;totalStats.dayShortWrite+=snap.dayShortWrite;
                totalStats.dayActive+=(snap.dayWrite!=0);
                totalStats.dayMax=std::max(totalStats.dayMax,snap.dayRead+snap.dayWrite);
                totalStats.dmaReadCalls += AscendC::g_stats.dmaReadCalls;
                totalStats.dmaReadBytes += AscendC::g_stats.dmaReadBytes;
                totalStats.dmaWriteCalls += AscendC::g_stats.dmaWriteCalls;
                totalStats.dmaWriteBytes += AscendC::g_stats.dmaWriteBytes;
                totalStats.vecOps += AscendC::g_stats.vecOps;
                totalStats.trans5hdOps += AscendC::g_stats.trans5hdOps;
                totalStats.gatherOps += AscendC::g_stats.gatherOps;
                totalStats.svBarrierOps += AscendC::g_stats.svBarrierOps;
                if (AscendC::g_stats.queueDepthObserved > totalStats.queueDepthObserved)
                    totalStats.queueDepthObserved = AscendC::g_stats.queueDepthObserved;
                if (AscendC::g_stats.peakUbBytes > totalStats.peakUbBytes)
                    totalStats.peakUbBytes = AscendC::g_stats.peakUbBytes;
            }
        }
    }
    auto t1 = std::chrono::steady_clock::now();
    assert(xRaw==originalInput);
    for(uint8_t*p=yRaw.data();p<yPtr;++p)assert(*p==0xa5);
    for(uint8_t*p=yPtr+totalBytes;p<yRaw.data()+yRaw.size();++p)assert(*p==0xa5);
    if(ctx.tilingKey==CTD_BATCH)assert(totalStats.peakUbBytes<=184*1024);
    if(ctx.platform.ubBytes==196608)assert(totalStats.peakUbBytes<=188*1024);
    AscendC::g_maxPeakUb=std::max(AscendC::g_maxPeakUb,totalStats.peakUbBytes);
    assert(totalStats.peakUbBytes <= ctx.platform.ubBytes);
    if (totalBytes > 0 && std::memcmp(yPtr, ref.data(), totalBytes) != 0) {
        std::cerr << "2323 MISMATCH! key=" << ctx.tilingKey << " totalBytes=" << totalBytes << "\n";
        return false;
    }
    double cores = static_cast<double>(ctx.blockDim);
    double rUs = (totalStats.dmaReadBytes / cores) / 400.0e3 + (totalStats.dmaReadCalls / cores) * 0.045;
    double wUs = (totalStats.dmaWriteBytes / cores) / 400.0e3 + (totalStats.dmaWriteCalls / cores) * 0.045;
    double vUs = (totalStats.vecOps / cores) * 0.02 + (totalStats.gatherOps / cores) * 0.04 + (totalStats.svBarrierOps / cores) * 0.12;
    double pipeUs = (totalStats.queueDepthObserved >= 2 && totalStats.dmaReadCalls / cores > 2.0)
                        ? std::max({rUs, vUs, wUs}) * 1.12
                        : (rUs + vUs + wUs);
    double launchUs = 2.40 + (cores > 1 ? 0.55 + 0.025 * cores : 0.0);
    if (hostUs) *hostUs = std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;
    if (simUs) *simUs = launchUs + pipeUs;
    if (outStats) *outStats = totalStats;
    if (outBlocks) *outBlocks = ctx.blockDim;
    if (outKey) *outKey = ctx.tilingKey;
    return true;
}


#ifdef NEXT_ARM
static void CheckOffsets(){
    using namespace NsConfusionTransposeD;
    uint32_t checked=0;std::mt19937 rng(762323);
    for(uint32_t rank=2;rank<=4;++rank){
        CTDCompact p{};p.axisCount=rank;p.runBytes=4;p.blockCount=48;p.tileBytes=32768;p.slots=4;
        uint32_t dims[4]={1023,1024,1024,1};uint64_t count=1;
        for(uint32_t i=0;i<rank;++i){p.extent[i]=dims[i];count*=dims[i];}
        p.totalBytes=uint32_t(count*4);
        std::vector<uint32_t>axes(rank);std::iota(axes.begin(),axes.end(),0);
        do{
            uint64_t stride=4;
            for(int j=int(rank)-1;j>=0;--j){p.srcStride[axes[j]]=uint32_t(stride);stride*=p.extent[axes[j]];}
            for(uint32_t sample=0;sample<256;++sample){
                uint32_t linear=uint32_t(uint64_t(rng())%count),rem=linear;uint64_t expected=0;
                for(int j=int(rank)-1;j>=0;--j){expected+=uint64_t(rem%p.extent[j])*p.srcStride[j];rem/=p.extent[j];}
                assert(GridSourceOffset(p,linear)==expected);assert(expected+4<=p.totalBytes);++checked;
            }
        }while(std::next_permutation(axes.begin(),axes.end()));
    }
    ConfusionTransposeDTilingData large{};large.axisCount=2;large.totalBytes=uint64_t(UINT32_MAX)+1;
    Grid g{};assert(!SelectGrid(large,nullptr,g));++checked;
    CTDSmall small{};small.run=4;small.groups=65535;small.lines=5;small.tile=UINT32_MAX;
    assert(SmallTileRows(small,13,65)==0);++checked;
    std::cout<<"OFFSET_CHECKS="<<checked<<"\n";
}
#endif
int main() {
    std::cout.setf(std::ios::unitbuf);
#ifdef NEXT_ARM
    CheckOffsets();
#endif
    int passed = 0;
    for (auto dt : {ge::DT_UINT8, ge::DT_FLOAT16, ge::DT_BF16, ge::DT_FLOAT, ge::DT_INT64}) {
        // CTD_SMALL & SmallWordTile expansions (<=64 x <=256)
        assert(RunCTDCase({16, 16}, {1, 0}, {16, 16}, true, dt, 0, nullptr, nullptr, nullptr, nullptr, nullptr)); ++passed;
        assert(RunCTDCase({13, 29}, {1, 0}, {13, 29}, true, dt, 0, nullptr, nullptr, nullptr, nullptr, nullptr)); ++passed;
        assert(RunCTDCase({20, 64}, {1, 0}, {20, 64}, true, dt, 0, nullptr, nullptr, nullptr, nullptr, nullptr)); ++passed;
        assert(RunCTDCase({32, 64}, {1, 0}, {32, 64}, true, dt, 0, nullptr, nullptr, nullptr, nullptr, nullptr)); ++passed;
        assert(RunCTDCase({16, 128}, {1, 0}, {16, 128}, true, dt, 0, nullptr, nullptr, nullptr, nullptr, nullptr)); ++passed;
        assert(RunCTDCase({64, 16}, {1, 0}, {64, 16}, true, dt, 0, nullptr, nullptr, nullptr, nullptr, nullptr)); ++passed;
        assert(RunCTDCase({4, 8, 12}, {0, 2, 1}, {4, 8, 12}, true, dt, 0, nullptr, nullptr, nullptr, nullptr, nullptr)); ++passed;

        // GridTranspose / RectRange / Band (WordTile + ByteGrid + LUT)
        assert(RunCTDCase({64, 128}, {1, 0}, {64, 128}, true, dt, 0, nullptr, nullptr, nullptr, nullptr, nullptr)); ++passed;
        assert(RunCTDCase({256, 256}, {1, 0}, {256, 256}, true, dt, 0, nullptr, nullptr, nullptr, nullptr, nullptr)); ++passed;
        assert(RunCTDCase({130, 70}, {1, 0}, {130, 70}, true, dt, 0, nullptr, nullptr, nullptr, nullptr, nullptr)); ++passed;
        assert(RunCTDCase({8, 16, 64, 64}, {0, 2, 1, 3}, {8, 64, 16, 64}, true, dt, 0, nullptr, nullptr, nullptr, nullptr, nullptr)); ++passed;
        assert(RunCTDCase({4, 3, 17, 19}, {2, 0, 3, 1}, {4, 3, 17, 19}, false, dt, 0, nullptr, nullptr, nullptr, nullptr, nullptr)); ++passed;
        // 5D -> CTD_STRIDED/CTD_SPANS fallback (axisCount > 4)
        assert(RunCTDCase({3, 4, 5, 6, 7}, {4, 2, 0, 3, 1}, {3, 4, 5, 6, 7}, true, dt, 0, nullptr, nullptr, nullptr, nullptr, nullptr)); ++passed;
        // RectRange Band with unaligned 512B y base forcing single/fallback vs RectRange
        assert(RunCTDCase({200, 100}, {1, 0}, {200, 100}, true, dt, 64, nullptr, nullptr, nullptr, nullptr, nullptr)); ++passed;
    }
    // Zero-size & identity
    assert(RunCTDCase({0, 16}, {1, 0}, {0, 16}, true, ge::DT_FLOAT, 0, nullptr, nullptr, nullptr, nullptr, nullptr)); ++passed;
    assert(RunCTDCase({32, 64}, {0, 1}, {32, 64}, true, ge::DT_FLOAT, 0, nullptr, nullptr, nullptr, nullptr, nullptr)); ++passed;

    // 2KB..16KB regular matrices rejected by SmallPlan + multi-core 512B unaligned + reduced UB + run=6/12/20/32
    assert(RunCTDCase({32, 32}, {1, 0}, {32, 32}, true, ge::DT_FLOAT, 0, nullptr, nullptr, nullptr, nullptr, nullptr)); ++passed;
    assert(RunCTDCase({64, 32}, {1, 0}, {64, 32}, true, ge::DT_FLOAT, 0, nullptr, nullptr, nullptr, nullptr, nullptr)); ++passed;
    assert(RunCTDCase({64, 64}, {1, 0}, {64, 64}, true, ge::DT_FLOAT16, 0, nullptr, nullptr, nullptr, nullptr, nullptr)); ++passed;
    assert(RunCTDCase({64, 64}, {1, 0}, {64, 64}, true, ge::DT_FLOAT, 128, nullptr, nullptr, nullptr, nullptr, nullptr)); ++passed;
    assert(RunCTDCase({64, 64}, {1, 0}, {64, 64}, true, ge::DT_FLOAT, 0, nullptr, nullptr, nullptr, nullptr, nullptr, 1, 32768)); ++passed;
    assert(RunCTDCase({16, 32, 3}, {0, 2, 1}, {16, 32, 3}, true, ge::DT_FLOAT16, 0, nullptr, nullptr, nullptr, nullptr, nullptr)); ++passed;
    assert(RunCTDCase({16, 32, 3}, {0, 2, 1}, {16, 32, 3}, true, ge::DT_FLOAT, 0, nullptr, nullptr, nullptr, nullptr, nullptr)); ++passed;
    assert(RunCTDCase({16, 32, 5}, {0, 2, 1}, {16, 32, 5}, true, ge::DT_FLOAT, 0, nullptr, nullptr, nullptr, nullptr, nullptr)); ++passed;

#ifndef USE_BASELINE
    // 2,000-case randomized stress fuzzer across 0D..6D, odd/prime dims, reduced UB, alignment biases
    {
        std::mt19937 frng(23232026);
        const ge::DataType dts[] = {ge::DT_UINT8, ge::DT_FLOAT16, ge::DT_BF16, ge::DT_FLOAT, ge::DT_INT64};
        const int64_t choices[] = {1, 2, 3, 4, 5, 7, 8, 9, 12, 15, 16, 17, 24, 31, 32, 33, 48, 64};
        const size_t biases[] = {0, 32, 64, 128};
        for (int c = 0; c < 2000; ++c) {
            int rank = static_cast<int>(frng() % 6) + 1;
            if (c < 10) rank = 0;
            std::vector<int64_t> dims(rank);
            uint64_t elems = 1;
            for (int i = 0; i < rank; ++i) {
                int64_t d = (rank >= 4) ? choices[frng() % 10] : choices[frng() % 18];
                if (elems * d > 131072ULL) d = 2;
                dims[i] = d;
                elems *= static_cast<uint64_t>(d);
            }
            if (c % 200 == 1 && rank > 0) dims[frng() % rank] = 0;
            std::vector<int64_t> perm(rank);
            std::iota(perm.begin(), perm.end(), 0);
            std::shuffle(perm.begin(), perm.end(), frng);
            if (rank > 0 && (frng() % 4 == 0)) perm[frng() % rank] -= rank; // negative axis
            bool tf = (frng() % 2) == 0;
            std::vector<int64_t> sh;
            if (rank > 0) {
                for (int i = 0; i < rank; ++i) {
                    int64_t ax = perm[i] < 0 ? perm[i] + rank : perm[i];
                    sh.push_back(tf ? dims[ax] : dims[i]);
                }
            }
            ge::DataType dt = dts[frng() % 5];
            size_t bias = biases[frng() % 4];
            uint64_t ubCap = (frng() % 8 == 0) ? 32768ULL : 196608ULL;
            assert(RunCTDCase(dims, perm, sh, tf, dt, bias, nullptr, nullptr, nullptr, nullptr, nullptr, 1, ubCap));
            ++passed;
        }
    }
#endif


    const ge::DataType allTypes[]={ge::DT_UINT8,ge::DT_FLOAT16,ge::DT_BF16,ge::DT_FLOAT,ge::DT_INT64};
    for(auto dt:allTypes){
        uint32_t eb=ElemBytes(dt);
        for(int64_t h:{7,13,17,20,31,32,33,48,63,64,65,127,128})
          for(int64_t w:{7,8,15,16,17,20,31,32,33,48,63,64,65,127,128}){
            if(h*w*eb<2048||h*w*eb>16384)continue;
            for(size_t bias:{size_t(0),size_t(eb),size_t(32-eb),size_t(64-eb),size_t(128-eb),size_t(512-eb)}){
                assert(RunCTDCase({h,w},{1,0},{w,h},true,dt,bias,nullptr,nullptr,nullptr,nullptr,nullptr));++passed;
            }
          }
    }
    for(std::vector<int64_t>d:{std::vector<int64_t>{17,65},{3,17,19},{3,4,5,17},{2,3,4,5,7}}){
        std::vector<int64_t>p(d.size());std::iota(p.begin(),p.end(),0);
        do{
            for(auto dt:allTypes)for(bool tf:{false,true}){
                std::vector<int64_t>sh;for(size_t i=0;i<d.size();++i)sh.push_back(tf?d[p[i]]:d[i]);
                for(size_t bias:{size_t(0),size_t(ElemBytes(dt)),size_t(512-ElemBytes(dt))}){
                    assert(RunCTDCase(d,p,sh,tf,dt,bias,nullptr,nullptr,nullptr,nullptr,nullptr));++passed;
                }
            }
        }while(std::next_permutation(p.begin(),p.end()));
    }
    for(auto dt:allTypes)for(int64_t batch:{1,7,17,33})for(int64_t h:{5,13,31,33}){
        assert(RunCTDCase({batch,h,65},{0,2,1},{batch,65,h},true,dt,ElemBytes(dt),nullptr,nullptr,nullptr,nullptr,nullptr,1,32768));++passed;
    }


    for(auto dt : {ge::DT_UINT8,ge::DT_FLOAT16,ge::DT_BF16,ge::DT_FLOAT,ge::DT_INT64}){
        for(int64_t c:{3,6,12,24,48,80,96,100}){
            assert(RunCTDCase({2,7,11,c},{0,2,1,3},{2,11,7,c},true,dt,0,nullptr,nullptr,nullptr,nullptr,nullptr));++passed;
            assert(RunCTDCase({2,7,11,c},{0,3,1,2},{2,c,7,11},true,dt,ElemBytes(dt),nullptr,nullptr,nullptr,nullptr,nullptr));++passed;
        }
    }


    for(auto dt : {ge::DT_UINT8,ge::DT_FLOAT16,ge::DT_BF16,ge::DT_FLOAT,ge::DT_INT64})
      for(int64_t w : {490,491,492,706,707,708,819,820})
        for(uint64_t ub : {32768ULL,196608ULL})
          for(size_t bias : {size_t(0),size_t(512-ElemBytes(dt))}){
              int64_t h=w>=819?5:4;
              assert(RunCTDCase({h,w},{1,0},{w,h},true,dt,bias,nullptr,nullptr,nullptr,nullptr,nullptr,1,ub));++passed;
          }
    for(int64_t w : {629,630})for(uint64_t ub : {32768ULL,196608ULL})for(size_t bias : {size_t(0),size_t(511)}){
        assert(RunCTDCase({3,w,6},{1,0,2},{w,3,6},true,ge::DT_UINT8,bias,nullptr,nullptr,nullptr,nullptr,nullptr,1,ub));++passed;
    }

    for(auto dt:{ge::DT_UINT8,ge::DT_FLOAT16,ge::DT_BF16,ge::DT_FLOAT,ge::DT_INT64}) {
      for(int rank=6;rank<=13;++rank) {
        std::vector<int64_t> dims(rank,2),rev(rank),rot(rank),evenodd;
        for(int i=0;i<rank;++i){rev[i]=rank-1-i;rot[i]=(i+1)%rank;}
        for(int i=0;i<rank;i+=2)evenodd.push_back(i);
        for(int i=1;i<rank;i+=2)evenodd.push_back(i);
        for(auto perm:{rev,rot,evenodd})for(size_t bias:{size_t(0),size_t(ElemBytes(dt)),size_t(512-ElemBytes(dt))})for(uint64_t ub:{uint64_t(32768),uint64_t(196608)}) {
          assert(RunCTDCase(dims,perm,dims,true,dt,bias,nullptr,nullptr,nullptr,nullptr,nullptr,1,ub));++passed;
        }
      }
      for(auto hw:{std::pair<int64_t,int64_t>{2,2048},{3,1365},{5,819},{2,4096},{5,820}})for(size_t bias:{size_t(0),size_t(512-ElemBytes(dt))})for(uint64_t ub:{uint64_t(32768),uint64_t(196608)}) {
        assert(RunCTDCase({hw.first,hw.second},{1,0},{hw.second,hw.first},true,dt,bias,nullptr,nullptr,nullptr,nullptr,nullptr,1,ub));++passed;
      }
      for(int64_t f:{17,34,68,257,1025,2050})for(size_t bias:{size_t(0),size_t(ElemBytes(dt)),size_t(512-ElemBytes(dt))})for(uint64_t ub:{uint64_t(32768),uint64_t(196608)}) {
        assert(RunCTDCase({2,2,f},{1,0,2},{2,2,f},true,dt,bias,nullptr,nullptr,nullptr,nullptr,nullptr,1,ub));++passed;
      }
      for(auto dims:{std::vector<int64_t>{7,20,64},{4,17,6,32},{2,127,8,16},{3,5,7,96}})for(size_t bias:{size_t(0),size_t(32),size_t(ElemBytes(dt)),size_t(512-ElemBytes(dt))})for(uint64_t ub:{uint64_t(32768),uint64_t(196608)}) {
        std::vector<int64_t> perm=dims.size()==3?std::vector<int64_t>{0,2,1}:std::vector<int64_t>{0,2,1,3};std::vector<int64_t> out;for(auto d:perm)out.push_back(dims[d]);
        assert(RunCTDCase(dims,perm,out,true,dt,bias,nullptr,nullptr,nullptr,nullptr,nullptr,1,ub));++passed;
      }
    }
    // Exact quotient check at every index and representative non-power-of-two divisors.
    for(int d:{1,2,3,5,7,11,127,255,257,511,1023,1025,2049,4095,4100,8191,16383,32767,65535,65536})for(int i=0;i<65536;++i) {
      float inv=1.0f/float(d);float q=(float(i)+0.5f)*inv;assert(int(std::floor(q))==i/d);
    }
    for(auto dt:{ge::DT_UINT8,ge::DT_FLOAT16,ge::DT_BF16,ge::DT_FLOAT,ge::DT_INT64}) {
      std::vector<int64_t> dims(25,1),perm(25),out;
      for(int i:{0,3,6,9,12,15,18,24})dims[i]=2;
      for(int i=0;i<25;++i)perm[i]=24-i;
      for(auto a:perm)out.push_back(dims[a]);
      for(size_t bias:{size_t(0),size_t(ElemBytes(dt)),size_t(512-ElemBytes(dt))})for(uint64_t ub:{uint64_t(32768),uint64_t(196608)}) {
        assert(RunCTDCase(dims,perm,out,true,dt,bias,nullptr,nullptr,nullptr,nullptr,nullptr,1,ub));++passed;
      }
    }
    for(auto dt:{ge::DT_UINT8,ge::DT_FLOAT16,ge::DT_BF16,ge::DT_FLOAT,ge::DT_INT64})for(int rank=5;rank<=8;++rank){
      std::vector<int64_t> dims(rank,3),rev(rank),rot(rank),evenodd;
      for(int i=0;i<rank;++i){rev[i]=rank-1-i;rot[i]=(i+1)%rank;}
      for(int i=0;i<rank;i+=2)evenodd.push_back(i);for(int i=1;i<rank;i+=2)evenodd.push_back(i);
      for(auto perm:{rev,rot,evenodd})for(size_t bias:{size_t(0),size_t(ElemBytes(dt)),size_t(512-ElemBytes(dt))})for(uint64_t ub:{uint64_t(32768),uint64_t(196608)}){
        assert(RunCTDCase(dims,perm,dims,true,dt,bias,nullptr,nullptr,nullptr,nullptr,nullptr,1,ub));++passed;
      }
    }
    for(auto dt:{ge::DT_UINT8,ge::DT_FLOAT16,ge::DT_BF16,ge::DT_FLOAT,ge::DT_INT64})for(int64_t cols:{512,2048,4096})
      for(size_t bias:{size_t(0),size_t(32),size_t(ElemBytes(dt)),size_t(512-ElemBytes(dt))})for(uint64_t ub:{uint64_t(32768),uint64_t(196608)}){
        assert(RunCTDCase({20,cols},{1,0},{cols,20},true,dt,bias,nullptr,nullptr,nullptr,nullptr,nullptr,1,ub));++passed;
      }
    const int oldPassed = passed;
    byteRamp=true;
    for(auto dt:{ge::DT_UINT8,ge::DT_INT8}) {
      for(int64_t h:{3,5,7,13,17,31,33,65})for(int64_t w:{17,31,63,65,127,129})
        for(size_t bias:{size_t(0),size_t(1),size_t(32),size_t(511)})for(uint64_t ub:{uint64_t(32768),uint64_t(196608)}) {
          assert(RunCTDCase({h,w},{1,0},{w,h},true,dt,bias,nullptr,nullptr,nullptr,nullptr,nullptr,1,ub));++passed;
        }
      for(int64_t run:{1,3,5,7,9,15,17,31})for(int64_t h:{3,7,13,17})for(int64_t w:{5,11,17})
        for(size_t bias:{size_t(0),size_t(1),size_t(32),size_t(511)})for(uint64_t ub:{uint64_t(32768),uint64_t(196608)}) {
          assert(RunCTDCase({h,w,run},{1,0,2},{w,h,run},true,dt,bias,nullptr,nullptr,nullptr,nullptr,nullptr,1,ub));++passed;
        }
      for(int64_t n:{127,128,129,255,256,257,511,512,513,8191,8192,8193,16383,16384,16385})
        for(size_t bias:{size_t(0),size_t(511)}) {
          assert(RunCTDCase({3,n,1},{1,0,2},{n,3,1},true,dt,bias,nullptr,nullptr,nullptr,nullptr,nullptr));++passed;
        }
      for(int64_t run:{1,3,5,7})for(auto dims:{std::vector<int64_t>{2,3,5,7,run},std::vector<int64_t>{3,5,7,11,run}}) {
        std::vector<int64_t> perm{3,1,0,2,4}, out; for(auto d:perm)out.push_back(dims[d]);
        for(size_t bias:{size_t(0),size_t(511)})for(uint64_t ub:{uint64_t(32768),uint64_t(196608)}){
          assert(RunCTDCase(dims,perm,out,true,dt,bias,nullptr,nullptr,nullptr,nullptr,nullptr,1,ub));++passed;
        }
      }
    }
    byteRamp=false;
    std::cout<<"BYTE_EXTRA_CASES="<<(passed-oldPassed)<<" BYTE_KEY_CASES="<<bytePathCases<<"\n";
    const int previousCases=passed;
    for(auto dt:{ge::DT_UINT8,ge::DT_INT8,ge::DT_FLOAT16,ge::DT_BF16,ge::DT_FLOAT,
                 ge::DT_INT16,ge::DT_UINT16,ge::DT_INT32,ge::DT_UINT32,ge::DT_INT64,ge::DT_UINT64}) {
      for(int64_t c:{9,10,14,18,20,22,26,28,30,40,48,56,80,100,112,126,127,129})
        for(size_t bias:{size_t(0),size_t(ElemBytes(dt)),size_t(512-ElemBytes(dt))})for(uint64_t ub:{uint64_t(32768),uint64_t(196608)}) {
          assert(RunCTDCase({2,7,11,c},{0,2,1,3},{2,11,7,c},true,dt,bias,nullptr,nullptr,nullptr,nullptr,nullptr,1,ub));++passed;
        }
      for(int64_t n:{15,16,17,31,32,33,63,64,65,127,128,129})for(bool tf:{false,true})
        for(size_t bias:{size_t(0),size_t(512-ElemBytes(dt))})for(uint64_t ub:{uint64_t(32768),uint64_t(196608)}) {
          assert(RunCTDCase({4,n},{1,0},{n,4},tf,dt,bias,nullptr,nullptr,nullptr,nullptr,nullptr,1,ub));++passed;
        }
    }
    std::cout<<"ROW_EXTRA_CASES="<<(passed-previousCases)<<"\n";
    const int beforeBatch=passed;
    for(auto dt:{ge::DT_UINT8,ge::DT_FLOAT16,ge::DT_BF16,ge::DT_FLOAT,ge::DT_INT64})
      for(int64_t b:{2,3,7,16,49})for(int64_t r:{16,20,24,31})for(int64_t c:{32,64,128})
        for(size_t bias:{size_t(0),size_t(ElemBytes(dt)),size_t(32),size_t(512-ElemBytes(dt))})
          for(uint64_t ub:{uint64_t(32768),uint64_t(196608)}) {
            assert(RunCTDCase({b,r,c},{0,2,1},{b,c,r},true,dt,bias,nullptr,nullptr,nullptr,nullptr,nullptr,1,ub));++passed;
          }
    std::cout<<"BATCH_EXTRA_CASES="<<(passed-beforeBatch)<<"\n";
    struct B { const char* name; std::vector<int64_t> in, perm, sh; bool tf; ge::DataType dt; int it; };
    std::vector<B> specs = {
        {"public3_fp32", {3,4,5},{0,2,1},{3,5,4},true,ge::DT_FLOAT,300},
        {"public4_fp32", {3,4,5},{0,2,1},{3,5,4},false,ge::DT_FLOAT,300},
        {"public1_fp32", {2,3,4,5},{0,2,1,3},{2,4,3,5},true,ge::DT_FLOAT,300},
        {"nhwc_c3_fp32", {2,7,11,3},{0,2,1,3},{2,11,7,3},true,ge::DT_FLOAT,100},
        {"nhwc_c12_fp32", {2,7,11,12},{0,3,1,2},{2,12,7,11},true,ge::DT_FLOAT,100},
        {"nhwc_c24_fp32", {2,7,11,24},{0,2,1,3},{2,11,7,24},true,ge::DT_FLOAT,100},
        {"transformer_h6_d8_fp32", {2,17,6,8},{0,2,1,3},{2,6,17,8},true,ge::DT_FLOAT,100},
        {"5d_i64_bias64", {2,3,4,5,7},{4,2,0,3,1},{7,4,2,5,3},true,ge::DT_INT64,100},
        {"mat_32x32_fp32_4KB", {32, 32}, {1, 0}, {32, 32}, true, ge::DT_FLOAT, 200},
        {"mat_64x64_fp16_8KB", {64, 64}, {1, 0}, {64, 64}, true, ge::DT_FLOAT16, 200},
        {"small_32x64_fp16", {32, 64}, {1, 0}, {32, 64}, true, ge::DT_FLOAT16, 200},
        {"small_20x64_fp32", {20, 64}, {1, 0}, {20, 64}, true, ge::DT_FLOAT, 200},
        {"rect_200x100_fp32_bias64", {200, 100}, {1, 0}, {200, 100}, true, ge::DT_FLOAT, 80},
        {"grid_256x256_fp16", {256, 256}, {1, 0}, {256, 256}, true, ge::DT_FLOAT16, 80},
        {"grid_256x512_fp16", {256, 512}, {1, 0}, {256, 512}, true, ge::DT_FLOAT16, 40},
        {"grid_128x256_fp32", {128, 256}, {1, 0}, {128, 256}, true, ge::DT_FLOAT, 40},
        {"grid_4d_8x16x64x64_fp16", {8, 16, 64, 64}, {0, 2, 1, 3}, {8, 64, 16, 64}, true, ge::DT_FLOAT16, 30},
        {"grid_512x512_fp32", {512, 512}, {1, 0}, {512, 512}, true, ge::DT_FLOAT, 20},
    };
    std::cout << "PASSED_CASES=" << passed << "\n";
    for (auto& s : specs) {
        double hu = 0, su = 0; AscendC::SimStats st{}; uint32_t blk = 0; uint64_t key = 0;
        assert(RunCTDCase(s.in, s.perm, s.sh, s.tf, s.dt, std::string(s.name).find("bias64") != std::string::npos ? 64 : 0,
                          &hu, &su, &st, &blk, &key, s.it));
        std::cout << "BENCH|" << s.name
                  << "|host_us=" << std::fixed << std::setprecision(2) << hu
                  << "|sim910b_us=" << su
                  << "|blocks=" << blk << "|key=" << key
                  << "|dmaR=" << st.dmaReadCalls << "|dmaW=" << st.dmaWriteCalls
                  << "|5hd=" << st.trans5hdOps << "|gather=" << st.gatherOps
                  << "|sv=" << st.svBarrierOps << "|qDepth=" << st.queueDepthObserved
                  << "|ubKB=" << (st.peakUbBytes / 1024.0) << "\n";
    }
    std::cout<<"MAX_UB="<<AscendC::g_maxPeakUb<<" MAX_DMA_BLOCKS="<<AscendC::g_maxDmaBlocks<<"\n";
    std::cout<<"KEY_CASES";for(uint32_t k=0;k<16;k++)if(keyCases[k])std::cout<<" "<<k<<":"<<keyCases[k];std::cout<<"\n";
    return 0;
}
