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


 std::cout<<ctx.tilingKey<<","<<ctx.blockDim<<",";bool shift=false;
 if(ctx.tilingKey==6){CTDGrid g;memcpy(&g,ctx.raw.buf.data(),sizeof g);
 // SHIFT
 }
 std::cout<<shift<<std::endl;return true;}
 int main(){for(int dt:{4,1,27,0})for(int tf:{0,1}){
 std::cout<<"r2w17p0,"<<dt<<","<<tf<<",";RunCTDCase({256,17},{1,0},tf?std::vector<int64_t>{17,256}:std::vector<int64_t>{256,17},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r2w17p1,"<<dt<<","<<tf<<",";RunCTDCase({256,17},{1,0},tf?std::vector<int64_t>{17,256}:std::vector<int64_t>{256,17},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r2w17p2,"<<dt<<","<<tf<<",";RunCTDCase({256,17},{1,0},tf?std::vector<int64_t>{17,256}:std::vector<int64_t>{256,17},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r2w63p0,"<<dt<<","<<tf<<",";RunCTDCase({256,63},{1,0},tf?std::vector<int64_t>{63,256}:std::vector<int64_t>{256,63},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r2w63p1,"<<dt<<","<<tf<<",";RunCTDCase({256,63},{1,0},tf?std::vector<int64_t>{63,256}:std::vector<int64_t>{256,63},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r2w63p2,"<<dt<<","<<tf<<",";RunCTDCase({256,63},{1,0},tf?std::vector<int64_t>{63,256}:std::vector<int64_t>{256,63},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r2w64p0,"<<dt<<","<<tf<<",";RunCTDCase({256,64},{1,0},tf?std::vector<int64_t>{64,256}:std::vector<int64_t>{256,64},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r2w64p1,"<<dt<<","<<tf<<",";RunCTDCase({256,64},{1,0},tf?std::vector<int64_t>{64,256}:std::vector<int64_t>{256,64},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r2w64p2,"<<dt<<","<<tf<<",";RunCTDCase({256,64},{1,0},tf?std::vector<int64_t>{64,256}:std::vector<int64_t>{256,64},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r2w96p0,"<<dt<<","<<tf<<",";RunCTDCase({256,96},{1,0},tf?std::vector<int64_t>{96,256}:std::vector<int64_t>{256,96},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r2w96p1,"<<dt<<","<<tf<<",";RunCTDCase({256,96},{1,0},tf?std::vector<int64_t>{96,256}:std::vector<int64_t>{256,96},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r2w96p2,"<<dt<<","<<tf<<",";RunCTDCase({256,96},{1,0},tf?std::vector<int64_t>{96,256}:std::vector<int64_t>{256,96},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r2w127p0,"<<dt<<","<<tf<<",";RunCTDCase({256,127},{1,0},tf?std::vector<int64_t>{127,256}:std::vector<int64_t>{256,127},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r2w127p1,"<<dt<<","<<tf<<",";RunCTDCase({256,127},{1,0},tf?std::vector<int64_t>{127,256}:std::vector<int64_t>{256,127},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r2w127p2,"<<dt<<","<<tf<<",";RunCTDCase({256,127},{1,0},tf?std::vector<int64_t>{127,256}:std::vector<int64_t>{256,127},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r2w128p0,"<<dt<<","<<tf<<",";RunCTDCase({256,128},{1,0},tf?std::vector<int64_t>{128,256}:std::vector<int64_t>{256,128},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r2w128p1,"<<dt<<","<<tf<<",";RunCTDCase({256,128},{1,0},tf?std::vector<int64_t>{128,256}:std::vector<int64_t>{256,128},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r2w128p2,"<<dt<<","<<tf<<",";RunCTDCase({256,128},{1,0},tf?std::vector<int64_t>{128,256}:std::vector<int64_t>{256,128},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r2w255p0,"<<dt<<","<<tf<<",";RunCTDCase({256,255},{1,0},tf?std::vector<int64_t>{255,256}:std::vector<int64_t>{256,255},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r2w255p1,"<<dt<<","<<tf<<",";RunCTDCase({256,255},{1,0},tf?std::vector<int64_t>{255,256}:std::vector<int64_t>{256,255},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r2w255p2,"<<dt<<","<<tf<<",";RunCTDCase({256,255},{1,0},tf?std::vector<int64_t>{255,256}:std::vector<int64_t>{256,255},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r2w256p0,"<<dt<<","<<tf<<",";RunCTDCase({256,256},{1,0},tf?std::vector<int64_t>{256,256}:std::vector<int64_t>{256,256},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r2w256p1,"<<dt<<","<<tf<<",";RunCTDCase({256,256},{1,0},tf?std::vector<int64_t>{256,256}:std::vector<int64_t>{256,256},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r2w256p2,"<<dt<<","<<tf<<",";RunCTDCase({256,256},{1,0},tf?std::vector<int64_t>{256,256}:std::vector<int64_t>{256,256},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r2w257p0,"<<dt<<","<<tf<<",";RunCTDCase({256,257},{1,0},tf?std::vector<int64_t>{257,256}:std::vector<int64_t>{256,257},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r2w257p1,"<<dt<<","<<tf<<",";RunCTDCase({256,257},{1,0},tf?std::vector<int64_t>{257,256}:std::vector<int64_t>{256,257},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r2w257p2,"<<dt<<","<<tf<<",";RunCTDCase({256,257},{1,0},tf?std::vector<int64_t>{257,256}:std::vector<int64_t>{256,257},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r2w300p0,"<<dt<<","<<tf<<",";RunCTDCase({256,300},{1,0},tf?std::vector<int64_t>{300,256}:std::vector<int64_t>{256,300},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r2w300p1,"<<dt<<","<<tf<<",";RunCTDCase({256,300},{1,0},tf?std::vector<int64_t>{300,256}:std::vector<int64_t>{256,300},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r2w300p2,"<<dt<<","<<tf<<",";RunCTDCase({256,300},{1,0},tf?std::vector<int64_t>{300,256}:std::vector<int64_t>{256,300},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r2w512p0,"<<dt<<","<<tf<<",";RunCTDCase({256,512},{1,0},tf?std::vector<int64_t>{512,256}:std::vector<int64_t>{256,512},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r2w512p1,"<<dt<<","<<tf<<",";RunCTDCase({256,512},{1,0},tf?std::vector<int64_t>{512,256}:std::vector<int64_t>{256,512},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r2w512p2,"<<dt<<","<<tf<<",";RunCTDCase({256,512},{1,0},tf?std::vector<int64_t>{512,256}:std::vector<int64_t>{256,512},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r2w768p0,"<<dt<<","<<tf<<",";RunCTDCase({256,768},{1,0},tf?std::vector<int64_t>{768,256}:std::vector<int64_t>{256,768},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r2w768p1,"<<dt<<","<<tf<<",";RunCTDCase({256,768},{1,0},tf?std::vector<int64_t>{768,256}:std::vector<int64_t>{256,768},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r2w768p2,"<<dt<<","<<tf<<",";RunCTDCase({256,768},{1,0},tf?std::vector<int64_t>{768,256}:std::vector<int64_t>{256,768},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r2w1024p0,"<<dt<<","<<tf<<",";RunCTDCase({256,1024},{1,0},tf?std::vector<int64_t>{1024,256}:std::vector<int64_t>{256,1024},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r2w1024p1,"<<dt<<","<<tf<<",";RunCTDCase({256,1024},{1,0},tf?std::vector<int64_t>{1024,256}:std::vector<int64_t>{256,1024},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r2w1024p2,"<<dt<<","<<tf<<",";RunCTDCase({256,1024},{1,0},tf?std::vector<int64_t>{1024,256}:std::vector<int64_t>{256,1024},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r3w17p0,"<<dt<<","<<tf<<",";RunCTDCase({2,256,17},{0,2,1},tf?std::vector<int64_t>{2,17,256}:std::vector<int64_t>{2,256,17},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r3w17p1,"<<dt<<","<<tf<<",";RunCTDCase({2,256,17},{2,1,0},tf?std::vector<int64_t>{17,256,2}:std::vector<int64_t>{2,256,17},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r3w17p2,"<<dt<<","<<tf<<",";RunCTDCase({2,256,17},{1,2,0},tf?std::vector<int64_t>{256,17,2}:std::vector<int64_t>{2,256,17},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r3w17p3,"<<dt<<","<<tf<<",";RunCTDCase({2,256,17},{0,2,1},tf?std::vector<int64_t>{2,17,256}:std::vector<int64_t>{2,256,17},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r3w63p0,"<<dt<<","<<tf<<",";RunCTDCase({2,256,63},{0,2,1},tf?std::vector<int64_t>{2,63,256}:std::vector<int64_t>{2,256,63},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r3w63p1,"<<dt<<","<<tf<<",";RunCTDCase({2,256,63},{2,1,0},tf?std::vector<int64_t>{63,256,2}:std::vector<int64_t>{2,256,63},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r3w63p2,"<<dt<<","<<tf<<",";RunCTDCase({2,256,63},{1,2,0},tf?std::vector<int64_t>{256,63,2}:std::vector<int64_t>{2,256,63},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r3w63p3,"<<dt<<","<<tf<<",";RunCTDCase({2,256,63},{0,2,1},tf?std::vector<int64_t>{2,63,256}:std::vector<int64_t>{2,256,63},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r3w64p0,"<<dt<<","<<tf<<",";RunCTDCase({2,256,64},{0,2,1},tf?std::vector<int64_t>{2,64,256}:std::vector<int64_t>{2,256,64},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r3w64p1,"<<dt<<","<<tf<<",";RunCTDCase({2,256,64},{2,1,0},tf?std::vector<int64_t>{64,256,2}:std::vector<int64_t>{2,256,64},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r3w64p2,"<<dt<<","<<tf<<",";RunCTDCase({2,256,64},{1,2,0},tf?std::vector<int64_t>{256,64,2}:std::vector<int64_t>{2,256,64},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r3w64p3,"<<dt<<","<<tf<<",";RunCTDCase({2,256,64},{0,2,1},tf?std::vector<int64_t>{2,64,256}:std::vector<int64_t>{2,256,64},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r3w96p0,"<<dt<<","<<tf<<",";RunCTDCase({2,256,96},{0,2,1},tf?std::vector<int64_t>{2,96,256}:std::vector<int64_t>{2,256,96},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r3w96p1,"<<dt<<","<<tf<<",";RunCTDCase({2,256,96},{2,1,0},tf?std::vector<int64_t>{96,256,2}:std::vector<int64_t>{2,256,96},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r3w96p2,"<<dt<<","<<tf<<",";RunCTDCase({2,256,96},{1,2,0},tf?std::vector<int64_t>{256,96,2}:std::vector<int64_t>{2,256,96},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r3w96p3,"<<dt<<","<<tf<<",";RunCTDCase({2,256,96},{0,2,1},tf?std::vector<int64_t>{2,96,256}:std::vector<int64_t>{2,256,96},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r3w127p0,"<<dt<<","<<tf<<",";RunCTDCase({2,256,127},{0,2,1},tf?std::vector<int64_t>{2,127,256}:std::vector<int64_t>{2,256,127},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r3w127p1,"<<dt<<","<<tf<<",";RunCTDCase({2,256,127},{2,1,0},tf?std::vector<int64_t>{127,256,2}:std::vector<int64_t>{2,256,127},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r3w127p2,"<<dt<<","<<tf<<",";RunCTDCase({2,256,127},{1,2,0},tf?std::vector<int64_t>{256,127,2}:std::vector<int64_t>{2,256,127},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r3w127p3,"<<dt<<","<<tf<<",";RunCTDCase({2,256,127},{0,2,1},tf?std::vector<int64_t>{2,127,256}:std::vector<int64_t>{2,256,127},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r3w128p0,"<<dt<<","<<tf<<",";RunCTDCase({2,256,128},{0,2,1},tf?std::vector<int64_t>{2,128,256}:std::vector<int64_t>{2,256,128},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r3w128p1,"<<dt<<","<<tf<<",";RunCTDCase({2,256,128},{2,1,0},tf?std::vector<int64_t>{128,256,2}:std::vector<int64_t>{2,256,128},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r3w128p2,"<<dt<<","<<tf<<",";RunCTDCase({2,256,128},{1,2,0},tf?std::vector<int64_t>{256,128,2}:std::vector<int64_t>{2,256,128},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r3w128p3,"<<dt<<","<<tf<<",";RunCTDCase({2,256,128},{0,2,1},tf?std::vector<int64_t>{2,128,256}:std::vector<int64_t>{2,256,128},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r3w255p0,"<<dt<<","<<tf<<",";RunCTDCase({2,256,255},{0,2,1},tf?std::vector<int64_t>{2,255,256}:std::vector<int64_t>{2,256,255},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r3w255p1,"<<dt<<","<<tf<<",";RunCTDCase({2,256,255},{2,1,0},tf?std::vector<int64_t>{255,256,2}:std::vector<int64_t>{2,256,255},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r3w255p2,"<<dt<<","<<tf<<",";RunCTDCase({2,256,255},{1,2,0},tf?std::vector<int64_t>{256,255,2}:std::vector<int64_t>{2,256,255},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r3w255p3,"<<dt<<","<<tf<<",";RunCTDCase({2,256,255},{0,2,1},tf?std::vector<int64_t>{2,255,256}:std::vector<int64_t>{2,256,255},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r3w256p0,"<<dt<<","<<tf<<",";RunCTDCase({2,256,256},{0,2,1},tf?std::vector<int64_t>{2,256,256}:std::vector<int64_t>{2,256,256},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r3w256p1,"<<dt<<","<<tf<<",";RunCTDCase({2,256,256},{2,1,0},tf?std::vector<int64_t>{256,256,2}:std::vector<int64_t>{2,256,256},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r3w256p2,"<<dt<<","<<tf<<",";RunCTDCase({2,256,256},{1,2,0},tf?std::vector<int64_t>{256,256,2}:std::vector<int64_t>{2,256,256},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r3w256p3,"<<dt<<","<<tf<<",";RunCTDCase({2,256,256},{0,2,1},tf?std::vector<int64_t>{2,256,256}:std::vector<int64_t>{2,256,256},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r3w257p0,"<<dt<<","<<tf<<",";RunCTDCase({2,256,257},{0,2,1},tf?std::vector<int64_t>{2,257,256}:std::vector<int64_t>{2,256,257},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r3w257p1,"<<dt<<","<<tf<<",";RunCTDCase({2,256,257},{2,1,0},tf?std::vector<int64_t>{257,256,2}:std::vector<int64_t>{2,256,257},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r3w257p2,"<<dt<<","<<tf<<",";RunCTDCase({2,256,257},{1,2,0},tf?std::vector<int64_t>{256,257,2}:std::vector<int64_t>{2,256,257},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r3w257p3,"<<dt<<","<<tf<<",";RunCTDCase({2,256,257},{0,2,1},tf?std::vector<int64_t>{2,257,256}:std::vector<int64_t>{2,256,257},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r3w300p0,"<<dt<<","<<tf<<",";RunCTDCase({2,256,300},{0,2,1},tf?std::vector<int64_t>{2,300,256}:std::vector<int64_t>{2,256,300},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r3w300p1,"<<dt<<","<<tf<<",";RunCTDCase({2,256,300},{2,1,0},tf?std::vector<int64_t>{300,256,2}:std::vector<int64_t>{2,256,300},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r3w300p2,"<<dt<<","<<tf<<",";RunCTDCase({2,256,300},{1,2,0},tf?std::vector<int64_t>{256,300,2}:std::vector<int64_t>{2,256,300},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r3w300p3,"<<dt<<","<<tf<<",";RunCTDCase({2,256,300},{0,2,1},tf?std::vector<int64_t>{2,300,256}:std::vector<int64_t>{2,256,300},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r3w512p0,"<<dt<<","<<tf<<",";RunCTDCase({2,256,512},{0,2,1},tf?std::vector<int64_t>{2,512,256}:std::vector<int64_t>{2,256,512},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r3w512p1,"<<dt<<","<<tf<<",";RunCTDCase({2,256,512},{2,1,0},tf?std::vector<int64_t>{512,256,2}:std::vector<int64_t>{2,256,512},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r3w512p2,"<<dt<<","<<tf<<",";RunCTDCase({2,256,512},{1,2,0},tf?std::vector<int64_t>{256,512,2}:std::vector<int64_t>{2,256,512},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r3w512p3,"<<dt<<","<<tf<<",";RunCTDCase({2,256,512},{0,2,1},tf?std::vector<int64_t>{2,512,256}:std::vector<int64_t>{2,256,512},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r3w768p0,"<<dt<<","<<tf<<",";RunCTDCase({2,256,768},{0,2,1},tf?std::vector<int64_t>{2,768,256}:std::vector<int64_t>{2,256,768},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r3w768p1,"<<dt<<","<<tf<<",";RunCTDCase({2,256,768},{2,1,0},tf?std::vector<int64_t>{768,256,2}:std::vector<int64_t>{2,256,768},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r3w768p2,"<<dt<<","<<tf<<",";RunCTDCase({2,256,768},{1,2,0},tf?std::vector<int64_t>{256,768,2}:std::vector<int64_t>{2,256,768},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r3w768p3,"<<dt<<","<<tf<<",";RunCTDCase({2,256,768},{0,2,1},tf?std::vector<int64_t>{2,768,256}:std::vector<int64_t>{2,256,768},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r3w1024p0,"<<dt<<","<<tf<<",";RunCTDCase({2,256,1024},{0,2,1},tf?std::vector<int64_t>{2,1024,256}:std::vector<int64_t>{2,256,1024},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r3w1024p1,"<<dt<<","<<tf<<",";RunCTDCase({2,256,1024},{2,1,0},tf?std::vector<int64_t>{1024,256,2}:std::vector<int64_t>{2,256,1024},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r3w1024p2,"<<dt<<","<<tf<<",";RunCTDCase({2,256,1024},{1,2,0},tf?std::vector<int64_t>{256,1024,2}:std::vector<int64_t>{2,256,1024},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r3w1024p3,"<<dt<<","<<tf<<",";RunCTDCase({2,256,1024},{0,2,1},tf?std::vector<int64_t>{2,1024,256}:std::vector<int64_t>{2,256,1024},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r4w17p0,"<<dt<<","<<tf<<",";RunCTDCase({2,2,256,17},{0,1,3,2},tf?std::vector<int64_t>{2,2,17,256}:std::vector<int64_t>{2,2,256,17},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r4w17p1,"<<dt<<","<<tf<<",";RunCTDCase({2,2,256,17},{3,2,1,0},tf?std::vector<int64_t>{17,256,2,2}:std::vector<int64_t>{2,2,256,17},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r4w17p2,"<<dt<<","<<tf<<",";RunCTDCase({2,2,256,17},{1,2,3,0},tf?std::vector<int64_t>{2,256,17,2}:std::vector<int64_t>{2,2,256,17},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r4w17p3,"<<dt<<","<<tf<<",";RunCTDCase({2,2,256,17},{0,2,1,3},tf?std::vector<int64_t>{2,256,2,17}:std::vector<int64_t>{2,2,256,17},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r4w63p0,"<<dt<<","<<tf<<",";RunCTDCase({2,2,256,63},{0,1,3,2},tf?std::vector<int64_t>{2,2,63,256}:std::vector<int64_t>{2,2,256,63},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r4w63p1,"<<dt<<","<<tf<<",";RunCTDCase({2,2,256,63},{3,2,1,0},tf?std::vector<int64_t>{63,256,2,2}:std::vector<int64_t>{2,2,256,63},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r4w63p2,"<<dt<<","<<tf<<",";RunCTDCase({2,2,256,63},{1,2,3,0},tf?std::vector<int64_t>{2,256,63,2}:std::vector<int64_t>{2,2,256,63},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r4w63p3,"<<dt<<","<<tf<<",";RunCTDCase({2,2,256,63},{0,2,1,3},tf?std::vector<int64_t>{2,256,2,63}:std::vector<int64_t>{2,2,256,63},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r4w64p0,"<<dt<<","<<tf<<",";RunCTDCase({2,2,256,64},{0,1,3,2},tf?std::vector<int64_t>{2,2,64,256}:std::vector<int64_t>{2,2,256,64},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r4w64p1,"<<dt<<","<<tf<<",";RunCTDCase({2,2,256,64},{3,2,1,0},tf?std::vector<int64_t>{64,256,2,2}:std::vector<int64_t>{2,2,256,64},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r4w64p2,"<<dt<<","<<tf<<",";RunCTDCase({2,2,256,64},{1,2,3,0},tf?std::vector<int64_t>{2,256,64,2}:std::vector<int64_t>{2,2,256,64},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r4w64p3,"<<dt<<","<<tf<<",";RunCTDCase({2,2,256,64},{0,2,1,3},tf?std::vector<int64_t>{2,256,2,64}:std::vector<int64_t>{2,2,256,64},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r4w96p0,"<<dt<<","<<tf<<",";RunCTDCase({2,2,256,96},{0,1,3,2},tf?std::vector<int64_t>{2,2,96,256}:std::vector<int64_t>{2,2,256,96},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r4w96p1,"<<dt<<","<<tf<<",";RunCTDCase({2,2,256,96},{3,2,1,0},tf?std::vector<int64_t>{96,256,2,2}:std::vector<int64_t>{2,2,256,96},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r4w96p2,"<<dt<<","<<tf<<",";RunCTDCase({2,2,256,96},{1,2,3,0},tf?std::vector<int64_t>{2,256,96,2}:std::vector<int64_t>{2,2,256,96},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r4w96p3,"<<dt<<","<<tf<<",";RunCTDCase({2,2,256,96},{0,2,1,3},tf?std::vector<int64_t>{2,256,2,96}:std::vector<int64_t>{2,2,256,96},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r4w127p0,"<<dt<<","<<tf<<",";RunCTDCase({2,2,256,127},{0,1,3,2},tf?std::vector<int64_t>{2,2,127,256}:std::vector<int64_t>{2,2,256,127},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r4w127p1,"<<dt<<","<<tf<<",";RunCTDCase({2,2,256,127},{3,2,1,0},tf?std::vector<int64_t>{127,256,2,2}:std::vector<int64_t>{2,2,256,127},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r4w127p2,"<<dt<<","<<tf<<",";RunCTDCase({2,2,256,127},{1,2,3,0},tf?std::vector<int64_t>{2,256,127,2}:std::vector<int64_t>{2,2,256,127},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r4w127p3,"<<dt<<","<<tf<<",";RunCTDCase({2,2,256,127},{0,2,1,3},tf?std::vector<int64_t>{2,256,2,127}:std::vector<int64_t>{2,2,256,127},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r4w128p0,"<<dt<<","<<tf<<",";RunCTDCase({2,2,256,128},{0,1,3,2},tf?std::vector<int64_t>{2,2,128,256}:std::vector<int64_t>{2,2,256,128},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r4w128p1,"<<dt<<","<<tf<<",";RunCTDCase({2,2,256,128},{3,2,1,0},tf?std::vector<int64_t>{128,256,2,2}:std::vector<int64_t>{2,2,256,128},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r4w128p2,"<<dt<<","<<tf<<",";RunCTDCase({2,2,256,128},{1,2,3,0},tf?std::vector<int64_t>{2,256,128,2}:std::vector<int64_t>{2,2,256,128},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r4w128p3,"<<dt<<","<<tf<<",";RunCTDCase({2,2,256,128},{0,2,1,3},tf?std::vector<int64_t>{2,256,2,128}:std::vector<int64_t>{2,2,256,128},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r4w255p0,"<<dt<<","<<tf<<",";RunCTDCase({2,2,256,255},{0,1,3,2},tf?std::vector<int64_t>{2,2,255,256}:std::vector<int64_t>{2,2,256,255},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r4w255p1,"<<dt<<","<<tf<<",";RunCTDCase({2,2,256,255},{3,2,1,0},tf?std::vector<int64_t>{255,256,2,2}:std::vector<int64_t>{2,2,256,255},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r4w255p2,"<<dt<<","<<tf<<",";RunCTDCase({2,2,256,255},{1,2,3,0},tf?std::vector<int64_t>{2,256,255,2}:std::vector<int64_t>{2,2,256,255},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r4w255p3,"<<dt<<","<<tf<<",";RunCTDCase({2,2,256,255},{0,2,1,3},tf?std::vector<int64_t>{2,256,2,255}:std::vector<int64_t>{2,2,256,255},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r4w256p0,"<<dt<<","<<tf<<",";RunCTDCase({2,2,256,256},{0,1,3,2},tf?std::vector<int64_t>{2,2,256,256}:std::vector<int64_t>{2,2,256,256},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r4w256p1,"<<dt<<","<<tf<<",";RunCTDCase({2,2,256,256},{3,2,1,0},tf?std::vector<int64_t>{256,256,2,2}:std::vector<int64_t>{2,2,256,256},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r4w256p2,"<<dt<<","<<tf<<",";RunCTDCase({2,2,256,256},{1,2,3,0},tf?std::vector<int64_t>{2,256,256,2}:std::vector<int64_t>{2,2,256,256},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r4w256p3,"<<dt<<","<<tf<<",";RunCTDCase({2,2,256,256},{0,2,1,3},tf?std::vector<int64_t>{2,256,2,256}:std::vector<int64_t>{2,2,256,256},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r4w257p0,"<<dt<<","<<tf<<",";RunCTDCase({2,2,256,257},{0,1,3,2},tf?std::vector<int64_t>{2,2,257,256}:std::vector<int64_t>{2,2,256,257},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r4w257p1,"<<dt<<","<<tf<<",";RunCTDCase({2,2,256,257},{3,2,1,0},tf?std::vector<int64_t>{257,256,2,2}:std::vector<int64_t>{2,2,256,257},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r4w257p2,"<<dt<<","<<tf<<",";RunCTDCase({2,2,256,257},{1,2,3,0},tf?std::vector<int64_t>{2,256,257,2}:std::vector<int64_t>{2,2,256,257},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r4w257p3,"<<dt<<","<<tf<<",";RunCTDCase({2,2,256,257},{0,2,1,3},tf?std::vector<int64_t>{2,256,2,257}:std::vector<int64_t>{2,2,256,257},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r4w300p0,"<<dt<<","<<tf<<",";RunCTDCase({2,2,256,300},{0,1,3,2},tf?std::vector<int64_t>{2,2,300,256}:std::vector<int64_t>{2,2,256,300},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r4w300p1,"<<dt<<","<<tf<<",";RunCTDCase({2,2,256,300},{3,2,1,0},tf?std::vector<int64_t>{300,256,2,2}:std::vector<int64_t>{2,2,256,300},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r4w300p2,"<<dt<<","<<tf<<",";RunCTDCase({2,2,256,300},{1,2,3,0},tf?std::vector<int64_t>{2,256,300,2}:std::vector<int64_t>{2,2,256,300},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r4w300p3,"<<dt<<","<<tf<<",";RunCTDCase({2,2,256,300},{0,2,1,3},tf?std::vector<int64_t>{2,256,2,300}:std::vector<int64_t>{2,2,256,300},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r4w512p0,"<<dt<<","<<tf<<",";RunCTDCase({2,2,256,512},{0,1,3,2},tf?std::vector<int64_t>{2,2,512,256}:std::vector<int64_t>{2,2,256,512},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r4w512p1,"<<dt<<","<<tf<<",";RunCTDCase({2,2,256,512},{3,2,1,0},tf?std::vector<int64_t>{512,256,2,2}:std::vector<int64_t>{2,2,256,512},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r4w512p2,"<<dt<<","<<tf<<",";RunCTDCase({2,2,256,512},{1,2,3,0},tf?std::vector<int64_t>{2,256,512,2}:std::vector<int64_t>{2,2,256,512},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r4w512p3,"<<dt<<","<<tf<<",";RunCTDCase({2,2,256,512},{0,2,1,3},tf?std::vector<int64_t>{2,256,2,512}:std::vector<int64_t>{2,2,256,512},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r4w768p0,"<<dt<<","<<tf<<",";RunCTDCase({2,2,256,768},{0,1,3,2},tf?std::vector<int64_t>{2,2,768,256}:std::vector<int64_t>{2,2,256,768},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r4w768p1,"<<dt<<","<<tf<<",";RunCTDCase({2,2,256,768},{3,2,1,0},tf?std::vector<int64_t>{768,256,2,2}:std::vector<int64_t>{2,2,256,768},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r4w768p2,"<<dt<<","<<tf<<",";RunCTDCase({2,2,256,768},{1,2,3,0},tf?std::vector<int64_t>{2,256,768,2}:std::vector<int64_t>{2,2,256,768},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r4w768p3,"<<dt<<","<<tf<<",";RunCTDCase({2,2,256,768},{0,2,1,3},tf?std::vector<int64_t>{2,256,2,768}:std::vector<int64_t>{2,2,256,768},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r4w1024p0,"<<dt<<","<<tf<<",";RunCTDCase({2,2,256,1024},{0,1,3,2},tf?std::vector<int64_t>{2,2,1024,256}:std::vector<int64_t>{2,2,256,1024},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r4w1024p1,"<<dt<<","<<tf<<",";RunCTDCase({2,2,256,1024},{3,2,1,0},tf?std::vector<int64_t>{1024,256,2,2}:std::vector<int64_t>{2,2,256,1024},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r4w1024p2,"<<dt<<","<<tf<<",";RunCTDCase({2,2,256,1024},{1,2,3,0},tf?std::vector<int64_t>{2,256,1024,2}:std::vector<int64_t>{2,2,256,1024},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r4w1024p3,"<<dt<<","<<tf<<",";RunCTDCase({2,2,256,1024},{0,2,1,3},tf?std::vector<int64_t>{2,256,2,1024}:std::vector<int64_t>{2,2,256,1024},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r5w17p0,"<<dt<<","<<tf<<",";RunCTDCase({2,2,2,256,17},{0,1,2,4,3},tf?std::vector<int64_t>{2,2,2,17,256}:std::vector<int64_t>{2,2,2,256,17},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r5w17p1,"<<dt<<","<<tf<<",";RunCTDCase({2,2,2,256,17},{4,3,2,1,0},tf?std::vector<int64_t>{17,256,2,2,2}:std::vector<int64_t>{2,2,2,256,17},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r5w17p2,"<<dt<<","<<tf<<",";RunCTDCase({2,2,2,256,17},{1,2,3,4,0},tf?std::vector<int64_t>{2,2,256,17,2}:std::vector<int64_t>{2,2,2,256,17},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r5w17p3,"<<dt<<","<<tf<<",";RunCTDCase({2,2,2,256,17},{0,2,4,1,3},tf?std::vector<int64_t>{2,2,17,2,256}:std::vector<int64_t>{2,2,2,256,17},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r5w63p0,"<<dt<<","<<tf<<",";RunCTDCase({2,2,2,256,63},{0,1,2,4,3},tf?std::vector<int64_t>{2,2,2,63,256}:std::vector<int64_t>{2,2,2,256,63},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r5w63p1,"<<dt<<","<<tf<<",";RunCTDCase({2,2,2,256,63},{4,3,2,1,0},tf?std::vector<int64_t>{63,256,2,2,2}:std::vector<int64_t>{2,2,2,256,63},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r5w63p2,"<<dt<<","<<tf<<",";RunCTDCase({2,2,2,256,63},{1,2,3,4,0},tf?std::vector<int64_t>{2,2,256,63,2}:std::vector<int64_t>{2,2,2,256,63},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r5w63p3,"<<dt<<","<<tf<<",";RunCTDCase({2,2,2,256,63},{0,2,4,1,3},tf?std::vector<int64_t>{2,2,63,2,256}:std::vector<int64_t>{2,2,2,256,63},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r5w64p0,"<<dt<<","<<tf<<",";RunCTDCase({2,2,2,256,64},{0,1,2,4,3},tf?std::vector<int64_t>{2,2,2,64,256}:std::vector<int64_t>{2,2,2,256,64},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r5w64p1,"<<dt<<","<<tf<<",";RunCTDCase({2,2,2,256,64},{4,3,2,1,0},tf?std::vector<int64_t>{64,256,2,2,2}:std::vector<int64_t>{2,2,2,256,64},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r5w64p2,"<<dt<<","<<tf<<",";RunCTDCase({2,2,2,256,64},{1,2,3,4,0},tf?std::vector<int64_t>{2,2,256,64,2}:std::vector<int64_t>{2,2,2,256,64},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r5w64p3,"<<dt<<","<<tf<<",";RunCTDCase({2,2,2,256,64},{0,2,4,1,3},tf?std::vector<int64_t>{2,2,64,2,256}:std::vector<int64_t>{2,2,2,256,64},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r5w96p0,"<<dt<<","<<tf<<",";RunCTDCase({2,2,2,256,96},{0,1,2,4,3},tf?std::vector<int64_t>{2,2,2,96,256}:std::vector<int64_t>{2,2,2,256,96},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r5w96p1,"<<dt<<","<<tf<<",";RunCTDCase({2,2,2,256,96},{4,3,2,1,0},tf?std::vector<int64_t>{96,256,2,2,2}:std::vector<int64_t>{2,2,2,256,96},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r5w96p2,"<<dt<<","<<tf<<",";RunCTDCase({2,2,2,256,96},{1,2,3,4,0},tf?std::vector<int64_t>{2,2,256,96,2}:std::vector<int64_t>{2,2,2,256,96},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r5w96p3,"<<dt<<","<<tf<<",";RunCTDCase({2,2,2,256,96},{0,2,4,1,3},tf?std::vector<int64_t>{2,2,96,2,256}:std::vector<int64_t>{2,2,2,256,96},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r5w127p0,"<<dt<<","<<tf<<",";RunCTDCase({2,2,2,256,127},{0,1,2,4,3},tf?std::vector<int64_t>{2,2,2,127,256}:std::vector<int64_t>{2,2,2,256,127},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r5w127p1,"<<dt<<","<<tf<<",";RunCTDCase({2,2,2,256,127},{4,3,2,1,0},tf?std::vector<int64_t>{127,256,2,2,2}:std::vector<int64_t>{2,2,2,256,127},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r5w127p2,"<<dt<<","<<tf<<",";RunCTDCase({2,2,2,256,127},{1,2,3,4,0},tf?std::vector<int64_t>{2,2,256,127,2}:std::vector<int64_t>{2,2,2,256,127},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r5w127p3,"<<dt<<","<<tf<<",";RunCTDCase({2,2,2,256,127},{0,2,4,1,3},tf?std::vector<int64_t>{2,2,127,2,256}:std::vector<int64_t>{2,2,2,256,127},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r5w128p0,"<<dt<<","<<tf<<",";RunCTDCase({2,2,2,256,128},{0,1,2,4,3},tf?std::vector<int64_t>{2,2,2,128,256}:std::vector<int64_t>{2,2,2,256,128},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r5w128p1,"<<dt<<","<<tf<<",";RunCTDCase({2,2,2,256,128},{4,3,2,1,0},tf?std::vector<int64_t>{128,256,2,2,2}:std::vector<int64_t>{2,2,2,256,128},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r5w128p2,"<<dt<<","<<tf<<",";RunCTDCase({2,2,2,256,128},{1,2,3,4,0},tf?std::vector<int64_t>{2,2,256,128,2}:std::vector<int64_t>{2,2,2,256,128},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r5w128p3,"<<dt<<","<<tf<<",";RunCTDCase({2,2,2,256,128},{0,2,4,1,3},tf?std::vector<int64_t>{2,2,128,2,256}:std::vector<int64_t>{2,2,2,256,128},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r5w255p0,"<<dt<<","<<tf<<",";RunCTDCase({2,2,2,256,255},{0,1,2,4,3},tf?std::vector<int64_t>{2,2,2,255,256}:std::vector<int64_t>{2,2,2,256,255},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r5w255p1,"<<dt<<","<<tf<<",";RunCTDCase({2,2,2,256,255},{4,3,2,1,0},tf?std::vector<int64_t>{255,256,2,2,2}:std::vector<int64_t>{2,2,2,256,255},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r5w255p2,"<<dt<<","<<tf<<",";RunCTDCase({2,2,2,256,255},{1,2,3,4,0},tf?std::vector<int64_t>{2,2,256,255,2}:std::vector<int64_t>{2,2,2,256,255},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r5w255p3,"<<dt<<","<<tf<<",";RunCTDCase({2,2,2,256,255},{0,2,4,1,3},tf?std::vector<int64_t>{2,2,255,2,256}:std::vector<int64_t>{2,2,2,256,255},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r5w256p0,"<<dt<<","<<tf<<",";RunCTDCase({2,2,2,256,256},{0,1,2,4,3},tf?std::vector<int64_t>{2,2,2,256,256}:std::vector<int64_t>{2,2,2,256,256},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r5w256p1,"<<dt<<","<<tf<<",";RunCTDCase({2,2,2,256,256},{4,3,2,1,0},tf?std::vector<int64_t>{256,256,2,2,2}:std::vector<int64_t>{2,2,2,256,256},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r5w256p2,"<<dt<<","<<tf<<",";RunCTDCase({2,2,2,256,256},{1,2,3,4,0},tf?std::vector<int64_t>{2,2,256,256,2}:std::vector<int64_t>{2,2,2,256,256},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r5w256p3,"<<dt<<","<<tf<<",";RunCTDCase({2,2,2,256,256},{0,2,4,1,3},tf?std::vector<int64_t>{2,2,256,2,256}:std::vector<int64_t>{2,2,2,256,256},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r5w257p0,"<<dt<<","<<tf<<",";RunCTDCase({2,2,2,256,257},{0,1,2,4,3},tf?std::vector<int64_t>{2,2,2,257,256}:std::vector<int64_t>{2,2,2,256,257},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r5w257p1,"<<dt<<","<<tf<<",";RunCTDCase({2,2,2,256,257},{4,3,2,1,0},tf?std::vector<int64_t>{257,256,2,2,2}:std::vector<int64_t>{2,2,2,256,257},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r5w257p2,"<<dt<<","<<tf<<",";RunCTDCase({2,2,2,256,257},{1,2,3,4,0},tf?std::vector<int64_t>{2,2,256,257,2}:std::vector<int64_t>{2,2,2,256,257},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r5w257p3,"<<dt<<","<<tf<<",";RunCTDCase({2,2,2,256,257},{0,2,4,1,3},tf?std::vector<int64_t>{2,2,257,2,256}:std::vector<int64_t>{2,2,2,256,257},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r5w300p0,"<<dt<<","<<tf<<",";RunCTDCase({2,2,2,256,300},{0,1,2,4,3},tf?std::vector<int64_t>{2,2,2,300,256}:std::vector<int64_t>{2,2,2,256,300},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r5w300p1,"<<dt<<","<<tf<<",";RunCTDCase({2,2,2,256,300},{4,3,2,1,0},tf?std::vector<int64_t>{300,256,2,2,2}:std::vector<int64_t>{2,2,2,256,300},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r5w300p2,"<<dt<<","<<tf<<",";RunCTDCase({2,2,2,256,300},{1,2,3,4,0},tf?std::vector<int64_t>{2,2,256,300,2}:std::vector<int64_t>{2,2,2,256,300},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r5w300p3,"<<dt<<","<<tf<<",";RunCTDCase({2,2,2,256,300},{0,2,4,1,3},tf?std::vector<int64_t>{2,2,300,2,256}:std::vector<int64_t>{2,2,2,256,300},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r5w512p0,"<<dt<<","<<tf<<",";RunCTDCase({2,2,2,256,512},{0,1,2,4,3},tf?std::vector<int64_t>{2,2,2,512,256}:std::vector<int64_t>{2,2,2,256,512},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r5w512p1,"<<dt<<","<<tf<<",";RunCTDCase({2,2,2,256,512},{4,3,2,1,0},tf?std::vector<int64_t>{512,256,2,2,2}:std::vector<int64_t>{2,2,2,256,512},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r5w512p2,"<<dt<<","<<tf<<",";RunCTDCase({2,2,2,256,512},{1,2,3,4,0},tf?std::vector<int64_t>{2,2,256,512,2}:std::vector<int64_t>{2,2,2,256,512},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r5w512p3,"<<dt<<","<<tf<<",";RunCTDCase({2,2,2,256,512},{0,2,4,1,3},tf?std::vector<int64_t>{2,2,512,2,256}:std::vector<int64_t>{2,2,2,256,512},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r5w768p0,"<<dt<<","<<tf<<",";RunCTDCase({2,2,2,256,768},{0,1,2,4,3},tf?std::vector<int64_t>{2,2,2,768,256}:std::vector<int64_t>{2,2,2,256,768},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r5w768p1,"<<dt<<","<<tf<<",";RunCTDCase({2,2,2,256,768},{4,3,2,1,0},tf?std::vector<int64_t>{768,256,2,2,2}:std::vector<int64_t>{2,2,2,256,768},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r5w768p2,"<<dt<<","<<tf<<",";RunCTDCase({2,2,2,256,768},{1,2,3,4,0},tf?std::vector<int64_t>{2,2,256,768,2}:std::vector<int64_t>{2,2,2,256,768},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r5w768p3,"<<dt<<","<<tf<<",";RunCTDCase({2,2,2,256,768},{0,2,4,1,3},tf?std::vector<int64_t>{2,2,768,2,256}:std::vector<int64_t>{2,2,2,256,768},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r5w1024p0,"<<dt<<","<<tf<<",";RunCTDCase({2,2,2,256,1024},{0,1,2,4,3},tf?std::vector<int64_t>{2,2,2,1024,256}:std::vector<int64_t>{2,2,2,256,1024},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r5w1024p1,"<<dt<<","<<tf<<",";RunCTDCase({2,2,2,256,1024},{4,3,2,1,0},tf?std::vector<int64_t>{1024,256,2,2,2}:std::vector<int64_t>{2,2,2,256,1024},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r5w1024p2,"<<dt<<","<<tf<<",";RunCTDCase({2,2,2,256,1024},{1,2,3,4,0},tf?std::vector<int64_t>{2,2,256,1024,2}:std::vector<int64_t>{2,2,2,256,1024},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r5w1024p3,"<<dt<<","<<tf<<",";RunCTDCase({2,2,2,256,1024},{0,2,4,1,3},tf?std::vector<int64_t>{2,2,1024,2,256}:std::vector<int64_t>{2,2,2,256,1024},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r6w17p0,"<<dt<<","<<tf<<",";RunCTDCase({2,2,2,2,256,17},{0,1,2,3,5,4},tf?std::vector<int64_t>{2,2,2,2,17,256}:std::vector<int64_t>{2,2,2,2,256,17},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r6w17p1,"<<dt<<","<<tf<<",";RunCTDCase({2,2,2,2,256,17},{5,4,3,2,1,0},tf?std::vector<int64_t>{17,256,2,2,2,2}:std::vector<int64_t>{2,2,2,2,256,17},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r6w17p2,"<<dt<<","<<tf<<",";RunCTDCase({2,2,2,2,256,17},{1,2,3,4,5,0},tf?std::vector<int64_t>{2,2,2,256,17,2}:std::vector<int64_t>{2,2,2,2,256,17},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r6w17p3,"<<dt<<","<<tf<<",";RunCTDCase({2,2,2,2,256,17},{0,2,4,1,3,5},tf?std::vector<int64_t>{2,2,256,2,2,17}:std::vector<int64_t>{2,2,2,2,256,17},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r6w63p0,"<<dt<<","<<tf<<",";RunCTDCase({2,2,2,2,256,63},{0,1,2,3,5,4},tf?std::vector<int64_t>{2,2,2,2,63,256}:std::vector<int64_t>{2,2,2,2,256,63},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r6w63p1,"<<dt<<","<<tf<<",";RunCTDCase({2,2,2,2,256,63},{5,4,3,2,1,0},tf?std::vector<int64_t>{63,256,2,2,2,2}:std::vector<int64_t>{2,2,2,2,256,63},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r6w63p2,"<<dt<<","<<tf<<",";RunCTDCase({2,2,2,2,256,63},{1,2,3,4,5,0},tf?std::vector<int64_t>{2,2,2,256,63,2}:std::vector<int64_t>{2,2,2,2,256,63},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r6w63p3,"<<dt<<","<<tf<<",";RunCTDCase({2,2,2,2,256,63},{0,2,4,1,3,5},tf?std::vector<int64_t>{2,2,256,2,2,63}:std::vector<int64_t>{2,2,2,2,256,63},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r6w64p0,"<<dt<<","<<tf<<",";RunCTDCase({2,2,2,2,256,64},{0,1,2,3,5,4},tf?std::vector<int64_t>{2,2,2,2,64,256}:std::vector<int64_t>{2,2,2,2,256,64},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r6w64p1,"<<dt<<","<<tf<<",";RunCTDCase({2,2,2,2,256,64},{5,4,3,2,1,0},tf?std::vector<int64_t>{64,256,2,2,2,2}:std::vector<int64_t>{2,2,2,2,256,64},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r6w64p2,"<<dt<<","<<tf<<",";RunCTDCase({2,2,2,2,256,64},{1,2,3,4,5,0},tf?std::vector<int64_t>{2,2,2,256,64,2}:std::vector<int64_t>{2,2,2,2,256,64},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r6w64p3,"<<dt<<","<<tf<<",";RunCTDCase({2,2,2,2,256,64},{0,2,4,1,3,5},tf?std::vector<int64_t>{2,2,256,2,2,64}:std::vector<int64_t>{2,2,2,2,256,64},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r6w96p0,"<<dt<<","<<tf<<",";RunCTDCase({2,2,2,2,256,96},{0,1,2,3,5,4},tf?std::vector<int64_t>{2,2,2,2,96,256}:std::vector<int64_t>{2,2,2,2,256,96},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r6w96p1,"<<dt<<","<<tf<<",";RunCTDCase({2,2,2,2,256,96},{5,4,3,2,1,0},tf?std::vector<int64_t>{96,256,2,2,2,2}:std::vector<int64_t>{2,2,2,2,256,96},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r6w96p2,"<<dt<<","<<tf<<",";RunCTDCase({2,2,2,2,256,96},{1,2,3,4,5,0},tf?std::vector<int64_t>{2,2,2,256,96,2}:std::vector<int64_t>{2,2,2,2,256,96},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r6w96p3,"<<dt<<","<<tf<<",";RunCTDCase({2,2,2,2,256,96},{0,2,4,1,3,5},tf?std::vector<int64_t>{2,2,256,2,2,96}:std::vector<int64_t>{2,2,2,2,256,96},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r6w127p0,"<<dt<<","<<tf<<",";RunCTDCase({2,2,2,2,256,127},{0,1,2,3,5,4},tf?std::vector<int64_t>{2,2,2,2,127,256}:std::vector<int64_t>{2,2,2,2,256,127},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r6w127p1,"<<dt<<","<<tf<<",";RunCTDCase({2,2,2,2,256,127},{5,4,3,2,1,0},tf?std::vector<int64_t>{127,256,2,2,2,2}:std::vector<int64_t>{2,2,2,2,256,127},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r6w127p2,"<<dt<<","<<tf<<",";RunCTDCase({2,2,2,2,256,127},{1,2,3,4,5,0},tf?std::vector<int64_t>{2,2,2,256,127,2}:std::vector<int64_t>{2,2,2,2,256,127},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r6w127p3,"<<dt<<","<<tf<<",";RunCTDCase({2,2,2,2,256,127},{0,2,4,1,3,5},tf?std::vector<int64_t>{2,2,256,2,2,127}:std::vector<int64_t>{2,2,2,2,256,127},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r6w128p0,"<<dt<<","<<tf<<",";RunCTDCase({2,2,2,2,256,128},{0,1,2,3,5,4},tf?std::vector<int64_t>{2,2,2,2,128,256}:std::vector<int64_t>{2,2,2,2,256,128},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r6w128p1,"<<dt<<","<<tf<<",";RunCTDCase({2,2,2,2,256,128},{5,4,3,2,1,0},tf?std::vector<int64_t>{128,256,2,2,2,2}:std::vector<int64_t>{2,2,2,2,256,128},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r6w128p2,"<<dt<<","<<tf<<",";RunCTDCase({2,2,2,2,256,128},{1,2,3,4,5,0},tf?std::vector<int64_t>{2,2,2,256,128,2}:std::vector<int64_t>{2,2,2,2,256,128},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r6w128p3,"<<dt<<","<<tf<<",";RunCTDCase({2,2,2,2,256,128},{0,2,4,1,3,5},tf?std::vector<int64_t>{2,2,256,2,2,128}:std::vector<int64_t>{2,2,2,2,256,128},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r6w255p0,"<<dt<<","<<tf<<",";RunCTDCase({2,2,2,2,256,255},{0,1,2,3,5,4},tf?std::vector<int64_t>{2,2,2,2,255,256}:std::vector<int64_t>{2,2,2,2,256,255},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r6w255p1,"<<dt<<","<<tf<<",";RunCTDCase({2,2,2,2,256,255},{5,4,3,2,1,0},tf?std::vector<int64_t>{255,256,2,2,2,2}:std::vector<int64_t>{2,2,2,2,256,255},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r6w255p2,"<<dt<<","<<tf<<",";RunCTDCase({2,2,2,2,256,255},{1,2,3,4,5,0},tf?std::vector<int64_t>{2,2,2,256,255,2}:std::vector<int64_t>{2,2,2,2,256,255},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r6w255p3,"<<dt<<","<<tf<<",";RunCTDCase({2,2,2,2,256,255},{0,2,4,1,3,5},tf?std::vector<int64_t>{2,2,256,2,2,255}:std::vector<int64_t>{2,2,2,2,256,255},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r6w256p0,"<<dt<<","<<tf<<",";RunCTDCase({2,2,2,2,256,256},{0,1,2,3,5,4},tf?std::vector<int64_t>{2,2,2,2,256,256}:std::vector<int64_t>{2,2,2,2,256,256},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r6w256p1,"<<dt<<","<<tf<<",";RunCTDCase({2,2,2,2,256,256},{5,4,3,2,1,0},tf?std::vector<int64_t>{256,256,2,2,2,2}:std::vector<int64_t>{2,2,2,2,256,256},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r6w256p2,"<<dt<<","<<tf<<",";RunCTDCase({2,2,2,2,256,256},{1,2,3,4,5,0},tf?std::vector<int64_t>{2,2,2,256,256,2}:std::vector<int64_t>{2,2,2,2,256,256},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r6w256p3,"<<dt<<","<<tf<<",";RunCTDCase({2,2,2,2,256,256},{0,2,4,1,3,5},tf?std::vector<int64_t>{2,2,256,2,2,256}:std::vector<int64_t>{2,2,2,2,256,256},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r6w257p0,"<<dt<<","<<tf<<",";RunCTDCase({2,2,2,2,256,257},{0,1,2,3,5,4},tf?std::vector<int64_t>{2,2,2,2,257,256}:std::vector<int64_t>{2,2,2,2,256,257},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r6w257p1,"<<dt<<","<<tf<<",";RunCTDCase({2,2,2,2,256,257},{5,4,3,2,1,0},tf?std::vector<int64_t>{257,256,2,2,2,2}:std::vector<int64_t>{2,2,2,2,256,257},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r6w257p2,"<<dt<<","<<tf<<",";RunCTDCase({2,2,2,2,256,257},{1,2,3,4,5,0},tf?std::vector<int64_t>{2,2,2,256,257,2}:std::vector<int64_t>{2,2,2,2,256,257},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r6w257p3,"<<dt<<","<<tf<<",";RunCTDCase({2,2,2,2,256,257},{0,2,4,1,3,5},tf?std::vector<int64_t>{2,2,256,2,2,257}:std::vector<int64_t>{2,2,2,2,256,257},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r6w300p0,"<<dt<<","<<tf<<",";RunCTDCase({2,2,2,2,256,300},{0,1,2,3,5,4},tf?std::vector<int64_t>{2,2,2,2,300,256}:std::vector<int64_t>{2,2,2,2,256,300},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r6w300p1,"<<dt<<","<<tf<<",";RunCTDCase({2,2,2,2,256,300},{5,4,3,2,1,0},tf?std::vector<int64_t>{300,256,2,2,2,2}:std::vector<int64_t>{2,2,2,2,256,300},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r6w300p2,"<<dt<<","<<tf<<",";RunCTDCase({2,2,2,2,256,300},{1,2,3,4,5,0},tf?std::vector<int64_t>{2,2,2,256,300,2}:std::vector<int64_t>{2,2,2,2,256,300},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r6w300p3,"<<dt<<","<<tf<<",";RunCTDCase({2,2,2,2,256,300},{0,2,4,1,3,5},tf?std::vector<int64_t>{2,2,256,2,2,300}:std::vector<int64_t>{2,2,2,2,256,300},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r6w512p0,"<<dt<<","<<tf<<",";RunCTDCase({2,2,2,2,256,512},{0,1,2,3,5,4},tf?std::vector<int64_t>{2,2,2,2,512,256}:std::vector<int64_t>{2,2,2,2,256,512},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r6w512p1,"<<dt<<","<<tf<<",";RunCTDCase({2,2,2,2,256,512},{5,4,3,2,1,0},tf?std::vector<int64_t>{512,256,2,2,2,2}:std::vector<int64_t>{2,2,2,2,256,512},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r6w512p2,"<<dt<<","<<tf<<",";RunCTDCase({2,2,2,2,256,512},{1,2,3,4,5,0},tf?std::vector<int64_t>{2,2,2,256,512,2}:std::vector<int64_t>{2,2,2,2,256,512},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r6w512p3,"<<dt<<","<<tf<<",";RunCTDCase({2,2,2,2,256,512},{0,2,4,1,3,5},tf?std::vector<int64_t>{2,2,256,2,2,512}:std::vector<int64_t>{2,2,2,2,256,512},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r6w768p0,"<<dt<<","<<tf<<",";RunCTDCase({2,2,2,2,256,768},{0,1,2,3,5,4},tf?std::vector<int64_t>{2,2,2,2,768,256}:std::vector<int64_t>{2,2,2,2,256,768},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r6w768p1,"<<dt<<","<<tf<<",";RunCTDCase({2,2,2,2,256,768},{5,4,3,2,1,0},tf?std::vector<int64_t>{768,256,2,2,2,2}:std::vector<int64_t>{2,2,2,2,256,768},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r6w768p2,"<<dt<<","<<tf<<",";RunCTDCase({2,2,2,2,256,768},{1,2,3,4,5,0},tf?std::vector<int64_t>{2,2,2,256,768,2}:std::vector<int64_t>{2,2,2,2,256,768},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r6w768p3,"<<dt<<","<<tf<<",";RunCTDCase({2,2,2,2,256,768},{0,2,4,1,3,5},tf?std::vector<int64_t>{2,2,256,2,2,768}:std::vector<int64_t>{2,2,2,2,256,768},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r6w1024p0,"<<dt<<","<<tf<<",";RunCTDCase({2,2,2,2,256,1024},{0,1,2,3,5,4},tf?std::vector<int64_t>{2,2,2,2,1024,256}:std::vector<int64_t>{2,2,2,2,256,1024},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r6w1024p1,"<<dt<<","<<tf<<",";RunCTDCase({2,2,2,2,256,1024},{5,4,3,2,1,0},tf?std::vector<int64_t>{1024,256,2,2,2,2}:std::vector<int64_t>{2,2,2,2,256,1024},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r6w1024p2,"<<dt<<","<<tf<<",";RunCTDCase({2,2,2,2,256,1024},{1,2,3,4,5,0},tf?std::vector<int64_t>{2,2,2,256,1024,2}:std::vector<int64_t>{2,2,2,2,256,1024},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
std::cout<<"r6w1024p3,"<<dt<<","<<tf<<",";RunCTDCase({2,2,2,2,256,1024},{0,2,4,1,3,5},tf?std::vector<int64_t>{2,2,256,2,2,1024}:std::vector<int64_t>{2,2,2,2,256,1024},tf,ge::DataType(dt),0,nullptr,nullptr,nullptr,nullptr,nullptr);
}}