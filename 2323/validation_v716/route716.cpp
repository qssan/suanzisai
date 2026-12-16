#include "mock_ascend.hpp"
#include <iostream>
#include <cassert>
#include <cstring>
#include "op_host/confusion_transpose_d_tiling.cpp"
static gert::StorageShape makeShape(const std::vector<int64_t>& d) {
    gert::StorageShape s; s.origin.dims=d; s.storage.dims=d; return s;
}
static std::vector<int64_t> readDims(){
    size_t n;std::cin>>n;assert(n<=25);
    std::vector<int64_t> d(n);for(auto &x:d)std::cin>>x;return d;
}
int main(){
    int dt,bias,tf;
    while(std::cin>>dt>>bias>>tf){
        auto dims=readDims(),perm=readDims(),shape=readDims(),out=readDims();
        gert::TilingContext c;
        c.raw.buf.assign(4096,0);c.platform.cores=48;c.platform.ubBytes=196608;
        c.attrs.hasListInts[0]=c.attrs.hasListInts[1]=true;
        c.attrs.listInts[0].data=perm;c.attrs.listInts[1].data=shape;
        c.attrs.hasBools={false,false,true};c.attrs.bools={false,false,bool(tf)};
        c.inShapes.push_back(makeShape(dims));c.outShapes.push_back(makeShape(out));
        c.inDescs.push_back({static_cast<ge::DataType>(dt),ge::FORMAT_ND});
        c.outDescs.push_back({static_cast<ge::DataType>(dt),ge::FORMAT_ND});
        assert(optiling::ConfusionTransposeDTilingFunc(&c)==ge::GRAPH_SUCCESS);
        CTDFlat p{};if(c.tilingKey==5 || c.tilingKey==13 || c.tilingKey==9 || c.tilingKey==8 || c.tilingKey==10)std::memcpy(&p,c.raw.buf.data(),sizeof(p));
        std::cout<<c.tilingKey<<' '<<c.blockDim<<' '<<p.tileWords<<' '<<p.seedWords<<' '<<p.wordBytes<<'\n';
    }
}
