#include <cstdint>
#include <cstdio>
#include <cassert>
#include <set>
struct Config{ unsigned cols,rows,width,copy,q[3];
void init(int i,unsigned n,unsigned size){q[i]=size*n;}
void init(int i,unsigned size){q[i]=size;}
bool operator==(const Config& y)const{return rows==y.rows&&width==y.width&&copy==y.copy&&cols==y.cols&&q[0]==y.q[0]&&q[1]==y.q[1]&&q[2]==y.q[2];}};
constexpr int in_=0,out_=1,index_=2;
bool IsByteRun(uint64_t run){return run==1;}
Config slow(uint64_t rows,uint64_t whole,uint64_t run,uint32_t budget,uint32_t slots_) {
 Config x{};uint32_t word=run==2?2:4;
 auto eval=[&](){
        const uint32_t maxTileBytes = (run == 2 ? 16384U : 32768U);
        uint32_t bestW = 0, bestH = 0, bestReserved = UINT32_MAX, bestIndexBytes = 0;
        uint64_t bestRowPasses = UINT64_MAX, bestColPasses = UINT64_MAX;
        for (uint32_t w = 128; w >= 32; w /= 2) {
            const uint32_t minCols = w == 32 ? 1U : static_cast<uint32_t>((w / run) > 2 ? (w / (2 * run)) : 1U);
            if (whole < minCols) continue;
            const uint32_t maxH = maxTileBytes / w;
            const uint64_t colPasses = (whole + (w / run) - 1) / (w / run);
            for (uint32_t h = maxH; h >= 32; h /= 2) {
                const uint32_t size = h * w;
                const uint32_t indexBytes = IsByteRun(run) ? 0 : size / word * sizeof(uint32_t);
                const uint32_t reserved = 4 * size + indexBytes;
                const uint64_t rowLimit = IsByteRun(run) ? (rows < 32 ? 32 : rows * 2 - 1) : (rows < 32 ? 32 : rows);
                if (h > rowLimit || budget < reserved + slots_ * 1024) continue;
                const uint64_t rowPasses = (rows + h - 1) / h;
                if (rowPasses < bestRowPasses ||
                    (rowPasses == bestRowPasses && colPasses < bestColPasses) ||
                    (rowPasses == bestRowPasses && colPasses == bestColPasses && reserved < bestReserved)) {
                    bestRowPasses = rowPasses;
                    bestColPasses = colPasses;
                    bestReserved = reserved;
                    bestIndexBytes = indexBytes;
                    bestW = w;
                    bestH = h;
                }
            }
        }
        if (bestW) {
            const uint32_t size = bestH * bestW;
            x.cols = static_cast<uint32_t>(bestW / run);
            x.rows = bestH;
            x.width = bestW;
            x.copy = (budget - bestReserved) / slots_ / 32 * 32;
            x.init(in_, 2, size);
            x.init(out_, 2, size);
            if (bestIndexBytes) x.init(index_, bestIndexBytes);
            return;
        }

 };eval();return x;}
Config fast(uint64_t rows,uint64_t whole,uint64_t run,uint32_t budget,uint32_t slots_) {
 Config x{};uint32_t word=run==2?2:4;
 auto eval=[&](){
        // With powers of two and h < 2*rows, halving a legal h increases row passes.
        // Width 32 admits the tallest tile. Grow width only when it saves a column pass.
        const bool bytes = IsByteRun(run);
        const uint32_t factor = bytes ? 4U : (word == 2 ? 6U : 5U);
        const uint32_t keep = slots_ * 1024U;
        if (budget < keep + factor * 1024U) return;
        const uint32_t avail = budget - keep;
        const uint64_t bound = bytes ? rows * 2U - 1U : rows;
        const uint32_t h =
            (run != 2 && bound >= 1024 && avail >= factor * 32768U) ? 1024U :
            (bound >= 512 && avail >= factor * 16384U) ? 512U :
            (bound >= 256 && avail >= factor * 8192U) ? 256U :
            (bound >= 128 && avail >= factor * 4096U) ? 128U :
            (bound >= 64 && avail >= factor * 2048U) ? 64U : 32U;
        const uint32_t maxTile = run == 2 ? 16384U : 32768U;
        const uint64_t demand = whole * run;
        const uint32_t w =
            (demand > 64 && h * 128U <= maxTile && avail >= factor * h * 128U) ? 128U :
            (demand > 32 && h * 64U <= maxTile && avail >= factor * h * 64U) ? 64U : 32U;
        const uint32_t size = h * w;
        x.cols = static_cast<uint32_t>(w / run);
        x.rows = h;
        x.width = w;
        x.copy = (budget - factor * size) / slots_ / 32 * 32;
        x.init(in_, 2, size);
        x.init(out_, 2, size);
        if (!bytes) x.init(index_, size / word * sizeof(uint32_t));

 };eval();return x;}

int main(){long long n=0;
 for(unsigned run:{1u,2u,4u,8u})for(unsigned slots:{1u,2u,4u}){
 std::set<unsigned> budgets={0u,32u,32768u,98304u,188416u,192512u};
 for(unsigned size=1024; size<=32768;size*=2)for(int b=-1;b<=1;b++)budgets.insert(size*(run==1?4:run==2?6:5)+slots*1024+b);
 for(auto budget:budgets)for(unsigned rows=16;rows<=1050;rows++)for(unsigned whole=1;whole<=132;whole++){
 auto x=slow(rows,whole,run,budget,slots),y=fast(rows,whole,run,budget,slots);
 if(!(x==y)){printf("mismatch %u %u %u %u %u\n",run,slots,budget,rows,whole);return 2;}
 n++;
 }
 }
 printf("matched %lld\n",n);
}
