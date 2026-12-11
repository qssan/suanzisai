from pathlib import Path
import json,hashlib
R=Path(__file__).resolve().parent
src=R/'work/split/code';dst=R/'work/final/code'
m=json.loads((R/'split-source-manifest.json').read_text())
for n in m:
 p=dst/n;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes((src/n).read_bytes())
p=dst/'op_kernel/confusion_transpose_d.cpp';s=p.read_text(encoding='utf-8')
base=(R/'work/baseline/code/op_kernel/confusion_transpose_d.cpp').read_text(encoding='utf-8')
a=base.index('__aicore__ inline void DispatchStrided(');b=base.index('__aicore__ inline void FlatRowOffsets(',a)
x=s.index('static __aicore__ __attribute__((noinline)) void RunStridedGrid(');y=s.index('__aicore__ inline void FlatRowOffsets(',x)
s=s[:x]+base[a:b]+s[y:]
x=s.index('// A direct DMA cursor');y=s.index('// Whole-kernel ownership:',x)
s=s[:x]+s[y:];p.write_text(s,encoding='utf-8',newline='\n')
p=dst/'tests/ut/op_host/test_confusion_transpose_d_tiling.cpp';s=p.read_text(encoding='utf-8')
s=s.replace('EXPECT_TRUE(info.tilingKey==GET_TPL_TILING_KEY(CTD_BATCH)||info.tilingKey==GET_TPL_TILING_KEY(CTD_BATCH_LARGE));','EXPECT_EQ(info.tilingKey, GET_TPL_TILING_KEY(CTD_BATCH));')
s+='''
TEST(ConfusionTransposeDHost, LargeBatchesUseIsolatedAlignmentFallback)
{
    Args args("ConfusionTransposeD", {Tensor<Args>({48, 20, 64}, ge::DT_FLOAT16)},
              {Tensor<Args>({48, 64, 20}, ge::DT_FLOAT16)},
              Attrs<Args>({0, 2, 1}, {48, 64, 20}, true), nullptr, 48, 196608, 4096);
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(args, info));
    EXPECT_EQ(info.tilingKey, GET_TPL_TILING_KEY(CTD_BATCH_LARGE));
    EXPECT_EQ(info.tilingDataSize, sizeof(CTDSmall));
    EXPECT_EQ(info.blockNum, 48U);
}
'''
p.write_text(s,encoding='utf-8',newline='\n')
for n in m:
 p=dst/n;data=p.read_bytes().replace(b'\r\n',b'\n');p.write_bytes(data.rstrip(b'\n')+b'\n')
m={n:hashlib.sha256((dst/n).read_bytes()).hexdigest() for n in m}
(R/'final-source-manifest.json').write_text(json.dumps(m,indent=2)+'\n',encoding='utf-8',newline='\n')
print('FINAL_STAGED',len(m))
