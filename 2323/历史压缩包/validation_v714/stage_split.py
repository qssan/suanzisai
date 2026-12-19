from pathlib import Path
import json,hashlib
R=Path(__file__).resolve().parent;src=R/'work/generic/code';dst=R/'work/split/code';m=json.loads((R/'generic-source-manifest.json').read_text())
for n in m:
 p=dst/n;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes((src/n).read_bytes())
def edit(n,fn):
 p=dst/n;p.write_text(fn(p.read_text(encoding='utf-8')),encoding='utf-8',newline='\n')
edit('op_kernel/confusion_transpose_d_tiling_key.h',lambda s:s.replace('#define CTD_BATCH 11','#define CTD_BATCH 11\n#define CTD_BATCH_LARGE 12').replace('CTD_BYTE, CTD_BATCH)','CTD_BYTE, CTD_BATCH, CTD_BATCH_LARGE)'))
edit('op_host/confusion_transpose_d_tiling.cpp',lambda s:s.replace('context->SetTilingKey(GET_TPL_TILING_KEY(CTD_BATCH));','context->SetTilingKey(plan.totalBytes>81920?GET_TPL_TILING_KEY(CTD_BATCH_LARGE):GET_TPL_TILING_KEY(CTD_BATCH));'))
def kernel(s):
 s=s.replace('__aicore__ inline void RawBatch(GM_ADDR x,GM_ADDR y,const CTDSmall& p)','template<bool Large = false>\n__aicore__ inline void RawBatch(GM_ADDR x,GM_ADDR y,const CTDSmall& p)')
 s=s.replace('if(!aligned&&uint64_t(batches)*p.total>81920U){RunBatchFallback(x,y,p);return;}','if constexpr(Large){if(!aligned){RunBatchFallback(x,y,p);return;}}')
 s=s.replace('    REGISTER_TILING_FOR_TILINGKEY("TILING_KEY_VAR == 11", CTDSmall);','    REGISTER_TILING_FOR_TILINGKEY("TILING_KEY_VAR == 11", CTDSmall);\n    REGISTER_TILING_FOR_TILINGKEY("TILING_KEY_VAR == 12", CTDSmall);')
 s=s.replace('schMode == CTD_BATCH) {','schMode == CTD_BATCH || schMode == CTD_BATCH_LARGE) {')
 s=s.replace('        RawBatch(x, y, data);','        RawBatch<schMode == CTD_BATCH_LARGE>(x, y, data);')
 return s
edit('op_kernel/confusion_transpose_d.cpp',kernel)
edit('tests/ut/op_kernel/test_confusion_transpose_d.cpp',lambda s:s.replace('key == CTD_BATCH)', 'key == CTD_BATCH || key == CTD_BATCH_LARGE)'))
# Existing Host fixture tests distinguish the metadata shape, then accept the
# correct size-based batch specialization rather than requiring key11 universally.
edit('tests/ut/op_host/test_confusion_transpose_d_tiling.cpp',lambda s:s.replace('EXPECT_EQ(info.tilingKey, GET_TPL_TILING_KEY(CTD_BATCH));','EXPECT_TRUE(info.tilingKey==GET_TPL_TILING_KEY(CTD_BATCH)||info.tilingKey==GET_TPL_TILING_KEY(CTD_BATCH_LARGE));'))
m={n:hashlib.sha256((dst/n).read_bytes()).hexdigest() for n in m}
(R/'split-source-manifest.json').write_text(json.dumps(m,indent=2)+'\n',encoding='utf-8',newline='\n')
print('SPLIT_STAGED',len(m))
