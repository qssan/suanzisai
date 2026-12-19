from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parent
CODE = ROOT / 'work/selected/code'
shutil.copytree(ROOT / 'work/p7_noinline/code', CODE, dirs_exist_ok=True)
raw = ROOT / 'work/p6_rawfast/code'
for name in ['op_host/confusion_transpose_d_tiling.cpp', 'op_kernel/confusion_transpose_d_tiling_key.h']:
    shutil.copyfile(raw / name, CODE / name)
p = CODE / 'op_host/confusion_transpose_d_tiling.cpp';s = p.read_text(encoding='utf-8')
old = '    if (reads < 4) return false;'
assert s.count(old) == 1
s = s.replace(old, '''    const bool batchSource = small.groups > small.blocks;
    const uint32_t sourceStep = batchSource ? uint32_t(small.lines) * small.blocks * small.run :
                                             small.run + small.srcGap;
    // Contiguous GM bursts and 512B-step reads already favor the DMA path.
    if (reads < 12 || (!batchSource && !small.srcGap) || sourceStep % 512 == 0) return false;''')
p.write_text(s, encoding='utf-8', newline='\n')

p = CODE / 'op_kernel/confusion_transpose_d.cpp';s = p.read_text(encoding='utf-8')
t = (raw / 'op_kernel/confusion_transpose_d.cpp').read_text(encoding='utf-8')
a = t.index('#ifndef CTD_SOFT_MOCK\n// Intrinsic forms')
b = t.index('__aicore__ inline void BatchGather(', a)
block = t[a:b]
block = block.replace('#ifndef CTD_SOFT_MOCK',
                      '#if !defined(CTD_SOFT_MOCK) && (!defined(ASCENDC_CPU_DEBUG) || ASCENDC_CPU_DEBUG != 1)')
block = block.replace('#ifdef CTD_SOFT_MOCK',
                      '#if defined(CTD_SOFT_MOCK) || (defined(ASCENDC_CPU_DEBUG) && ASCENDC_CPU_DEBUG == 1)')
s = s.replace('__aicore__ inline void BatchGather(', block + '__aicore__ inline void BatchGather(')
old = 'REGISTER_TILING_FOR_TILINGKEY("TILING_KEY_VAR == 11", CTDSmall);'
assert s.count(old) == 1
s = s.replace(old, old + '\n    REGISTER_TILING_FOR_TILINGKEY("TILING_KEY_VAR == 12", CTDFlat);\n'
                        '    REGISTER_TILING_FOR_TILINGKEY("TILING_KEY_VAR == 13", CTDFlat);')
s = s.replace('} else if constexpr (schMode == CTD_BATCH) {', '''} else if constexpr (schMode == CTD_RAW) {
        GET_TILING_DATA_WITH_STRUCT(CTDFlat, data, tiling);
        RawSeedGather(x, y, data);
    } else if constexpr (schMode == CTD_BATCH) {''')
s = s.replace('schMode == CTD_SEED) {', 'schMode == CTD_SEED || schMode == CTD_TINY) {')
p.write_text(s, encoding='utf-8', newline='\n')

p = CODE / 'tests/ut/op_kernel/test_confusion_transpose_d.cpp';s = p.read_text(encoding='utf-8')
s = s.replace('key == CTD_SEED || key == CTD_BYTE)',
              'key == CTD_SEED || key == CTD_BYTE || key == CTD_TINY || key == CTD_RAW)')
p.write_text(s, encoding='utf-8', newline='\n')

p = CODE / 'tests/ut/op_host/test_confusion_transpose_d_tiling.cpp';s = p.read_text(encoding='utf-8')
at = s.index('TEST(ConfusionTransposeDHost, RejectsWrongOutputAndWrongType)')
s = s[:at] + '''TEST(ConfusionTransposeDHost, FragmentedSmallReadUsesRawGather)
{
    Args args("ConfusionTransposeD", {Tensor<Args>({4, 16, 4, 8})}, {Tensor<Args>({4, 4, 16, 8})},
              Attrs<Args>({0, 2, 1, 3}, {4, 4, 16, 8}, true), nullptr, 32, 196608, 4096);
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(args, info));
    ASSERT_EQ(info.tilingDataSize, sizeof(CTDFlat));
    EXPECT_EQ(info.tilingKey, GET_TPL_TILING_KEY(CTD_RAW));
    EXPECT_EQ(info.blockNum, 1U);
    CTDFlat plan{};
    std::memcpy(&plan, info.tilingData.get(), sizeof(plan));
    EXPECT_EQ(plan.wordBytes, 4U);
    EXPECT_EQ(plan.runBytes, 32U);
}

''' + s[at:]
p.write_text(s, encoding='utf-8', newline='\n')
print('SELECTED_STAGED: dtype pruning + internal cold fallback + fragmented-input raw microkernel')
