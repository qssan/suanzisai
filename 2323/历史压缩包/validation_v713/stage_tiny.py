from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parent
CODE = ROOT / 'work/p4_tiny/code'
shutil.copytree(ROOT / 'work/v712/code', CODE, dirs_exist_ok=True)


def edit(name, before, after):
    p = CODE / name;s = p.read_text(encoding='utf-8')
    assert s.count(before) == 1, (name, before[:70])
    p.write_text(s.replace(before, after), encoding='utf-8', newline='\n')


edit('op_kernel/confusion_transpose_d_tiling_key.h', '#define CTD_BATCH 11',
     '#define CTD_BATCH 11\n#define CTD_TINY 12')
p = CODE / 'op_kernel/confusion_transpose_d_tiling_key.h';s = p.read_text()
assert s.count('CTD_BYTE, CTD_BATCH') == 2
p.write_text(s.replace('CTD_BYTE, CTD_BATCH', 'CTD_BYTE, CTD_BATCH, CTD_TINY'),
             encoding='utf-8', newline='\n')
edit('op_kernel/confusion_transpose_d.cpp',
     'REGISTER_TILING_FOR_TILINGKEY("TILING_KEY_VAR == 11", CTDSmall);',
     'REGISTER_TILING_FOR_TILINGKEY("TILING_KEY_VAR == 11", CTDSmall);\n'
     '    REGISTER_TILING_FOR_TILINGKEY("TILING_KEY_VAR == 12", CTDFlat);')
edit('op_kernel/confusion_transpose_d.cpp',
     'schMode == CTD_SEED) {', 'schMode == CTD_SEED || schMode == CTD_TINY) {')
edit('op_host/confusion_transpose_d_tiling.cpp',
     '// Byte payloads widen losslessly', '''// Experimental whole-UB path for existing SmallPlan DMA shapes only.
bool TinyGatherPlan(const ConfusionTransposeDTilingData& p, uint64_t ub,
                    const CTDSmall& small, CTDFlat& f)
{
    if (p.totalBytes <= 128 || p.totalBytes > 16384 || p.axisCount < 2 || p.axisCount > 16 ||
        p.runBytes < 2 || p.runBytes % 2 || ub <= 8192) return false;
    if (SmallGatherHeight(small, static_cast<uint32_t>(p.extent[p.axisCount - 1]),
                          static_cast<uint32_t>(p.extent[p.axisCount - 2]))) return false;
    const uint32_t reads = small.groups > small.blocks ? uint32_t(small.lines) * small.blocks :
                                                       uint32_t(small.groups) * small.lines;
    if (reads < 4) return false;
    const uint64_t word = p.runBytes % 4 == 0 ? 4 : 2, words = p.totalBytes / word;
    const uint64_t capacity = ((p.totalBytes + 31) / 32 * 32);
    const uint64_t budget = std::min<uint64_t>(ub - 8192, 184U * 1024U);
    if (words > 8192 || 2 * capacity + ((words * 4 + 31) / 32 * 32) > budget) return false;
    uint64_t seed = p.runBytes / word;
    uint32_t axis = p.axisCount, group = 1;
    while (seed % 8 && axis) {
        --axis;
        const uint32_t need = 8 / static_cast<uint32_t>(seed & (0U - seed));
        group = p.extent[axis] % need == 0 ? need : static_cast<uint32_t>(p.extent[axis]);
        seed *= group;
    }
    if (seed % 8 || seed > 64) return false;
    f.totalBytes = static_cast<uint32_t>(p.totalBytes); f.wordBytes = static_cast<uint32_t>(word);
    f.rank = p.axisCount; f.runBytes = static_cast<uint32_t>(p.runBytes);
    f.kind = 2; f.seedWords = static_cast<uint32_t>(seed); f.seedAxis = axis;
    f.seedGroup = group; f.tileWords = static_cast<uint32_t>(words);
    for (uint32_t d = 0; d < p.axisCount; ++d) {
        f.extent[d] = static_cast<uint32_t>(p.extent[d]);
        f.srcStride[d] = static_cast<uint32_t>(p.srcStride[d]);
    }
    return true;
}

// Byte payloads widen losslessly''')
edit('op_host/confusion_transpose_d_tiling.cpp',
     '''    } else if (useSmall) {
        const uint32_t gatherHeight''',
     '''    } else if (useSmall && TinyGatherPlan(plan, ub, small, flat)) {
        context->SetBlockDim(1);
        if (!Store(context, flat)) return ge::GRAPH_FAILED;
        context->SetTilingKey(GET_TPL_TILING_KEY(CTD_TINY));
    } else if (useSmall) {
        const uint32_t gatherHeight''')
print('STAGED_TINY: existing DMA-only small shapes -> dedicated integer seed Gather')
