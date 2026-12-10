from pathlib import Path
import shutil
import zipfile

ROOT = Path(__file__).resolve().parent
WORK = Path((ROOT / 'v78-workdir.txt').read_text().strip())
dest = WORK / 'isolated' / 'code'
shutil.copytree(WORK / 'v76' / 'code', dest, dirs_exist_ok=True)
p = dest / 'op_kernel/confusion_transpose_d_tiling_key.h'
s = p.read_text().replace('#define CTD_SMALL 3', '#define CTD_SMALL 3\n#define CTD_FLAT 4')
s = s.replace('schMode, 2,', 'schMode, 3,').replace('CTD_COMPACT, CTD_SMALL)', 'CTD_COMPACT, CTD_SMALL, CTD_FLAT)')
p.write_text(s, newline='\n')
p = dest / 'op_kernel/confusion_transpose_d.cpp'
s = p.read_text()
v77 = (WORK / 'v77/code/op_kernel/confusion_transpose_d.cpp').read_text()
flat = v77[v77.index('// Exact byte-offset tables'):v77.index('__aicore__ inline bool SmallFlatGather')]
s = s.replace('}  // namespace NsConfusionTransposeD', flat + '}  // namespace NsConfusionTransposeD')
s = s.replace('    if constexpr (schMode == CTD_SMALL) {', '''    if constexpr (schMode == CTD_FLAT) {
        GET_TILING_DATA_WITH_STRUCT(ConfusionTransposeDTilingData, data, tiling);
        FlatGather(x, y, data);
    } else if constexpr (schMode == CTD_SMALL) {''')
p.write_text(s, newline='\n')
p = dest / 'op_host/confusion_transpose_d_tiling.cpp'
s = p.read_text()
helper = '''// Keep the established matrix kernel and dense-feature DMA paths unchanged.
// Flat Gather has its own specialization so its buffers and registers cannot
// enlarge the existing CTD_SMALL/CTD_COMPACT kernel specializations.
bool FlatPlan(const ConfusionTransposeDTilingData& p, uint64_t ub, const CTDSmall* small)
{
    if (p.axisCount < 2 || p.totalBytes < 128 || p.totalBytes > kGrain ||
        p.runBytes < 2 || p.runBytes % 2 || p.runBytes % 32 == 0) return false;
    if (!small && p.axisCount < 3 && p.runBytes < 32) return false;
    const uint64_t pitch = (p.runBytes + 31) / 32 * 32;
    const uint64_t count = p.totalBytes / p.runBytes;
    const uint64_t word = p.runBytes % 4 == 0 ? 4 : 2;
    const uint64_t output = count * pitch;
    const uint64_t needed = (p.totalBytes + 31) / 32 * 32 + output + output / word * 4;
    const uint64_t reserve = std::min(kUbReserve, ub / 16 / kAlign * kAlign);
    if (count > 4095 || needed > ub - reserve || needed > 188U * 1024U) return false;
    if (small) {
        const uint32_t d = p.axisCount - 1;
        const uint32_t rows = static_cast<uint32_t>(p.extent[d]);
        const uint32_t cols = static_cast<uint32_t>(p.extent[d - 1]);
        if (small->run < 32 && small->lines >= 5 && uint64_t(small->groups) * cols <= 4095) {
            uint32_t height = rows;
            if (rows % 8) {
                if (rows > 64) return true;
                const uint32_t align = small->run % 4 ? 16 : 8;
                height = (rows + align - 1) / align * align;
            }
            const uint64_t out = uint64_t(height) * cols * small->groups * small->run;
            const uint64_t gather = (p.totalBytes + 31) / 32 * 32 + (out + 31) / 32 * 32 +
                                    (out / word * 4 + 31) / 32 * 32;
            if (gather <= small->tile) return false;
        }
    }
    return true;
}

'''
s = s.replace('template<class T>\nbool Store', helper + 'template<class T>\nbool Store')
s = s.replace('    if (SmallPlan(plan, ub, small)) {', '''    const bool useSmall = SmallPlan(plan, ub, small);
    if (FlatPlan(plan, ub, useSmall ? &small : nullptr)) {
        if (!Store(context, plan)) return ge::GRAPH_FAILED;
        context->SetTilingKey(GET_TPL_TILING_KEY(CTD_FLAT));
    } else if (useSmall) {''')
p.write_text(s, newline='\n')
with zipfile.ZipFile(WORK / 'isolated.zip', 'w', zipfile.ZIP_DEFLATED) as z:
    for p in sorted(dest.rglob('*')):
        if p.is_file(): z.writestr(p.relative_to(WORK).as_posix(), p.read_bytes())
print(WORK / 'isolated.zip')
