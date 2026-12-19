from pathlib import Path

ROOT = Path(__file__).resolve().parent
CODE = ROOT / 'work/p2_split/code'


def edit(name, before, after):
    path = CODE / name
    text = path.read_text(encoding='utf-8')
    assert text.count(before) == 1, (name, before[:80])
    path.write_text(text.replace(before, after), encoding='utf-8', newline='\n')


edit('op_kernel/confusion_transpose_d_tiling_key.h',
     '#define CTD_BATCH 11',
     '#define CTD_BATCH 11\n#define CTD_RECT 12\n#define CTD_GRID_RECT 13')
path = CODE / 'op_kernel/confusion_transpose_d_tiling_key.h'
text = path.read_text(encoding='utf-8')
assert text.count('CTD_BYTE, CTD_BATCH') == 2
path.write_text(text.replace('CTD_BYTE, CTD_BATCH',
                           'CTD_BYTE, CTD_BATCH, CTD_RECT, CTD_GRID_RECT'),
                encoding='utf-8', newline='\n')

edit('op_kernel/confusion_transpose_d.h',
     'schMode == CTD_COMPACT || schMode == CTD_NLAST)',
     'schMode == CTD_COMPACT || schMode == CTD_NLAST || schMode == CTD_RECT)')
edit('op_kernel/confusion_transpose_d.h',
     'const uint32_t minCols = w == 32 ? 1U :',
     'constexpr bool dense = schMode == CTD_RECT || schMode == CTD_STRIDED;\n'
     '            const uint32_t minCols = w == 32 ? (dense ? 1U : 4U) :')
edit('op_kernel/confusion_transpose_d.h',
     'if (!inside && whole >= 1) {',
     'constexpr bool dense = schMode == CTD_RECT || schMode == CTD_STRIDED;\n'
     '            if (!inside && whole >= (dense ? 1U : 4U)) {')
edit('op_kernel/confusion_transpose_d.h',
     '''                if (run != 1 && pos % run == 0 && n % run == 0) {
                    if (run == 2) RectTail<uint16_t>(pos, n);
                    else RectTail<uint32_t>(pos, n);
                    indexed = false;
                } else {
                    CopyRange(pos, pos + n);
                }''',
     '''                if constexpr (dense) {
                    if (run != 1 && pos % run == 0 && n % run == 0) {
                        if (run == 2) RectTail<uint16_t>(pos, n);
                        else RectTail<uint32_t>(pos, n);
                        indexed = false;
                    } else {
                        CopyRange(pos, pos + n);
                    }
                } else {
                    CopyRange(pos, pos + n);
                }''')

edit('op_kernel/confusion_transpose_d.cpp',
     '__aicore__ inline void DispatchStrided(',
     '''static __aicore__ inline void RunRectFallback(GM_ADDR x, GM_ADDR y, const CTDCompact& p)
{
    ConfusionTransposeD<CTD_RECT, CTDCompact> op;
    op.Init(x, y, &p);
    op.Process();
}

__aicore__ inline void DispatchStrided(''')
edit('op_kernel/confusion_transpose_d.cpp',
     'REGISTER_TILING_FOR_TILINGKEY("TILING_KEY_VAR == 11", CTDSmall);',
     'REGISTER_TILING_FOR_TILINGKEY("TILING_KEY_VAR == 11", CTDSmall);\n'
     '    REGISTER_TILING_FOR_TILINGKEY("TILING_KEY_VAR == 12", CTDCompact);\n'
     '    REGISTER_TILING_FOR_TILINGKEY("TILING_KEY_VAR == 13", CTDGrid);')
edit('op_kernel/confusion_transpose_d.cpp',
     '''} else if constexpr (schMode == CTD_GRID) {
        GET_TILING_DATA_WITH_STRUCT(CTDGrid, data, tiling);
        if (data.plan.blockCount > 1 && (reinterpret_cast<uint64_t>(y) & 511U) != 0U) {
            RunCompactFallback(x, y, data.plan);''',
     '''} else if constexpr (schMode == CTD_GRID || schMode == CTD_GRID_RECT) {
        GET_TILING_DATA_WITH_STRUCT(CTDGrid, data, tiling);
        if (data.plan.blockCount > 1 && (reinterpret_cast<uint64_t>(y) & 511U) != 0U) {
            if constexpr (schMode == CTD_GRID_RECT) RunRectFallback(x, y, data.plan);
            else RunCompactFallback(x, y, data.plan);''')
edit('op_kernel/confusion_transpose_d.cpp',
     'schMode == CTD_COMPACT || schMode == CTD_NLAST) {',
     'schMode == CTD_COMPACT || schMode == CTD_NLAST || schMode == CTD_RECT) {')

edit('op_host/confusion_transpose_d_tiling.cpp',
     'template<class T>\nbool Store(',
     '''// Prediction uses aligned 512B ownership boundaries. Unknown GM bias is
// still handled correctly by either kernel; this is only a performance choice.
bool DenseRectPlan(const CTDCompact& p)
{
    if (p.axisCount < 2 || (p.runBytes != 2 && p.runBytes != 4 && p.runBytes != 8)) return false;
    const uint32_t d = p.axisCount - 1;
    if (p.extent[d] < 16 || p.srcStride[d - 1] != p.runBytes ||
        p.srcStride[d] < p.runBytes) return false;
    const uint64_t row = uint64_t(p.extent[d]) * p.runBytes;
    if (row > UINT32_MAX) return false;
    const uint32_t tail = p.extent[d - 1] % (32U / p.runBytes);
    if (p.extent[d - 1] < 4 || (tail && tail < 4)) return true;
    if (p.blockCount <= 1) return false;
    const uint64_t owners = (uint64_t(p.totalBytes) + 511) / 512;
    const uint64_t whole = owners / p.blockCount, extra = owners % p.blockCount;
    return whole * 512 % row || (extra && (whole + 1) * 512 % row);
}

template<class T>
bool Store(''')
edit('op_host/confusion_transpose_d_tiling.cpp',
     'context->SetTilingKey(GET_TPL_TILING_KEY(CTD_GRID));',
     '''const uint64_t row = uint64_t(t.extent[t.axisCount - 1]) * t.runBytes;
            const bool dense = DenseRectPlan(t) && (row & (row - 1));
            context->SetTilingKey(dense ? GET_TPL_TILING_KEY(CTD_GRID_RECT) : GET_TPL_TILING_KEY(CTD_GRID));''')
edit('op_host/confusion_transpose_d_tiling.cpp',
     'context->SetTilingKey(GET_TPL_TILING_KEY(CTD_COMPACT));',
     'context->SetTilingKey(DenseRectPlan(t) ? GET_TPL_TILING_KEY(CTD_RECT) : GET_TPL_TILING_KEY(CTD_COMPACT));')

print('STAGED_SPLIT: key2/6 lean, key12/13 dense; no CTDCompact ABI or queue changes')
