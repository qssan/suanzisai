from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parent
CODE = ROOT / 'work/p3_dtype/code'
shutil.copytree(ROOT / 'work/v712/code', CODE, dirs_exist_ok=True)


def edit(name, before, after):
    p = CODE / name
    s = p.read_text(encoding='utf-8')
    assert s.count(before) == 1, (name, before[:60])
    p.write_text(s.replace(before, after), encoding='utf-8', newline='\n')


edit('op_kernel/confusion_transpose_d.h', 'using namespace AscendC;\n', '''using namespace AscendC;

// The standalone mock has no DTYPE_X and tests runtime dtypes in one binary.
// Every native CANN specialization supplies the actual input element type.
#ifdef DTYPE_X
constexpr uint32_t kPayloadBytes = sizeof(DTYPE_X);
#else
constexpr uint32_t kPayloadBytes = 0;
#endif

__aicore__ inline bool IsByteRun(uint64_t run)
{
    if constexpr (kPayloadBytes >= 2) return false;
    return run == 1;
}

__aicore__ inline uint32_t PackedWord(uint32_t run)
{
    if constexpr (kPayloadBytes >= 4) return 4;
    return run % 4 == 0 ? 4 : 2;
}
''')
path = CODE / 'op_kernel/confusion_transpose_d.h'
s = path.read_text(encoding='utf-8')
s = s.replace('const uint32_t word = run == 2 ? 2 : 4, budget',
              'const uint32_t word = kPayloadBytes >= 4 ? 4 : (run == 2 ? 2 : 4), budget')
s = s.replace('word = run == 2 ? 2 : 4;',
              'word = kPayloadBytes >= 4 ? 4 : (run == 2 ? 2 : 4);')
s = s.replace('run == 1 ? 0 : size', 'IsByteRun(run) ? 0 : size')
s = s.replace('run != 1 && !indexed', '!IsByteRun(run) && !indexed')
s = s.replace('if (run == 1) Band<uint8_t>',
              'if constexpr (kPayloadBytes >= 4) Band<uint32_t>(src_, pos, rows, p_->srcStride[d], cols);\n'
              '                else if (IsByteRun(run)) Band<uint8_t>')
s = s.replace('if (run != 1 && pos % run', 'if (!IsByteRun(run) && pos % run')
s = s.replace('if (run == 2) RectTail<uint16_t>(pos, n);',
              'if constexpr (kPayloadBytes >= 4) RectTail<uint32_t>(pos, n);\n'
              '                    else if (run == 2) RectTail<uint16_t>(pos, n);')
path.write_text(s, encoding='utf-8', newline='\n')

edit('op_kernel/confusion_transpose_d.cpp',
     'return run == 1 ? 1 : (run % 4 == 0 ? 4 : 2);',
     'return IsByteRun(run) ? 1 : PackedWord(run);')
path = CODE / 'op_kernel/confusion_transpose_d.cpp'
s = path.read_text(encoding='utf-8')
s = s.replace('run == 1', 'IsByteRun(run)').replace('run != 1', '!IsByteRun(run)')
s = s.replace('word = run % 4 == 0 ? 4 : 2,', 'word = PackedWord(run),')
s = s.replace('(run % 4 != 0) ? 16U : 8U', '(kPayloadBytes >= 4 || run % 4 == 0) ? 8U : 16U')
s = s.replace('word=p.wordBytes', 'word=(kPayloadBytes >= 4 ? 4U : p.wordBytes)')
s = s.replace('word = p.wordBytes', 'word = kPayloadBytes >= 4 ? 4U : p.wordBytes')
s = s.replace('word = p.ubLine,', 'word = kPayloadBytes >= 4 ? 4U : p.ubLine,')
path.write_text(s, encoding='utf-8', newline='\n')
edit('op_kernel/confusion_transpose_d.cpp', '''        GET_TILING_DATA_WITH_STRUCT(CTDFlat, data, tiling);
        ByteGather(x, y, data);''', '''        if constexpr (kPayloadBytes == 0 || kPayloadBytes == 1) {
            GET_TILING_DATA_WITH_STRUCT(CTDFlat, data, tiling);
            ByteGather(x, y, data);
        }''')
print('STAGED_DTYPE: device only; Host, ABI, keys and event ordering unchanged')
