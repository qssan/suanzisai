from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parent
CODE = ROOT / 'work/p6_rawfast/code'
shutil.copytree(ROOT / 'work/p5_raw/code', CODE, dirs_exist_ok=True)
p = CODE / 'op_host/confusion_transpose_d_tiling.cpp'
s = p.read_text(encoding='utf-8')
old = 'p.runBytes < 2 || p.runBytes % 2 || ub <= 8192) return false;'
assert s.count(old) == 1
s = s.replace(old, 'p.runBytes < 32 || p.runBytes % 32 || p.runBytes > 256 || ub <= 8192) return false;')
p.write_text(s, encoding='utf-8', newline='\n')
p = CODE / 'op_kernel/confusion_transpose_d.cpp'
s = p.read_text(encoding='utf-8')
a = s.index('    const uint32_t total = p.totalBytes, word = p.wordBytes;', s.index('void RawSeedGather('))
b = s.index('    set_flag(PIPE_V, PIPE_MTE3', a)
s = s[:a] + '''    const uint32_t total = p.totalBytes;
    if (!total || total > 16384 || p.runBytes % 32 || p.runBytes > 256) return;
    const uint32_t capacity = Align32(total), lanes = p.runBytes / 4;
    constexpr uint32_t base = 256;
    auto in = (__ubuf__ uint8_t*)(uint64_t(base));
    auto out = (__ubuf__ uint8_t*)(uint64_t(base + capacity));
    auto index = (__ubuf__ int32_t*)(uint64_t(base + 2 * capacity));
    copy_gm_to_ubuf_align_b8(in, (__gm__ uint8_t*)x, 0, 1, total, 0, 0, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    // A complete contiguous feature is an aligned seed: no scalar div/mod.
    for (uint32_t i = 0; i < lanes; ++i) index[i] = static_cast<int32_t>(i * 4);
    set_flag(PIPE_S, PIPE_V, EVENT_ID0); wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
    uint32_t entries = lanes;
    for (uint32_t d = p.rank; d > 0; --d) {
        RawRepeat(index, entries, p.extent[d - 1], p.srcStride[d - 1]); entries *= p.extent[d - 1];
    }
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    RawGather<uint32_t>(out, in, index, total);
''' + s[b:]
p.write_text(s, encoding='utf-8', newline='\n')

NOINLINE = ROOT / 'work/p7_noinline/code'
shutil.copytree(ROOT / 'work/p3_dtype/code', NOINLINE, dirs_exist_ok=True)
p = NOINLINE / 'op_kernel/confusion_transpose_d.cpp'
s = p.read_text(encoding='utf-8')
old = 'static __aicore__ inline void RunCompactFallback('
assert s.count(old) == 1
p.write_text(s.replace(old, 'static __aicore__ __attribute__((noinline)) void RunCompactFallback('),
             encoding='utf-8', newline='\n')
print('STAGED_RAWFAST and internal-linkage NOINLINE experiments')
