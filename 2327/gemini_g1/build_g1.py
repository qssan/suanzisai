from pathlib import Path
import sys, re, zipfile, io, hashlib, subprocess
sys.dont_write_bytecode = True

D = Path(__file__).resolve().parent
ROOT = D.parents[1]
S6 = D.parent / 'stage6_v62'
S4 = D.parent / 'stage4_v61'
H = 'code/op_kernel/multilabel_margin_loss.h'
T = 'code/op_host/multilabel_margin_loss_tiling.cpp'

OLD_BF_BLOCK = '''    if (!wide) {
        if (bf) {
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            CastImpl<float, bfloat16_t>(expanded, (__ubuf__ bfloat16_t*)x, RoundMode::CAST_NONE, totalElems);
            set_flag(PIPE_V, PIPE_S, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
        } else {
            auto fp16 = (__ubuf__ half*)x;
            for (uint32_t i=0; i<totalElems; ++i) vals[i]=static_cast<float>(fp16[i]);
        }
    }'''

# 50/50-proven paired 32-bit unpack for both BF16 and FP16 (zero PIPE_V / CastImpl dependency!)
NEW_BF_BLOCK = '''    if (!wide) {
        auto pairs = (__ubuf__ uint32_t*)x;
        uint32_t j = 0U;
        for (; j + 1U < totalElems; j += 2U) {
            const uint32_t pair = pairs[j >> 1];
            const uint16_t lo = static_cast<uint16_t>(pair);
            const uint16_t hi = static_cast<uint16_t>(pair >> 16);
            vals[j] = bf ? TinyBf16ToFloat(lo) : TinyHalfToFloat(lo);
            vals[j + 1U] = bf ? TinyBf16ToFloat(hi) : TinyHalfToFloat(hi);
        }
        if (j < totalElems) {
            const uint16_t lo = ((__ubuf__ uint16_t*)x)[j];
            vals[j] = bf ? TinyBf16ToFloat(lo) : TinyHalfToFloat(lo);
        }
    }'''

def patch_zip(src_zip, out_zip, tag):
    with zipfile.ZipFile(src_zip) as z:
        files = {n: z.read(n) for n in z.namelist()}
    h = files[H].decode('utf-8')
    assert h.count(OLD_BF_BLOCK) == 1, f'Anchor missing in {src_zip.name}'
    h = h.replace(OLD_BF_BLOCK, NEW_BF_BLOCK, 1)
    assert 'CastImpl<' not in h, 'CastImpl still present!'
    # Verify no non-static free noinline
    for line in h.splitlines():
        if '__attribute__((noinline))' in line and '__aicore__' in line:
            assert line.startswith('    ') or line.startswith('static '), f'Bad free noinline: {line}'
    files[H] = h.encode('utf-8')

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w') as z:
        for n, data in sorted(files.items()):
            assert b'\r' not in data, f'CR in {n}'
            z.writestr(zipfile.ZipInfo(n), data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    out_zip.write_bytes(buf.getvalue())

    out_dir = D / tag
    with zipfile.ZipFile(out_zip) as z:
        assert z.testzip() is None and len(z.namelist()) == 38
        assert sum(z.read(n).count(b'REGISTER_TILING_DEFAULT(') for n in z.namelist()) == 1
        z.extractall(out_dir)

    print(f'BUILT: {out_zip.name} ({out_zip.stat().st_size} B) sha256={hashlib.sha256(out_zip.read_bytes()).hexdigest()}')
    chk = ROOT / '2323' / '历史压缩包' / 'validation_v722_gemini' / 'check_bisheng_cce.py'
    subprocess.run([sys.executable, '-X', 'utf8', str(chk), str(out_dir / 'code')], check=True)

if __name__ == '__main__':
    patch_zip(S6 / '2327_S6A_SLIM_ELF_ZERO_TPIPE_C128_CLEAN38.zip', D / '2327_G1A_FIXED_S6A_CLEAN38.zip', 'G1A')
    patch_zip(S6 / '2327_S6B_BIG_BATCH_PIPELINE_CLEAN38.zip', D / '2327_G1B_FIXED_S6B_CLEAN38.zip', 'G1B')
