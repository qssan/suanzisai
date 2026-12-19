from restore import *
q=r.parent/'round4/cases'
t='WideCore'
f={n:(q/'DirectCore/code'/n).read_bytes() for n in orig}
name='op_kernel/confusion_transpose_d.h'
s=f[name].decode()
a=s.index('        // With powers of two')
b=s.index('        const uint32_t size = h * w;',a)
s=s[:a]+"""        // Prefer a wider DMA when the row tile can still hold at least 128 rows.
        const bool bytes = IsByteRun(run);
        const uint32_t factor = bytes ? 4U : (word == 2 ? 6U : 5U);
        const uint32_t keep = slots_ * 1024U;
        if (budget < keep + factor * 1024U) return;
        const uint32_t avail = budget - keep;
        const uint32_t area =
            (run != 2 && avail >= factor * 32768U) ? 32768U :
            avail >= factor * 16384U ? 16384U :
            avail >= factor * 8192U ? 8192U :
            avail >= factor * 4096U ? 4096U :
            avail >= factor * 2048U ? 2048U : 1024U;
        const uint64_t bound = bytes ? rows * 2U - 1U : rows;
        const uint32_t tall = bound >= 1024 ? 1024U : bound >= 512 ? 512U :
                              bound >= 256 ? 256U : bound >= 128 ? 128U : bound >= 64 ? 64U : 32U;
        const uint32_t target = tall < 128U ? tall : 128U;
        const uint64_t demand = whole * run;
        const uint32_t shift = (demand > 64 && area >= target * 128U) ? 7U :
                               (demand > 32 && area >= target * 64U) ? 6U : 5U;
        const uint32_t w = 1U << shift;
        const uint32_t h = tall < (area >> shift) ? tall : (area >> shift);
"""+s[b:]
f[name]=s.encode()
for n,b in f.items():
 dest=q/t/'code'/n
 dest.parent.mkdir(exist_ok=True,parents=True)
 if dest.exists():assert dest.read_bytes()==b
 else:dest.write_bytes(b)
(r/(t+'.patch')).write_bytes(diff(f))
print(t,tree(f))
