from prepare716 import *
d=paths(W/'lean'/'code')
h='op_host/confusion_transpose_d_tiling.cpp'
s=d[h].decode()
def edit(a,b):
 global s
 assert s.count(a)==1,a
 s=s.replace(a,b)
edit('''    if (small && SmallGatherHeight(*small, static_cast<uint32_t>(p.extent[p.axisCount - 1]),
                                   static_cast<uint32_t>(p.extent[p.axisCount - 2]), wordHint)) return false;''',
'''    const bool smallGather = small && SmallGatherHeight(*small,
        static_cast<uint32_t>(p.extent[p.axisCount - 1]),
        static_cast<uint32_t>(p.extent[p.axisCount - 2]), wordHint);
    // Hundreds of sub-block rows otherwise require hundreds of short writes.
    // Preserve the small kernel when it already has an unpadded height.
    if (smallGather && (p.axisCount != 2 || p.extent[0] < 256 ||
                        p.extent[1] % 8 == 0 || p.extent[1] * p.runBytes >= 32)) return false;''')
edit('if (seed % 8 == 0 && seed <= 64 && 2 * input','if (!smallGather && seed % 8 == 0 && seed <= 64 && 2 * input')
edit('const bool cheapRow = row >= 32','const bool cheapRow = smallGather || row >= 32')
edit('if (p.runBytes >= 64) return false;\n    const uint64_t chunk','if (smallGather || p.runBytes >= 64) return false;\n    const uint64_t chunk')
d[h]=s.encode()
stage('span',d)
payload('span',d)
print('sha',fingerprint(d))
import difflib
for tag,src in [('lean',paths(W/'lean'/'code')),('v714',base),('v715',cur)]:
 diff=''.join(''.join(difflib.unified_diff(src[n].decode().splitlines(True),d[n].decode().splitlines(True),'a/'+n,'b/'+n)) for n in sorted(d) if src[n]!=d[n])
 (R/('span-from-'+tag+'.patch')).write_bytes(diff.encode())
