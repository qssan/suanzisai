from pathlib import Path
import json,hashlib
R=Path(__file__).resolve().parent
m=json.loads((R/'source-manifests.json').read_text())
tag='dense_safe'
dst=R/'work'/tag/'code'
for n in m['baseline']:
 p=dst/n;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes((R/'work/stripe_safe/code'/n).read_bytes())
h=dst/'op_host/confusion_transpose_d_tiling.cpp'
s=h.read_text()
old='''      uint64_t tile = std::min(words, (available - input - scratch) / (word + 4));
      tile -= tile % (32 / word);
      if (tile < 32 / word) return false;'''.replace('\n  ','\n').lstrip()
assert s.count(old)==1
s=s.replace(old,'''// Reserve whole DMA blocks, but keep the exact number of valid words when
    // the final partial block fits. Rounding down first forces a tiny second Gather.
    const uint64_t capacity = (available - input - scratch) / (word + 4);
    const uint64_t aligned = capacity - capacity % (32 / word);
    if (!aligned) return false;
    const uint64_t tile = std::min(words, aligned);''')
h.write_text(s,encoding='utf-8',newline='\n')
m[tag]={n:hashlib.sha256((dst/n).read_bytes()).hexdigest() for n in m['baseline']}
(R/'source-manifests.json').write_text(json.dumps(m,indent=2)+'\n',encoding='utf-8',newline='\n')
print(tag,m[tag]['op_host/confusion_transpose_d_tiling.cpp'])
