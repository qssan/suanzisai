from pathlib import Path
import hashlib,json
R=Path(__file__).resolve().parent
m=json.loads((R/'source-manifests.json').read_text())
tag='stripe_safe'
dst=R/'work'/tag/'code'
for n in m['baseline']:
 p=dst/n;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes((R/'work/fold_safe/code'/n).read_bytes())
def update(p,a,b):
 s=p.read_text();assert s.count(a)==1,a
 p.write_text(s.replace(a,b),encoding='utf-8',newline='\n')
h=dst/'op_host/confusion_transpose_d_tiling.cpp'
update(h,'''        context->SetBlockDim(1);
        if (!Store(context, flat)) return ge::GRAPH_FAILED;
        context->SetTilingKey(flat.kind''','''        // Key 5 alone uses seedWords as its output stripe length. Budget room for
        // the initial GM bias so that interior boundaries are physical 512 B lines.
        uint32_t blocks = 1;
        if (flat.kind == 0 && flat.totalBytes > 1024U * flat.wordBytes && cores > 1) {
            const uint32_t limit = std::min(cores, 32U);
            const uint32_t span = flat.totalBytes + 511U;
            const uint32_t pitch = std::max(1024U * flat.wordBytes,
                ((span + limit * 512U - 1U) / (limit * 512U)) * 512U);
            flat.seedWords = pitch / flat.wordBytes;
            blocks = (span + pitch - 1U) / pitch;
        }
        context->SetBlockDim(blocks);
        if (!Store(context, flat)) return ge::GRAPH_FAILED;
        context->SetTilingKey(flat.kind''')
k=dst/'op_kernel/confusion_transpose_d.cpp'
update(k,'''    if(GetBlockIdx())return;
    const uint32_t total=p.totalBytes,word=kPayloadBytes?(kPayloadBytes>=4?4U:2U):p.wordBytes,words=total/word,scratch=1024;''','''    const uint32_t total=p.totalBytes,word=kPayloadBytes?(kPayloadBytes>=4?4U:2U):p.wordBytes,words=total/word,scratch=1024;
    const uint32_t id=GetBlockIdx(), bias=reinterpret_cast<uint64_t>(y)&511U;
    uint32_t begin=0, end=words;
    if (p.seedWords && bias%word==0) {
        // Each internal cut is aligned in physical GM. A spare tail core may be idle.
        begin=id ? id*p.seedWords-bias/word : 0U;
        if (begin>=words) return;
        end=static_cast<uint32_t>(Minimum(words,(id+1U)*p.seedWords-bias/word));
    } else if (id) {
        // An unaligned word would straddle a cut. Let core 0 handle the entire output.
        return;
    }''')
update(k,'for(uint32_t first=0;first<words;first+=p.tileWords){','for(uint32_t first=begin;first<end;first+=p.tileWords){')
update(k,'Minimum(p.tileWords,words-first)','Minimum(p.tileWords,end-first)')
update(k,'if(!first)wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);','if(first==begin)wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);')
m[tag]={n:hashlib.sha256((dst/n).read_bytes()).hexdigest() for n in m['baseline']}
(R/'source-manifests.json').write_text(json.dumps(m,indent=2)+'\n',encoding='utf-8',newline='\n')
print(tag,m[tag]['op_kernel/confusion_transpose_d.cpp'])
