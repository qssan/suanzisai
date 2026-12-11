from pathlib import Path
import json,hashlib
R=Path(__file__).resolve().parent;src=R/'work/broad/code';dst=R/'work/paired/code';m=json.loads((R/'broad-source-manifest.json').read_text())
for n in m:
 p=dst/n;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes((src/n).read_bytes())
p=dst/'op_kernel/confusion_transpose_d.cpp';s=p.read_text(encoding='utf-8')
s=s.replace('Reorder(b,a,table.Get<uint32_t>(),run,outBytes)','Reorder(b,a,table.Get<uint32_t>(),word,outBytes)')
s=s.replace('Reorder(b, a, table.Get<uint32_t>(), p.run, bytes)','Reorder(b, a, table.Get<uint32_t>(), word, bytes)')
old='''            RawIota<int32_t>(index+start,static_cast<int32_t>((first+start)*word),static_cast<int32_t>(word),n);
            RawIota<float>(pos,static_cast<float>(static_cast<int32_t>(first+start))+0.5f,1.0f,n);'''
new='''            for(uint32_t i=0;i<8;++i){index[start+i]=static_cast<int32_t>((first+start+i)*word);pos[i]=static_cast<float>(static_cast<int32_t>(first+start+i))+0.5f;}
            RawScalarReady();
            for(uint32_t at=8;at<n;at*=2){
                const int32_t more=static_cast<int32_t>(Minimum(at,n-at));
                AddsImpl<int32_t>(index+start+at,index+start,static_cast<int32_t>(at*word),more);
                AddsImpl<float>(pos+at,pos,static_cast<float>(static_cast<int32_t>(at)),more);pipe_barrier(PIPE_V);
            }'''
assert s.count(old)==1;s=s.replace(old,new)
s=s.replace('''        // All prior vector reads finish before the next scalar iota overwrites LUT.
        set_flag(PIPE_V,PIPE_S,EVENT_ID0);wait_flag(PIPE_V,PIPE_S,EVENT_ID0);''','''        // RawWrite waits MTE3->S, after its V->MTE3 dependency: no live LUT reads remain.''')
p.write_text(s,encoding='utf-8',newline='\n')
m={n:hashlib.sha256((dst/n).read_bytes()).hexdigest() for n in m}
(R/'paired-source-manifest.json').write_text(json.dumps(m,indent=2)+'\n',encoding='utf-8',newline='\n')
print('PAIRED_STAGED',len(m))
