from pathlib import Path
import json,hashlib
R=Path(__file__).resolve().parent;src=R/'work/paired/code';dst=R/'work/selected/code';m=json.loads((R/'paired-source-manifest.json').read_text())
for n in m:
 p=dst/n;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes((src/n).read_bytes())
host='op_host/confusion_transpose_d_tiling.cpp';p=dst/host;s=p.read_text(encoding='utf-8');narrow=(R/'work/word2/code'/host).read_text(encoding='utf-8')
a=s.index('bool TinyGatherPlan(');b=s.index('// Byte payloads',a);x=narrow.index('bool TinyGatherPlan(');y=narrow.index('// Byte payloads',x)
s=s[:a]+narrow[x:y]+s[b:]
a=s.index('bool FlatPlan(');b=s.index('// Experimental whole-UB',a);part=s[a:b]
part=part.replace('const uint64_t chunk = std::min<uint64_t>(words, 1024);','const uint64_t chunk = 1024;')
s=s[:a]+part+s[b:];p.write_text(s,encoding='utf-8',newline='\n')
p=dst/'op_kernel/confusion_transpose_d.cpp';s=p.read_text(encoding='utf-8')
s=s.replace('Reorder(b,a,table.Get<uint32_t>(),run,outBytes)','Reorder(b,a,table.Get<uint32_t>(),word,outBytes)')
s=s.replace('Reorder(b, a, table.Get<uint32_t>(), p.run, bytes)','Reorder(b, a, table.Get<uint32_t>(), word, bytes)')
s=s.replace('words=total/word,scratch=static_cast<uint32_t>(Minimum(words,1024));','words=total/word,scratch=1024;')
a=s.index('    for(uint32_t i=0;i<p.seedWords;++i){',s.index('void RawSeedGeneral('));b=s.index('    RawScalarReady();uint32_t entries=',a)
old=s[a:b]
s=s[:a]+'''    if(p.seedWords==lanes){
        for(uint32_t i=0;i<p.seedWords;++i)index[i]=static_cast<int32_t>(i*word);
    }else{
'''+old+'''    }
'''+s[b:]
p.write_text(s,encoding='utf-8',newline='\n')
m={n:hashlib.sha256((dst/n).read_bytes()).hexdigest() for n in m}
(R/'selected-source-manifest.json').write_text(json.dumps(m,indent=2)+'\n',encoding='utf-8',newline='\n')
print('SELECTED_STAGED',len(m),'raw 12 kernels; narrowed measured route; paired iota; fixed scratch; fast seed')
