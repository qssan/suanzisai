from pathlib import Path
import hashlib,json
R=Path(__file__).resolve().parent;m=json.loads((R/'source-manifests.json').read_text())
old='index[start+i]=static_cast<int32_t>(first+start+i)*step;'
new='index[start+i]=static_cast<int32_t>(uint32_t(first+start+i)*static_cast<uint32_t>(step));'
for src,tag in [('fold','fold_safe'),('mix','mix_safe')]:
 dst=R/'work'/tag/'code'
 for n in m['baseline']:
  p=dst/n;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes((R/'work'/src/'code'/n).read_bytes())
 p=dst/'op_kernel/confusion_transpose_d.cpp';s=p.read_text(encoding='utf-8');assert s.count(old)==1;s=s.replace(old,new);p.write_text(s,encoding='utf-8',newline='\n')
 m[tag]={n:hashlib.sha256((dst/n).read_bytes()).hexdigest() for n in m['baseline']}
(R/'source-manifests.json').write_text(json.dumps(m,indent=2)+'\n',encoding='utf-8',newline='\n');print('SAFE_CANDIDATES_STAGED')
