from pathlib import Path
import hashlib,json
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
rows={}
for p in Path('.').glob('prof_*/OPPROF*/dump/aicore_binary.o'):
 tag=p.parts[0][5:];folder=Path(tag.replace('i64_','').replace('attn_',''))/'code/build/op_kernel/ascendc_kernels/binary/ascend910b/confusion_transpose_d'
 ids=[a for a in folder.glob('*.o') if sha(a)==sha(p)]
 assert len(ids)==1
 rows[tag]=[json.loads(ids[0].with_suffix('.json').read_bytes())['supportInfo']['inputs'][0]['dtype'],sha(p)]
print(json.dumps(rows))
