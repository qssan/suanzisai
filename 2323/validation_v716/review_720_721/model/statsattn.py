import sys,hashlib,json,csv,collections
from pathlib import Path
def audit(t):
 q=Path('model_'+t)
 results=json.loads((q/'checks.json').read_bytes())
 assert len(results)==(1 if t.startswith("attn_") else 14) and Path(t+'.sim').read_text().strip()=='0' and ("MODEL_PASS "+str(len(results))) in Path(t+'.simlog').read_text()
 p=next(Path('prof_'+t).glob('OPPROF*'))
 first=(q/'suite.txt').read_text().splitlines()[0].split('/')[-1]
 binary=hashlib.sha256((p/'dump/aicore_binary.o').read_bytes()).hexdigest()
 entry=[]
 for n in sorted((p/'simulator').glob('core*/*_instr_exe.csv')):
  counter=collections.Counter()
  for row in csv.DictReader(n.open()):
   k=row['instr'];num=int(row['call_count'])
   counter[k]+=num
   counter['_all']+=num
   counter['_pipe_'+row['pipe']]+=num
  entry.append((n.parent.name,counter))
 assert entry
 return dict(checks=results,first=first,binary=binary,cores=len(entry),stats=entry)
data={t:audit(t) for t in sys.argv[1:]}
assert all(item['checks']==next(iter(data.values()))['checks'] for item in data.values())
print(json.dumps(data))
