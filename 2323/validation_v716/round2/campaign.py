"""Read-only progress checker and pair planner for the 2323 Gemini campaign."""
from pathlib import Path
import csv,hashlib,itertools,json,re,sys,zipfile
from collections import Counter,defaultdict
R=Path(__file__).resolve().parent
TASKS=[f'G{i:02d}{a}' for i in range(1,25) for a in 'ABCD']
def sha(b):return hashlib.sha256(b).hexdigest()
def load(p):return json.loads(p.read_bytes())
def evidence(p):return p.is_file() and p.stat().st_size>0
def check_bundle():
 for line in (R/'KIT_SHA256.txt').read_text(encoding='utf8').splitlines():
  h,n=line.split('  ',1)
  if sha((R/n).read_bytes())!=h:raise SystemExit('Modified input '+n)
 for p in [*R.glob('Confusion*.zip'),*(R/'history').glob('*.zip')]:
  with zipfile.ZipFile(p) as z:
   if z.testzip() is not None or len(z.namelist())!=38:raise SystemExit('Broken archive '+p.name)
 print('Verified immutable inputs')
def state(tag):
 p=R/'evidence'/tag
 if not (p/'record.json').exists():return 'TODO','missing record'
 try:
  v=load(p/'record.json');s=v['state']
  if s not in ('ready','rejected','blocked'):return 'WIP','state'
  if not all(evidence(p/n) for n in ('report.md','run.log')):return 'WIP','missing report or log'
  if not all(v.get(k) for k in ('hypothesis','command','finding')):return 'WIP','missing explanation'
  if s=='blocked':return 'BLOCKED',v['finding'][:100]
  if not evidence(p/'metrics.json') or not load(p/'metrics.json'):return 'WIP','metrics'
  if s=='rejected':
   return ('REJECTED','') if evidence(p/'counterexample.json') else ('WIP','counterexample')
  if int(tag[1:3])>18:
   if not any(t.is_file() and t.suffix in ('.py','.cpp','.cc') and t.stat().st_size>0 for t in (p/'src').rglob('*')):return 'WIP','source'
   if not evidence(p/'negative.json'):return 'WIP','negative control'
   return 'TOOL',''
  c=R/'cases'/tag
  m=load(c/'manifest.json')
  patch=(c/'changes.patch').read_bytes()
  if not m['changed'] or not patch or sha(patch)!=m['patch_sha256']:return 'WIP','patch'
  files={f.relative_to(c/'code').as_posix():sha(f.read_bytes()) for f in (c/'code').rglob('*') if f.is_file()}
  tree=sha(json.dumps(files,sort_keys=True,separators=(',',':')).encode())
  if len(files)!=38 or tree!=m['tree_sha256']:return 'WIP','tree drift'
  def passed(f):
   r=load(f);a=r['params']
   return r['source']==tree and r['complete'] and a['suite'] in ('train','all') and not a['key'] and a['cores']==40 and a['ub']==196608 and a['x']==a['y']==None and r.get('replayed')==500
  if not any(passed(f) for f in (c/'results'/tree[:12]).glob('*/result.json')):return 'WIP','default 500 replay'
  if not evidence(p/'queue.jsonl') or len([json.loads(x) for x in (p/'queue.jsonl').read_text(encoding='utf8').splitlines() if x.strip()])<10:return 'WIP','board queue'
  return 'CANDIDATE',tree
 except (KeyError,ValueError,TypeError,AttributeError,OSError) as e:return 'WIP',str(e)
def main():
 check_bundle()
 if sys.argv[1:]==['check']:return
 states={n:state(n) for n in TASKS}
 duplicates=defaultdict(list)
 for n,(s,c) in states.items():
  if s=='CANDIDATE':duplicates[c].append(n)
 for tags in duplicates.values():
  for n in tags[1:]:states[n]=('WIP','duplicate tree '+tags[0])
 if sys.argv[1:2]==['pairs']:
  tags=sys.argv[2:]
  if len(tags)!=12 or len(set(tags))!=12 or not all(states.get(t,('?',))[0]=='CANDIDATE' for t in tags):
   raise SystemExit('Supply twelve distinct, checked candidate IDs')
  with (R/'pairs.csv').open('x',encoding='utf8',newline='') as f:
   w=csv.writer(f);w.writerow(['left','right','shared_files','state'])
   for l,r in itertools.combinations(tags,2):
    files=lambda n:set(load(R/'cases'/n/'manifest.json')['changed'])
    w.writerow([l,r,' '.join(sorted(files(l)&files(r))),'inspect'])
  print('66 pairs. File overlap alone does not prove a conflict.')
 with (R/'progress.csv').open('w',encoding='utf8',newline='') as f:
  w=csv.writer(f);w.writerow(['task','state','detail'])
  for tag,(s,c) in states.items():w.writerow([tag,s,c])
 print(dict(Counter(s for s,c in states.values())))
 print('Next:',[t for t,(s,c) in states.items() if s in ('TODO','WIP')][:8])
 print('Evidence checks only. Review diffs, coverage, safety and timings independently.')
if __name__=='__main__':main()
