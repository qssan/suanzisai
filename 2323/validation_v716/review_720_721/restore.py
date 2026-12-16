from audit_inputs import *
import difflib,re
def apply(patch):
 files=orig.copy()
 lines=patch.decode().splitlines(True)
 i=0
 while i<len(lines):
  m=re.match(r'^--- a/([^ \t\n]+)',lines[i]);n=m[1];i+=1
  assert re.match(r'^\+\+\+ b/([^ \t\n]+)',lines[i])[1]==n and n in orig and n.endswith(('.h','.cpp'))
  i+=1;old=orig[n].decode().splitlines(True);out=[];prev=0
  while i<len(lines) and lines[i].startswith('@@ '):
   a,b,c,e=re.match(r'@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@',lines[i]).groups();i+=1
   a=int(a)-1;assert prev<=a
   out.extend(old[prev:a]);prev=a;start=len(out);assert start==int(c)-1
   while i<len(lines) and not lines[i].startswith(('@@ ','--- a/')):
    s=lines[i];i+=1;assert s[0] in ' +-'
    if s[0] in ' -':assert old[prev]==s[1:];prev+=1
    if s[0] in ' +':out.append(s[1:])
   assert prev-a==int(b or 1) and len(out)-start==int(e or 1)
  files[n]=''.join(out+old[prev:]).encode()
 return files
def diff(f):
 return ''.join(''.join(difflib.unified_diff(orig[n].decode().splitlines(True),f[n].decode().splitlines(True),'a/'+n,'b/'+n)) for n in sorted(f) if f[n]!=orig[n]).encode()
def sources():
 rows=[];know={}
 for v in [720,721]:
  z=zipfile.ZipFile(d/f'validation_v{v}_gemini.zip')
  for n in sorted(z.namelist()):
   if not n.endswith('/manifest.json'):continue
   meta=json.loads(z.read(n));t=n.split('/')[1];p=z.read(n.replace('manifest.json','changes.patch'))
   files=apply(p)
   assert tree(files)==meta['tree_sha256'] and all(b'\r' not in b and b.endswith(b'\n') for b in files.values()),t
   if t in know:assert files==know[t]
   know[t]=files
   rows.append(dict(v=v,id=t,tree=tree(files),patch_match=h(p)==meta['patch_sha256'],canonical_match=h(diff(files))==meta['patch_sha256'],files=','.join(meta['changed'])))
 write('patches.csv',rows)
 return know
if __name__=='__main__':
 fs=sources();print(len(fs),'trees',len(set(tree(f) for f in fs.values())))
 for tag in ['V21_CHAMP32K','V21_CHAMP16K','M1110_T02a','M1111','M1110']:
  target=r.parent/'round4/cases'/tag/'code'
  for n,b in fs[tag].items():
   dest=target/n
   if dest.exists():assert dest.read_bytes()==b
   else:dest.parent.mkdir(exist_ok=True,parents=True);dest.write_bytes(b)
 print('checked')
