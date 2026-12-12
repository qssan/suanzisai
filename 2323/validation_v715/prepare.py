from pathlib import Path,PurePosixPath
import zipfile,json,hashlib,shutil,zlib,base64
R=Path(__file__).resolve().parent;P=R.parent
sha=lambda b:hashlib.sha256(b).hexdigest()
archive=Path('E:/gemini/validation_v715_gemini.zip');assert sha(archive.read_bytes())=='2f7c6d00ee1dd1b96406d6b41e3fdde074c039180a7fb0cb921e29265112e442'
shutil.copyfile(archive,R/'gemini-original.zip')
with zipfile.ZipFile(archive) as z:
 assert z.testzip() is None
 for n in z.namelist():
  parts=PurePosixPath(n).parts;assert parts[0]=='validation_v715_gemini' and '..' not in parts and ':' not in n
  if n.endswith('/'):continue
  p=R/'gemini'/Path(*parts[1:]);p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(z.read(n))
fp=json.loads((R/'gemini/results/candidate_fingerprints.json').read_text())
baseline=P/'ConfusionTransposeD_2323_v7.14.zip';assert sha(baseline.read_bytes())=='4e04d43b3f19df7cb0c018a35633f866d60e0d47a8389c6d9c62603a858794d4'
payload={};manifests={}
with zipfile.ZipFile(baseline) as z:
 paths=[n[5:] for n in z.namelist()];assert len(paths)==38
 for tag,cand in [('baseline',None),('c01','cand_01_padded_gather_lut'),('c02','cand_02_grouped_seed_expand')]:
  dst=R/'work'/tag/'code';m={}
  for n in paths:
   data=z.read('code/'+n) if cand is None else (R/'gemini/candidates'/cand/n).read_bytes()
   assert b'\r' not in data and data.endswith(b'\n')
   if cand is not None:assert sha(data)==fp['variants'][cand]['files'][n]
   p=dst/n;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(data);m[n]=sha(data)
  if cand:assert [n for n in paths if (dst/n).read_bytes()!=z.read('code/'+n)]==['op_kernel/confusion_transpose_d.cpp']
  manifests[tag]=m
  if cand:payload[tag]=(dst/'op_kernel/confusion_transpose_d.cpp').read_text(encoding='utf-8')
with zipfile.ZipFile(P/'validation_v714/regression-suite.zip') as z:
 for n in z.namelist():
  if n.startswith('work/') or n in ['raw_model.cpp','make_variant_model.py']:
   p=R/n;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(z.read(n))
(R/'source-manifests.json').write_text(json.dumps(manifests,indent=2)+'\n',encoding='utf-8',newline='\n')
(R/'stage-payload.b64').write_text(base64.b64encode(zlib.compress(json.dumps({'cpp':payload,'manifests':manifests}).encode(),9)).decode())
print('ORIGINAL_CANDIDATES_VERIFIED 38 EACH CPP_ONLY; TRANSFER', (R/'stage-payload.b64').stat().st_size)
