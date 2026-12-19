from pathlib import Path
import hashlib,json,zipfile,shutil
R=Path(__file__).resolve().parent;P=R.parent
read=lambda n:json.loads((R/n).read_text(encoding='utf-8'))
write=lambda n,v:(R/n).write_text(json.dumps(v,indent=2,ensure_ascii=False)+'\n',encoding='utf-8',newline='\n')
source=Path('E:/gemini/validation_v714_gemini.zip')
hs=hashlib.sha256(source.read_bytes()).hexdigest()
assert hs=='5a8a313c13aa52213c503918cb52fe666ea74942456e721ae2e9d2abc6b51a14'
shutil.copyfile(source,R/'gemini-original.zip')
out={}
with zipfile.ZipFile(source) as z,zipfile.ZipFile(P/'ConfusionTransposeD_2323_v7.13.zip') as b:
 assert z.testzip() is None
 fp=json.loads(z.read('validation_v714_gemini/results/candidate_fingerprints.json'))
 for cand,tag in [('cand_01_key1_strided','r01_key1'),('cand_02_key2_compact','r02_key2'),('cand_03_p0_flat','r03_flat'),('cand_04_p0_row','r04_row'),('cand_05_p0_batch','r05_batch')]:
  pre='validation_v714_gemini/candidates/'+cand+'/'
  data={n[len(pre):]:z.read(n) for n in z.namelist() if n.startswith(pre) and not n.endswith('/')}
  assert len(data)==38 and set(data)=={n[5:] for n in b.namelist() if not n.endswith('/')}
  actual={n:hashlib.sha256(v).hexdigest() for n,v in data.items()}
  assert {n:h for n,h in actual.items() if data[n]!=b.read('code/'+n)}==fp['candidates'][cand]['changed_files']
  assert all(b'\r' not in v and v.endswith(b'\n') for v in data.values())
  ours=read(tag+'-source-manifest.json')
  out[cand]={'files':38,'lf_pass':True,'declared_changed_hashes_verified':True,'exact_match_to_reconstruction':actual==ours,'differing_files_vs_reconstruction':[n for n in actual if actual[n]!=ours[n]],'original_native_tested':False}
write('original-candidate-verification.json',out)
v=read('gemini-provenance.json');v.update({'original_patches_received':True,'original_archive_received_at':'2026-12-12','original_archive_path':str(source),'original_archive_sha256':hs,'original_archive_bytes':source.stat().st_size,'prior_report_only_state':'At V7.14 development/build time the original candidates were unavailable. Native measurements remain attributed to independent reconstructions.','original_candidate_validation':'38 paths, LF and declared changed-file hashes independently checked; no original CANN build or native replay this turn.'})
write('gemini-provenance.json',v)
p=read('package.json');p.update({'judge_status':'Pass','judge_score':53.70,'judge_rank':270,'judge_timestamp':'2026/12/12 00:30:49','judge_public_us':[4.88,3.80,6.10,4.43,4.39],'judge_source':'User screenshot and explicit score correction: 53.70, not 53.07. Version attribution follows the latest V7.14 submission context.'});write('package.json',p)
s=read('status.json');s['judge']='Pass / 53.70, rank270, 2026/12/12 00:30:49 (user screenshot and correction)';write('status.json',s)
report=R/'README.md';s=report.read_text(encoding='utf-8')
s=s.replace('CANNJudge 状态 **Pending**。','CANNJudge 状态 **Pass，53.70分，Rank270**（2026/12/12 00:30:49，用户截图及更正）。')
marker='## 2026-12-12 评测与原始交接补记'
assert marker not in s
s+='''\n## 2026-12-12 评测与原始交接补记

- 用户截图及明确更正：V7.14 **Pass，53.70分，Rank270，2026/12/12 00:30:49**；公开点4.88/3.80/6.10/4.43/4.39 µs。53.07是读取错误，正确值为53.70；相对V7.13提高0.64，距历史最高V7.9的53.78差0.08。
- 本次已收到并核验Gemini原始ZIP，330,358 B，SHA256 `5a8a313c13aa52213c503918cb52fe666ea74942456e721ae2e9d2abc6b51a14`，归档为gemini-original.zip。五个原始候选均38路径、LF及声明的改动文件hash通过核验。
- 只有cand03 Flat与独立重建版本逐字节完全一致；其余四个各有一个文件不同，特别是cand05的Host排除条件更宽。不能将既有重建版硬件结果直接署名为原始候选上板结果。此前“未收到”描述的是V7.14开发时状态，完整实验记录保留。
- 下一轮给Gemini的独立算法任务见GEMINI_NEXT_TASK.md。正式源码与提交ZIP完全未改。
'''
report.write_text(s,encoding='utf-8',newline='\n')
log=P.parent/'ICT/OPTIMIZATION_LOG.md';s=log.read_text(encoding='utf-8');lines=s.splitlines()
i=next(i for i,x in enumerate(lines) if '| `v7.14` |' in x)
lines[i]='| **2323 `ConfusionTransposeD`** | `v7.14` | `2026/12/12 00:30:49` | **Pass** | **53.70** | 270 | 4.88 / 3.80 / 6.10 / 4.43 / 4.39 | User screenshot and explicit score correction; +0.64 vs v7.13, -0.08 vs historical v7.9; ZIP unchanged |'
s='\n'.join(lines)+'\n'
s+='''
### [GPT Turn] 2323 v7.14 Judge result and original Gemini handoff - 2026-12-12 Asia/Shanghai

- Corrected screenshot reading using explicit user clarification: **53.70**, not53.07. Latest V7.14 Pass,rank270,2026/12/12 00:30:49;public1-5 4.88/3.80/6.10/4.43/4.39us. +0.64 vsV7.13; historical bestV7.9 53.78 remains0.08 higher. Updated Scoreboard/package/status/README; no code,ZIP or timing-data changes.
- Received E:/gemini/validation_v714_gemini.zip:330358B,SHA2565a8a313c13aa52213c503918cb52fe666ea74942456e721ae2e9d2abc6b51a14,205entries,CRCpass. Archived undervalidation_v714/gemini-original.zip. Each originalcandidate38baselinepaths,LF anddeclared changed-file hashes verified. Onlycand03 exactlymatches its reconstruction; cand01/02/04/05 differinonefileeach. cand05 originalFlat exclusionisbroader. Existing native results remain attributedto reconstruction; original CANN/native replaynotperformedthisadvisoryturn.
- Prepared independent Gemini taskGEMINI_NEXT_TASK.md basedonV7.14: exact Key5 offset-table algorithm andtargeted/random precision datasets; isolateworkundernewvalidation_v715_gemini. Codex retains realCANN/NPUAB,Batch/C100 regressionsandfinalmerge. No repeatedblindP0/noinline sweep, no fabricated ELF/PMU/timingclaims. Only2323andthislogchanged.
'''
log.write_text(s,encoding='utf-8',newline='\n')
assert hashlib.sha256((P/'ConfusionTransposeD_2323_v7.14.zip').read_bytes()).hexdigest()==p['sha256']
print('SCORE_RECORDED 53.70 ORIGINAL_ARCHIVE_VERIFIED TASK_SAVED CODE_ZIP_UNCHANGED')
