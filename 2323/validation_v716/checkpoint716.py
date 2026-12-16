from prepare716 import *
import re,difflib
def txt(f):return (R/f).read_text(encoding='utf8')
def log(f):return txt('lean-'+f+'.log')
def write(p,s):p.write_text(s,encoding='utf-8',newline='\n')
def dump(n,v):write(R/n,json.dumps(v,ensure_ascii=False,indent=2)+'\n')
d=paths(W/'lean/code')
assert len(d)==38 and d.keys()==base.keys()
assert all(b.endswith(b'\n') and b'\r' not in b for b in d.values())
assert paths(R.parent/'code')==cur
with zipfile.ZipFile(R.parent/'ConfusionTransposeD_2323_v6A.zip') as z:
 assert set('code/'+n for n in d)=={i.filename for i in z.infolist() if not i.is_dir()}
assert fingerprint(d)=='ded32f6c6c598216eb93fb201631cec4bcb05ce3343b68ee5b711f4dbd89863f'
assert sha((R.parent/'ConfusionTransposeD_2323_v7.15.zip').read_bytes())=='41e11d934dd8856d93e4c3d35d90837233071ce74715ba9c978de4db8f51de31'
changed=[n for n in d if d[n]!=base[n]]
assert len(changed)==4
for label,src in [('v714',base),('v715',cur)]:
 diff=''.join(''.join(difflib.unified_diff(src[n].decode().splitlines(keepends=True),d[n].decode().splitlines(keepends=True),fromfile='a/'+n,tofile='b/'+n)) for n in sorted(d) if src[n]!=d[n])
 write(R/('lean-from-'+label+'.patch'),diff)
def raw(b):return b[b.index(b'__aicore__ inline void RawFlat('):b.index(b'\n#endif',b.index(b'__aicore__ inline void RawFlat('))]
assert raw(d[cpp])==raw(base[cpp])
assert 'PASSED_CASES=18632' in log('regression') and 'EXTENDED_CASES=10080' in log('extended')
assert 'STRATIFIED_CASES=528' in log('stratified') and 'RAW_MODEL_CASES=2614' in log('raw')
typed=sum(int(re.search(r'CASES=(\d+)',log('dtype'+str(i)))[1]) for i in [0,1,27,2,4,6,7,3,8,9,10])
assert typed==1287
assert 'checked=11616 executed=9145' in log('extra')
executions=[int(re.search(r'exact (\d+)',log('replay'+str(i)))[1]) for i in [1,2,4,8]]
assert sum(executions)==3240
for t in ['base','k8','k9','k10','trial','lean']:
 s=txt(t+'-direct.log')
 assert sum(int(i) for i in re.findall(r'\d+:(\d+)',next(l for l in s.splitlines() if l.startswith('EXECUTED_BY_KEY'))))==930
 assert 'key10Kind0Exec=223 key10Kind2Exec=56' in s
meta={'as_of':'2026-12-14','selected_for_validation':'lean','main_tree':'v7.15','official_package':False,'fingerprint':fingerprint(d),'changed_vs_v714':changed,'files':{n:sha(b) for n,b in d.items()},'local_byte_exact_executions':30527+2614+930+9145+3240,'local_breakdown':{'high_level':30527,'raw':2614,'direct':930,'extra':9145,'typed_replay':sum(executions)},'local_tiling_only':102+2471+480,'v714_rawflat_source_equal':True,'native_observed_before_disconnect':{'source':'SSH console, full reports pending','board':'Ascend910B2','CANN':'9.1.0','lean_build_dtypes':11,'lean_all11':297,'lean_failures_observed':0,'trial_build_dtypes':11,'trial_run_exit':0,'trial_geomean_speedup_vs_v714':{'500':0.991,'8':0.9604,'9':0.9888,'10':1.1535}},'pending':['lean two-round 500/400 holdout/30 focus and boundaries','ELF hashes','Ascend910B3 simulator','release decision'],'remote':'/workspace/ctd_v716_hw'}
dump('status.json',meta)
judge={'status':'Runtime Error','score':0.0,'rank':752,'timestamp':'2026/12/12 15:04:42','tests_us':[4.87,3.90,5.77,4.29,4.20],'attribution':'User screenshot after v7.15 release. No package hash or failure trace on ranking page.'}
for n in ['package.json','status.json']:
 p=R.parent/'validation_v715'/n
 info=json.loads(p.read_bytes());a=info if n=='package.json' else info['package']
 assert a['sha256']=='41e11d934dd8856d93e4c3d35d90837233071ce74715ba9c978de4db8f51de31'
 a['judge_status']='Runtime Error';a['judge']=judge
 if n=='status.json':info['state']='judge_runtime_error_reported'
 write(p,json.dumps(info,indent=2,ensure_ascii=False)+'\n')
old=R.parent/'validation_v715/README.md'
write(old,old.read_text(encoding='utf8').replace('CANNJudge 待评测。','CANNJudge 返回 Runtime Error，0.00 分，排名 752。按提交顺序归于 V7.15，截图未显示包哈希或隐藏点错误栈。'))
p=R.parent.parent/'ICT/OPTIMIZATION_LOG.md'
s=p.read_text(encoding='utf8')
line=next(l for l in s.splitlines() if l.startswith('| **2323') and chr(96)+'v7.15'+chr(96) in l)
replacement='| **2323 '+chr(96)+'ConfusionTransposeD'+chr(96)+'** | '+chr(96)+'v7.15'+chr(96)+' | 2026/12/12 15:04:42 | **Runtime Error** | 0.00 | 752 | 4.87 / 3.90 / 5.77 / 4.29 / 4.20 | User ranking screenshot following v7.15 release. No archive hash or hidden failure trace shown. |'
assert '**Pending**' in line or line==replacement
s=s.replace(line,replacement,1)
title='### [GPT Turn] 2323 v7.16 candidates - 2026-12-14 Asia/Shanghai'
if title not in s:s=s.rstrip()+'\n\n'+title+'''
 
- V7.15 recorded as RE from the ranking screenshot, attributed by submission order. Rebased experiments on passing V7.14 (53.70). V7.15 archive and main sources unchanged.
- The three original kernel patches built together on 910B2. Two-round 500-case result was 0.9910×. By V7.14 dispatch, Key 8 0.9604×, Key 9 0.9888× and Key 10 1.1535×. 5×819 INT64 improved 12.65 → 3.38 µs but 33×63 FP16 regressed 3.15 → 5.73 µs. Rejected direct merge.
- Staged lean under 2323/validation_v716. Key 13 handles eligible long two-axis groups, Key 9 decodes outer coordinates once per row, Key 10 overlaps DMA and reuses chunk positions. Kept V7.14 Key 5. Files are op_host/confusion_transpose_d_tiling.cpp, op_kernel/confusion_transpose_d.cpp, op_kernel/confusion_transpose_d_tiling_key.h and tests/ut/op_kernel/test_confusion_transpose_d.cpp.
- Local O3 C++17 passed 46,456 byte-exact executions including replays, plus 3,053 routing-only checks. Lean CANN 9.1.0 built 11 dtype binaries on 910B2. Observed 297 native cases pass before disconnect. Need renewed SSH to verify remaining background results, ELF and B3 simulator. No release ZIP or Pending scoreboard entry until the A/B is confirmed.
'''
write(p,s.replace(title+'\n \n',title+'\n\n'))
print('checkpoint',meta['local_byte_exact_executions'],meta['local_tiling_only'],changed)
