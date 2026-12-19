from build import *
out=''
for v in ['PB','A','B']:
 d=a if v=='PB' else read(path(v)) if path(v).exists() else {n:(D/v/n).read_bytes() for n in a}
 s=d[H].decode()
 t=d[T].decode()
 f=d[K].decode()
 host=chunk(t,10,18)+'''Plan run(uint64_t n,uint64_t c,uint64_t k,int mode,uint64_t elemSize,uint32_t cores){
 uint64_t ub=196608;
'''+chunk(t,44,49)+t[t.index('    const uint64_t yRowUnit'):t.index('    auto raw =')]+t[t.index('    const bool useTinySmallKey'):t.index('    if (useTinySmallKey) {')]+'''return {workers,wsSize,tile,useTinySmallKey?3:useFastBatchKey?1:useSingleTileRowKey?2:0};}'''
 out+='namespace host'+v+'{'+host+'}\n'
 s=s[s.index('namespace Ns'):]+f[f.index('template<uint32_t schMode>'):]
 s=s.replace('NsMultilabelMarginLoss','NS'+v).replace('void multilabel_margin_loss(','void kernel'+v+'(')
 s=s.replace('uint64_t(256U);','uint64_t(256U);')
 s=re.sub(r'\*\)uint64_t\((256|2304|4352|6400)U\);',r'*)(arena+\1U);',s)
 s=s.replace('MULTILABELMARGINLOSS_TPL_SCH_MODE_','')
 s=s.replace('loss = 0.0f;\n            return true;', 'loss = 0.0f;\n            ++m.zero; return true;').replace('loss = part;', '++m.prune; loss = part;')
 s=s.replace('if (activeCount == 0U) {','if (activeCount == 0U) { ++m.zero;').replace('if (useTilePrune && score >= tileMaxShifted) continue;', 'if (useTilePrune && score >= tileMaxShifted) {++m.prune; continue;}').replace('activeCount = wIdx;', 'm.prune += activeCount-wIdx; activeCount = wIdx;')
 out+=s+'\n'
(D/'generated.inc').write_bytes(out.encode())
mock=(D.parent/'opt_v57/mock.hpp').read_text(encoding='utf-8-sig').split('template<class T>void MrgSort')[0]
mock=mock.replace('event,ub','event,ub,sync,pipe,zero,prune,sort').replace('struct TPipe{','struct TPipe{ TPipe(){m.pipe++;}').replace('gate->','m.sync++;gate->')
mock=mock.replace('auto a=s.p[i];d.p[i]=E;', 'auto a=s.p[i];d.p[i]=E;')
(D/'mock.hpp').write_bytes((mock+inp('extra.inc')).encode())

