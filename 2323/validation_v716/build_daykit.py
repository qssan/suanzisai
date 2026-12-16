"""Build the separate Gemini day kit. Never change the contest tree or the original kit."""
import json,zipfile,hashlib
from pathlib import Path
root=Path(__file__).resolve().parent
kit=root/'daykit'
def save(name,content):
 p=kit/name
 p.parent.mkdir(exist_ok=True,parents=True)
 if isinstance(content,str):content=content.encode('utf8')
 p.write_bytes(content)
with zipfile.ZipFile(root/'Gemini_2323_next.zip') as z:
 assert z.testzip() is None
 names=[n for n in z.namelist() if n!='GEMINI_NEXT_TASK.md']
 for n in names:
  assert '..' not in n and not n.startswith(('/', '\\'))
  save(n,z.read(n))
def replace(name,changes):
 s=(kit/name).read_text(encoding='utf8')
 for a,b in changes:
  assert s.count(a)==1,a
  s=s.replace(a,b)
 save(name,s)
replace('work/mock_ascend.hpp',[
 ('struct SimStats {','''struct SimStats {
    uint64_t dayRead=0, dayWrite=0, dayShortRead=0, dayShortWrite=0, dayActive=0, dayMax=0;'''),
 ('++g_stats.dmaReadCalls;', '''++g_stats.dmaReadCalls;
    g_stats.dayRead += p.blockCount;
    if (p.blockLen<32) g_stats.dayShortRead += p.blockCount;'''),
 ('++g_stats.dmaWriteCalls;', '''++g_stats.dmaWriteCalls;
    g_stats.dayWrite += p.blockCount;
    if (p.blockLen<32) g_stats.dayShortWrite += p.blockCount;''')])
replace('work/regression.cpp',[
 ('int forced = -1)', 'int forced = -1, int dayInputBias = -1)'),
 ('xRaw.data()) + 511ULL) & ~511ULL) + yAlignBias);','xRaw.data()) + 511ULL) & ~511ULL) + (dayInputBias<0 ? yAlignBias : size_t(dayInputBias)));'),
 ('totalStats.dmaReadCalls += AscendC::g_stats.dmaReadCalls;', '''const auto& snap=AscendC::g_stats;
                totalStats.dayRead+=snap.dayRead; totalStats.dayWrite+=snap.dayWrite;
                totalStats.dayShortRead+=snap.dayShortRead;totalStats.dayShortWrite+=snap.dayShortWrite;
                totalStats.dayActive+=(snap.dayWrite!=0);
                totalStats.dayMax=std::max(totalStats.dayMax,snap.dayRead+snap.dayWrite);
                totalStats.dmaReadCalls += AscendC::g_stats.dmaReadCalls;''')])
names += ['work/replay500.cpp','day.py','START_HERE.md','baseline_500.csv','TASKS.csv']
if all((kit/n).is_file() for n in names):
 out=root/'Gemini_2323_V716_Day1.zip'
 with zipfile.ZipFile(out,'w') as z:
  for n in sorted(names):
   b=(kit/n).read_bytes()
   f=zipfile.ZipInfo(n,(2026,12,14,0,0,0));f.create_system=3;f.external_attr=0o100644<<16
   z.writestr(f,b,compress_type=zipfile.ZIP_DEFLATED,compresslevel=9)
 with zipfile.ZipFile(out) as z:
  assert z.testzip() is None and set(names)==set(z.namelist())
  for n in names:
   b=z.read(n)
   if not n.endswith('.zip'):
    assert all(x not in b for x in [b'jt_',b'root@',b'@113.',b'Users/LENOVO',b'Users\\LENOVO'])
  p=json.loads(z.read('package.json'))
  assert hashlib.sha256(z.read(p['name'])).hexdigest()==p['sha256']
 print('daykit',len(names),out.stat().st_size,hashlib.sha256(out.read_bytes()).hexdigest())
else:print('kit staged')
