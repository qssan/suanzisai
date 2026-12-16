"""V7.16 + C_TOP replay with counters for actual dispatch and predicted H05D/H06D eligibility."""
from pathlib import Path
import sys,os,subprocess,shutil,argparse
dst=Path(__file__).resolve().parent
r=dst.parent/'round4'
sys.path.insert(0,str(r))
import day,rebuild
cases=rebuild.load('M1111')
for n,b in cases.items():
 if not n.startswith(('op_kernel/','op_host/')):continue
 p=dst/'trace'/n;p.parent.mkdir(exist_ok=True,parents=True)
 x=b.decode()
 if n=='op_kernel/confusion_transpose_d.cpp':
  x=x.replace('using Grid = CTDGridMeta;','using Grid = CTDGridMeta;\ninline uint32_t Budget(const CTDCompact& p) {return p.tileBytes*p.slots;}')
  x=x.replace('    const uint32_t ubNext = sweepLast ? g.inner * pitch : pitch;', '''    const uint32_t ubNext = sweepLast ? g.inner * pitch : pitch;
    {
      const uint32_t n=((g.jobs-1-id)/p.blockCount+1)*g.pack;
      const uint32_t lutSize=IsByteRun(run)?0:Align32(g.tableRows*block/word*4);
      const uint32_t fit=Budget(p)>lutSize?(Budget(p)-lutSize)/(2*size):0;
      ++obs.cores;
      obs.iter+=n;
      obs.single+=n==1;
      obs.dual+=(n>=2 && fit>=2);
      obs.four+=(n>=4 && fit>=4);
      obs.depth2+=(g.depth>=2);
    }''')
  x=x.replace('RunCompactFallback(x, y, data.plan);','++obs.fallback; RunCompactFallback(x, y, data.plan);')
  assert '++obs.cores' in x
 if n=='op_kernel/confusion_transpose_d.h':
  x=x.replace('RectByteTail32(pos, n);','++obs.bytetail; RectByteTail32(pos, n);')
  x=x.replace('cols_ = static_cast<uint32_t>(w / run);','if(w>32 && whole < 3*w/(4*run)) ++obs.newRect;\n                cols_ = static_cast<uint32_t>(w / run);')
  assert '++obs.newRect' in x and '++obs.bytetail' in x
 p.write_bytes(x.encode())
s=(r/'work/replay500.cpp').read_text(encoding='utf8')
s='struct Obs {unsigned cores,iter,single,dual,four,depth2,fallback,bytetail,newRect;} obs{};\n'+s
s=s.replace('name,x_bias,y_bias,core_cap,ub_cap,key,blocks,write_cores,read_calls,write_calls,read_segments,write_segments,read_lt32,write_lt32,max_segments_per_core,max_dma_blocks,peak_ub,read_bytes,write_bytes,gather_calls,trans5hd_calls','name,key,blocks,grid_cores,iterations,single,dual_fit,four_fit,depth2,fallback,byte_tail_calls,new_rect_cores')
s=s.replace('bool good=RunCTDCase','obs={};bool good=RunCTDCase')
s=s.split('        std::cout<<name')[0]+'''        std::cout<<name<<','<<key<<','<<blocks<<','<<obs.cores<<','<<obs.iter<<','<<obs.single<<','<<obs.dual<<','<<obs.four<<','<<obs.depth2<<','<<obs.fallback<<','<<obs.bytetail<<','<<obs.newRect<<std::endl;
    }
    return 0;
}
'''
(dst/'trace.cpp').write_bytes(s.encode())
(dst/'trace.txt').write_bytes(('\n'.join(day.runspec(argparse.Namespace(x=None,y=None,key=None,ub=196608,cores=40)))+'\n').encode())
cxx=os.getenv('CXX') or shutil.which('g++') or 'C:/msys64/ucrt64/bin/g++.exe'
env=os.environ.copy();env['PATH']=str(Path(cxx).parent)+os.pathsep+env['PATH']
subprocess.run([cxx,'-std=c++17','-O3','-DCTD_SOFT_MOCK','-Itrace','-I../round4/work','-I../round4/work/mock_inc','trace.cpp','-o','trace.exe'],check=True,cwd=dst,env=env)
for tag,f in [('500','trace.txt'),('96','../round4/large_proxy.txt')]:
 with (dst/('trace'+tag+'.csv')).open('wb') as out:subprocess.run([str(dst/'trace.exe'),f],cwd=dst,check=True,env=env,stdout=out)
print('trace ok')
