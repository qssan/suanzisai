import argparse, json, os, re, shutil, subprocess
from pathlib import Path

def decode(text,sizes=None):
    sizes=sizes or {}
    rows=[]
    r=None
    for l in text.splitlines():
        m=re.match(r'^\s*([a-fA-F0-9]+)\s+<(.+)>:',l)
        if m:
            name=m[2]
            key=re.search(r'(?:tiling_?key|sch_?mode|ILj|<)\D{0,3}(\d+)',name,re.I)
            r=dict(symbol=name,key_hint=key[1] if key else None,address=int(m[1],16),
                   text_bytes=sizes.get(name),span_bytes=0,instructions=0,frame_alloc=[],stack_rw=0,
                   set_flag=0,wait_flag=0,pipe_barrier=0,sync_all=0,ffts=0,atomic=0)
            rows.append(r)
            continue
        a=re.match(r'^\s*([\da-f]+):\s+((?:(?:[\da-f]{2}|[\da-f]{4}|[\da-f]{8}|[\da-f]{16})\s+)*)(.*)',l.lower())
        if not a or r is None or not a[3]: continue
        ins=a[3].strip()
        r['instructions']+=1
        r['span_bytes']=max(r['span_bytes'],int(a[1],16)-r['address']+len(''.join(a[2].split()))//2)
        m=re.search(r'\b(sub|add)\s+sp,\s*sp,\s*#?(-?(?:0x[\da-f]+|\d+))(?:,\s*lsl\s*#?(\d+))?',ins)
        if m:
            val=int(m[2],0)*(1 if m[1]=='sub' else -1)<<int(m[3] or 0)
            if val>0:r['frame_alloc'].append(val)
        m=re.search(r'\[sp,\s*#?-(0x[\da-f]+|\d+)\]!',ins)
        if m:r['frame_alloc'].append(int(m[1],0))
        if re.search(r'\[sp\b|\(sp\)',ins):r['stack_rw']+=1
        for k in ('set_flag','wait_flag','pipe_barrier','sync_all','ffts','atomic'):
            if k.replace('_','') in ins.replace('_','').replace('.',''):r[k]+=1
    for r in rows:
        r['frame_bytes']=sum(r['frame_alloc']) or None
    return rows

def tools():
    home=Path(os.environ.get('ASCEND_HOME_PATH','/usr/local/Ascend/ascend-toolkit/latest'))
    return list(dict.fromkeys(str(p) for p in [
        home/'aarch64-linux/bin/llvm-objdump',
        home/'tools/ccec_compiler/bin/llvm-objdump',
        home/'compiler/ccec_compiler/bin/llvm-objdump',
        home/'bin/llvm-objdump',
        home/'compiler/ccec_compiler/bin/objdump',
    ]+[shutil.which(x) for x in ('llvm-objdump','aarch64-linux-gnu-objdump','objdump')] if p and Path(p).is_file()))
def call(args):
    try:
        p=subprocess.run(args,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,timeout=90)
        return p.stdout.decode(errors='replace') if not p.returncode else ''
    except (OSError,subprocess.TimeoutExpired):return ''
def audit(root):
    result=[]
    candidates=tools()
    for p in root.rglob('*'):
        if not p.is_file() or not (p.suffix in ('.o','.bin','.fatbin','.so','.elf') or '.so.' in p.name or 'ascendc_kernels' in p.parts):continue
        d=dict(file=str(p.relative_to(root)),functions=[],status='no disassembly')
        result.append(d)
        sizes={}
        if shutil.which('readelf'):
            for l in call(['readelf','-Ws',str(p)]).splitlines():
                a=l.split()
                if len(a)>=8 and a[3]=='FUNC' and a[6]!='UND' and a[2].isdigit():sizes[a[7]]=int(a[2])
        for exe in candidates:
            rows=decode(call([exe,'-d',str(p)]),sizes)
            if rows:
                d.update(tool=exe,status='decoded',functions=rows)
                break
        else:
            d['symbols_only']=sizes
    return result
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('root',type=Path)
    ap.add_argument('--output',type=Path,default=Path('elf_audit.json'))
    ap.add_argument('--fixture',action='store_true')
    a=ap.parse_args()
    data=[dict(file=a.root.name,functions=decode(a.root.read_text()))] if a.fixture else audit(a.root)
    a.output.write_text(json.dumps(data,indent=1),encoding='utf8')
    print('ELF',len(data),'files',sum(len(d['functions']) for d in data),'symbols')
