import argparse,os,subprocess,sys,time,re,json,shlex,shutil,hashlib
from bundle import D,Z,extract,source
from pathlib import Path

def probe(code):
    f=code/'op_host/multilabel_margin_loss_tiling.cpp'
    s=f.read_text(encoding='utf8')
    a=s.index('const uint64_t capacity')
    end=s.index('return ge::GRAPH_SUCCESS;',a)
    s=s[:a]+'''if (n < 1 || n > 16 || c < 1 || c > 128 || k != c || n*c > 512) return ge::GRAPH_FAILED;
    auto raw = ctx->GetRawTilingData();
    auto ws = ctx->GetWorkspaceSizes(1);
    if (!raw || !ws || raw->GetCapacity() < sizeof(MultilabelMarginLossTilingData)) return ge::GRAPH_FAILED;
    auto p = ctx->GetTilingData<MultilabelMarginLossTilingData>();
    if (!p) return ge::GRAPH_FAILED;
    *p = {static_cast<uint64_t>(n),static_cast<uint64_t>(c),static_cast<uint64_t>(k),
          static_cast<uint64_t>(mode),0ULL,dtype == ge::DT_FLOAT ? 4ULL : 2ULL,1ULL};
    raw->SetDataSize(sizeof(*p));
    ws[0] = 0;
    ctx->SetBlockDim(1);
    ctx->SetTilingKey(GET_TPL_TILING_KEY(MULTILABELMARGINLOSS_TPL_SCH_MODE_3));
    '''+s[end:]
    f.write_bytes(s.encode())
    ker=code/'op_kernel'
    key=ker/'multilabel_margin_loss_tiling_key.h'
    s,n=re.subn(r'ASCENDC_TPL_UI_LIST,[^)]+','ASCENDC_TPL_UI_LIST, MULTILABELMARGINLOSS_TPL_SCH_MODE_3',key.read_text(encoding='utf8'))
    assert n==2
    key.write_bytes(s.encode())
    shutil.copyfile(D/'probe.cpp',ker/'multilabel_margin_loss.cpp')
    (ker/'multilabel_margin_loss.h').write_bytes(b'#pragma once\n')

def cmd(args,log,env,cwd,limit=300):
    log.parent.mkdir(parents=True,exist_ok=True)
    with log.open('wb') as f:
        try:return subprocess.run([str(x) for x in args],cwd=cwd,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=limit).returncode
        except (OSError,subprocess.TimeoutExpired) as e:f.write(str(e).encode());return 125

def split_batch(path,tags,kind,rc):
    records={}
    for line in path.read_text(errors='replace').splitlines():
        m=re.search(r'XRAY tag=(\w+) .*?verify=(PASS|OFF|FAIL)\b.*',line)
        if m:records[m[1]]=(m[0],m[2])
    for tag,bucket,core in tags:
        b=path.parent/tag
        b.mkdir(exist_ok=True)
        p=b/'status.json'
        s=json.loads(p.read_text()) if p.exists() else {'bucket':bucket}
        line,state=records.get(tag,('missing batch record rc='+str(rc),'MISSING'))
        s[kind]=0 if state==('PASS' if kind=='bench' else 'OFF') else 1 if state=='FAIL' else rc or 125
        if kind=='official' and 'error=official_' in line:s[kind]='SKIP'
        (b/(kind+'.log')).write_bytes((line+'\n').encode())
        p.write_text(json.dumps(s))

def find_vendor(code):
    vp=code/'build/packages/vendors'
    if vp.is_dir():
        for p in sorted(vp.iterdir()):
            if (p/'op_api/include').is_dir() and (p/'op_api/lib').is_dir():
                return p
    if (code/'build_out/op_api/include').is_dir() and (code/'build_out/op_api/lib').is_dir():
        return code/'build_out'
    return None

def variant(k,a,root):
    op=k[:4]
    bare=k.endswith('probe')
    base='2327_v57_01' if bare else k
    d=root/k
    d.mkdir()
    cache=D/'out/cache'/k
    home=Path(os.environ.get('ASCEND_HOME_PATH','/usr/local/Ascend/ascend-toolkit/latest'))
    base_env=os.environ.copy()
    env=base_env.copy()
    binary=cache/'bench'
    official=cache/'official'
    code=cache/'code'
    sig=hashlib.sha256(b''.join(p.read_bytes() for p in [source(base),D/'bench.h',D/('bench_'+op+'_xray.cpp'),D/'probe.cpp',D/'run.py'])).hexdigest()
    stamp=cache/'stamp'
    vendor=find_vendor(code)
    if not a.skip_build:
        cache.mkdir(parents=True,exist_ok=True)
        if stamp.exists():stamp.unlink()
        if not (a.reuse_ops and vendor is not None):
            if code.exists():code.rename(cache/('old_'+root.name))
            code=extract(base,cache)
            if bare:probe(code)
            if cmd(['bash','build.sh','-j'+os.getenv('JOBS','8')],d/'build.log',env,code,1800):raise RuntimeError('build.log')
            vendor=find_vendor(code)
        if vendor is None:raise RuntimeError('vendor op_api not found after build')
        api=vendor/'op_api'
        lib=api/'lib'
        cc=['g++','-std=c++17','-O2','-ffp-contract=off','-I'+str(api/'include'),'-I'+str(home/'include'),D/('bench_'+op+'_xray.cpp'),
            '-L'+str(lib),'-L'+str(home/'lib64'),'-Wl,-rpath,'+str(lib)+':'+str(home/'lib64'),'-lascendcl']
        if cmd(cc+(['-DXRAY_PROBE'] if bare else [])+['-lcust_opapi','-lnnopbase','-ldl','-o',binary],d/'compile.log',env,d):raise RuntimeError('compile.log')
        if not bare and op!='2323':
            if official.exists():official.unlink()
            if cmd(cc+['-DOFFICIAL','-lnnopbase','-ldl','-o',official],d/'official_compile.log',env,d):
                (d/'official.error').write_text('compile failed')
        stamp.write_text(sig)
    if not stamp.exists() or stamp.read_text()!=sig:raise RuntimeError('missing or stale cache')
    vendor=find_vendor(code)
    if vendor is None:raise RuntimeError('vendor op_api missing')
    lib=vendor/'op_api/lib'
    audit_root=vendor if (vendor/'op_impl').is_dir() else code
    if cmd([sys.executable,D/'audit_elf.py',audit_root,'--output',d/'elf_audit.json'],d/'audit.log',env,d,600):
        (d/'audit.error').write_text('audit failed')
    env['ASCEND_CUSTOM_OPP_PATH']=str(vendor)+(':'+base_env['ASCEND_CUSTOM_OPP_PATH'] if base_env.get('ASCEND_CUSTOM_OPP_PATH') else '')
    env['LD_LIBRARY_PATH']=str(lib)+':'+str(home/'lib64')+':'+base_env.get('LD_LIBRARY_PATH','')
    off_env=base_env.copy()
    off_env['LD_LIBRARY_PATH']=str(home/'lib64')+':'+base_env.get('LD_LIBRARY_PATH','')
    if cmd([binary,'--list'],d/'list.log',env,d):raise RuntimeError('list.log')
    tags=[l.split() for l in (d/'list.log').read_text().splitlines() if re.fullmatch(r'\w+ \w+ [01]',l)]
    if not tags:raise RuntimeError('empty case list')
    metrics=['PipeUtilization','MemoryUB']
    profile=not a.no_msprof and shutil.which('msprof')
    if not profile and not a.no_msprof:(d/'profile.error').write_text('msprof missing')
    tags=[row for row in tags if not a.quick or row[2]=='1']
    common=['--warmup','3','--iters','15']
    for kind,exe,args,run_env in [('bench',binary,['--verify','--roofline'],env),('official',official,[],off_env)]:
        if kind=='official' and (op=='2323' or bare or not exe.is_file()):continue
        log=d/(kind+'_batch.log')
        rc=cmd([exe,*args,*common]+(['--quick'] if a.quick else []),log,run_env,d,900)
        split_batch(log,tags,kind,rc)
        if rc and kind=='bench':(d/'batch.error').write_text('rc='+str(rc)+' see bench_batch.log')
    for tag,bucket,core in tags:
        b=d/tag
        options=['--case',tag,*common]
        status=json.loads((b/'status.json').read_text())
        def mark(name,rc):
            status[name]=rc
            (b/'status.json').write_text(json.dumps(status))
        if profile and core=='1' and (not status['bench'] or 'host_us=' in (b/'bench.log').read_text(errors='ignore')):
            for metric in metrics[:]:
                dest=b/metric
                dest.mkdir()
                app=' '.join(shlex.quote(str(x)) for x in [binary,*options])
                rc=cmd(['msprof','--output='+str(dest),'--aic-metrics='+metric,'--application='+app],b/(metric+'.log'),env,b)
                mark(metric,rc)
                if rc and metric=='MemoryUB' and re.search('unsupported|not support|invalid.*metric', (b/(metric+'.log')).read_text(errors='ignore'),re.I):
                    metrics.remove(metric)
                    (d/'MemoryUB.error').write_text('unsupported')
        if a.san:
            for tool in ['memcheck','racecheck']:
                log=b/(tool+'.log')
                rc=cmd(['mssanitizer','--tool='+tool,'--log-level=warn','--log-file='+str(b/(tool+'.txt')),binary,'--case',tag,'--warmup','0','--iters','1','--verify'],log,env,b,600)
                mark(tool,rc)
    return (d/"batch.error").exists() or any(json.loads(p.read_text())['bench'] for p in d.glob('*/status.json'))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--op',choices=['all','2323','2326','2327'],default='all')
    for flag in ('quick','san','skip-build','reuse-ops','no-msprof'):ap.add_argument('--'+flag,action='store_true')
    a=ap.parse_args()
    root=D/'out'/(time.strftime('%Y%m%d-%H%M%S')+'-'+str(os.getpid()))
    root.mkdir(parents=True)
    bad=False
    try:
        for k in list(Z)+['2327_probe']:
            if a.op!='all' and not k.startswith(a.op):continue
            try:bad=variant(k,a,root) or bad
            except Exception as e:
                bad=True
                (root/k/'run.error').write_text(str(e))
                print(k,e,flush=True)
    finally:
        subprocess.run([sys.executable,D/'parse_xray.py',root,'--out',root.parent],check=True)
    return int(bad)
if __name__=='__main__':sys.exit(main())
