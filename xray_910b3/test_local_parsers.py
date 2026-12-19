import json,sys,tempfile,subprocess,shutil
from bundle import D,extract,Z
from run import probe,split_batch
from parse_xray import label,report
from pathlib import Path

def test():
    with tempfile.TemporaryDirectory(dir=D) as tmp:
        root=Path(tmp)
        d=root/'2327_v58_01'
        b=d/'T1'
        for metric in ('PipeUtilization','MemoryUB'):
            p=b/metric/'PROF_123/mindstudio_profiler_output'
            p.mkdir(parents=True)
            csv='Op Name,Kernel Name,Task Duration(ns),Block Dim,Tiling Key,AIV_VEC_TIME(μs),aiv_scalar_ratio(%),AIV_MTE2_ratio,aiv_mte3_time(us),aiv_icache_miss_rate,ub_read_bw(GB/s)\n'
            csv+='MultilabelMarginLoss,Memcpy,20000,1,3,3,99,0,0,0,0\nOther,other,90000,2,0,2,2,0,0,0,0\n'
            for i in range(18):
                csv+='MultilabelMarginLoss,multilabel_margin_loss_3,%d,1,3,1,70,0.12,0.5,0.02,%s\n'%(100000 if i<3 else 4000+100*(i-10),'123' if metric=='MemoryUB' else '')
            (p/'op_summary_9.csv').write_bytes(csv.encode('utf-8-sig'))
        (b/'status.json').write_text('{"bucket":"T_public","bench":0,"PipeUtilization":0,"MemoryUB":0}')
        (b/'bench.log').write_text('XRAY tag=T1 host_us=13 roof_us=0.5 verify=PASS\n')
        fixture=root/'asm.txt'
        fixture.write_text("""00000000 <multilabel_margin_loss_tilingKey3>:
 0: d12203ff sub sp, sp, #2176
 4: 00 00 00 00 str x0, [sp, #16]
 8: 12345678 set_flag MTE2, V
 c: 12345678 wait_flag MTE2, V
10: 12345678 pipe_barrier V
14: 12345678 sync_all
18: 12345678 ffts
1c: 12345678 atomic_add
20 <SmallTinyLoss>:
20: d12203ff add sp, sp, #-0xe00
""")
        subprocess.run([sys.executable,D/'audit_elf.py',fixture,'--fixture','--output',d/'elf_audit.json'],check=True)
        subprocess.run([sys.executable,D/'parse_xray.py',root],check=True)
        data=json.loads((root/'XRAY_SUMMARY_910B3.json').read_text(encoding='utf8'))
        x,=data['cases']
        r=x['median']
        assert x['diagnosis']=='SCALAR-BOUND' and r['samples']==15 and r['us']==4 and r['block']==1 and r['key']=='3'
        assert r['vec']==.25 and r['mte3']==.125 and r['mte2']==.12 and r['gap']==8 and r['ub_read_GBs']==123
        for k in ('vec','sync','mte2','mte3'):assert label({k:.9})==k.upper()+'-BOUND'
        assert label(r,3.9)=='LAUNCH-FLOOR' and label({})=='NO-PROFILE'
        a,z=data['elf'][d.name][0]['functions']
        assert a['frame_bytes']==2176 and a['span_bytes']==32 and a['instructions']==8 and z['frame_bytes']==3584
        assert all(a[k]==1 for k in 'stack_rw set_flag wait_flag pipe_barrier sync_all ffts atomic'.split())
        print(json.dumps(r),x['diagnosis'],a['frame_bytes'],z['frame_bytes'])
        batch=root/'batch.log'
        batch.write_bytes(b'noise\nXRAY tag=A bucket=X host_us=8 verify=PASS\nXRAY tag=B bucket=X verify=FAIL error=bad\n')
        tags=[(t,'X','1') for t in 'ABC']
        split_batch(batch,tags,'bench',1)
        batch.write_bytes(b'XRAY tag=A bucket=X host_us=7 verify=OFF\n')
        split_batch(batch,tags,'official',0)
        flags=[json.loads((root/t/'status.json').read_text()) for t in 'ABC']
        assert [d['bench'] for d in flags]==[0,1,1] and [d['official'] for d in flags]==[0,125,125]
        for k in Z:
            code=extract(k,root/k/'source')
            assert (code/'build.sh').exists()
            if k=='2327_v57_01':
                probe(code)
                lint=next((D.parent/'2323').glob('*/validation_v722_gemini/check_bisheng_cce.py'),None)
                if lint is not None:subprocess.run([sys.executable,'-X','utf8',lint,code],check=True)
                assert (code/'op_kernel/multilabel_margin_loss_tiling_key.h').read_text().count('SCH_MODE_3')==3
        if shutil.which('g++'):
            for op,flag in [('2323',''),('2326',''),('2327',''),('2327','XRAY_PROBE'),('2326','OFFICIAL'),('2327','OFFICIAL')]:
                exe=root/'check.exe'
                subprocess.run(['g++','-std=c++17','-DXRAY_LOCAL','-D'+(flag or 'CUSTOM'),'bench_'+op+'_xray.cpp','-o',exe.relative_to(D)],cwd=D,check=True)
                tags=subprocess.check_output([exe,'--list'],text=True).splitlines()
                assert len({s.split()[0] for s in tags})==len(tags)
                quick=subprocess.check_output([exe,'--list','--quick'],text=True).splitlines()
                assert (len(tags),len(quick))==((7,7) if flag=='XRAY_PROBE' else {'2323':(63,13),'2326':(42,15),'2327':(33,14)}[op])
                if flag=='OFFICIAL':
                    results=subprocess.check_output([exe,'--verify','--case','T1','--iters','1','--warmup','0'],text=True)
                    assert 'offline=reference_only verify=PASS' in results
                else:
                    results=subprocess.check_output([exe,'--verify','--iters','1','--warmup','0'],text=True)
                    assert results.count('verify=PASS')==len(tags)
                print(op,flag,len(tags),'quick',sum(t.endswith(' 1') for t in tags))
        print('PASS')
if __name__=='__main__':test()
