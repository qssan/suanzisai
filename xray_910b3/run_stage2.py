import argparse, hashlib, json, math, os, re, shlex, shutil, statistics, subprocess, sys, time, zipfile
from collections import defaultdict
from pathlib import Path
import parse_xray

D = Path(__file__).resolve().parent

VARIANTS = {
    '2323_V736': ('baselines', 'ConfusionTransposeD_2323_V736_V731_NLAST_GRAIN2048.zip', '../2323/历史压缩包'),
    '2323_S2A':  ('stage2', '2323_S2A_V736_HALFG_CLEAN38.zip', '../2323/stage2_v770'),
    '2323_S2B':  ('stage2', '2323_S2B_OFF32_FAST_CLEAN38.zip', '../2323/stage2_v770'),
    '2323_S2C':  ('stage2', '2323_S2C_FULL_COMBO_CLEAN38.zip', '../2323/stage2_v770'),
    '2323_S2D':  ('stage2', '2323_S2D_BATCH5HD_CLEAN38.zip', '../2323/stage2_v770'),
    '2323_S3A':  ('stage3', '2323_S3A_BATCH_ONLY_CLEAN38.zip', '../2323/stage3_v771'),
    '2326_V57A': ('baselines', 'LayerNormV3_2326_V57A_TINY_W512_BRS_910B3_PASS.zip', '../2326/历史压缩包'),
    '2326_S2A':  ('stage2', '2326_S2A_MIXED_AND_WIDE_VEC_CLEAN38.zip', '../2326/stage2_v63'),
    '2326_S2B':  ('stage2', '2326_S2B_RAW_CCE_BF16_CLEAN38.zip', '../2326/stage2_v63'),
    '2326_S2C':  ('stage2', '2326_S2C_SLIM_ZERO_TPIPE_TINY_CLEAN38.zip', '../2326/stage2_v63'),
    '2326_S2D':  ('stage2', '2326_S2D_VEC_MULTIROW_AND_MIXED_CLEAN38.zip', '../2326/stage2_v63'),
    '2326_S3A':  ('stage3', '2326_S3A_MIXED_KEYS_CLEAN38.zip', '../2326/stage3_v64'),
    '2326_S3B':  ('stage3', '2326_S3B_ZERO_TPIPE_BF16_TINY_CLEAN38.zip', '../2326/stage3_v64'),
    '2327_v57_01': ('baselines', 'MultilabelMarginLoss_2327_v57_01_V47_SAFE_RECOVERY_CODEX_CLEAN38.zip', '../2327/历史压缩包'),
    '2327_S2A':  ('stage2', '2327_S2A_V47_CLEAN_RM_WIN_CLEAN38.zip', '../2327/stage2_v59'),
    '2327_S2B':  ('stage2', '2327_S2B_PURE_TINY_NO_TPIPE_CLEAN38.zip', '../2327/stage2_v59'),
    '2327_S2C':  ('stage2', '2327_S2C_SYNCALL_AND_BATCH_OPT_CLEAN38.zip', '../2327/stage2_v59'),
    '2327_S2D':  ('stage2', '2327_S2D_BEST_OF_ALL_CLEAN38.zip', '../2327/stage2_v59'),
    '2327_S3A':  ('stage3', '2327_S3A_SPLIT_TINY_DENSE8_CLEAN38.zip', '../2327/stage3_v60'),
    '2327_S3B':  ('stage3', '2327_S3B_BITMAP_STRIPE_CLEAN38.zip', '../2327/stage3_v60'),
}

BASE_FOR = {'2323': '2323_V736', '2326': '2326_V57A', '2327': '2327_v57_01'}

EXTRA_PROFILE = {
    '2323': {'T4', 'T5'},
    '2326': {'wide_fp16_8192', 'wide_bf16_32768', 'transformer_bf16_768', 'transformer_bf16_4096'},
    '2327': {'dup_oob', 'R4096_t16_fp16', 'M16384_t200_fp32'},
}

SAN_CRITICAL = {
    '2323': ['T1', 'T2', 'T5', 'RE_fp16_65568', 'grid5HD', 'batch5HD_3d', 'batch5HD_4d'],
    '2326': ['T1', 'T3', 'T5', 'hunt_bf16_mixed', 'hunt_bf16_row', 'transformer_bf16_768', 'wide_bf16_8192', 'wide_fp16_8192'],
    '2327': ['T1', 'T2', 'T3', 'T5', 'B1', 'B512_t16_bf16', 'R4096_t4_fp32', 'M16384_t16_fp32'],
}


def ts():
    return time.strftime('%H:%M:%S')


def log_msg(msg):
    print(f'[{ts()}] {msg}', flush=True)


def zip_source(k):
    sub, name, fallback = VARIANTS[k]
    p = D / sub / name
    if p.exists():
        return p
    return (D / fallback / name).resolve()


def extract_zip(k, dst):
    with zipfile.ZipFile(zip_source(k)) as z:
        for i in z.infolist():
            a = Path(i.filename).parts
            if 'code' not in a or i.is_dir():
                continue
            assert '..' not in a
            f = dst.joinpath(*a[a.index('code'):])
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(z.read(i))
            if f.suffix == '.sh':
                f.chmod(0o755)
    return dst / 'code'


def run_cmd(args, log_path, env, cwd, limit=600):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open('wb') as f:
        try:
            return subprocess.run([str(x) for x in args], cwd=cwd, env=env,
                                  stdout=f, stderr=subprocess.STDOUT, timeout=limit).returncode
        except (OSError, subprocess.TimeoutExpired) as e:
            f.write(str(e).encode())
            return 125


def find_vendor(code):
    vp = code / 'build/packages/vendors'
    if vp.is_dir():
        for p in sorted(vp.iterdir()):
            if (p / 'op_api/include').is_dir() and (p / 'op_api/lib').is_dir():
                return p
    if (code / 'build_out/op_api/include').is_dir() and (code / 'build_out/op_api/lib').is_dir():
        return code / 'build_out'
    return None


def split_batch(path, tags, rc):
    records = {}
    for line in path.read_text(errors='replace').splitlines():
        m = re.search(r'XRAY tag=(\w+) .*?verify=(PASS|OFF|FAIL)\b.*', line)
        if m:
            records[m[1]] = (m[0], m[2])
    passed = 0
    for tag, bucket, core in tags:
        b = path.parent / tag
        b.mkdir(exist_ok=True)
        p = b / 'status.json'
        s = json.loads(p.read_text()) if p.exists() else {'bucket': bucket}
        line, state = records.get(tag, ('missing batch record rc=' + str(rc), 'MISSING'))
        s['bench'] = 0 if state == 'PASS' else 1 if state == 'FAIL' else (rc or 125)
        if s['bench'] == 0:
            passed += 1
        (b / 'bench.log').write_bytes((line + '\n').encode())
        p.write_text(json.dumps(s))
    return passed


def check_san_log(b, tool, rc):
    txt = '\n'.join(x.read_text(errors='ignore') for x in b.glob(tool + '*') if x.is_file())
    if rc != 0 or re.search(r'\b[1-9]\d* errors?|\[error\]|data race|invalid read|invalid write|out of bounds|illegal', txt, re.I):
        return 'FAIL'
    if re.search(r'\b0 errors?|ERROR SUMMARY: 0|no race|0 race', txt, re.I) or rc == 0:
        return 'PASS'
    return 'REVIEW'


def run_variant(k, args, root):
    op = k[:4]
    is_base = (k == BASE_FOR[op])
    d = root / k
    d.mkdir(parents=True, exist_ok=True)
    cache = D / 'out/cache' / k
    home = Path(os.environ.get('ASCEND_HOME_PATH', '/usr/local/Ascend/cann-9.1.0'))
    base_env = os.environ.copy()
    env = base_env.copy()
    binary = cache / 'bench'
    code = cache / 'code'
    zpath = zip_source(k)
    sig = hashlib.sha256(b''.join(p.read_bytes() for p in [zpath, D / 'bench.h', D / f'bench_{op}_xray.cpp'])).hexdigest()
    stamp = cache / 'stage2_stamp'
    vendor = find_vendor(code)

    t0 = time.time()
    need_op_build = not (vendor is not None and (args.reuse_all or (is_base and not args.rebuild_base) or (stamp.exists() and stamp.read_text().strip() == sig)))
    if not args.skip_build:
        cache.mkdir(parents=True, exist_ok=True)
        if need_op_build:
            log_msg(f'[{k}] building AscendC op ({zpath.name}, -j{args.jobs})...')
            if code.exists():
                old = cache / ('old_' + root.name)
                if old.exists():
                    shutil.rmtree(old, ignore_errors=True)
                code.rename(old)
            code = extract_zip(k, cache)
            if run_cmd(['bash', 'build.sh', f'-j{args.jobs}'], d / 'build.log', env, code, 1800):
                raise RuntimeError(f'build failed, see {d / "build.log"}')
            vendor = find_vendor(code)
            log_msg(f'[{k}] AscendC op built in {time.time() - t0:.1f}s')
        else:
            log_msg(f'[{k}] reusing cached AscendC op ({vendor})')
        if vendor is None:
            raise RuntimeError('vendor op_api not found')
        api = vendor / 'op_api'
        lib = api / 'lib'
        cc = ['g++', '-std=c++17', '-O2', '-ffp-contract=off',
              '-I' + str(api / 'include'), '-I' + str(home / 'include'),
              str(D / f'bench_{op}_xray.cpp'),
              '-L' + str(lib), '-L' + str(home / 'lib64'),
              '-Wl,-rpath,' + str(lib) + ':' + str(home / 'lib64'),
              '-lascendcl', '-lcust_opapi', '-lnnopbase', '-ldl', '-o', str(binary)]
        if run_cmd(cc, d / 'compile.log', env, d, 300):
            raise RuntimeError(f'host bench compile failed, see {d / "compile.log"}')
        stamp.write_text(sig)

    vendor = find_vendor(code)
    if vendor is None or not binary.is_file():
        raise RuntimeError('missing vendor or bench binary')
    lib = vendor / 'op_api/lib'
    audit_root = vendor if (vendor / 'op_impl').is_dir() else code
    if run_cmd([sys.executable, str(D / 'audit_elf.py'), str(audit_root), '--output', str(d / 'elf_audit.json')],
               d / 'audit.log', env, d, 600):
        (d / 'audit.error').write_text('audit failed')

    env['ASCEND_CUSTOM_OPP_PATH'] = str(vendor) + (':' + base_env['ASCEND_CUSTOM_OPP_PATH'] if base_env.get('ASCEND_CUSTOM_OPP_PATH') else '')
    env['LD_LIBRARY_PATH'] = str(lib) + ':' + str(home / 'lib64') + ':' + base_env.get('LD_LIBRARY_PATH', '')

    if run_cmd([str(binary), '--list'], d / 'list.log', env, d, 60):
        raise RuntimeError('list failed')
    tags = [l.split() for l in (d / 'list.log').read_text().splitlines() if re.fullmatch(r'\w+ \w+ [01]', l)]
    if not tags:
        raise RuntimeError('empty case list')
    if args.quick:
        tags = [row for row in tags if row[2] == '1']

    common = ['--warmup', '3', '--iters', '15']
    t1 = time.time()
    rc = run_cmd([str(binary), '--verify', '--roofline', *common] + (['--quick'] if args.quick else []),
                 d / 'bench_batch.log', env, d, 900)
    passed = split_batch(d / 'bench_batch.log', tags, rc)
    if rc or passed != len(tags):
        (d / 'batch.error').write_text(f'rc={rc} passed={passed}/{len(tags)}')
    log_msg(f'[{k}] verify {passed}/{len(tags)} PASS (rc={rc}, {time.time() - t1:.1f}s)')

    has_msprof = (not args.no_msprof) and bool(shutil.which('msprof'))
    extra_set = EXTRA_PROFILE.get(op, set()) if not args.no_extra_core else set()
    prof_tags = [row for row in tags if row[2] == '1' or row[0] in extra_set]
    if has_msprof:
        t2 = time.time()
        prof_ok = 0
        for tag, bucket, core in prof_tags:
            b = d / tag
            status = json.loads((b / 'status.json').read_text())
            if status['bench'] != 0 and 'host_us=' not in (b / 'bench.log').read_text(errors='ignore'):
                continue
            dest = b / 'PipeUtilization'
            dest.mkdir(exist_ok=True)
            app = ' '.join(shlex.quote(str(x)) for x in [binary, '--case', tag, *common])
            prc = run_cmd(['msprof', '--output=' + str(dest), '--aic-metrics=PipeUtilization', '--application=' + app],
                          b / 'PipeUtilization.log', env, b, 300)
            status['PipeUtilization'] = prc
            (b / 'status.json').write_text(json.dumps(status))
            if prc == 0:
                prof_ok += 1
        log_msg(f'[{k}] msprof PipeUtilization {prof_ok}/{len(prof_tags)} ({time.time() - t2:.1f}s)')

    do_san = (args.san_all or (args.san and not is_base)) and bool(shutil.which('mssanitizer'))
    if do_san:
        t3 = time.time()
        tag_set = {row[0] for row in tags}
        san_list = [t for t in SAN_CRITICAL.get(op, []) if t in tag_set]
        san_fail = []
        for tag in san_list:
            b = d / tag
            status = json.loads((b / 'status.json').read_text())
            for tool in ('memcheck', 'racecheck'):
                src = run_cmd(['mssanitizer', '--tool=' + tool, '--log-level=warn',
                               '--log-file=' + str(b / (tool + '.txt')), '--',
                               str(binary), '--case', tag, '--warmup', '0', '--iters', '1', '--verify'],
                              b / (tool + '.log'), env, b, 300)
                status[tool] = src
                verdict = check_san_log(b, tool, src)
                status[tool + '_verdict'] = verdict
                if verdict != 'PASS':
                    san_fail.append(f'{tag}:{tool}={verdict}')
            (b / 'status.json').write_text(json.dumps(status))
        log_msg(f'[{k}] mssanitizer {len(san_list)} cases (memcheck+racecheck): '
                f'{"0 errors" if not san_fail else ", ".join(san_fail)} ({time.time() - t3:.1f}s)')

    return (passed != len(tags)) or (d / 'batch.error').exists()


def build_gate_report(data, root, out):
    by_var = defaultdict(dict)
    for c in data['cases']:
        by_var[c['variant']][c['tag']] = c

    lines = ['# Stage-2 910B3 Hardware & mssanitizer Gate Report', '', f'Run: `{root.name}`', '']
    summary = {'run': root.name, 'ops': {}}

    for op in ('2323', '2326', '2327'):
        base_v = BASE_FOR[op]
        cands = [f'{op}_S2A', f'{op}_S2B', f'{op}_S2C', f'{op}_S2D', f'{op}_S3A', f'{op}_S3B']
        present = [v for v in [base_v, *cands] if v in by_var]
        if not present:
            continue
        lines += [f'## Operator {op} (PB Baseline: `{base_v}`)', '']
        lines += ['| Variant | Verify | mssanitizer | Profiled | Median Speedup vs PB | Geomean Speedup vs PB | Max Regression | Verdict |',
                  '| --- | --- | --- | --- | --- | --- | --- | --- |']
        base_map = by_var.get(base_v, {})
        op_sum = {}

        for v in present:
            vmap = by_var[v]
            tot = len(vmap)
            ok = sum(1 for r in vmap.values() if r['status'].get('bench') == 0 and r['bench'].get('verify') == 'PASS')
            san_checks, san_bad = 0, []
            for tag, r in vmap.items():
                st = r['status']
                for tool in ('memcheck', 'racecheck'):
                    if tool in st:
                        san_checks += 1
                        if st.get(tool + '_verdict') != 'PASS' and st.get(tool + '_result') != '0 errors':
                            san_bad.append(f'{tag}:{tool}')
            san_str = '—' if not san_checks else (f'PASS ({san_checks})' if not san_bad else 'FAIL: ' + ','.join(san_bad[:3]))
            ratios = []
            worst_reg = 0.0
            worst_tag = ''
            for tag, r in vmap.items():
                u = r['median'].get('us')
                bu = base_map.get(tag, {}).get('median', {}).get('us')
                if u and bu and u > 0 and bu > 0:
                    ratios.append(bu / u)
                    reg = (u - bu) / bu * 100.0
                    if reg > worst_reg:
                        worst_reg = reg
                        worst_tag = tag
            med_sp = f'{statistics.median(ratios):.3f}x' if ratios else '—'
            geo_sp = f'{math.exp(sum(math.log(x) for x in ratios) / len(ratios)):.3f}x' if ratios else '—'
            reg_str = f'+{worst_reg:.1f}% ({worst_tag})' if worst_reg > 0 else '0.0%'
            verdict = 'BASELINE' if v == base_v else (
                'PASS-GATE' if (ok == tot and not san_bad and worst_reg <= 2.0 and ratios and math.exp(sum(math.log(x) for x in ratios) / len(ratios)) >= 1.02)
                else 'CHECK-REG' if (ok == tot and not san_bad)
                else 'FAIL'
            )
            lines.append(f'| {v} | {ok}/{tot} | {san_str} | {len(ratios)} | {med_sp} | {geo_sp} | {reg_str} | **{verdict}** |')
            op_sum[v] = dict(ok=ok, tot=tot, san_bad=san_bad, ratios=len(ratios),
                             median_speedup=(statistics.median(ratios) if ratios else None),
                             geomean_speedup=(math.exp(sum(math.log(x) for x in ratios) / len(ratios)) if ratios else None),
                             worst_reg_pct=worst_reg, worst_tag=worst_tag, verdict=verdict)

        lines += ['', f'### {op} Per-Case Device Time (µs) vs `{base_v}`', '']
        hdr = ['Case', 'Bucket', base_v] + [c for c in cands if c in by_var]
        lines += ['| ' + ' | '.join(hdr) + ' |', '| ' + ' | '.join(['---'] * len(hdr)) + ' |']
        all_tags = sorted(set().union(*(by_var[v].keys() for v in present)))
        for tag in all_tags:
            has_any_prof = any(by_var[v].get(tag, {}).get('median', {}).get('us') for v in present)
            if not has_any_prof:
                continue
            b_rec = base_map.get(tag, {})
            bu = b_rec.get('median', {}).get('us')
            bucket = b_rec.get('bucket') or next((by_var[v][tag]['bucket'] for v in present if tag in by_var[v]), '')
            row = [tag, bucket, f'{bu:.2f}' if bu else '—']
            for c in cands:
                if c not in by_var:
                    continue
                cr = by_var[c].get(tag, {})
                cu = cr.get('median', {}).get('us')
                st = cr.get('status', {}).get('bench')
                if st and st != 0:
                    row.append('FAIL')
                elif cu and bu:
                    pct = (cu - bu) / bu * 100.0
                    row.append(f'{cu:.2f} ({pct:+.1f}%)')
                elif cu:
                    row.append(f'{cu:.2f}')
                else:
                    row.append('—')
            lines.append('| ' + ' | '.join(row) + ' |')
        lines.append('')
        summary['ops'][op] = op_sum

    md = '\n'.join(lines) + '\n'
    for d in {root, out}:
        (d / 'STAGE2_GATE_REPORT.md').write_bytes(md.encode())
        (d / 'STAGE2_GATE_SUMMARY.json').write_bytes(json.dumps(summary, ensure_ascii=False, indent=2).encode())
    log_msg(f'Wrote {out / "STAGE2_GATE_REPORT.md"}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--op', choices=['all', '2323', '2326', '2327'], default='all')
    ap.add_argument('--only', nargs='*', default=None, help='Specific variant names to run')
    ap.add_argument('--jobs', type=int, default=int(os.getenv('JOBS', '16')))
    ap.add_argument('--san', action='store_true', default=True)
    ap.add_argument('--no-san', dest='san', action='store_false')
    ap.add_argument('--san-all', action='store_true')
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--skip-build', action='store_true')
    ap.add_argument('--reuse-all', action='store_true')
    ap.add_argument('--rebuild-base', action='store_true')
    ap.add_argument('--no-msprof', action='store_true')
    ap.add_argument('--s2d', action='store_true', help='Run only 3 PB baselines + 3 S2D candidates')
    ap.add_argument('--s3', action='store_true', help='Run only 3 PB baselines + 5 S3 candidates')
    ap.add_argument('--no-extra-core', action='store_true')
    args = ap.parse_args()

    root = D / 'out' / ('stage2-' + time.strftime('%Y%m%d-%H%M%S') + '-' + str(os.getpid()))
    root.mkdir(parents=True)
    if args.s3 and not args.only:
        args.only = ['2323_V736', '2323_S3A', '2326_V57A', '2326_S3A', '2326_S3B', '2327_v57_01', '2327_S3A', '2327_S3B']
    elif args.s2d and not args.only:
        args.only = ['2323_V736', '2323_S2D', '2326_V57A', '2326_S2D', '2327_v57_01', '2327_S2D']
    selected = [k for k in VARIANTS if (args.op == 'all' or k.startswith(args.op)) and (not args.only or k in args.only)]
    log_msg(f'Stage-2 910B3 run start: {len(selected)} variants -> {selected}')

    bad = False
    try:
        for k in selected:
            try:
                bad = run_variant(k, args, root) or bad
            except Exception as e:
                bad = True
                (root / k).mkdir(parents=True, exist_ok=True)
                (root / k / 'run.error').write_text(str(e))
                log_msg(f'[{k}] ERROR: {e}')
    finally:
        data = parse_xray.report(root, root.parent)
        build_gate_report(data, root, root.parent)
    return int(bad)


if __name__ == '__main__':
    sys.exit(main())
