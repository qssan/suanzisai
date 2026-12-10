import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WORK = Path((ROOT / 'v78-workdir.txt').read_text().strip())
reports = {}
for tag in ['v6A', 'v76', 'v77', 'v78']:
    p = WORK / (tag + '.json')
    if p.exists():
        reports[tag] = json.loads(p.read_text())
        assert len(reports[tag]) >= 500
        assert all(v['bad_bytes'] == 0 and v['input_unchanged'] and v['gm_guards'] == 'pass' for v in reports[tag].values())
if 'v76' not in reports or 'v77' not in reports:
    raise SystemExit('Waiting for both v7.6 and v7.7 reports')
comparisons = {}
for tag, report in reports.items():
    if tag == 'v76': continue
    rows = []
    for name, before in reports['v76'].items():
        after = report[name]
        old, new = before['median_us'], after['median_us']
        rows.append({'case': name, 'baseline_us': old, 'candidate_us': new, 'speedup': old / new, 'delta_us': new - old})
    comparisons[tag] = rows
    print(tag, 'geomean speedup:', round(statistics.geometric_mean(r['speedup'] for r in rows), 4))
    print('IMPROVEMENTS', json.dumps(sorted(rows, key=lambda r: r['speedup'], reverse=True)[:20], indent=1))
    print('REGRESSIONS', json.dumps(sorted(rows, key=lambda r: r['speedup'])[:25], indent=1))
    print('PUBLIC', json.dumps([r for r in rows if r['case'].startswith('public')], indent=1))
(WORK / 'comparison.json').write_text(json.dumps(comparisons, indent=1) + '\n')
