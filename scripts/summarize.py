"""Mean and sample standard deviation of all finished runs, next to the reference results."""
import collections
import glob
import json
import statistics

with open('results/reference.json') as f:
    reference = json.load(f)
name = {}
for p in glob.glob('configs/*.json'):
    with open(p) as f:
        c = json.load(f)
    name[c['dataset'], c['increment']] = p[len('configs/'):-len('.json')]


def cell(values):
    return f'{statistics.mean(values):.2f} ± {statistics.stdev(values) if len(values) > 1 else 0:.2f}' if values else '-'


runs = collections.defaultdict(dict)
for p in glob.glob('logs/*/*/*/reproduce/*.json'):
    with open(p) as f:
        r = json.load(f)
    s = r['settings']
    for m, v in r['readouts'].items():
        runs[name[s['dataset'], s['increment']], m][str(s['seed'])] = v
print('| config | readout | seeds | A_last | reference, same seeds | A_avg | reference, same seeds |\n|---|---|---|---|---|---|---|')
for (n, m), v in sorted(runs.items()):
    row = [n, m, ' '.join(sorted(v))]
    for k in ('A_last', 'A_avg'):
        row += [cell([100 * x[k] for x in v.values()]), cell([reference[n][m][s][k] for s in v if s in reference.get(n, {}).get(m, {})])]
    print('|', ' | '.join(row), '|')
