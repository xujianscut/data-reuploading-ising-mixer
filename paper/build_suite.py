"""Merge the raw sweep records (results/sweep/part1, part2) into suite.json.

For each model family and order k, every hyperparameter configuration that finished all
eight seeds competes; the configuration with the highest mean validation accuracy is kept
and its eight validation-selected test accuracies are stored."""
import json, glob, os, collections, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)) + '/'
files = sorted(glob.glob(HERE + '../results/sweep/part*/*.jsonl')); assert files
rows = {}
for f in files:
    for l in open(f):
        try: r = json.loads(l)
        except ValueError: continue
        if r.get('protocol') != 'val' or 'best_val' not in r or 'val_selected_test' not in r: continue
        rows.setdefault((r['name'], r['k'], r['seed'], r['lr'], r['epochs']), r)
def fam(n):
    n = n.rsplit('_i', 1)[0] if n.startswith('hofm_') else n
    return {'attn1_d16': 'attn1', 'attn1_d32': 'attn1', 'fnet_s': 'fnet', 'fnet_m': 'fnet'}.get(n, n)
g = collections.defaultdict(lambda: collections.defaultdict(dict))
for (n, k, s, lr, ep), r in rows.items(): g[(fam(n), k)][(n, lr, ep)][s] = r
out = {}
for (f, k), h in sorted(g.items()):
    full = {hp: v for hp, v in h.items() if len(v) >= 8}
    if not full: continue
    b = max(full, key=lambda hp: np.mean([r['best_val'] for r in full[hp].values()]))
    t = [full[b][s]['val_selected_test'] for s in range(8)]
    out[f'{f}|{k}'] = dict(cfg=list(b), params=full[b][0]['params'], acc=t, ncfg=len(full), ntot=len(h))
print(len(files), 'files,', len(rows), 'runs,', len(out), 'cells')
json.dump(out, open(HERE + 'suite.json', 'w'), indent=1)
