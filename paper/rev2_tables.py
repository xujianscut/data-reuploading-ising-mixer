"""Summaries of the second-round runs in results/rev2 (validation protocol, cube probe of the
validation-selected model): fresh supports, probe of the selected models, cube accuracy of the
Clifford circuits at order five, circuits without couplings, and the single detuned edge."""
import json, glob, collections, numpy as np
from common import RES
P = RES + 'rev2/'
def rows(f):
    fs = glob.glob(P + f); assert fs, f
    return [json.loads(l) for x in fs for l in open(x)]
def pick(rs, key):
    """per key: the learning rate with highest mean best_val over the complete seed set"""
    g = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rs: g[key(r)][r['lr']].append(r)
    out = {}
    for k, h in g.items():
        m = max(len(v) for v in h.values()); full = {lr: v for lr, v in h.items() if len(v) == m}
        out[k] = max(full.values(), key=lambda v: np.mean([r['best_val'] for r in v]))
    return out
sv = lambda v: int(sum(r['val_selected_test'] >= .9 for r in v))
rep = {}
# fresh supports, locked hyperparameters, three initializations each
g = collections.defaultdict(list)
for r in rows('fresh.jsonl'): g[(r['name'], r['k'])].append(r)
for (nm, k), v in sorted(g.items()):
    assert len(v) == 24, (nm, k, len(v))
    by = collections.defaultdict(list)
    for r in v: by[r['seed']].append(r['val_selected_test'] >= .9)
    rep[f'fresh {nm} k={k}'] = dict(runs=f'{sv(v)}/24', supports_any=f'{sum(any(b) for b in by.values())}/8',
        supports_all=f'{sum(all(b) for b in by.values())}/8', mean=round(np.mean([r["val_selected_test"] for r in v]), 3),
        cube=round(np.mean([r['cube_acc'] for r in v]), 3))
# probe of the selected models
suite = json.load(open(RES + '../paper/suite.json'))
fam = {'attn1_d16': 'attn1', 'qha': 'qha', 'tiny_mlp': 'tiny_mlp'}
g = collections.defaultdict(list)
for r in rows('probe_sel.jsonl'): g[(r['name'], r['k'])].append(r)
for (nm, k), v in sorted(g.items()):
    assert len(v) == 8, (nm, k); v = sorted(v, key=lambda r: r['seed'])
    ref = suite[f'{fam[nm]}|{k}']['acc']
    rep[f'probe {nm} k={k}'] = dict(test=round(np.mean([r['val_selected_test'] for r in v]), 3), suite=round(np.mean(ref), 3),
        max_dev_vs_suite=round(max(abs(r['val_selected_test'] - a) for r, a in zip(v, ref)), 4),
        cube=round(np.mean([r['cube_acc'] for r in v]), 4), chiS=round(np.mean([r['mass_chiS'] for r in v]), 4),
        chiS_min=round(min(r['mass_chiS'] for r in v), 5), proper=round(np.mean([r['mass_proper'] for r in v]), 4),
        infl=f"{sum(r['infl_exact'] for r in v)}/8", grad=f"{sum(r['grad_exact'] for r in v)}/8")
# Clifford circuits at order five on the whole cube
for (n, L), v in sorted(pick(rows('cube.jsonl'), lambda r: (r['n'], r['cfg']['L'])).items()):
    c = [r['cube_acc'] for r in v]
    rep[f'cube n={n} L={L} k=5'] = dict(lr=v[0]['lr'], test=round(np.mean([r['val_selected_test'] for r in v]), 3),
        cube_mean=round(np.mean(c), 4), cube_max=round(max(c), 4), solved=f'{sv(v)}/8')
# no couplings
for (nm, k), v in sorted(pick(rows('nocoup.jsonl'), lambda r: (r['name'], r['k'])).items()):
    rep[f'{nm} k={k}'] = dict(params=v[0]['params'], test=round(np.mean([r['val_selected_test'] for r in v]), 3),
        cube=round(np.mean([r['cube_acc'] for r in v]), 4), cube_max=round(max(r['cube_acc'] for r in v), 4), solved=f'{sv(v)}/8')
# single detuned edge
for d, v in sorted(pick(rows('edge.jsonl'), lambda r: round(float(r['name'].split('_')[1]), 4)).items()):
    rep[f'edge delta={d}'] = dict(test=round(np.mean([r['val_selected_test'] for r in v]), 3),
        min=round(min(r['val_selected_test'] for r in v), 3), cube=round(np.mean([r['cube_acc'] for r in v]), 3),
        solved=f'{sv(v)}/8', chiS=round(np.mean([r['mass_chiS'] for r in v]), 3))
for k, v in rep.items(): print(k, v)
json.dump(rep, open(P + 'rev2_summary.json', 'w'), indent=1)
# LaTeX rows of the probe table (Table IV)
lab = {'qha': 'DRIM', 'tiny_mlp': 'MLP (302)', 'attn1_d16': 'Attention'}
L = []
for nm in ['qha', 'tiny_mlp', 'attn1_d16']:
    for k in (4, 5, 6):
        d = rep[f'probe {nm} k={k}']
        L.append(f"{lab[nm]} & {k} & {d['test']:.3f} & {d['cube']:.3f} & {d['chiS']:.3f} & {d['proper']:.3f} & {d['infl']} & {d['grad']}\\\\")
open(RES + '../paper/probe_rows.tex', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
