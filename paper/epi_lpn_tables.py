"""Epistasis table and the learning-parity-with-noise numbers, from results/epi_tune,
results/lpn_tune (tuned models) and results/sweep/part1/epi_rerun.jsonl (fixed models, MDR).
Tuned models: the configuration with the best mean validation accuracy over seeds is kept."""
import json, glob, os, collections, numpy as np
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results') + '/'
def tuned(pat, nseed):
    rows = {}
    fs = glob.glob(R + pat); assert fs, pat
    for f in fs:
        for l in open(f):
            r = json.loads(l)
            rows.setdefault((r['fam'], json.dumps(r['cfg'], sort_keys=True), r['k'], r['noise'], r['seed'], r['lr'], r['epochs'], r['wd']), r)
    g = collections.defaultdict(lambda: collections.defaultdict(dict))
    for (fam, c, k, nu, s, lr, ep, wd), r in rows.items(): g[(fam, k, nu)][(c, lr, ep, wd)][s] = r
    out = {}
    for key, h in g.items():
        full = {hp: v for hp, v in h.items() if len(v) >= nseed}
        b = max(full, key=lambda hp: np.mean([r['best_val'] for r in full[hp].values()]))
        rs = [full[b][s] for s in sorted(full[b])][:nseed]
        out[key] = dict(acc=[r['val_selected_test'] for r in rs], params=rs[0]['params'],
                        grad=np.mean([r['grad_exact'] for r in rs]), perm=np.mean([r['perm_exact'] for r in rs]), ncfg=len(full))
    return out
T = tuned('epi_tune/part*/*.jsonl', 6)
F = collections.defaultdict(list)
for l in open(R + 'sweep/part1/epi_rerun.jsonl'):
    r = json.loads(l); F[(r['model'], r['k'], r['noise'])].append(r)
fmt = lambda a: f'{np.mean(a):.2f}+-{np.std(a):.2f}'
cols = [('linear', 'F'), ('pairwise', 'F'), ('mdr_seltrain', 'F'), ('hofm_r2', 'T'), ('hofm_r6', 'T'), ('tiny_mlp', 'T'), ('mlp', 'T'), ('qha', 'T')]
print('setting      ' + '  '.join(f'{c:>12s}' for c, _ in cols))
for k, nu in [(2, .1), (3, 0.), (3, .1), (3, .2), (4, .1)]:
    cells = []
    for c, src in cols:
        cells.append(fmt([r['acc'] for r in F[(c, k, nu)]]) if src == 'F' else fmt(T[(c, k, nu)]['acc']))
    print(f'k={k} nu={nu:<4} ' + '  '.join(f'{x:>12s}' for x in cells))
print('params', {c: T[(c, 3, .1)]['params'] for c, s in cols if s == 'T'}, 'configs', {c: T[(c, 3, .1)]['ncfg'] for c, s in cols if s == 'T'})
print('DRIM gradient-score recovery per setting:', {f'k={k},nu={nu}': T[('qha', k, nu)]['grad'] for (f, k, nu) in T if f == 'qha'})
print('permutation recovery, tuned models:', min(v['perm'] for v in T.values()))
L = tuned('lpn_tune/part*/*.jsonl', 6)
print('LPN k=4 nu=0.05:', {f: fmt(v['acc']) for (f, k, nu), v in L.items()})
