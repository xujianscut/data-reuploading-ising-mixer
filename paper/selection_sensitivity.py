"""Sensitivity of Table I to the rule that picks the configuration: pooled over the eight tasks
(paper), per task, and leave one task out. Ties are reported as the range over tied configurations."""
import json, glob, os, collections, numpy as np
H = os.path.dirname(os.path.abspath(__file__)) + '/'
rows = {}
for f in sorted(glob.glob(H + '../results/sweep/part*/*.jsonl')):
    for l in open(f):
        try: r = json.loads(l)
        except ValueError: continue
        if r.get('protocol') != 'val' or 'best_val' not in r or 'val_selected_test' not in r: continue
        rows.setdefault((r['name'], r['k'], r['seed'], r['lr'], r['epochs']), r)
fam = lambda n: {'attn1_d16': 'attn1', 'attn1_d32': 'attn1'}.get(n, n)
g = collections.defaultdict(lambda: collections.defaultdict(dict))
for (n, k, s, lr, ep), r in rows.items(): g[(fam(n), k)][(n, lr, ep)][s] = r
for m in ('attn1', 'qha'):
    for k in (4, 5, 6):
        full = {hp: v for hp, v in g[(m, k)].items() if len(v) >= 8}
        V = {hp: np.array([full[hp][s]['best_val'] for s in range(8)]) for hp in full}
        T = {hp: np.array([full[hp][s]['val_selected_test'] for s in range(8)]) for hp in full}
        def solved(pick):          # pick(s) -> list of tied configs for task s
            lo = sum(min(T[hp][s] for hp in pick(s)) >= .9 for s in range(8))
            hi = sum(max(T[hp][s] for hp in pick(s)) >= .9 for s in range(8))
            return f'{lo}' if lo == hi else f'{lo}-{hi}'
        best = lambda score: [hp for hp in full if np.isclose(score(hp), max(score(h) for h in full))]
        pooled = solved(lambda s: best(lambda hp: V[hp].mean()))
        per = solved(lambda s: best(lambda hp: V[hp][s]))
        loo = solved(lambda s: best(lambda hp: np.delete(V[hp], s).mean()))
        print(f'{m:6s} k={k} configs={len(full):2d}  pooled {pooled}/8  per-task {per}/8  leave-one-out {loo}/8')
