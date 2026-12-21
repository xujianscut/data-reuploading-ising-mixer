"""Coupling graphs at equal depth (Sec. VI F): DRIM with ring, butterfly, and all-to-all couplings,
n=12, L=3 and 4, validation protocol; the learning rate is chosen per setting on validation data."""
import json, os, collections, numpy as np
H = os.path.dirname(os.path.abspath(__file__)) + '/'
g = collections.defaultdict(lambda: collections.defaultdict(dict)); par = {}
for l in open(H + '../results/pra/graphs.jsonl'):
    r = json.loads(l); g[(r['name'], r['k'])][r['lr']][r['seed']] = r; par[r['name']] = r['params']
S = json.load(open(H + 'suite.json'))
for name in ['ring_L3', 'ring_L4', 'butterfly_L3', 'butterfly_L4']:
    cells = []
    for k in (3, 4, 5, 6):
        h = g[(name, k)]; full = {lr: v for lr, v in h.items() if len(v) == 8}; assert len(full) == 3
        b = max(full, key=lambda lr: np.mean([r['best_val'] for r in full[lr].values()]))
        a = np.array([full[b][s]['val_selected_test'] for s in range(8)]); cells.append(f'{a.mean():.2f} ({int((a >= .9).sum())}/8)')
    print(f'{name:13s} params={par[name]:4d}  ' + '  '.join(cells))
print('all_L3        params= 296  ' + '  '.join(f"{np.mean(S[f'qha|{k}']['acc']):.2f} ({sum(x >= .9 for x in S[f'qha|{k}']['acc'])}/8)" for k in (3, 4, 5, 6)))
