"""Real-gate table: generic re-uploading circuit with a CNOT ring, without R_Z, with fixed T gates, and with
trainable R_Z (results/qst/realgate.jsonl; validation protocol, learning rate chosen by mean validation accuracy)."""
import json, collections, numpy as np
from common import RES
R = {}
for l in open(RES + 'qst/realgate.jsonl'):
    r = json.loads(l); R.setdefault((r['name'], r['k'], r['lr'], r['seed']), r)
assert len(R) == 576, len(R)
rows = [('none', '$R_Y$, CNOT (real gates)'), ('T', '\\quad + fixed $T$ gate'), ('train', '\\quad + trainable $R_Z$')]
rep = {}
for L in (3, 6):
    for rz, lab in rows:
        cells = []
        for k in (3, 4, 5, 6):
            g = collections.defaultdict(list)
            for (nm, kk, lr, s), r in R.items():
                if nm == f'vqc_{rz}_L{L}' and kk == k: g[lr].append(r)
            assert sorted(map(len, g.values())) == [8, 8, 8]
            v = max(g.values(), key=lambda v: np.mean([r['best_val'] for r in v])); a = np.array([r['val_selected_test'] for r in v])
            c = [r['cube_acc'] for v2 in g.values() for r in v2]
            cells.append(f'${a.mean():.2f}\\pm{a.std():.2f}$ ({(a >= .9).sum()})')
            rep[f'{rz} L={L} k={k}'] = dict(params=v[0]['params'], lr=v[0]['lr'], solved=int((a >= .9).sum()), mean=round(a.mean(), 3),
                std=round(a.std(), 3), best=a.max(), cube_min=min(c), cube_max=max(c), any_lr=[int(sum(r['val_selected_test'] >= .9 for r in x)) for _, x in sorted(g.items())])
        print(f'{lab} & {L} & {v[0]["params"]} & ' + ' & '.join(cells) + ' \\\\')
print(json.dumps(rep, indent=0, default=float)); json.dump(rep, open('realgate_numbers.json', 'w'), indent=1, default=float)
for rz in ('none',):      # Proposition 3(a): exactly half of the cube at odd order, every run and learning rate
    for L in (3, 6):
        for k in (3, 5): assert rep[f'{rz} L={L} k={k}']['cube_min'] == rep[f'{rz} L={L} k={k}']['cube_max'] == .5, rep[f'{rz} L={L} k={k}']
