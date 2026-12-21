"""Fourier-probe table (results/probe) and IBM hardware table (results/hardware)."""
import json, glob, os, collections, numpy as np
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results') + '/'
g = collections.defaultdict(list)
for l in open(R + 'probe/fourier.jsonl'):
    r = json.loads(l); g[(r['model'], r['k'])].append(r)
print('model        k   acc    chi_S  proper  infl  grad')
for (m, k), rs in sorted(g.items()):
    f = lambda key: np.mean([r[key] for r in rs])
    print(f'{m:12s} {k}  {f("acc_all_inputs"):.3f}  {f("mass_on_chiS"):.3f}  {f("mass_on_proper_subsets"):.3f}  '
          f'{sum(r["infl_exact"] for r in rs)}/{len(rs)}   {sum(r["grad_exact"] for r in rs)}/{len(rs)}')
print('\n n  depth  sim   hw    rho')
for f in sorted(glob.glob(R + 'hardware/hw_results*.json'), key=lambda f: json.load(open(f))['n']):
    d = json.load(open(f)); print(f"{d['n']:2d}  {d['depth']:4d}  {d['sim_acc']:.2f}  {d['hw_acc']:.2f}  {d['sim_hw_corr']:.2f}")
