"""Table I: exact one-sided Wilcoxon signed-rank test of DRIM against the tuned single attention
layer, on the paired differences of correct test predictions (1500 test sequences) over the eight
seeds. Tied absolute differences receive average ranks and the null distribution is obtained by
enumerating all 2^8 sign patterns. Holm correction over k = 4, 5, 6."""
import json, os, itertools, numpy as np
from scipy.stats import rankdata
d = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'suite.json')))
def exact(diff):
    diff = diff[diff != 0]; r = rankdata(np.abs(diff)); obs = r[diff > 0].sum()
    null = [sum(ri for ri, s in zip(r, sg) if s) for sg in itertools.product([0, 1], repeat=len(r))]
    return np.mean(np.array(null) >= obs - 1e-9)
p = {}
for k in (4, 5, 6):
    diff = np.rint(1500 * (np.array(d[f'qha|{k}']['acc']) - np.array(d[f'attn1|{k}']['acc']))).astype(int)
    p[k] = exact(diff); print(f'k={k}: differences in correct predictions {diff.tolist()}  p={p[k]:.4f}')
order = sorted(p, key=p.get); run = 0
for i, k in enumerate(order): run = max(run, min(1, (len(p) - i) * p[k])); print(f'k={k}: Holm {run:.3f}')
