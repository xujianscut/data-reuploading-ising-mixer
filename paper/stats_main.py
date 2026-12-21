"""One-sided Wilcoxon signed-rank tests, DRIM versus the tuned attention layer over eight seeds,
Holm corrected over k = 4, 5, 6 (Table I)."""
import json, os
from scipy.stats import wilcoxon
d = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'suite.json')))
p = {k: wilcoxon(d[f'qha|{k}']['acc'], d[f'attn1|{k}']['acc'], alternative='greater').pvalue for k in (4, 5, 6)}
order = sorted(p, key=p.get); holm, run = {}, 0
for i, k in enumerate(order): run = max(run, min(1, (len(p) - i) * p[k])); holm[k] = run
for k in (4, 5, 6): print(f'k={k}: p={p[k]:.4f}  Holm={holm[k]:.3f}')
