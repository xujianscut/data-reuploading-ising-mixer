"""Gradient variance of <Z_0> with respect to the first-block rotation angle of qubit 0, over random
angles and a random Boolean input, for three coupling graphs at the same number of blocks (Fig. 4e)."""
import argparse, json, math, numpy as np, torch
from qsim import QHASim
ap = argparse.ArgumentParser(); ap.add_argument("--ns", type=int, nargs="+", default=[4, 6, 8, 10, 12, 14])
ap.add_argument("--Ls", type=int, nargs="+", default=[3, 4]); ap.add_argument("--samples", type=int, default=500)
ap.add_argument("--out", default="res/grad_equal_depth.jsonl"); ap.add_argument("--device", default="cuda")
a = ap.parse_args()
for L in a.Ls:
    for n in a.ns:
        for ent in ("all", "ring", "butterfly"):
            torch.manual_seed(1000 * L + n)
            g = []
            for s in range(a.samples):
                m = QHASim(n, L, ent).to(a.device)          # angles drawn uniformly in [0, 2pi)
                x = (torch.randint(0, 2, (1, n), device=a.device).float() * 2 - 1)
                z = m.expvals(x)[0, 0]; z.backward(); g.append(m.rot_w.grad[0, 0].item())
            g = np.array(g); v = float(g.var())
            bs = np.random.default_rng(0).choice(g, (2000, g.size)).var(1)
            rec = dict(n=n, L=L, ent=ent, var=v, ci=[float(np.quantile(bs, .025)), float(np.quantile(bs, .975))],
                       samples=a.samples, pairs=len(m.pairs))
            print(json.dumps(rec), flush=True); open(a.out, "a").write(json.dumps(rec) + "\n")
