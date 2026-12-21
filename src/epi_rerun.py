"""Re-run the epistasis tables under ONE protocol (fixed final epoch, seeds 0-5, 45 epochs, same
generator and models as epistasis2.py) to fix three issues raised in review / found in audit:
  1. noise-sweep table was a stale 3-seed best-epoch run -> rerun nu in {0,0.1,0.2} at k=3.
  2. MDR picked its k-tuple by TEST accuracy -> select by TRAIN accuracy (old variant also logged).
  3. attribution probe: mean|grad| (paper) vs permutation importance (interaction-aware, discrete).
QHA uses the GPU statevector re-implementation (qsim.QHASim, verified equal to PennyLane to 1e-7).
"""
import argparse, json, os, sys, time, itertools
import numpy as np, torch
os.environ["QHA_REPORT"] = "final"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
torch.set_num_threads(2)
from epistasis2 import make_epistasis, attribution, Linear
from d0_order_k_gap import MLP, HOFM, FM, count_params, train_eval
from qsim import QHASim


def mdr_both(gtr, ytr, gte, yte, k):
    n = gtr.shape[1]; best = dict(train=(-1, None, None), test=(-1, None, None))
    for S in itertools.combinations(range(n), k):
        kt = np.zeros(len(ytr), int); ke = np.zeros(len(yte), int); b = 1
        for i in S:
            kt += gtr[:, i] * b; ke += gte[:, i] * b; b *= 3
        cl = np.zeros(3 ** k, int)
        for c in range(3 ** k):
            m = kt == c
            cl[c] = int(ytr[m].mean() >= 0.5) if m.any() else 0
        tr = (cl[kt] == ytr).mean(); te = (cl[ke] == yte).mean()
        if tr > best["train"][0]: best["train"] = (tr, te, set(S))
        if te > best["test"][0]: best["test"] = (te, te, set(S))
    return best


def perm_importance(model, X, y, k, dev, reps=5, seed=0):
    g = torch.Generator().manual_seed(seed)
    model.eval()
    with torch.no_grad():
        base = (model(X.to(dev)).argmax(-1).cpu() == y).float().mean().item()
        drops = []
        for i in range(X.shape[1]):
            d = 0
            for _ in range(reps):
                Xp = X.clone(); Xp[:, i] = Xp[torch.randperm(X.shape[0], generator=g), i]
                d += base - (model(Xp.to(dev)).argmax(-1).cpu() == y).float().mean().item()
            drops.append(d / reps)
    drops = torch.tensor(drops)
    return set(torch.topk(drops, k).indices.tolist()), drops


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int); ap.add_argument("--noise", type=float); ap.add_argument("--seed", type=int)
    ap.add_argument("--out", default="res/epi_rerun.jsonl")
    a = ap.parse_args()
    n, k, seed = 12, a.k, a.seed
    torch.manual_seed(seed); np.random.seed(seed)
    gtr, Xtr, ytr, gte, Xte, yte, S = make_epistasis(n, k, 0.29, a.noise, 4000, 2000, seed)
    Sset = set(int(s) for s in S)
    Xtr_t, ytr_t, Xte_t, yte_t = map(torch.tensor, (Xtr, ytr, Xte, yte))
    recs = []
    t0 = time.time(); b = mdr_both(gtr, ytr, gte, yte, k)
    for sel in ("train", "test"):
        _, te, Sh = b[sel]
        recs.append(dict(model=f"mdr_sel{sel}", acc=round(float(te), 4), exact=int(Sh == Sset),
                         prec=round(len(Sh & Sset) / k, 3), secs=round(time.time() - t0, 1)))
    for mname in ["linear", "pairwise", "hofm", "mlp", "quantum"]:
        t0 = time.time(); torch.manual_seed(seed)
        dev = "cpu"
        if mname == "linear": model = Linear(n)
        elif mname == "pairwise": model = FM(n, rank=23)
        elif mname == "hofm": model = HOFM(n, rank=6, degree=5)
        elif mname == "mlp": model = MLP(n, hidden=64)
        else: model = QHASim(n, 3); dev = "cuda"
        npar = count_params(model)
        npar_used = npar - (2 * n * 6 + 2 if mname == "hofm" else 0)   # V[0],V[1],beta[0],beta[1] unused
        acc = train_eval(model, Xtr_t, ytr_t, Xte_t, yte_t, 45, 5e-3, 64, dev)
        r = dict(model=mname, params=npar, params_used=npar_used, acc=round(acc, 4), secs=None)
        if mname in ("mlp", "quantum", "hofm", "pairwise"):
            model = model.to(dev)
            Xa = Xte_t[:1000].to(dev)
            top, _ = attribution(model, Xa, k)
            r.update(grad_exact=int(top == Sset), grad_prec=round(len(top & Sset) / k, 3))
            topp, drops = perm_importance(model, Xte_t[:1000], yte_t[:1000], k, dev, seed=seed)
            r.update(perm_exact=int(topp == Sset), perm_prec=round(len(topp & Sset) / k, 3),
                     perm_drop_in=round(float(drops[list(Sset)].mean()), 4),
                     perm_drop_out=round(float(drops[[i for i in range(n) if i not in Sset]].mean()), 4))
        r["secs"] = round(time.time() - t0, 1)
        recs.append(r)
    with open(a.out, "a") as f:
        for r in recs:
            r.update(k=k, noise=a.noise, seed=seed, support=sorted(Sset))
            f.write(json.dumps(r) + "\n")
            print(json.dumps(r), flush=True)


if __name__ == "__main__":
    main()
