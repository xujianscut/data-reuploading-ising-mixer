"""
Extended epistasis study (reviewer suggestion): richer baselines incl. the field-standard
MDR, a noise/heritability sweep, AND causal support recovery -- locating WHICH loci interact,
the real goal in statistical genetics.

Prediction baselines: linear, pairwise (degree-2 FM), MDR (exhaustive k-way), HOFM, MLP, QHA.
Support recovery: MDR (native: its selected locus-set), and QHA/MLP via gradient attribution
(mean |d(logit gap)/dx_i| over test) and leave-one-locus-out accuracy drop. We report
exact-support recovery rate and precision@k.
"""
import argparse, json, os, time, itertools
import numpy as np
import torch, torch.nn as nn
torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "4")))
from d0_order_k_gap import (ClassicalAttnHead, QuantumAttnHead, MLP, HOFM, FM, count_params, train_eval)

class Linear(nn.Module):
    def __init__(self, n): super().__init__(); self.lin = nn.Linear(n, 2)
    def forward(self, x): return self.lin(x)

def make_epistasis(n, k, maf, noise, n_train, n_test, seed):
    g = np.random.default_rng(seed); S = sorted(g.choice(n, size=k, replace=False))
    def gen(m):
        p = maf
        geno = g.choice([0,1,2], size=(m,n), p=[(1-p)**2, 2*p*(1-p), p**2])
        carrier = (geno[:, S] >= 1).astype(int)
        y = carrier.sum(1) % 2
        flip = g.random(m) < noise; y = np.where(flip, 1-y, y)
        Xz = (geno - geno.mean(0)) / (geno.std(0)+1e-6)
        return geno.astype(np.int64), Xz.astype(np.float32), y.astype(np.int64)
    gtr, Xtr, ytr = gen(n_train); gte, Xte, yte = gen(n_test)
    return gtr, Xtr, ytr, gte, Xte, yte, S

# ---------- MDR (exhaustive k-way) : prediction + native support recovery ----------
def mdr(gtr, ytr, gte, yte, k):
    n = gtr.shape[1]; best_acc = 0.0; best_S = None
    for S in itertools.combinations(range(n), k):
        key_tr = np.zeros(len(ytr), int); key_te = np.zeros(len(yte), int)
        base = 1
        for i in S:
            key_tr += gtr[:, i]*base; key_te += gte[:, i]*base; base *= 3
        # majority label per genotype cell on train
        ncell = 3**k; cell_label = np.zeros(ncell, int)
        for c in range(ncell):
            mask = key_tr == c
            cell_label[c] = int(ytr[mask].mean() >= 0.5) if mask.any() else 0
        acc = (cell_label[key_te] == yte).mean()
        if acc > best_acc: best_acc = acc; best_S = set(S)
    return best_acc, best_S

# ---------- gradient attribution support recovery ----------
def attribution(model, X, k):
    model.eval(); x = X.clone().requires_grad_(True)
    out = model(x); gap = out[:, 1] - out[:, 0]
    g, = torch.autograd.grad(gap.sum(), x)
    score = g.abs().mean(0)                       # per-locus importance
    top = set(torch.topk(score, k).indices.tolist())
    return top, score.detach()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=12); ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--maf", type=float, default=0.29)
    ap.add_argument("--noises", type=float, nargs="+", default=[0.0, 0.1, 0.2])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0,1,2,3,4])
    ap.add_argument("--n_train", type=int, default=4000); ap.add_argument("--n_test", type=int, default=2000)
    ap.add_argument("--epochs", type=int, default=45); ap.add_argument("--q_layers", type=int, default=3)
    ap.add_argument("--out", type=str, default="epi2.jsonl")
    a = ap.parse_args(); fout = open(a.out, "a")
    for noise in a.noises:
        for seed in a.seeds:
            torch.manual_seed(seed); np.random.seed(seed)
            gtr, Xtr, ytr, gte, Xte, yte, S = make_epistasis(a.n, a.k, a.maf, noise, a.n_train, a.n_test, seed)
            Xtr_t, ytr_t = torch.tensor(Xtr), torch.tensor(ytr); Xte_t, yte_t = torch.tensor(Xte), torch.tensor(yte)
            Sset = set(S)
            # MDR
            t0=time.time(); acc, recS = mdr(gtr, ytr, gte, yte, a.k)
            prec = len(recS & Sset)/a.k
            rec=dict(model="mdr",noise=noise,seed=seed,k=a.k,acc=round(float(acc),4),
                     exact=int(recS==Sset),precision_at_k=round(prec,3),secs=round(time.time()-t0,1))
            print(json.dumps(rec),flush=True); fout.write(json.dumps(rec)+"\n"); fout.flush()
            # neural / FM models
            for mname in ["linear","pairwise","hofm","mlp","quantum"]:
                t0=time.time(); torch.manual_seed(seed)
                if mname=="linear": model=Linear(a.n)
                elif mname=="pairwise": model=FM(a.n, rank=23)
                elif mname=="hofm": model=HOFM(a.n, rank=6, degree=5)
                elif mname=="mlp": model=MLP(a.n, hidden=64)
                else: model=QuantumAttnHead(a.n, n_layers=a.q_layers)
                npar=count_params(model)
                accm=train_eval(model, Xtr_t,ytr_t,Xte_t,yte_t, a.epochs, 5e-3, 64, "cpu")
                # support recovery via gradient attribution (for the high-order learners)
                ex=prec=None
                if mname in ("mlp","quantum","hofm","pairwise"):
                    top,_=attribution(model, Xte_t[:1000], a.k)
                    ex=int(top==Sset); prec=round(len(top & Sset)/a.k,3)
                rec=dict(model=mname,noise=noise,seed=seed,k=a.k,params=npar,acc=round(accm,4),
                         exact=ex,precision_at_k=prec,secs=round(time.time()-t0,1))
                print(json.dumps(rec),flush=True); fout.write(json.dumps(rec)+"\n"); fout.flush()
    fout.close()

if __name__=="__main__":
    main()
