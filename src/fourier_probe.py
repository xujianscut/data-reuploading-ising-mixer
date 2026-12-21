"""Controlled mechanism probe on the parity task (n=12): train a model, then on ALL 2^12 inputs
  * Walsh-Hadamard spectrum of the logit gap g(x): mass on the target chi_S, on proper subsets
    of S, and by degree;
  * exact Boolean influence Inf_i = Pr_x[sign g(x) != sign g(x xor e_i)]  (data-domain only);
  * mean |dg/dx_i| at the data points (the paper's attribution; uses the continuous extension).
Writes one JSON line per (model, k, seed)."""
import argparse, json, os, sys, time
import numpy as np, torch, torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
torch.set_num_threads(2)
from qsim import QHASim
from d0_order_k_gap import make_parity_dataset, ClassicalAttnHead, TinyMLP


def wht(v):
    v = v.copy(); h = 1
    while h < len(v):
        v = v.reshape(-1, 2, h); a, b = v[:, 0, :].copy(), v[:, 1, :].copy()
        v[:, 0, :], v[:, 1, :] = a + b, a - b; v = v.reshape(-1); h *= 2
    return v / len(v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qha"); ap.add_argument("--k", type=int); ap.add_argument("--seed", type=int)
    ap.add_argument("--lr", type=float, default=8e-3); ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--out", default="res_probe/fourier.jsonl")
    a = ap.parse_args(); n = 12; dev = "cuda"
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    Xtr, ytr, Xte, yte, S = make_parity_dataset(n, a.k, 2500, 1500, a.seed)
    torch.manual_seed(a.seed)
    model = {"qha": lambda: QHASim(n, 3), "attn": lambda: ClassicalAttnHead(n, d_model=16),
             "tiny_mlp": lambda: TinyMLP(n, 20)}[a.model]().to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs); lf = nn.CrossEntropyLoss()
    Xtr, ytr = Xtr.to(dev), ytr.to(dev)
    for ep in range(a.epochs):
        model.train(); perm = torch.randperm(len(Xtr), device=dev)
        for i in range(0, len(Xtr), 128):
            idx = perm[i:i + 128]; opt.zero_grad(); lf(model(Xtr[idx]), ytr[idx]).backward(); opt.step()
        sch.step()
    model.eval()
    # all inputs, index i <-> bits with wire 0 = MSB (so WHT index T has bit (n-1-j) for variable j)
    idx = np.arange(1 << n); bits = ((idx[:, None] >> (n - 1 - np.arange(n))[None]) & 1)
    Xall = torch.tensor(1 - 2 * bits, dtype=torch.float32, device=dev)   # bit 0 -> +1
    with torch.no_grad():
        out = torch.cat([model(Xall[i:i + 512]) for i in range(0, len(Xall), 512)])
    g = (out[:, 1] - out[:, 0]).double().cpu().numpy()
    # label y = parity of (x>0) on S  ->  y=1 iff prod_{S} x = (-1)^k ... use sign agreement with chi_S
    chi = np.prod((1 - 2 * bits)[:, S], axis=1)
    acc_all = float(((g > 0).astype(int) == ((((1 - 2 * bits)[:, S] > 0).sum(1)) % 2)).mean())
    c = wht(g); mass = c ** 2; tot = mass[1:].sum() + 1e-30
    Tmask = sum(1 << (n - 1 - j) for j in S)
    deg = np.array([bin(t).count("1") for t in range(1 << n)])
    sub = np.array([(t & ~Tmask) == 0 and t != 0 and t != Tmask for t in range(1 << n)])
    by_deg = [float(mass[deg == d].sum() / tot) for d in range(1, n + 1)]
    # Boolean influence of the classifier sign(g) and gradient attribution at data points
    sg = g > 0
    infl = [float((sg != sg[idx ^ (1 << (n - 1 - j))]).mean()) for j in range(n)]
    Xg = Xte[:1000].to(dev).clone().requires_grad_(True)
    o = model(Xg); gr, = torch.autograd.grad((o[:, 1] - o[:, 0]).sum(), Xg)
    grad_attr = gr.abs().mean(0).cpu().tolist()
    top_inf = set(np.argsort(infl)[-a.k:].tolist()); top_grad = set(np.argsort(grad_attr)[-a.k:].tolist())
    rec = dict(model=a.model, k=a.k, seed=a.seed, support=[int(s) for s in S], acc_all_inputs=round(acc_all, 4),
               mass_on_chiS=round(float(mass[Tmask] / tot), 4), mass_on_proper_subsets=round(float(mass[sub].sum() / tot), 4),
               mass_by_degree=[round(x, 4) for x in by_deg],
               influence=[round(x, 4) for x in infl], grad_attr=[round(x, 5) for x in grad_attr],
               infl_exact=int(top_inf == set(map(int, S))), grad_exact=int(top_grad == set(map(int, S))))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "a") as f: f.write(json.dumps(rec) + "\n")
    print(json.dumps({kk: v for kk, v in rec.items() if kk not in ("influence", "grad_attr")}), flush=True)


if __name__ == "__main__":
    main()
