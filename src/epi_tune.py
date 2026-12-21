"""Epistasis with TUNED baselines (rebuttal). Same generator/settings as epistasis2.py / epi_rerun.py
(n=12 loci, MAF 0.29, 4000 train / 2000 test, seeds 0-5). Every learned model, QHA included, uses
the same protocol: the last 800 training points are a validation split (train on 3200); the epoch and
the hyper-parameters (lr, epochs, weight decay, init) are chosen by MEAN VALIDATION accuracy over
seeds in agg_epi.py. Test is never used for selection.
Worker mode: python epi_tune.py --worker i --nworkers W  (job list is generated deterministically)."""
import argparse, json, os, sys, time, itertools
import numpy as np, torch, torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
torch.set_num_threads(1)
from qsim import QHASim, HOFMClean, count_params
from d0_order_k_gap import MLP, TinyMLP

N = 12
SETTINGS = [(2, 0.1), (3, 0.0), (3, 0.1), (3, 0.2), (4, 0.1)]
SEEDS = range(6)


def make_epistasis(n, k, maf, noise, n_train, n_test, seed):          # verbatim from epistasis2.py
    g = np.random.default_rng(seed); S = sorted(g.choice(n, size=k, replace=False))
    def gen(m):
        p = maf
        geno = g.choice([0, 1, 2], size=(m, n), p=[(1 - p) ** 2, 2 * p * (1 - p), p ** 2])
        carrier = (geno[:, S] >= 1).astype(int)
        y = carrier.sum(1) % 2
        flip = g.random(m) < noise; y = np.where(flip, 1 - y, y)
        Xz = (geno - geno.mean(0)) / (geno.std(0) + 1e-6)
        return geno.astype(np.int64), Xz.astype(np.float32), y.astype(np.int64)
    gtr, Xtr, ytr = gen(n_train); gte, Xte, yte = gen(n_test)
    return gtr, Xtr, ytr, gte, Xte, yte, S


def jobs():
    J = []
    grid = [(lr, ep, wd) for lr in (1e-3, 3e-3, 1e-2) for ep in (45, 100, 200) for wd in (0.0, 1e-4, 1e-3)]
    fams = [("mlp", {"kind": "mlp"}), ("tiny_mlp", {"kind": "tiny"}),
            ("hofm_r6", {"kind": "hofm", "rank": 6, "init": 0.1}), ("hofm_r6", {"kind": "hofm", "rank": 6, "init": 0.5}),
            ("hofm_r2", {"kind": "hofm", "rank": 2, "init": 0.1}), ("hofm_r2", {"kind": "hofm", "rank": 2, "init": 0.5})]
    for (k, nu) in SETTINGS:
        for s in SEEDS:
            for fam, cfg in fams:
                for lr, ep, wd in grid:
                    J.append(dict(fam=fam, cfg=cfg, k=k, noise=nu, seed=s, lr=lr, epochs=ep, wd=wd))
            for lr in (5e-3, 8e-3, 2e-2):
                for ep in (45, 100):
                    J.append(dict(fam="qha", cfg={"kind": "qha"}, k=k, noise=nu, seed=s, lr=lr, epochs=ep, wd=0.0))
    return J


def in_grid(j):
    """Final grid. HOFM was reduced (no 45-epoch, no wd=1e-4) for compute; agg uses the same filter."""
    if j["fam"].startswith("hofm") and (j["epochs"] == 45 or j["wd"] == 1e-4): return False
    return True


def key(j):
    return (j["fam"], json.dumps(j["cfg"], sort_keys=True), j["k"], j["noise"], j["seed"], j["lr"], j["epochs"], j["wd"])


class HOFMFast(HOFMClean):
    """Same function as HOFMClean; elementary symmetric polynomials via Newton's identities
    (power sums) instead of the per-coordinate DP, i.e. far fewer kernel launches."""
    def forward(self, x):
        s = self.b0 + (x @ self.w if self.w is not None else 0)
        V = torch.stack([self.V[str(t)] for t in self.degrees], 0)
        z = x[:, None, :, None] * V[None]                         # (B,D,n,r)
        p = [None] + [(z ** j).sum(2) for j in range(1, self.tmax + 1)]
        e = [torch.ones_like(p[1])]
        for t in range(1, self.tmax + 1):
            acc = 0
            for j in range(1, t + 1):
                acc = acc + ((-1) ** (j + 1)) * e[t - j] * p[j]
            e.append(acc / t)
        E_ = torch.stack(e, 1)
        D = len(self.degrees); deg = torch.tensor(self.degrees, device=x.device)
        sel = E_[:, deg, torch.arange(D, device=x.device), :]
        s = s + (sel.sum(-1) * self.beta[None]).sum(-1)
        return torch.stack([-s, s], -1)


def build(cfg):
    if cfg["kind"] == "mlp": return MLP(N, hidden=64)
    if cfg["kind"] == "tiny": return TinyMLP(N, 20)
    if cfg["kind"] == "hofm": return HOFMFast(N, rank=cfg["rank"], degrees=(2, 3, 4, 5), init_scale=cfg["init"])
    if cfg["kind"] == "qha": return QHASim(N, 3)
    raise ValueError(cfg)


def acc(model, X, y):
    model.eval()
    with torch.no_grad():
        return (torch.cat([model(X[i:i + 1000]).argmax(-1) for i in range(0, len(X), 1000)]) == y).float().mean().item()


def grad_top(model, X, k):
    model.eval(); x = X.clone().requires_grad_(True)
    o = model(x); g, = torch.autograd.grad((o[:, 1] - o[:, 0]).sum(), x)
    return set(torch.topk(g.abs().mean(0), k).indices.tolist())


def perm_top(model, X, y, k, seed, reps=5):
    gen = torch.Generator().manual_seed(seed); base = acc(model, X, y); d = []
    for i in range(X.shape[1]):
        t = 0
        for _ in range(reps):
            Xp = X.clone(); Xp[:, i] = Xp[torch.randperm(len(X), generator=gen).to(X.device), i]
            t += base - acc(model, Xp, y)
        d.append(t / reps)
    return set(torch.topk(torch.tensor(d), k).indices.tolist())


def run(j, dev, cache):
    ck = (j["k"], j["noise"], j["seed"])
    if ck not in cache:
        _, Xtr, ytr, _, Xte, yte, S = make_epistasis(N, j["k"], 0.29, j["noise"], 4000, 2000, j["seed"])
        T = lambda a: torch.tensor(a).to(dev)
        cache[ck] = (T(Xtr[:3200]), T(ytr[:3200]), T(Xtr[3200:]), T(ytr[3200:]), T(Xte), T(yte), set(int(s) for s in S))
    Xtr, ytr, Xva, yva, Xte, yte, S = cache[ck]
    torch.manual_seed(j["seed"]); model = build(j["cfg"]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=j["lr"], weight_decay=j["wd"])
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, j["epochs"]); lf = nn.CrossEntropyLoss()
    best_val, sel_test, best_state, t0 = -1, None, None, time.time()
    for ep in range(j["epochs"]):
        model.train(); perm = torch.randperm(len(Xtr), device=dev)
        for i in range(0, len(Xtr), 64):
            idx = perm[i:i + 64]; opt.zero_grad(); lf(model(Xtr[idx]), ytr[idx]).backward(); opt.step()
        sch.step()
        va = acc(model, Xva, yva)
        if va > best_val:
            best_val, sel_test = va, acc(model, Xte, yte)
            best_state = {kk: v.detach().clone() for kk, v in model.state_dict().items()}
    final_test = acc(model, Xte, yte)
    model.load_state_dict(best_state)          # support recovery on the val-selected model
    k = j["k"]; gt = grad_top(model, Xte[:1000], k); pt = perm_top(model, Xte[:1000], yte[:1000], k, j["seed"])
    return dict(j, params=count_params(model), best_val=round(best_val, 4), val_selected_test=round(sel_test, 4),
                final_test=round(final_test, 4), grad_exact=int(gt == S), perm_exact=int(pt == S),
                grad_prec=round(len(gt & S) / k, 3), perm_prec=round(len(pt & S) / k, 3), support=sorted(S),
                secs=round(time.time() - t0, 1))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--worker", type=int); ap.add_argument("--nworkers", type=int)
    ap.add_argument("--gpu", type=int, default=0); ap.add_argument("--out", default="res_epi_tune")
    a = ap.parse_args(); dev = f"cuda:{a.gpu}"
    os.makedirs(a.out, exist_ok=True); fn = f"{a.out}/w{a.worker:03d}.jsonl"
    done = set()
    import glob as _g
    for _f in _g.glob(f"{a.out}/w*.jsonl"):
        for l in open(_f):
            try: done.add(key(json.loads(l)))
            except Exception: pass
    J = [j for j in jobs() if in_grid(j)]
    order = np.random.default_rng(0).permutation(len(J))
    mine = [J[t] for p, t in enumerate(order) if p % a.nworkers == a.worker and key(J[t]) not in done]
    mine.sort(key=lambda j: j["fam"] != "qha")      # slowest first, now spread over all workers
    cache = {}
    for j in mine:
        if os.path.exists("STOP"): break
        r = run(j, dev, cache)
        with open(fn, "a") as f: f.write(json.dumps(r) + "\n")
    open(f"{a.out}/w{a.worker:03d}.done", "w").close()


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--count":
        print(len(jobs()))
    else:
        main()
