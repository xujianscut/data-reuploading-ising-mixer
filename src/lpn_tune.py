"""LPN (n=12, k=4, 5% label noise) with every model tuned on validation, same protocol as epi_tune.py.
Generator copied verbatim from lpn.py (disjoint split of the 4096-point cube, 2731/1365). The last
546 training points (20%) are the validation split."""
import argparse, json, os, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import epi_tune as E
from d0_order_k_gap import ClassicalAttnHead

SEEDS = range(6)


def make_lpn(n, k, noise, n_train, n_test, seed):             # verbatim from lpn.py
    g = np.random.default_rng(seed)
    S = g.choice(n, size=k, replace=False)
    N = 1 << n
    perm = g.permutation(N)
    need = n_train + n_test
    if need > N:
        n_train = int(round(N * n_train / need)); n_test = N - n_train
    idx_tr, idx_te = perm[:n_train], perm[n_train:n_train + n_test]
    def build(idx):
        a = ((idx[:, None] >> np.arange(n)[None, :]) & 1).astype(np.int64)
        b = a[:, S].sum(1) % 2
        e = (g.random(len(idx)) < noise).astype(int)
        y = ((b + e) % 2).astype(np.int64)
        X = (a * 2 - 1).astype(np.float32)
        return X, y
    Xtr, ytr = build(idx_tr); Xte, yte = build(idx_te)
    return Xtr, ytr, Xte, yte, S


def jobs():
    J = []
    grid = [(lr, ep, wd) for lr in (1e-3, 3e-3, 1e-2) for ep in (45, 100, 200) for wd in (0.0, 1e-4, 1e-3)]
    fams = [("mlp", {"kind": "mlp"}), ("tiny_mlp", {"kind": "tiny"}), ("attn", {"kind": "attn"}),
            ("hofm_r6", {"kind": "hofm", "rank": 6, "init": 0.1}), ("hofm_r6", {"kind": "hofm", "rank": 6, "init": 0.5}),
            ("hofm_r2", {"kind": "hofm", "rank": 2, "init": 0.1}), ("hofm_r2", {"kind": "hofm", "rank": 2, "init": 0.5})]
    for s in SEEDS:
        for fam, cfg in fams:
            for lr, ep, wd in grid:
                J.append(dict(fam=fam, cfg=cfg, k=4, noise=0.05, seed=s, lr=lr, epochs=ep, wd=wd))
        for lr in (5e-3, 8e-3, 2e-2):
            for ep in (45, 100):
                J.append(dict(fam="qha", cfg={"kind": "qha"}, k=4, noise=0.05, seed=s, lr=lr, epochs=ep, wd=0.0))
    return J


_build = E.build
def build(cfg):
    if cfg["kind"] == "attn": return ClassicalAttnHead(E.N, d_model=16)
    return _build(cfg)
E.build = build


def fill_cache(j, dev, cache):
    ck = (j["k"], j["noise"], j["seed"])
    if ck not in cache:
        Xtr, ytr, Xte, yte, S = make_lpn(E.N, 4, 0.05, 4000, 2000, j["seed"])
        nv = int(round(0.2 * len(Xtr))); T = lambda a: torch.tensor(a).to(dev)
        cache[ck] = (T(Xtr[:-nv]), T(ytr[:-nv]), T(Xtr[-nv:]), T(ytr[-nv:]), T(Xte), T(yte), set(int(s) for s in S))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--worker", type=int); ap.add_argument("--nworkers", type=int)
    ap.add_argument("--gpu", type=int, default=0); ap.add_argument("--out", default="res_lpn_tune")
    a = ap.parse_args(); dev = f"cuda:{a.gpu}"
    os.makedirs(a.out, exist_ok=True); fn = f"{a.out}/w{a.worker:03d}.jsonl"
    done = set()
    import glob as _g
    for _f in _g.glob(f"{a.out}/w*.jsonl"):
        for l in open(_f):
            try: done.add(E.key(json.loads(l)))
            except Exception: pass
    J = [j for j in jobs() if E.in_grid(j)]
    order = np.random.default_rng(0).permutation(len(J))
    mine = [J[t] for p, t in enumerate(order) if p % a.nworkers == a.worker and E.key(J[t]) not in done]
    mine.sort(key=lambda j: j["fam"] != "qha")
    cache = {}
    for j in mine:
        if os.path.exists("STOP"): break
        fill_cache(j, dev, cache)
        r = E.run(j, dev, cache)
        r["task"] = "lpn"
        with open(fn, "a") as f: f.write(json.dumps(r) + "\n")
    open(f"{a.out}/w{a.worker:03d}.done", "w").close()


if __name__ == "__main__":
    main()
