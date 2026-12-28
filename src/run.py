"""Rebuttal runner: one (model-config, k, seed, lr, epochs) per call, val-split epoch selection.

Data: identical to the paper (d0_order_k_gap.make_parity_dataset, n=12, n_train=2500, n_test=1500,
same seed -> same support & split). The last 500 training points are held out as a validation set
(train on 2000) for the 'val' protocol; 'full' trains on all 2500 and reports the fixed final epoch.
Writes one JSON line with final-epoch test acc, val-selected test acc, max-epoch test acc.
"""
import argparse, json, os, sys, time, math
import numpy as np, torch, torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
torch.set_num_threads(2)
from qsim import QHASim, GenericVQC, MLPMixer, FNetMixer, HOFMClean, count_params
from d0_order_k_gap import make_parity_dataset


def build(cfg, n, seed):
    kind = cfg["kind"]
    if kind == "qha":
        return QHASim(n, cfg.get("L", 3), cfg.get("ent", "all"), train_zz=cfg.get("train_zz", True),
                      zz_fixed=cfg.get("zz_fixed"), phase_bias=cfg.get("phase_bias", False))
    if kind == "vqc":
        return GenericVQC(n, cfg.get("L", 3), cnot=cfg.get("cnot", "ring"), rz=cfg.get("rz", "train"))
    if kind == "mixer":
        return MLPMixer(n, d=cfg["d"], h_tok=cfg["ht"], h_ch=cfg["hc"], blocks=cfg.get("blocks", 1))
    if kind == "fnet":
        return FNetMixer(n, d=cfg["d"], h_ch=cfg["hc"], blocks=cfg.get("blocks", 2))
    if kind == "hofm":
        return HOFMClean(n, rank=cfg["rank"], degrees=cfg["degrees"], init_scale=cfg.get("init", 0.1),
                         linear=cfg.get("linear", True))
    if kind == "block":                   # kernelised attention inside the full softmax-head block
        from attn_blocks import AttnBlock
        return AttnBlock(n, mix=cfg["mix"], d_model=cfg.get("d", 16))
    if kind == "d0":                      # the paper's own baseline classes, unchanged
        import d0_order_k_gap as D
        return getattr(D, cfg["cls"])(n, **cfg.get("kw", {}))
    raise ValueError(kind)


def detune_edge(model, S, n, delta, layer):
    """Set the coupling of one edge (r, d), r = S[0] in the support and d the first wire outside it,
    in block `layer` to pi/2 - delta (the single-edge construction of Prop. 2)."""
    r = int(S[0]); d = min(j for j in range(n) if j not in set(int(s) for s in S))
    e = (min(r, d), max(r, d)); i = model.pairs.index(e)
    with torch.no_grad():
        model.zz_w[layer, i] = math.pi / 2 - delta
    return [int(e[0]), int(e[1])]


def wht(v):
    v = v.copy(); h = 1
    while h < len(v):
        v = v.reshape(-1, 2, h); a, b = v[:, 0, :].copy(), v[:, 1, :].copy()
        v[:, 0, :], v[:, 1, :] = a + b, a - b; v = v.reshape(-1); h *= 2
    return v / len(v)


def cube_probe(model, n, S, Xte, dev):
    """On all 2^n inputs: accuracy, Walsh spectrum of the logit gap g, Boolean influence, and the
    gradient attribution on the first 1000 test inputs."""
    model.eval()
    idx = np.arange(1 << n); bits = ((idx[:, None] >> (n - 1 - np.arange(n))[None]) & 1)
    Xall = torch.tensor(1 - 2 * bits, dtype=torch.float32, device=dev)
    with torch.no_grad():
        out = torch.cat([model(Xall[i:i + 512]) for i in range(0, len(Xall), 512)])
    g = (out[:, 1] - out[:, 0]).double().cpu().numpy()
    y = (((1 - 2 * bits)[:, S] > 0).sum(1)) % 2
    acc = float(((g > 0).astype(int) == y).mean())
    mass = wht(g) ** 2; tot = mass[1:].sum() + 1e-30
    Tm = sum(1 << (n - 1 - int(j)) for j in S)
    t = np.arange(1 << n); sub = ((t & ~Tm) == 0) & (t != 0) & (t != Tm)
    sg = g > 0
    infl = np.array([(sg != sg[idx ^ (1 << (n - 1 - j))]).mean() for j in range(n)])
    Xg = Xte[:1000].clone().requires_grad_(True)
    o = model(Xg); gr, = torch.autograd.grad((o[:, 1] - o[:, 0]).sum(), Xg)
    ga = gr.abs().mean(0).detach().cpu().numpy()
    Sset = set(int(s) for s in S); k = len(S)
    return dict(cube_acc=round(acc, 5), mass_chiS=float(mass[Tm] / tot), mass_proper=float(mass[sub].sum() / tot),
                infl_exact=int(set(np.argsort(infl)[-k:].tolist()) == Sset),
                grad_exact=int(set(np.argsort(ga)[-k:].tolist()) == Sset))


def evaluate(model, X, y, bs=500):
    model.eval()
    with torch.no_grad():
        p = torch.cat([model(X[i:i + bs]).argmax(-1) for i in range(0, X.shape[0], bs)])
    return (p == y).float().mean().item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", required=True)          # json string
    ap.add_argument("--name", required=True)
    ap.add_argument("--k", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--lr", type=float, default=8e-3)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--n_train", type=int, default=2500)   # training + validation sequences
    ap.add_argument("--n_test", type=int, default=1500)
    ap.add_argument("--protocol", default="val", choices=["val", "full"])
    ap.add_argument("--init_seed", type=int, default=None)  # model init / batch order; default = --seed
    ap.add_argument("--probe", action="store_true")         # cube probe of the validation-selected model
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    cfg = json.loads(a.cfg)
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    Xtr, ytr, Xte, yte, S = make_parity_dataset(a.n, a.k, a.n_train, a.n_test, a.seed, task="parity")
    if a.protocol == "val":
        m = int(round(0.8 * Xtr.shape[0]))     # 80/20 train/validation split (2000/500 by default)
        Xva, yva = Xtr[m:], ytr[m:]; Xtr, ytr = Xtr[:m], ytr[:m]
    init_seed = a.seed if a.init_seed is None else a.init_seed
    torch.manual_seed(init_seed)
    model = build(cfg, a.n, a.seed).to(a.device)
    edge = detune_edge(model, S, a.n, cfg["edge_delta"], cfg.get("edge_layer", 1)) if "edge_delta" in cfg else None
    dev = a.device
    Xtr, ytr, Xte, yte = Xtr.to(dev), ytr.to(dev), Xte.to(dev), yte.to(dev)
    if a.protocol == "val":
        Xva, yva = Xva.to(dev), yva.to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    lossf = nn.CrossEntropyLoss()
    t0 = time.time(); best_val, sel_test, max_test, curve = -1, None, 0, []
    for ep in range(a.epochs):
        model.train()
        perm = torch.randperm(Xtr.shape[0], device=dev)
        for i in range(0, Xtr.shape[0], a.bs):
            idx = perm[i:i + a.bs]
            opt.zero_grad(); loss = lossf(model(Xtr[idx]), ytr[idx]); loss.backward(); opt.step()
        sched.step()
        te = evaluate(model, Xte, yte); max_test = max(max_test, te)
        if a.protocol == "val":
            va = evaluate(model, Xva, yva)
            if va > best_val:            # first epoch attaining the best val acc
                best_val, sel_test = va, te
                if a.probe:
                    sel_state = {kk: v.detach().clone() for kk, v in model.state_dict().items()}
        curve.append(round(te, 4))
    tr = evaluate(model, Xtr, ytr)
    probe = None
    if a.probe and a.protocol == "val":
        model.load_state_dict(sel_state); probe = cube_probe(model, a.n, S, Xte, dev)
    rec = dict(name=a.name, cfg=cfg, n=a.n, n_train=int(Xtr.shape[0]), n_val=int(Xva.shape[0]) if a.protocol == "val" else 0,
               n_test=int(Xte.shape[0]), k=a.k, seed=a.seed, lr=a.lr, epochs=a.epochs, protocol=a.protocol,
               params=count_params(model), final_test=round(te, 4), final_train=round(tr, 4),
               val_selected_test=None if sel_test is None else round(sel_test, 4),
               best_val=None if a.protocol != "val" else round(best_val, 4),
               max_epoch_test=round(max_test, 4), support=[int(s) for s in S],
               secs=round(time.time() - t0, 1), curve=curve, init_seed=init_seed)
    if edge is not None: rec["edge"] = edge
    if probe is not None: rec.update(probe)
    with open(a.out, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps({k: v for k, v in rec.items() if k != "curve"}), flush=True)


if __name__ == "__main__":
    main()
