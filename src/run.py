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
                      zz_fixed=cfg.get("zz_fixed"))
    if kind == "vqc":
        return GenericVQC(n, cfg.get("L", 3), cnot=cfg.get("cnot", "ring"))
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
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    cfg = json.loads(a.cfg)
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    Xtr, ytr, Xte, yte, S = make_parity_dataset(a.n, a.k, a.n_train, a.n_test, a.seed, task="parity")
    if a.protocol == "val":
        m = int(round(0.8 * Xtr.shape[0]))     # 80/20 train/validation split (2000/500 by default)
        Xva, yva = Xtr[m:], ytr[m:]; Xtr, ytr = Xtr[:m], ytr[:m]
    torch.manual_seed(a.seed)
    model = build(cfg, a.n, a.seed).to(a.device)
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
        curve.append(round(te, 4))
    tr = evaluate(model, Xtr, ytr)
    rec = dict(name=a.name, cfg=cfg, n=a.n, n_train=int(Xtr.shape[0]), n_val=int(Xva.shape[0]) if a.protocol == "val" else 0,
               n_test=int(Xte.shape[0]), k=a.k, seed=a.seed, lr=a.lr, epochs=a.epochs, protocol=a.protocol,
               params=count_params(model), final_test=round(te, 4), final_train=round(tr, 4),
               val_selected_test=None if sel_test is None else round(sel_test, 4),
               best_val=None if a.protocol != "val" else round(best_val, 4),
               max_epoch_test=round(max_test, 4), support=[int(s) for s in S],
               secs=round(time.time() - t0, 1), curve=curve)
    with open(a.out, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps({k: v for k, v in rec.items() if k != "curve"}), flush=True)


if __name__ == "__main__":
    main()
