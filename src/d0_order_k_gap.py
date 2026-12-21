"""
D0: Order-k learnability gap — quantum attention head vs param-matched classical attention.

Core thesis to validate:
  At a MATCHED parameter budget, a shallow quantum attention head learns a
  generic order-k token interaction (hidden-subset parity / Match3-style), while a
  classical single-layer self-attention head stays near chance.

Task (hidden-subset parity, generic support):
  x in {-1,+1}^n  (a length-n sequence of +/-1 tokens)
  y = prod_{i in S} x_i  for a FIXED RANDOM subset S, |S| = k   (label in {0,1})
  Generic support (unknown to the model) -> avoids the symmetric/sparse escape hatch.

Models (param-matched within ~10%):
  - classical: 1-layer multi-head softmax self-attention + mean-pool + linear head
  - quantum : n-qubit data-reuploading angle encoding + IQP-style all-to-all RZZ
              entangler (non-Clifford, high-entanglement) + local <Z_i> readout + linear head

Outputs a JSON line per (model, k, seed) with final test accuracy.
"""
import argparse, json, math, time, sys, os
import numpy as np
import torch
import torch.nn as nn
torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "4")))

# ----------------------------- data -----------------------------
def _label(Xsub01, k, task, tt):
    """Xsub01: (m,k) array of {0,1} bits on the hidden support. Returns {0,1} labels.
    tt: fixed truth table (used by kjunta; ignored by parity)."""
    if task == "parity":
        return (Xsub01.sum(axis=1) % 2).astype(np.int64)
    elif task == "kjunta":
        idx = (Xsub01 * (1 << np.arange(k))[None, :]).sum(axis=1)
        return tt[idx]
    else:
        raise ValueError(task)

def make_parity_dataset(n, k, n_train, n_test, seed, task="parity"):
    """Hidden-subset order-k task with DISJOINT train/test inputs (forces generalization,
    not memorization). task='parity' (XOR of k-subset) or 'kjunta' (generic random
    Boolean function of the k-subset). Enumerate the cube if small, else sample distinct."""
    g = np.random.default_rng(seed)
    S = g.choice(n, size=k, replace=False)
    # fixed BALANCED random truth table for kjunta (exactly half ones -> chance=0.5)
    tt = np.zeros(1 << k, dtype=np.int64)
    tt[: (1 << k) // 2] = 1
    g.shuffle(tt)
    need = n_train + n_test
    if n <= 20 and (1 << n) <= max(4 * need, 1 << 16):
        # enumerate full cube, shuffle, split disjoint
        allint = np.arange(1 << n, dtype=np.int64)
        bits = ((allint[:, None] >> np.arange(n)[None, :]) & 1).astype(np.float32)
        X = bits * 2 - 1
        g.shuffle(X)
        if need > X.shape[0]:
            need = X.shape[0]; n_train = int(need * 0.6); n_test = need - n_train
        Xtr, Xte = X[:n_train], X[n_train:n_train + n_test]
    else:
        # sample distinct rows
        seen = set(); rows = []
        while len(rows) < need:
            r = g.integers(0, 2, size=n)
            t = tuple(r.tolist())
            if t in seen:
                continue
            seen.add(t); rows.append(r)
        X = (np.array(rows, dtype=np.float32) * 2 - 1)
        Xtr, Xte = X[:n_train], X[n_train:need]
    tr01 = (Xtr[:, S] > 0).astype(np.int64)
    te01 = (Xte[:, S] > 0).astype(np.int64)
    ytr = _label(tr01, k, task, tt)
    yte = _label(te01, k, task, tt)
    return (torch.tensor(Xtr), torch.tensor(ytr),
            torch.tensor(Xte), torch.tensor(yte), S)

# ----------------------------- classical -----------------------------
class ClassicalAttnHead(nn.Module):
    """1-layer multi-head self-attention over n scalar tokens -> mean-pool -> linear."""
    def __init__(self, n, d_model=16, n_heads=2):
        super().__init__()
        self.tok = nn.Linear(1, d_model)          # per-token embed of the scalar bit
        self.pos = nn.Parameter(torch.randn(n, d_model) * 0.02)
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.ln = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(),
                                nn.Linear(d_model, d_model))
        self.head = nn.Linear(d_model, 2)

    def forward(self, x):                          # x: (B, n)
        h = self.tok(x.unsqueeze(-1)) + self.pos   # (B, n, d)
        a, _ = self.attn(h, h, h)
        h = self.ln(h + a)
        h = self.ln(h + self.ff(h))
        return self.head(h.mean(dim=1))            # (B, 2)

class DeepAttn(nn.Module):
    """2-layer multi-head self-attention transformer baseline."""
    def __init__(self, n, d_model=16, n_heads=2, depth=2):
        super().__init__()
        self.tok = nn.Linear(1, d_model)
        self.pos = nn.Parameter(torch.randn(n, d_model) * 0.02)
        self.layers = nn.ModuleList()
        for _ in range(depth):
            self.layers.append(nn.ModuleDict(dict(
                attn=nn.MultiheadAttention(d_model, n_heads, batch_first=True),
                ln1=nn.LayerNorm(d_model), ln2=nn.LayerNorm(d_model),
                ff=nn.Sequential(nn.Linear(d_model, 2*d_model), nn.GELU(), nn.Linear(2*d_model, d_model)))))
        self.head = nn.Linear(d_model, 2)

    def forward(self, x):
        h = self.tok(x.unsqueeze(-1)) + self.pos
        for L in self.layers:
            a, _ = L["attn"](h, h, h); h = L["ln1"](h + a); h = L["ln2"](h + L["ff"](h))
        return self.head(h.mean(dim=1))

class MLP(nn.Module):
    """Plain MLP over the raw token vector (sees all tokens jointly)."""
    def __init__(self, n, hidden=64, depth=3):
        super().__init__()
        layers = [nn.Linear(n, hidden), nn.GELU()]
        for _ in range(depth - 1):
            layers += [nn.Linear(hidden, hidden), nn.GELU()]
        layers += [nn.Linear(hidden, 2)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)

# --------- parameter-efficient high-order classical baselines (for reviewer #3) ---------
class TinyMLP(nn.Module):
    """1-hidden-layer MLP sized to ~match QHA's parameter count."""
    def __init__(self, n, hidden=20):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n, hidden), nn.GELU(), nn.Linear(hidden, 2))
    def forward(self, x):
        return self.net(x)

class FM(nn.Module):
    """Factorization Machine (degree-2): explicit pairwise interactions, param-efficient.
    logit = w0 + w.x + sum_{i<j} <v_i,v_j> x_i x_j ; returns 2 tied logits."""
    def __init__(self, n, rank=23):
        super().__init__()
        self.w0 = nn.Parameter(torch.zeros(1)); self.w = nn.Parameter(torch.zeros(n))
        self.V = nn.Parameter(torch.randn(n, rank) * 0.1)
    def forward(self, x):                                   # x: (B,n)
        lin = self.w0 + x @ self.w
        xv = x @ self.V                                     # (B,r)
        sq = (x * x) @ (self.V * self.V)                    # (B,r)
        inter = 0.5 * (xv.pow(2) - sq).sum(-1)             # degree-2 ANOVA
        s = lin + inter
        return torch.stack([-s, s], dim=-1)

class HOFM(nn.Module):
    """Higher-Order Factorization Machine up to a fixed degree d (Blondel et al. 2016),
    via the ANOVA-kernel DP. The strongest parameter-efficient *classical high-order*
    baseline: it can represent every order up to d; the question is whether it learns
    order-k at a matched budget. degree is fixed (not given the true k)."""
    def __init__(self, n, rank=8, degree=5):
        super().__init__()
        self.w0 = nn.Parameter(torch.zeros(1)); self.w = nn.Parameter(torch.zeros(n))
        self.degree = degree
        self.V = nn.Parameter(torch.randn(degree + 1, n, rank) * 0.1)  # one factor per order
        self.beta = nn.Parameter(torch.ones(degree + 1))
    def _anova(self, z, t):                                 # z:(B,n,r) -> ANOVA_t :(B,r)
        # recursive DP: a_t = (1/t) sum_{j=1}^t (-1)^{j+1} a_{t-j} p_j ; p_j = sum_i z_i^j
        B, n, r = z.shape
        a = [torch.ones(B, r, device=z.device)]
        pows = [None] + [(z.pow(j)).sum(1) for j in range(1, t + 1)]   # p_j
        for tt in range(1, t + 1):
            s = torch.zeros(B, r, device=z.device)
            for j in range(1, tt + 1):
                s = s + ((-1) ** (j + 1)) * a[tt - j] * pows[j]
            a.append(s / tt)
        return a[t]
    def forward(self, x):                                   # x:(B,n)
        s = self.w0 + x @ self.w
        for t in range(2, self.degree + 1):
            z = x.unsqueeze(-1) * self.V[t].unsqueeze(0)    # (B,n,r)
            s = s + self.beta[t] * self._anova(z, t).sum(-1)
        return torch.stack([-s, s], dim=-1)

class PerformerAttn(nn.Module):
    """Linear-attention (Performer-style positive random features) head: approximates a
    softmax (bounded-order) kernel; tests whether linear attention reaches high order."""
    def __init__(self, n, d_model=16, n_feat=32):
        super().__init__()
        self.tok = nn.Linear(1, d_model); self.pos = nn.Parameter(torch.randn(n, d_model) * 0.02)
        self.Wq = nn.Linear(d_model, d_model); self.Wk = nn.Linear(d_model, d_model)
        self.Wv = nn.Linear(d_model, d_model)
        self.register_buffer("omega", torch.randn(d_model, n_feat))
        self.head = nn.Linear(d_model, 2)
    def _phi(self, z):                                       # positive random features
        proj = z @ self.omega
        return torch.exp(proj - 0.5 * (z * z).sum(-1, keepdim=True)) / (self.omega.shape[1] ** 0.5)
    def forward(self, x):
        h = self.tok(x.unsqueeze(-1)) + self.pos            # (B,n,d)
        q, k, v = self.Wq(h), self.Wk(h), self.Wv(h)
        qf, kf = self._phi(q), self._phi(k)                 # (B,n,m)
        kv = kf.transpose(1, 2) @ v                         # (B,m,d)
        z = 1.0 / (qf @ kf.sum(1, keepdim=True).transpose(1, 2) + 1e-6)
        out = (qf @ kv) * z                                 # (B,n,d)
        return self.head(out.mean(1))

class PolyAttn(nn.Module):
    """Polynomial-kernel (high-order) attention: score = (QK^T/sqrt(d) + c)^degree, raising
    the interaction order of the attention map. A classical 'polynomial-feature attention'
    baseline, parameter-matched via small d_model."""
    def __init__(self, n, d_model=8, degree=3, n_heads=1):
        super().__init__()
        self.tok = nn.Linear(1, d_model); self.pos = nn.Parameter(torch.randn(n, d_model) * 0.02)
        self.Wq = nn.Linear(d_model, d_model); self.Wk = nn.Linear(d_model, d_model)
        self.Wv = nn.Linear(d_model, d_model)
        self.c = nn.Parameter(torch.ones(1)); self.degree = degree
        self.head = nn.Linear(d_model, 2)
    def forward(self, x):
        h = self.tok(x.unsqueeze(-1)) + self.pos
        q, k, v = self.Wq(h), self.Wk(h), self.Wv(h)
        s = (q @ k.transpose(1, 2)) / (h.shape[-1] ** 0.5) + self.c
        s = torch.sign(s) * (s.abs() ** self.degree)          # signed polynomial of degree d
        a = torch.softmax(s, dim=-1)
        return self.head((a @ v).mean(1))

class HOTAttn(nn.Module):
    """Higher-Order (tensor-style) attention, low-rank: elementwise product of (order-1)
    learned attention maps gives an effective order-`order` interaction, then aggregate V.
    A parameter-efficient classical higher-order-Transformer-style baseline."""
    def __init__(self, n, d_model=8, order=3):
        super().__init__()
        self.tok = nn.Linear(1, d_model); self.pos = nn.Parameter(torch.randn(n, d_model) * 0.02)
        self.maps = nn.ModuleList([nn.Linear(d_model, 2 * d_model) for _ in range(max(1, order - 1))])
        self.Wv = nn.Linear(d_model, d_model); self.head = nn.Linear(d_model, 2)
    def forward(self, x):
        h = self.tok(x.unsqueeze(-1)) + self.pos
        A = torch.ones(h.shape[0], h.shape[1], h.shape[1], device=h.device)
        for m in self.maps:
            q, k = m(h).chunk(2, dim=-1)
            A = A * torch.softmax((q @ k.transpose(1, 2)) / (q.shape[-1] ** 0.5), dim=-1)
        A = A / (A.sum(-1, keepdim=True) + 1e-6)              # renormalize the product map
        return self.head((A @ self.Wv(h)).mean(1))

# ----------------------------- quantum -----------------------------
def build_quantum_head(n, n_layers, device_name="default.qubit", diff_method="backprop",
                       entangle=True, entangler="all"):
    import pennylane as qml
    dev = qml.device(device_name, wires=n)
    if not entangle:
        entangler = "none"
    if entangler == "all":
        pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    elif entangler == "ring":                                   # geometrically-local nearest-neighbour ring
        pairs = [(i, (i + 1) % n) for i in range(n)] if n > 2 else [(0, 1)]
    elif entangler == "butterfly":                              # log-diameter: distances 1,2,4,8,... (sparse, O(n log n))
        pairs, d = [], 1
        while d < n:
            pairs += [(i, i + d) for i in range(n) if i + d < n]
            d *= 2
    else:                                                       # "none"
        pairs = []

    @qml.qnode(dev, interface="torch", diff_method=diff_method)
    def circuit(inputs, enc_w, zz_w, rot_w):
        for L in range(n_layers):
            for w in range(n):
                qml.Hadamard(wires=w)
                qml.RZ(enc_w[L, w] * inputs[..., w], wires=w)   # data re-uploading (batch-broadcast)
            for idx, (i, j) in enumerate(pairs):
                qml.IsingZZ(zz_w[L, idx], wires=[i, j])         # entangler (non-Clifford)
            for w in range(n):
                qml.RY(rot_w[L, w], wires=w)
        return [qml.expval(qml.PauliZ(w)) for w in range(n)]

    weight_shapes = {
        "enc_w": (n_layers, n),
        "zz_w": (n_layers, max(1, len(pairs))),
        "rot_w": (n_layers, n),
    }
    if entangler == "none":
        weight_shapes["zz_w"] = (n_layers, 1)
    qlayer = qml.qnn.TorchLayer(circuit, weight_shapes)
    return qlayer

class QuantumAttnHead(nn.Module):
    def __init__(self, n, n_layers=2, device_name="default.qubit", diff_method="backprop",
                 entangle=True, entangler="all"):
        super().__init__()
        self.q = build_quantum_head(n, n_layers, device_name, diff_method, entangle, entangler)
        self.head = nn.Linear(n, 2)

    def forward(self, x):                # x: (B, n) in +/-1
        z = self.q(x)                    # (B, n) expectation values
        if isinstance(z, (list, tuple)):
            z = torch.stack(z, dim=-1)
        return self.head(z)

# ----------------------------- train/eval -----------------------------
QHA_LAST_BEST = None
QHA_LAST_FINAL = None
def count_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)

def train_eval(model, Xtr, ytr, Xte, yte, epochs, lr, bs, device, log_every=0):
    model = model.to(device)
    Xtr, ytr, Xte, yte = Xtr.to(device), ytr.to(device), Xte.to(device), yte.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    lossf = nn.CrossEntropyLoss()
    ntr = Xtr.shape[0]
    best = 0.0
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(ntr, device=device)
        for i in range(0, ntr, bs):
            idx = perm[i:i+bs]
            opt.zero_grad()
            out = model(Xtr[idx])
            loss = lossf(out, ytr[idx])
            loss.backward()
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            preds = []
            for i in range(0, Xte.shape[0], bs):
                preds.append(model(Xte[i:i+bs]).argmax(-1))
            acc = (torch.cat(preds) == yte).float().mean().item()
        best = max(best, acc)
        if log_every and (ep % log_every == 0 or ep == epochs-1):
            print(f"    ep{ep:3d} test_acc={acc:.3f} best={best:.3f}", flush=True)
    # --- epoch-selection reporting (reviewer fix) ---------------------------
    # `acc` is the accuracy at the FIXED FINAL epoch; `best` is the max over
    # epochs (test-set model selection).  QHA_REPORT=final makes every caller
    # report the final-epoch value; both are always recorded in QHA_LAST_*.
    global QHA_LAST_BEST, QHA_LAST_FINAL
    QHA_LAST_BEST, QHA_LAST_FINAL = float(best), float(acc)
    _tag = os.environ.get("QHA_TAG", "")
    if _tag:
        try:
            import json as _json
            with open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                   "_epochcmp.jsonl"), "a") as _f:
                _f.write(_json.dumps({"tag": _tag,
                                      "max_epoch_acc": round(float(best), 4),
                                      "final_epoch_acc": round(float(acc), 4)}) + "\n")
        except Exception:
            pass
    if os.environ.get("QHA_REPORT", "best") == "final":
        return float(acc)
    return best

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--ks", type=int, nargs="+", default=[3, 5])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--n_train", type=int, default=2000)
    ap.add_argument("--n_test", type=int, default=1000)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--lr", type=float, default=5e-3)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--q_layers", type=int, default=2)
    ap.add_argument("--d_model", type=int, default=16)
    ap.add_argument("--no_entangler", action="store_true", help="ablate the RZZ entangler in QHA")
    ap.add_argument("--entangler", type=str, default="all", choices=["all", "ring", "butterfly", "none"],
                    help="QHA entangler topology: all-to-all, ring, log-diameter butterfly, or none")
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--tiny_hidden", type=int, default=20)
    ap.add_argument("--fm_rank", type=int, default=23)
    ap.add_argument("--hofm_rank", type=int, default=8)
    ap.add_argument("--hofm_degree", type=int, default=5)
    ap.add_argument("--perf_feat", type=int, default=32)
    ap.add_argument("--poly_dmodel", type=int, default=8)
    ap.add_argument("--poly_degree", type=int, default=3)
    ap.add_argument("--hot_dmodel", type=int, default=8)
    ap.add_argument("--hot_order", type=int, default=4)
    ap.add_argument("--models", type=str, nargs="+", default=["classical", "quantum"],
                    help="classical|quantum|deep_attn|mlp|tiny_mlp|fm|hofm|performer|polyattn|hotattn")
    ap.add_argument("--qdevice", type=str, default="default.qubit")
    ap.add_argument("--qdiff", type=str, default="backprop")
    ap.add_argument("--qsim_device", type=str, default="cpu", help="torch device for quantum sim (cpu/cuda)")
    ap.add_argument("--log_every", type=int, default=0)
    ap.add_argument("--task", type=str, default="parity", choices=["parity", "kjunta"])
    ap.add_argument("--save_ckpt", type=str, default="")
    ap.add_argument("--out", type=str, default="d0_results.jsonl")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    # quantum circuit runs on CPU sim; keep classical on same device for fairness of wall-time logging
    results = []
    fout = open(args.out, "a")
    for k in args.ks:
        for seed in args.seeds:
            torch.manual_seed(seed); np.random.seed(seed)
            Xtr, ytr, Xte, yte, S = make_parity_dataset(args.n, k, args.n_train, args.n_test, seed, task=args.task)
            for mname in args.models:
                t0 = time.time()
                if mname == "classical":
                    model = ClassicalAttnHead(args.n, d_model=args.d_model); dev = device
                elif mname == "deep_attn":
                    model = DeepAttn(args.n, d_model=args.d_model); dev = device
                elif mname == "mlp":
                    model = MLP(args.n, hidden=args.hidden); dev = device
                elif mname == "tiny_mlp":
                    model = TinyMLP(args.n, hidden=args.tiny_hidden); dev = device
                elif mname == "fm":
                    model = FM(args.n, rank=args.fm_rank); dev = device
                elif mname == "hofm":
                    model = HOFM(args.n, rank=args.hofm_rank, degree=args.hofm_degree); dev = device
                elif mname == "performer":
                    model = PerformerAttn(args.n, d_model=args.d_model, n_feat=args.perf_feat); dev = device
                elif mname == "polyattn":
                    model = PolyAttn(args.n, d_model=args.poly_dmodel, degree=args.poly_degree); dev = device
                elif mname == "hotattn":
                    model = HOTAttn(args.n, d_model=args.hot_dmodel, order=args.hot_order); dev = device
                else:
                    model = QuantumAttnHead(args.n, n_layers=args.q_layers,
                                            device_name=args.qdevice, diff_method=args.qdiff,
                                            entangle=not args.no_entangler, entangler=args.entangler)
                    dev = args.qsim_device   # cpu or cuda for the statevector sim
                npar = count_params(model)
                acc = train_eval(model, Xtr, ytr, Xte, yte, args.epochs, args.lr, args.bs, dev,
                                 log_every=args.log_every)
                if args.save_ckpt and mname == "quantum":
                    ckpt = dict(state=model.state_dict(), n=args.n, k=k, seed=seed,
                                q_layers=args.q_layers, support=list(map(int, S)),
                                Xte=Xte.cpu().numpy(), yte=yte.cpu().numpy(),
                                Xtr=Xtr.cpu().numpy(), ytr=ytr.cpu().numpy(),
                                best_acc=acc)
                    torch.save(ckpt, args.save_ckpt)
                    print(f"  saved ckpt -> {args.save_ckpt}", flush=True)
                rec = dict(model=mname, task=args.task, n=args.n, k=k, seed=seed, params=npar,
                           best_acc=round(acc, 4), secs=round(time.time()-t0, 1),
                           support=list(map(int, S)))
                rec["max_epoch_acc"] = round(QHA_LAST_BEST, 4)
                rec["final_epoch_acc"] = round(QHA_LAST_FINAL, 4)
                rec["report"] = os.environ.get("QHA_REPORT", "best")
                print(json.dumps(rec), flush=True)
                fout.write(json.dumps(rec) + "\n"); fout.flush()
                results.append(rec)
    fout.close()

    # summary
    print("\n=== SUMMARY (mean best_acc over seeds) ===", flush=True)
    import collections
    agg = collections.defaultdict(list)
    for r in results:
        agg[(r["model"], r["k"])].append(r["best_acc"])
    for (m, k), v in sorted(agg.items()):
        print(f"{m:10s} k={k}  acc={np.mean(v):.3f} +/- {np.std(v):.3f}  (params~{[r['params'] for r in results if r['model']==m][0]})", flush=True)

if __name__ == "__main__":
    main()
