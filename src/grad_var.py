"""
Empirical trainability (Thm 2): gradient variance of the QHA cost vs number of qubits, for
two entanglers:
  - 'all'  : all-to-all RZZ at fixed depth (the expressive variant used in experiments)
  - 'ring' : nearest-neighbour RZZ brickwork at depth O(log n) (the local-2-design variant
             that Thm 2 covers)
We then fit log(Var) vs n (exponential model) and log(Var) vs log(n) (polynomial model) and
report which fits better, so the decay rate is stated explicitly rather than hand-waved.
"""
import argparse, json, os, math
import numpy as np
import torch
torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "4")))
import pennylane as qml

def grad_var(n, n_layers, n_samples, entangler="all", seed=0):
    g = torch.Generator().manual_seed(seed)
    dev = qml.device("default.qubit", wires=n)
    if entangler == "all":
        pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    elif entangler == "butterfly":                       # log-diameter: distances 1,2,4,8,...
        pairs, d = [], 1
        while d < n:
            pairs += [(i, i + d) for i in range(n) if i + d < n]; d *= 2
    else:  # ring (nearest-neighbour) brickwork
        pairs = [(i, (i + 1) % n) for i in range(n)]

    @qml.qnode(dev, interface="torch", diff_method="backprop")
    def circuit(x, enc, zz, rot):
        for L in range(n_layers):
            for w in range(n):
                qml.Hadamard(wires=w); qml.RZ(enc[L, w] * x[w], wires=w)
            for idx, (i, j) in enumerate(pairs):
                qml.IsingZZ(zz[L, idx], wires=[i, j])
            for w in range(n):
                qml.RY(rot[L, w], wires=w)
        return qml.expval(qml.PauliZ(0))          # local observable

    grads = []
    for _ in range(n_samples):
        enc = (torch.rand(n_layers, n, generator=g) * 2 * math.pi).requires_grad_(True)
        zz = (torch.rand(n_layers, len(pairs), generator=g) * 2 * math.pi).requires_grad_(True)
        rot = (torch.rand(n_layers, n, generator=g) * 2 * math.pi).requires_grad_(True)
        x = (torch.randint(0, 2, (n,), generator=g).float() * 2 - 1)
        out = circuit(x, enc, zz, rot); out.backward()
        grads.append(rot.grad[0, 0].item())
    return float(np.var(grads))

def fit_report(ns, vs):
    ns = np.array(ns, float); ly = np.log(np.array(vs, float))
    # exponential: log V = a - b n  ; polynomial: log V = a - c log n
    be = np.polyfit(ns, ly, 1); rese = ly - np.polyval(be, ns)
    bp = np.polyfit(np.log(ns), ly, 1); resp = ly - np.polyval(bp, np.log(ns))
    sse_e = float((rese ** 2).sum()); sse_p = float((resp ** 2).sum())
    return dict(exp_slope_per_qubit=float(-be[0]), exp_sse=sse_e,
                poly_exponent=float(-bp[0]), poly_sse=sse_p,
                better="exponential" if sse_e < sse_p else "polynomial")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ns", type=int, nargs="+", default=[4, 6, 8, 10, 12, 14, 16])
    ap.add_argument("--all_layers", type=int, default=3)
    ap.add_argument("--n_samples", type=int, default=400)
    ap.add_argument("--out", type=str, default="grad_var2.jsonl")
    args = ap.parse_args()
    fout = open(args.out, "w")
    res = {"all": ([], []), "ring": ([], []), "butterfly": ([], [])}
    for ent in ["all", "ring", "butterfly"]:
        for n in args.ns:
            L = args.all_layers if ent == "all" else max(1, int(math.ceil(math.log2(n))))
            v = grad_var(n, L, args.n_samples, entangler=ent)
            rec = dict(entangler=ent, n=n, layers=L, var=v, n_samples=args.n_samples)
            print(json.dumps(rec), flush=True); fout.write(json.dumps(rec) + "\n"); fout.flush()
            res[ent][0].append(n); res[ent][1].append(v)
    for ent in ["all", "ring", "butterfly"]:
        fr = fit_report(*res[ent]); fr["entangler"] = ent
        print("FIT", json.dumps(fr), flush=True); fout.write(json.dumps({"fit": fr}) + "\n")
    fout.close()

if __name__ == "__main__":
    main()
