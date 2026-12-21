"""
Noise robustness (simulated): test accuracy of a trained QHA head under per-gate
depolarizing noise of varying strength p, via PennyLane default.mixed. Complements the
hardware run by sweeping a controlled noise level.
"""
import argparse, json, os
import numpy as np
import torch
torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "4")))
import pennylane as qml

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--ps", type=float, nargs="+", default=[0.0, 0.005, 0.01, 0.02, 0.05, 0.1])
    ap.add_argument("--n_eval", type=int, default=400)
    ap.add_argument("--out", type=str, default="noise_sweep.jsonl")
    args = ap.parse_args()

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    n, L = ck["n"], ck["q_layers"]
    enc = ck["state"]["q.enc_w"].numpy(); zz = ck["state"]["q.zz_w"].numpy(); rot = ck["state"]["q.rot_w"].numpy()
    W = ck["state"]["head.weight"].numpy(); b = ck["state"]["head.bias"].numpy()
    Xte, yte = ck["Xte"], ck["yte"]
    m = min(args.n_eval, Xte.shape[0]); Xte, yte = Xte[:m], yte[:m]
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]

    fout = open(args.out, "w")
    for p in args.ps:
        dev = qml.device("default.mixed", wires=n)
        @qml.qnode(dev)
        def circuit(x):
            for l in range(L):
                for w in range(n):
                    qml.Hadamard(wires=w); qml.RZ(float(enc[l, w]) * float(x[w]), wires=w)
                    if p > 0: qml.DepolarizingChannel(p, wires=w)
                for idx, (i, j) in enumerate(pairs):
                    qml.IsingZZ(float(zz[l, idx]), wires=[i, j])
                    if p > 0:
                        qml.DepolarizingChannel(p, wires=i); qml.DepolarizingChannel(p, wires=j)
                for w in range(n):
                    qml.RY(float(rot[l, w]), wires=w)
            return [qml.expval(qml.PauliZ(w)) for w in range(n)]
        Z = np.array([[v.item() if hasattr(v, "item") else float(v) for v in circuit(x)] for x in Xte])
        pred = (Z @ W.T + b).argmax(1)
        acc = float((pred == yte).mean())
        rec = dict(p=p, acc=acc, n=n, q_layers=L, n_eval=int(m))
        print(json.dumps(rec), flush=True); fout.write(json.dumps(rec) + "\n"); fout.flush()
    fout.close()

if __name__ == "__main__":
    main()
