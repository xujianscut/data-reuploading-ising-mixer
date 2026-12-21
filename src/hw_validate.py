"""
Hardware validation of a trained QHA head on IBM Heron.

Loads a checkpoint saved by d0_order_k_gap.py (--save_ckpt), reconstructs the EXACT
circuit in Qiskit with trained parameters baked in, evaluates <Z_i> per test input on a
real Heron backend via EstimatorV2, applies the trained linear head, and reports hardware
test accuracy vs noiseless-simulator accuracy on the same inputs and shot budget.

Conventions match PennyLane: H, RZ(phi)=e^{-i phi Z/2}, IsingZZ(t)=RZZ(t)=e^{-i t ZZ/2}, RY.
Token is read from the local file ./.ibm_tok (never passed on the command line).
"""
import argparse, json, os, time
import numpy as np
import torch

def build_qiskit_circuit(x, enc, zz, rot, n, L, pairs):
    from qiskit import QuantumCircuit
    qc = QuantumCircuit(n)
    for l in range(L):
        for w in range(n):
            qc.h(w)
            qc.rz(float(enc[l, w]) * float(x[w]), w)
        for idx, (i, j) in enumerate(pairs):
            qc.rzz(float(zz[l, idx]), i, j)
        for w in range(n):
            qc.ry(float(rot[l, w]), w)
    return qc

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--n_eval", type=int, default=100)
    ap.add_argument("--shots", type=int, default=2048)
    ap.add_argument("--backend", type=str, default="auto")
    ap.add_argument("--instance", type=str, default="", help="IBM Cloud instance CRN to run under")
    ap.add_argument("--opt_level", type=int, default=2)
    ap.add_argument("--out", type=str, default="hw_results.json")
    args = ap.parse_args()

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    n, L, support = ck["n"], ck["q_layers"], ck["support"]
    enc = ck["state"]["q.enc_w"].numpy()
    zz = ck["state"]["q.zz_w"].numpy()
    rot = ck["state"]["q.rot_w"].numpy()
    W = ck["state"]["head.weight"].numpy()    # (2, n)
    b = ck["state"]["head.bias"].numpy()      # (2,)
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]

    Xte, yte = ck["Xte"], ck["yte"]
    m = min(args.n_eval, Xte.shape[0])
    Xte, yte = Xte[:m], yte[:m]

    def predict(Z):                            # Z: (m,n) expectations
        logits = Z @ W.T + b
        return logits.argmax(1)

    # ---- simulator reference (exact statevector via the trained torch model) ----
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from d0_order_k_gap import QuantumAttnHead
    model = QuantumAttnHead(n, n_layers=L, device_name="default.qubit")
    model.load_state_dict(ck["state"]); model.eval()
    with torch.no_grad():
        Zsim = model.q(torch.tensor(Xte)).numpy()
    sim_acc = (predict(Zsim) == yte).mean()
    print(f"[sim] exact-statevector test acc on {m} inputs: {sim_acc:.4f}", flush=True)

    # ---- IBM hardware ----
    tok = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".ibm_tok")).read().strip()
    from qiskit_ibm_runtime import QiskitRuntimeService, EstimatorV2 as Estimator
    from qiskit.quantum_info import SparsePauliOp
    from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
    svc = (QiskitRuntimeService(channel="ibm_quantum_platform", instance=args.instance)
           if args.instance else QiskitRuntimeService(channel="ibm_quantum_platform"))
    if args.backend == "auto":
        cands = [bk for bk in svc.backends(operational=True, simulator=False) if bk.num_qubits >= n]
        bk = min(cands, key=lambda b: b.status().pending_jobs)
    else:
        bk = svc.backend(args.backend)
    print(f"[hw] backend={bk.name} ({bk.num_qubits}q) shots={args.shots}", flush=True)

    pm = generate_preset_pass_manager(optimization_level=args.opt_level, backend=bk)
    obs = [SparsePauliOp.from_sparse_list([("Z", [w], 1.0)], num_qubits=n) for w in range(n)]

    pubs = []
    t0 = time.time()
    for xi in Xte:
        qc = build_qiskit_circuit(xi, enc, zz, rot, n, L, pairs)
        isa = pm.run(qc)
        isa_obs = [o.apply_layout(isa.layout) for o in obs]
        pubs.append((isa, isa_obs))
    print(f"[hw] transpiled {len(pubs)} circuits in {time.time()-t0:.1f}s; depth~{pubs[0][0].depth()}", flush=True)

    est = Estimator(mode=bk)
    est.options.default_shots = args.shots
    job = est.run(pubs)
    print(f"[hw] job id={job.job_id()} submitted; waiting...", flush=True)
    res = job.result()
    Zhw = np.array([r.data.evs for r in res])   # (m, n)
    hw_acc = (predict(Zhw) == yte).mean()
    # readout fidelity proxy: correlation between sim and hw expectation values
    corr = float(np.corrcoef(Zsim.ravel(), Zhw.ravel())[0, 1])
    print(f"[hw] HARDWARE test acc on {m} inputs: {hw_acc:.4f}", flush=True)
    print(f"[hw] sim-vs-hw <Z> correlation: {corr:.4f}", flush=True)

    out = dict(ckpt=args.ckpt, backend=bk.name, n=n, q_layers=L, support=support,
               n_eval=int(m), shots=args.shots, sim_acc=float(sim_acc),
               hw_acc=float(hw_acc), sim_hw_corr=corr, job_id=job.job_id(),
               depth=int(pubs[0][0].depth()))
    json.dump(out, open(args.out, "w"), indent=2)
    print("saved ->", args.out, flush=True)

if __name__ == "__main__":
    main()
