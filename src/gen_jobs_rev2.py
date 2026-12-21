"""Job list of the second revision round (scripts/joblists/jobs_rev2.txt), all under the validation
protocol and with the cube probe of the validation-selected model:
  fresh  - eight new supports (data seeds 100-107), three initializations each, hyperparameters locked to
           the configuration selected in Table II;
  probe  - the selected configurations of Table II and the one-hidden-layer MLP, seeds 0-7;
  cube   - Clifford circuits at order five (n=12, L=3; n=13, L=3 and 4), accuracy on the whole cube;
  nocoup - circuits without couplings, with and without a trainable phase on every encoding rotation;
  edge   - Clifford circuit with one coupling of the second block set to pi/2 - delta (Prop. 2)."""
import json, itertools, math, os
P = "python run.py"; jobs = []; LR = [5e-3, 8e-3, 2e-2]; h = math.pi / 2
ATT = {"kind": "d0", "cls": "ClassicalAttnHead", "kw": {"d_model": 16}}
MLP = {"kind": "d0", "cls": "TinyMLP", "kw": {"hidden": 20}}
DRIM = {"kind": "qha"}
SEL = [("attn1_d16", ATT, {4: (5e-3, 200), 5: (5e-3, 200), 6: (3e-3, 200)}),   # suite.json, Table II
       ("qha", DRIM, {4: (8e-3, 100), 5: (2e-2, 100), 6: (2e-2, 100)}),
       ("tiny_mlp", MLP, {4: (3e-3, 200), 5: (5e-3, 200), 6: (1.2e-2, 200)})]
def job(name, cfg, n, k, s, lr, ep, out, extra=""):
    c = json.dumps(cfg, separators=(",", ":"))
    jobs.append(f"{P} --cfg '{c}' --name {name} --n {n} --k {k} --seed {s} --lr {lr} --epochs {ep} "
                f"--protocol val --probe {extra}--out res/{out}.jsonl")
for name, cfg, sel in SEL:
    for k, (lr, ep) in sel.items():
        for s in range(8):
            job(name, cfg, 12, k, s, lr, ep, "probe_sel")
        if name != "tiny_mlp":
            for s, i in itertools.product(range(100, 108), range(3)):
                job(name, cfg, 12, k, s, lr, ep, "fresh", extra=f"--init_seed {i} ")
for n, L in [(12, 3), (13, 3), (13, 4)]:
    for lr, s in itertools.product(LR, range(8)):
        job(f"cz_L{L}", {"kind": "qha", "L": L, "train_zz": False, "zz_fixed": h}, n, 5, s, lr, 100, "cube")
for name, cfg in [("nocoup", {"kind": "qha", "ent": "none"}),
                  ("nocoup_bias", {"kind": "qha", "ent": "none", "phase_bias": True})]:
    for k, lr, s in itertools.product(range(1, 7), LR, range(8)):
        job(name, cfg, 12, k, s, lr, 100, "nocoup")
for d in [0.1, 0.3, 0.6, h]:
    for lr, s in itertools.product(LR, range(8)):
        job(f"edge_{d:.4f}", {"kind": "qha", "L": 3, "train_zz": False, "zz_fixed": h, "edge_delta": d},
            12, 5, s, lr, 100, "edge")
jobs.sort(key=lambda j: (" --n 13 " not in j, '"L":4' not in j))
p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts", "joblists", "jobs_rev2.txt")
open(p, "w").write("\n".join(jobs) + "\n"); print(len(jobs))
