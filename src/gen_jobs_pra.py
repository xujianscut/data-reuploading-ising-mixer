"""Job list of the runs added for the PRA version (scripts/joblists/jobs_pra.txt):
Clifford couplings at odd/even register size and three/four blocks, uniform detuning of the
couplings, and the scaling ablations (size, depth, training-set size) under the validation protocol."""
import json, itertools, math, os
P = "python run.py"; jobs = []; LR = [5e-3, 8e-3, 2e-2]
def add(name, cfg, ns, ks, extra="", out=None):
    for n, k, lr, s in itertools.product(ns, ks, LR, range(8)):
        c = json.dumps(cfg, separators=(",", ":"))
        jobs.append(f"{P} --cfg '{c}' --name {name} --n {n} --k {k} --seed {s} --lr {lr} --epochs 100 "
                    f"--protocol val {extra}--out res/{out or name}.jsonl")
h = math.pi / 2
# Clifford point: odd register (n=13) at L=3,4 and even register (n=12) at L=4; n=12, L=3 is in res/qha_cz.jsonl
add("cz_L3", {"kind": "qha", "L": 3, "train_zz": False, "zz_fixed": h}, [13], [4, 5, 6], out="clifford")
add("cz_L4", {"kind": "qha", "L": 4, "train_zz": False, "zz_fixed": h}, [12, 13], [4, 5, 6], out="clifford")
# uniform detuning of every coupling, n=12, L=3, k=5
for d in [0.03, 0.1, 0.3, 0.6]:
    add(f"detune_{d}", {"kind": "qha", "L": 3, "train_zz": False, "zz_fixed": h - d}, [12], [5], out="detune")
# scaling ablations of DRIM under the validation protocol
add("qha", {"kind": "qha"}, [10, 14], [3, 4, 5, 6], out="scale_n")
for L in [1, 2, 4]:
    add(f"qha_L{L}", {"kind": "qha", "L": L}, [12], [4], out="scale_L")
for nt in [250, 500, 1000]:
    add(f"qha_nt{nt}", {"kind": "qha"}, [12], [4], extra=f"--n_train {nt} ", out="scale_ntrain")
# coupling graphs at the same number of blocks, n=12
for ent in ["ring", "butterfly"]:
    for L in [3, 4]:
        add(f"{ent}_L{L}", {"kind": "qha", "L": L, "ent": ent}, [12], [3, 4, 5, 6], out="graphs")
# slow jobs first
jobs.sort(key=lambda j: (" --n 14 " not in j, " --n 13 " not in j))
p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts", "joblists", "jobs_pra.txt")
open(p, "w").write("\n".join(jobs) + "\n"); print(len(jobs))
