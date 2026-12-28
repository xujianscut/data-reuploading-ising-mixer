"""Job list of the real-gate experiment (scripts/joblists/jobs_qst.txt): the generic re-uploading circuit
with a CNOT ring, without RZ gates (all trainable and entangling gates real), with a fixed T gate on
every wire, and with trainable RZ gates, at three and six blocks."""
import json, itertools, os
jobs = []
for L, rz, k, lr, s in itertools.product([6, 3], ["none", "T", "train"], [3, 4, 5, 6], [5e-3, 8e-3, 2e-2], range(8)):
    c = json.dumps({"kind": "vqc", "L": L, "cnot": "ring", "rz": rz}, separators=(",", ":"))
    jobs.append(f"python run.py --cfg '{c}' --name vqc_{rz}_L{L} --n 12 --k {k} --seed {s} --lr {lr} --epochs 100 "
                f"--protocol val --probe --out res/realgate.jsonl")
p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts", "joblists", "jobs_qst.txt")
open(p, "w").write("\n".join(jobs) + "\n"); print(len(jobs))
