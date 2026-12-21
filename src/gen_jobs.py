import json, itertools, os
P = "python run.py"
jobs = []
def add(name, cfg, ks, lrs, eps, seeds=range(8), out=None):
    for k, lr, ep, s in itertools.product(ks, lrs, eps, seeds):
        c = json.dumps(cfg, separators=(",", ":"))
        jobs.append(f"{P} --cfg '{c}' --name {name} --k {k} --seed {s} --lr {lr} --epochs {ep} --protocol val --out res/{out or name}.jsonl")
Q = [4, 5, 6]
# --- quantum (slow, first) ---
add("qha", {"kind": "qha"}, [3, 4, 5, 6], [5e-3, 8e-3, 2e-2], [50, 100])
add("qha_frozenzz", {"kind": "qha", "train_zz": False}, Q, [5e-3, 8e-3, 2e-2], [100])
add("qha_cz", {"kind": "qha", "train_zz": False, "zz_fixed": 1.5707963}, Q, [5e-3, 8e-3, 2e-2], [100])
add("vqc_ring_L3", {"kind": "vqc", "L": 3, "cnot": "ring"}, Q, [5e-3, 8e-3, 2e-2], [100])
add("vqc_all_L3", {"kind": "vqc", "L": 3, "cnot": "all"}, Q, [5e-3, 8e-3, 2e-2], [100])
add("vqc_ring_L8", {"kind": "vqc", "L": 8, "cnot": "ring"}, Q, [5e-3, 8e-3, 2e-2], [100])
# --- HOFM rank / budget sweep ---
for r in [1, 2, 4, 8]:
    for init in [0.1, 0.5, 1.0]:
        add(f"hofm_all_r{r}_i{init}", {"kind": "hofm", "rank": r, "degrees": [2, 3, 4, 5, 6], "init": init},
            Q, [5e-3, 1e-2, 2e-2], [100, 200], out="hofm")
for r in [1, 2, 4]:
    for init in [0.1, 0.5, 1.0]:
        add(f"hofm_d6only_r{r}_i{init}", {"kind": "hofm", "rank": r, "degrees": [6], "init": init},
            [6], [5e-3, 1e-2, 2e-2], [100, 200], out="hofm")
# --- classical token mixers ---
for nm, cfg in [("mixer_s", {"kind": "mixer", "d": 8, "ht": 8, "hc": 8, "blocks": 1}),
                ("mixer_m", {"kind": "mixer", "d": 16, "ht": 16, "hc": 32, "blocks": 2}),
                ("fnet_s", {"kind": "fnet", "d": 8, "hc": 16, "blocks": 2}),
                ("fnet_m", {"kind": "fnet", "d": 16, "hc": 32, "blocks": 2})]:
    add(nm, cfg, [3, 4, 5, 6], [3e-3, 5e-3, 8e-3, 1.2e-2], [100, 200], out="mixers")
# --- the paper's baselines under the val protocol ---
for nm, cls, kw in [("attn1_d16", "ClassicalAttnHead", {"d_model": 16}),
                    ("attn1_d32", "ClassicalAttnHead", {"d_model": 32}),
                    ("deep_attn", "DeepAttn", {"d_model": 16}),
                    ("performer", "PerformerAttn", {"d_model": 16, "n_feat": 32}),
                    ("polyattn", "PolyAttn", {"d_model": 8, "degree": 3}),
                    ("hotattn", "HOTAttn", {"d_model": 8, "order": 4}),
                    ("tiny_mlp", "TinyMLP", {"hidden": 20}),
                    ("mlp3", "MLP", {"hidden": 64})]:
    add(nm, {"kind": "d0", "cls": cls, "kw": kw}, [3, 4, 5, 6], [3e-3, 5e-3, 8e-3, 1.2e-2], [100, 200], out="baselines")
open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts", "joblists", "jobs.txt"), "w").write("\n".join(jobs) + "\n")
print(len(jobs))
