"""Aggregate rebuttal sweep. Hyper-parameters (lr, epochs, and every sweep axis encoded in the
run name) are chosen per (model, k) by MEAN VALIDATION accuracy over seeds; the epoch inside a
run is also chosen on validation. Test numbers are never used for selection."""
import json, glob, collections, sys
import numpy as np

rows = []
for f in glob.glob("res/*.jsonl"):
    for l in open(f):
        try: rows.append(json.loads(l))
        except Exception: pass

def family(name):
    # sweep axes that belong to the *same model* and may be tuned: HOFM init scale
    if name.startswith("hofm_"):
        return name.rsplit("_i", 1)[0]
    return name

g = collections.defaultdict(lambda: collections.defaultdict(list))
for r in rows:
    if r.get("protocol") != "val": continue
    hp = (r["name"], r["lr"], r["epochs"])
    g[(family(r["name"]), r["k"])][hp].append(r)

out = []
for (fam, k), hps in sorted(g.items()):
    full = {hp: v for hp, v in hps.items() if len(v) >= (int(sys.argv[1]) if len(sys.argv) > 1 else 8)}
    if not full: continue
    best_hp = max(full, key=lambda hp: np.mean([r["best_val"] for r in full[hp]]))
    v = full[best_hp]
    te = np.array([r["val_selected_test"] for r in v]); fin = np.array([r["final_test"] for r in v])
    out.append(dict(model=fam, k=k, params=v[0]["params"], n_seeds=len(v), n_cfgs=len(full),
                    sel=f"{best_hp[0]} lr={best_hp[1]} ep={best_hp[2]}",
                    test=round(te.mean(), 3), std=round(te.std(), 3), solved=int((te >= 0.9).sum()),
                    final=round(fin.mean(), 3),
                    oracle_test=round(max(np.mean([r["val_selected_test"] for r in vv]) for vv in full.values()), 3),
                    per_seed=[round(x, 3) for x in te]))
for o in out:
    print(f"{o['model']:22s} k={o['k']} p={o['params']:5d} seeds={o['n_seeds']} cfgs={o['n_cfgs']:2d} "
          f"test={o['test']:.3f}±{o['std']:.3f} solved={o['solved']}/{o['n_seeds']} final={o['final']:.3f} "
          f"oracle={o['oracle_test']:.3f}  [{o['sel']}]")
json.dump(out, open("res_summary.json", "w"), indent=1)
