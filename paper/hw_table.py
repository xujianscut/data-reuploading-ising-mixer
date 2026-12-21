"""IBM hardware table (results/hardware/hw_per_input.json): depth, two-qubit gates, accuracy, Wilson interval, correlation."""
import json, glob, os, collections, numpy as np
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results') + '/'
print(' n  depth(median,range)  2q gates(median,range)  sim  hw  Wilson95  rho  (per-input records, all 100 circuits)')
for d in json.load(open(R + 'hardware/hw_per_input.json')):
    y = np.array(d['y']); Zs, Zh = np.array(d['Z_sim']), np.array(d['Z_hw'])
    k = round(d['hw_acc'] * len(y)); m = len(y); z = 1.96; p = k / m
    c = (p + z * z / (2 * m)) / (1 + z * z / m); h = z * np.sqrt(p * (1 - p) / m + z * z / (4 * m * m)) / (1 + z * z / m)
    rho = np.corrcoef(Zs.ravel(), Zh.ravel())[0, 1]
    print(f"{d['n']:2d}  {int(np.median(d['depth']))} ({min(d['depth'])}-{max(d['depth'])})  "
          f"{int(np.median(d['two_qubit_gates']))} ({min(d['two_qubit_gates'])}-{max(d['two_qubit_gates'])})  "
          f"{d['sim_acc']:.2f}  {d['hw_acc']:.2f}  [{c - h:.2f}, {c + h:.2f}]  {rho:.2f}")
