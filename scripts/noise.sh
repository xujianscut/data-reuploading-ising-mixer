#!/bin/bash
# Depolarizing-noise sweep of the trained order-3 head on eight qubits (Fig. 5e).
cd "$(dirname "$0")/../src"; mkdir -p res
python noise_sweep.py --ckpt ../results/hardware/hw_head_n8k3.pt --ps 0.0 0.005 0.01 0.02 0.05 0.1 --n_eval 400 --out res/noise_sweep.jsonl
