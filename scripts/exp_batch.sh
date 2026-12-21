#!/bin/bash
# Expanded experiment matrix on CPU, run in concurrency-capped waves.
cd "$(dirname "$0")/../src"
PY=python
export OMP_NUM_THREADS=4 TORCH_THREADS=4
COMMON="--n_test 1500 --q_layers 3 --lr 8e-3 --bs 128 --qdevice default.qubit"
log() { echo "$(date '+%H:%M:%S') $*" >> exp_batch.log; }

log "WAVE1: n-scaling (parity k=3) + sample-efficiency"
rm -f nscan_n*.jsonl sample_nt*.jsonl
for n in 8 10 12 14; do
  $PY d0_order_k_gap.py --n $n --ks 3 --seeds 0 1 2 --n_train 3000 $COMMON \
     --epochs 40 --models classical quantum --task parity --out nscan_n${n}.jsonl > nscan_n${n}.log 2>&1 &
done
for nt in 250 500 1000 2000; do
  $PY d0_order_k_gap.py --n 12 --ks 3 --seeds 0 1 2 --n_train $nt $COMMON \
     --epochs 40 --models classical quantum --task parity --out sample_nt${nt}.jsonl > sample_nt${nt}.log 2>&1 &
done
wait; log "WAVE1 done"

log "WAVE2: depth ablation + entangler ablation + stronger baselines"
rm -f depth_L*.jsonl noent_all.jsonl baselines_all.jsonl
for L in 1 2 3 4; do
  $PY d0_order_k_gap.py --n 12 --ks 4 --seeds 0 1 2 --n_train 3000 --n_test 1500 --q_layers $L \
     --lr 8e-3 --bs 128 --epochs 40 --models quantum --task parity --out depth_L${L}.jsonl > depth_L${L}.log 2>&1 &
done
$PY d0_order_k_gap.py --n 12 --ks 2 3 4 5 --seeds 0 1 2 --n_train 3000 $COMMON \
   --epochs 40 --models quantum --task parity --no_entangler --out noent_all.jsonl > noent_all.log 2>&1 &
$PY d0_order_k_gap.py --n 12 --ks 3 4 --seeds 0 1 2 --n_train 3000 $COMMON \
   --epochs 40 --models deep_attn mlp --task parity --out baselines_all.jsonl > baselines_all.log 2>&1 &
wait; log "WAVE2 done"

log "WAVE3: n=16 quantum + grad-variance + noise sweep"
rm -f n16q_k*.jsonl
for k in 2 3 4; do
  $PY d0_order_k_gap.py --n 16 --ks $k --seeds 0 1 2 --n_train 4000 --n_test 2000 --q_layers 3 \
     --lr 8e-3 --bs 128 --epochs 35 --models quantum --task parity --out n16q_k${k}.jsonl > n16q_k${k}.log 2>&1 &
done
$PY grad_var.py --ns 4 6 8 10 12 14 --q_layers 3 --n_samples 200 --out grad_var.jsonl > grad_var.log 2>&1 &
$PY noise_sweep.py --ckpt hw_head_n8k3.pt --ps 0.0 0.005 0.01 0.02 0.05 0.1 --n_eval 400 --out noise_sweep.jsonl > noise_sweep.log 2>&1 &
wait; log "WAVE3 done"
log "ALL EXPANDED EXPERIMENTS DONE"
