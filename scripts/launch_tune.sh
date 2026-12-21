#!/bin/bash
cd "$(dirname "$0")/../src"; rm -f STOP; mkdir -p logs
P=python; G=(${GPUS:-0})
for i in $(seq 0 27); do OMP_NUM_THREADS=1 setsid nohup $P -u epi_tune.py --worker $i --nworkers 28 --gpu ${G[$((i%5))]} > logs/epit_w$i.log 2>&1 < /dev/null & done
for i in $(seq 0 7); do OMP_NUM_THREADS=1 setsid nohup $P -u lpn_tune.py --worker $i --nworkers 8 --gpu ${G[$((i%5))]} > logs/lpnt_w$i.log 2>&1 < /dev/null & done
