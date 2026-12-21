#!/bin/bash
# run probe_jobs.txt across GPUs, PER jobs per GPU; skips nothing (fresh run)
cd "$(dirname "$0")/../src"; mkdir -p logs res
GPUS=(${GPUS:-0})
PER=${PER:-5}
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONWARNINGS=ignore
N=$(( ${#GPUS[@]} * PER ))
i=0
while IFS= read -r line; do
  while [ "$(jobs -rp | wc -l)" -ge "$N" ]; do sleep 2; done
  g=${GPUS[$(( i % ${#GPUS[@]} ))]}
  ( CUDA_VISIBLE_DEVICES=$g bash -c "$line" >> logs/probe.log 2>>logs/probe_err.log ) &
  i=$((i+1))
done < ${JOBS:-../scripts/joblists/probe_jobs.txt}
wait
echo done > PROBE.done
