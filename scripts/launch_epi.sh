#!/bin/bash
# run epi_jobs.txt across GPUs, PER jobs per GPU; skips nothing (fresh run)
cd "$(dirname "$0")/../src"; mkdir -p logs res
GPUS=(${GPUS:-0})
PER=${PER:-5}
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONWARNINGS=ignore
N=$(( ${#GPUS[@]} * PER ))
i=0
while IFS= read -r line; do
  while [ "$(jobs -rp | wc -l)" -ge "$N" ]; do sleep 2; done
  g=${GPUS[$(( i % ${#GPUS[@]} ))]}
  ( CUDA_VISIBLE_DEVICES=$g bash -c "$line" >> logs/epi.log 2>>logs/epi_err.log ) &
  i=$((i+1))
done < ${JOBS:-../scripts/joblists/epi_jobs.txt}
wait
echo done > EPI.done
