#!/bin/bash
cd "$(dirname "$0")/../src"; mkdir -p logs res
G=(${GPUS:-0}); PER=${PER:-8}; i=0
while IFS= read -r line; do
  [ -f STOP ] && break
  while [ $(jobs -rp | wc -l) -ge $PER ]; do sleep 1; done
  g=${G[$((i%5))]}; i=$((i+1))
  OMP_NUM_THREADS=1 bash -c "$line --device cuda:$g" >> logs/blocks.log 2>&1 &
done < ${JOBS:-../scripts/joblists/jobs_blocks.txt}
wait; touch BLOCKS.done
