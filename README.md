# Higher-order token interactions via a data re-uploading Ising mixer

Code, raw results and IBM hardware records for the paper
*Higher-Order Token Interactions via a Data Re-uploading Ising Mixer*
(J. Xu, C. Li, D. Zeng, J. Paisley, Q. Zhao).

The data re-uploading Ising mixer (DRIM) is a circuit with one qubit per token that alternates
single-token rotations with all-to-all `R_ZZ` couplings and is read out through single-qubit
expectation values. The paper compares it with attention and with other token mixers on
hidden-subset parity, where the label depends on `k` tokens jointly.

The code predates the name DRIM: in file names, model names and result records, `qha` is DRIM.

## Layout

| Folder | Content |
|---|---|
| `src/` | models, training and evaluation (see below) |
| `scripts/` | launchers that run job lists over GPUs; `joblists/` holds the exact commands of the sweep (`jobs.txt`, `jobs_blocks.txt`), the Fourier probe and the epistasis reruns; `exp_batch.sh` holds the commands of the scaling and ablation runs |
| `results/` | every raw record behind the tables and figures (one JSON line per run) |
| `paper/` | scripts that turn `results/` into the tables and figures of the paper |

Main files in `src/`:

| File | Role |
|---|---|
| `qsim.py` | batched GPU state-vector simulator of DRIM (`QHASim`), generic variational circuit, MLP-Mixer, FNet, HOFM |
| `attn_blocks.py` | Performer, polynomial and higher-order attention with feed-forward, residual and layer norm |
| `run.py` | one training run under the validation protocol (training set split 2000/500, epoch chosen on validation) |
| `gen_jobs.py` | generates `scripts/joblists/jobs.txt`, the hyperparameter sweep of Tables I, II and VI |
| `agg.py` | per-model selection of the configuration with the best mean validation accuracy |
| `d0_order_k_gap.py` | earlier PennyLane implementation, data generators and the attention, MLP and HOFM baselines; used by the scaling and ablation runs of Fig. 4 |
| `check_equiv.py` | checks that `qsim.py` matches the PennyLane circuit in outputs and gradients |
| `fourier_probe.py` | Walsh-Hadamard spectrum, Boolean influence and gradient attribution of trained models (Table III) |
| `epistasis2.py`, `epi_tune.py`, `epi_rerun.py`, `lpn_tune.py` | epistasis and learning parity with noise (Table V) |
| `grad_var.py` | gradient variance versus qubit number |
| `hw_validate.py`, `noise_sweep.py`, `ibm_setup.py` | IBM Heron inference and depolarizing-noise sweep |

## Reproducing the paper from the raw records

```bash
pip install -r requirements.txt
cd paper
python build_suite.py        # results/sweep -> suite.json (6552 runs, 86 model/k cells)
python gen_tables.py         # Table II rows and Table VI (per seed)
python stats_main.py         # Wilcoxon and Holm p values of Table I
python probe_hw_tables.py    # Tables III and IV
python epi_lpn_tables.py     # Table V and the learning-parity-with-noise numbers
python fig_selection.py      # Fig. 2 (cached in selection.json; delete it to recompute)
python check_selection_rule.py   # numerical check of Proposition 1
python fig_primitives.py     # Fig. 3
python fig_ablation.py       # Fig. 4
```

Figures are written to `paper/figures/`.

| Paper | Records |
|---|---|
| Tables I, II, VI, Fig. 3 | `results/sweep/part1`, `results/sweep/part2` (the same job list, run on two clusters; `build_suite.py` removes duplicates) |
| Table III | `results/probe/fourier.jsonl` |
| Table IV | `results/hardware/` (`hw_results*.json` and the trained heads `hw_head_*.pt`) |
| Table V | `results/epi_tune`, `results/lpn_tune`, `results/sweep/part1/epi_rerun.jsonl` |
| Fig. 4, coupling-graph runs | `results/ablation/` |

The runs in `results/ablation/` use one training setting per experiment (40 to 50 epochs, three seeds,
best-epoch test accuracy), as stated in the paper.

## Running experiments

`run.py` needs a GPU for the quantum models at `n = 12` (about four minutes per run on an RTX A6000);
the classical models also run on CPU.

```bash
cd src
python check_equiv.py
python run.py --cfg '{"kind":"qha"}' --name qha --k 6 --seed 0 --lr 8e-3 --epochs 100 --out res/qha.jsonl
python run.py --cfg '{"kind":"mixer","d":8,"ht":8,"hc":8,"blocks":1}' --name mixer_s --k 4 --seed 0 \
    --lr 1.2e-2 --epochs 100 --device cpu --out res/mixers.jsonl
GPUS="0 1" PER=4 bash ../scripts/launch.sh          # runs scripts/joblists/jobs.txt
GPUS="0 1" PER=4 bash ../scripts/launch_blocks.sh   # attention with FFN, residual and layer norm
python agg.py
```

The hardware scripts read an IBM Quantum token from `src/.ibm_tok`, which is not part of the repository.

## License

MIT
