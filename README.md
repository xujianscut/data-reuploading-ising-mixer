# What fixed Clifford entanglers cannot learn: parity selection rules for data re-uploading circuits

Code, raw results and IBM hardware records for the paper
*What fixed Clifford entanglers cannot learn: parity selection rules for data re-uploading circuits*
(J. Xu, C. Li, D. Zeng, J. Paisley, Q. Zhao).

The data re-uploading Ising mixer (DRIM) is a circuit with one qubit per input bit that alternates
angle encoding, `R_ZZ` couplings and local `R_Y` rotations, and is read out through single-qubit
expectation values. The paper derives which Walsh degrees these read-outs can carry at the Clifford
angle `pi/2`, constructs exact parity read-outs with the minimal number of blocks, and tests the
predictions, together with a comparison against attention and other token mixers, on hidden-subset
parity.

The code predates the name DRIM: in file names, model names and result records, `qha` is DRIM.

## Layout

| Folder | Content |
|---|---|
| `src/` | models, training and evaluation (see below) |
| `scripts/` | launchers that run job lists over GPUs; `joblists/` holds the exact commands of every training run |
| `results/` | every raw record behind the tables and figures (one JSON line per run) |
| `paper/` | scripts that turn `results/` into the tables and figures, and numerical checks of the propositions |

Main files in `src/`:

| File | Role |
|---|---|
| `qsim.py` | batched GPU state-vector simulator of DRIM (`QHASim`, any coupling graph, fixed or trainable couplings), generic re-uploading circuit, MLP-Mixer, FNet, HOFM |
| `attn_blocks.py` | Performer, polynomial-kernel and product-of-maps attention inside a Transformer block |
| `d0_order_k_gap.py` | data generator, softmax attention and MLP baselines, and the PennyLane implementation of the circuit |
| `run.py` | one training run under the validation protocol (80/20 train/validation split, epoch chosen on validation); `--probe` adds the accuracy, Walsh-Hadamard spectrum, Boolean influence and gradient attribution of the validation-selected model on the whole cube; `--init_seed` separates the initialization from the support |
| `gen_jobs.py`, `gen_jobs_pra.py`, `gen_jobs_rev2.py`, `gen_jobs_qst.py` | the job lists `scripts/joblists/jobs.txt` (comparison of 22 models), `jobs_pra.txt` (Clifford couplings, detuning, scaling, coupling graphs) and `jobs_rev2.txt` (new supports, probe of the selected models, cube accuracy, circuits without couplings, single detuned coupling), and `jobs_qst.txt` (real gates, T gates and trainable R_Z) |
| `agg.py` | per-model selection of the configuration with the best mean validation accuracy |
| `check_equiv.py` | checks that `qsim.py` matches the PennyLane circuit in outputs and gradients |
| `grad_equal_depth.py` | gradient variance for three coupling graphs at equal depth |
| `hw_validate.py`, `noise_sweep.py`, `ibm_setup.py` | IBM Heron inference and depolarizing-noise sweep |

## Reproducing the paper from the raw records

```bash
pip install -r requirements.txt
cd paper
python check_constructions.py    # Propositions 1 and 2: constructions, single-edge cos(gamma) law, even-degree graphs
python check_real_gates.py       # Proposition 1(a) for CNOT/CZ circuits on any graph, and the T-gate repair
python check_selection_rule.py   # Proposition 1 on random angles, n = 5 to 8 and 12
python build_suite.py            # results/sweep -> suite.json (6552 runs, 86 model/order cells)
python gen_tables.py             # Table 4 rows and Table 7 (per seed)
python stats_main.py             # p values of Table 3
python selection_sensitivity.py  # configuration-selection rules (Sec. 6.3)
python rev2_tables.py            # Table 5 rows and the numbers of Secs. 6.1, 6.3, 6.5
python hw_table.py               # Table 6
python realgate_table.py          # Table 2 (real gates, T gates, trainable R_Z)
python fig_selection.py          # Fig. 2 (cached in selection.json; delete it to recompute)
python fig_primitives.py         # Fig. 4
python fig_pra.py                # Figs. 3 and 5, numbers in fig_pra_numbers.json
```

Figures are written to `paper/figures/`.

| Paper | Records |
|---|---|
| Tables 3, 4, 7, Fig. 4 | `results/sweep/part1`, `results/sweep/part2` (the same job list run on two clusters; `build_suite.py` removes duplicates) |
| Fig. 3 | `results/pra/clifford.jsonl`, `results/pra/detune.jsonl`, `results/rev2/edge.jsonl`, and the `qha_cz` runs in `results/sweep` |
| New supports, cube accuracy, circuits without couplings (Secs. 6.1, 6.3, 6.5) | `results/rev2/fresh.jsonl`, `cube.jsonl`, `nocoup.jsonl` |
| Table 2 | `results/qst/realgate.jsonl` |
| Fig. 5 | `results/pra/scale_*.jsonl`, `results/pra/grad_equal_depth.jsonl`, `results/noise/noise_sweep.jsonl` |
| Coupling graphs (Sec. 6.7) | `results/pra/graphs.jsonl` |
| Table 5 | `results/rev2/probe_sel.jsonl` |
| Table 6 | `results/hardware/hw_per_input.json`: inputs, labels, simulated and measured expectation values with standard errors, transpiled depth and two-qubit gate count of all 100 circuits per register size; trained heads `hw_head_*.pt` |

## Running experiments

`run.py` needs a GPU for the circuits at `n = 12` and above; classical models also run on CPU.

```bash
cd src
python check_equiv.py
python run.py --cfg '{"kind":"qha"}' --name qha --k 6 --seed 0 --lr 8e-3 --epochs 100 --out res/qha.jsonl
python run.py --cfg '{"kind":"qha","L":3,"train_zz":false,"zz_fixed":1.5707963}' --name cz --n 13 --k 5 \
    --seed 0 --lr 8e-3 --epochs 100 --out res/clifford.jsonl
python run.py --cfg '{"kind":"mixer","d":8,"ht":8,"hc":8,"blocks":1}' --name mixer_s --k 4 --seed 0 \
    --lr 1.2e-2 --epochs 100 --device cpu --out res/mixers.jsonl
GPUS="0 1" PER=4 bash ../scripts/launch.sh                                        # jobs.txt
GPUS="0 1" PER=4 JOBS=../scripts/joblists/jobs_pra.txt bash ../scripts/launch.sh  # jobs_pra.txt
GPUS="0 1" PER=4 bash ../scripts/launch_blocks.sh                                 # kernelized attention blocks
python agg.py
```

The hardware scripts read an IBM Quantum token from `src/.ibm_tok`, which is not part of the repository.

## License

MIT
