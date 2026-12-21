# AFDC: Adaptive Feasibility-Driven Calibration of Spiking Neural Network Thresholds and Leak

Adaptive Feasibility-Driven Calibration (AFDC) is a derivative-free, post-training calibration engine that jointly tunes each spiking layer's firing threshold ($\vartheta_\ell$) and membrane retention factor ($\beta_\ell$) while keeping all trained synaptic weights frozen. AFDC minimizes internal synaptic operations (SOPs) under three explicit constraints: a fixed one-percentage-point validation accuracy drop floor, an exponentially decaying tolerance on SOP budget excess, and a pre-scoring layer-wise firing-rate homeostasis screen in $[0.02, 0.35]$.

- **Full Paper (Springer Nature):** [`docs/AFDC_Full_Paper_SpringerNature.pdf`](docs/AFDC_Full_Paper_SpringerNature.pdf)
- **Editable Overleaf Bundle:** [`docs/AFDC_Full_Paper_SpringerNature_Overleaf.zip`](docs/AFDC_Full_Paper_SpringerNature_Overleaf.zip)

## Summary of Main Results

All stochastic methods share one frozen checkpoint, fixed stratified splits, and an identical 620-slot forward-simulation budget per seed (30 seeds on N-MNIST; 15 seeds on Fashion-MNIST and DVS128 Gesture). **Both** counts the same seeds meeting all three validation constraints and the separate one-percentage-point held-out test accuracy floor.

| Dataset | Seeds | Checkpoint Test Acc. (%) | AFDC Test Acc. (%) | Internal Test SOP Saving (%) | Val Feasible | Test Floor | Both |
|---|---:|---:|---:|---:|---:|---:|---:|
| N-MNIST | 30 | 95.03 | 94.35 ± 0.15 | 27.57 ± 1.54 | 28/30 | 28/30 | 28/30 |
| Fashion-MNIST | 15 | 88.31 | 85.92 ± 0.33 | 25.29 ± 1.81 | 8/15 | 0/15 | 0/15 |
| DVS128 Gesture | 15 | 77.65 | 76.34 ± 1.86 | 17.80 ± 2.65 | 4/15 | 6/15 | 1/15 |

- **Joint $(\vartheta, \beta)$ vs. threshold-only search:** Allowing membrane retention to vary reduced mean validation SOPs relative to threshold-only calibration by **3.35%** on N-MNIST (28/30 wins, Holm $p < 0.0001$) and **5.73%** on DVS128 Gesture (14/15 wins, Holm $p = 0.0033$); on static Fashion-MNIST the 1.01% difference was not statistically significant ($p = 0.4441$).
- **Baseline comparison:** Under the shared 620-slot budget, AFDC did not show a statistically significant validation SOP advantage over standard DE or PSO on any dataset, and constrained BO achieved lower validation SOPs on N-MNIST (while returning zero feasible solutions on DVS128 Gesture).
- **Scope of savings:** Energy proxies assume $0.9\text{ pJ/SOP}$ at 45 nm CMOS and are analytical counts, not measured hardware energy or latency. Including N-MNIST's fixed input projection (53,834.86 SOPs/example) reduces the 27.57% internal saving to 2.43% of total counted SOPs.

## Repository Layout

- `src/afdc_optimizer.py` — From-scratch NumPy AFDC engine, Deb feasibility rules, and derivative-free baselines (Standard DE, PSO, Constrained BO, and ablations)
- `src/snn_eval.py` — Frozen forward SNN models, exact pre-scoring batch-wise firing-rate screen, and SOP counters
- `src/run_benchmark.py` — Resumable benchmark runner with dataset/checkpoint/code protocol hashing and surrogate-gradient threshold comparator
- `src/benchmark_report.py` — Paired Wilcoxon signed-rank tests, Holm–Bonferroni corrections, and summary tables
- `src/plot_results.py` — Publication vector figure generator (`figures/pareto_fronts.pdf`, `figures/ablation_comparison.pdf`, `figures/convergence.pdf`)
- `src/statsutil.py` — Exact Wilcoxon signed-rank and Holm step-down statistical utilities
- `tests/` — Unit tests for the optimizer, firing-rate screen, statistical reporter, and resumable runner
- `notebooks/` — Kaggle/GPU benchmark notebooks (`benchmark_dvs128.ipynb`, `benchmark_fmnist_and_nmnist.ipynb`)

## Quick Verification & Analysis

Run from the repository root (Python 3.12; install a CUDA-compatible PyTorch/torchvision build on GPU machines):

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 -m unittest discover -s tests -v
python3 src/benchmark_report.py --results-dir results/benchmark
python3 src/plot_results.py --results-dir results/benchmark --fig-dir figures
```

## Re-Running the Full Benchmark Suite

### 1. Prepare Datasets & Checkpoints

- **N-MNIST:** 54,001 fit / 5,999 validation / 10,000 test (`10 x 30 ms`, `17 x 17 x 2` binary occupancy).
- **Fashion-MNIST:** 54,000 fit / 1,000 validation (100 per class) / 10,000 test. Place weights at `models/fashion_snn.pt` (or pass `--train-fashion` once during verification to train and save the frozen 8-epoch checkpoint).
- **DVS128 Gesture:** 967 fit / 110 validation / 264 test (`10 x 600 ms`, `64 x 64 x 2` binary occupancy), using `models/conv_dvs.pt`.

For preprocessed event datasets, supply all six arrays (`train_frames.npy`, `train_labels.npy`, `train_idx.npy`, `val_idx.npy`, `test_frames.npy`, `test_labels.npy`) prefixed by `nmnist_` or `dvs_`.

### 2. Verify and Run

```bash
python3 src/run_benchmark.py nmnist --verify
python3 src/run_benchmark.py fmnist --verify   # add --train-fashion on first setup if checkpoint is missing
python3 src/run_benchmark.py dvs128 --verify

python3 src/run_benchmark.py nmnist
python3 src/run_benchmark.py fmnist
python3 src/run_benchmark.py dvs128
```

Verification checks cached vs. uncached validation counts (expect 5,691/5,999 on N-MNIST, 888/1,000 on Fashion-MNIST, and 98/110 on DVS128 Gesture). Runs are checkpointed after each method/seed pair and guarded by a protocol hash (`5fbb807129cb` on N-MNIST, `b49e4e269e0b` on Fashion-MNIST, `d40fd8787dd0` on DVS128 Gesture).

For Kaggle GPU execution, attach the unpacked repository and six-file event datasets and run [`notebooks/benchmark_fmnist_and_nmnist.ipynb`](notebooks/benchmark_fmnist_and_nmnist.ipynb) or [`notebooks/benchmark_dvs128.ipynb`](notebooks/benchmark_dvs128.ipynb).
