# Post-Training Calibration of Spiking Neural Networks via Feasibility-Constrained Evolutionary Search of Layer-Wise Thresholds and Leak

Adaptive Feasibility-Driven Calibration (AFDC) tunes the firing threshold ($\vartheta_\ell$) and the membrane leak ($\beta_\ell$) of every layer of a trained spiking neural network. The weights stay frozen and no gradient is needed. AFDC looks for the setting with the fewest synaptic operations (SOPs) that loses at most one percentage point of validation accuracy and keeps the firing rate of every layer between 2% and 35%. It is a differential evolution with *foresight*: 342 possible children per agent are forecast from the earlier evaluations, and only the most promising one is run on the network.

- **Full Paper (IEEE):** [`docs/AFDC_Paper_IEEE.pdf`](docs/AFDC_Paper_IEEE.pdf), [Overleaf bundle](docs/AFDC_Paper_IEEE_Overleaf.zip)
- **Full Paper (Springer Nature), same text:** [`docs/AFDC_Paper_Springer.pdf`](docs/AFDC_Paper_Springer.pdf), [Overleaf bundle](docs/AFDC_Paper_Springer_Overleaf.zip)

## Foresight

AFDC is a differential evolution. With $b$ the best agent, every agent $z$ forms one child with **every** pair $(a, c)$ of other agents,

$$m = z + F_t\,(b - z) + F_t\,(a - c),$$

followed by layer-paired crossover. Before any child is tried, its result is forecast from what the earlier tries measured:

- **right answers**, from two memories: the class votes of all tries, clip by clip, and the accuracy counts of the 40 nearest tries. Each memory is corrected by its mean miss on the last 20 children and trusted as much as it was exact on them;
- **energy and firing rates** of every layer, as straight lines on a log scale.

Only the child with the largest *forecast energy saving × chance to hold the accuracy floor* gets a real try. Foresight needs no gradient, no weight change and no extra network run. It is one file, [`src/foresight.py`](src/foresight.py).

Selection uses the accuracy floor and the firing band. Energy is what AFDC minimizes; whether the SOP budget is met is reported for every answer.

## Benchmark

Many independent searches on frozen networks, 620 tries each. The main comparison has 15 methods on one network per dataset, with 30 searches per method on N-MNIST and 15 on SHD, DVS128 Gesture and Fashion-MNIST. Every try is measured on all validation clips and as many training clips. Smaller parts with 10 searches per method add two more networks per dataset (three on DVS128 Gesture), other accuracy limits (0.5 and 2 points) and energy budgets (0.6 and 0.9) on N-MNIST and Fashion-MNIST, and AFDC without the firing-rate check. All parts are listed in [`src/study_plan.py`](src/study_plan.py); methods, measures and tests are fixed in [`docs/analysis_plan.md`](docs/analysis_plan.md).

### On a server

One script downloads the official files with `curl`, checks them, builds the data, trains the networks that are missing, runs every method and makes the tables:

```bash
bash run_server.sh pilot                    # first: a short test of everything
bash run_server.sh train                    # only train the networks and show their accuracy
nohup bash run_server.sh > run.log 2>&1 &   # the study; follow it with: tail -f run.log
bash run_server.sh dvs128                   # only some datasets
SEEDS=30 bash run_server.sh dvs128          # add searches later; finished ones are kept
bash run_server.sh rivals                   # everything except AFDC and its variants, which can follow later
```

Searches do not depend on each other, so several run at once, each in its own process with one processor core: up to 8 on N-MNIST and SHD, 3 on DVS128 and 4 on Fashion-MNIST, fewer if the processor or the GPU memory does not allow it. `WORKERS=2` sets the number by hand. The results do not depend on it.

Finished searches are never repeated. Methods, networks and limits that were added to the plan later join the results in `results/study2/`, after a check that the code still gives exactly the saved numbers. Networks 2 and 3 of N-MNIST and Fashion-MNIST are only searched if they reach 90 % on validation. SHD needs `h5py`.

The pilot runs the unit tests, downloads and builds all data, and takes N-MNIST, SHD and DVS128 through training, all methods, tables and figures with two short searches per method. It repeats five searches alone to check that they give the same result as side by side, shows how much running side by side gains, and estimates how long each part of the study will take. Its networks are not part of the study. Fashion-MNIST is only downloaded, because it stays unseen until the study.

Several machines can share the work, because every network has its own result files. `NETWORKS="2 3" bash run_server.sh dvs128` runs only these networks. A network stays on the GPU type it started on.

[`notebooks/benchmark.ipynb`](notebooks/benchmark.ipynb) is the comparison of training recipes for DVS128 on Kaggle, with the code of that time.

To use a Python that already has PyTorch, put `PYTHON=python3` before `bash`. The study needs the same one from start to end.

It needs Python 3.10 or newer, `curl`, about 25 GB of free disk space and, for DVS128 and Fashion-MNIST, an NVIDIA GPU. It can be stopped at any time with `pkill -f run_server.sh; pkill -f run_benchmark.py`: the same command resumes downloads and keeps the trained networks and finished searches. Results of different data, networks, settings, library versions or GPU types are never mixed, and every result records the code that made it.

### Step by step

```bash
python3 src/data.py nmnist --raw FOLDER        # build the data once from the official files
python3 src/run_benchmark.py nmnist --train    # train and check the networks; no search
python3 src/run_benchmark.py nmnist --seeds 1  # one search per method
python3 src/run_benchmark.py nmnist            # all planned searches; continues where it stopped
python3 src/study_report.py                    # tables, tests and figures
```

Every split is built from the official recordings:

| Dataset | Official files | Fit / validation / test | Input |
|---|---|---|---|
| [N-MNIST](https://data.mendeley.com/datasets/468j46mzdv/1) | `Train.zip`, `Test.zip` | 54,001 / 5,999 / 10,000 | 10 x 30 ms, 17 x 17 x 2, on/off |
| [DVS128 Gesture](http://research.ibm.com/dvsgesture/) | `DvsGesture/` folder | 960 / 216 / 288, different people | 10 equal bins (16 for networks 2 to 4), 64 x 64 x 2, log counts |
| [SHD](https://zenkelab.org/datasets/) | `shd_train.h5`, `shd_test.h5` | 6,150 / 2,006 / 1,840, different speakers | 16 equal bins, 140 channels, log counts |
| Fashion-MNIST | `FashionMNIST/raw/` | 54,000 / 1,000 / 10,000 | 28 x 28 pixels |

### What is saved

The first run measured every try on validation clips only. Its results are in `results/study/`, with the figures in `figures/study/`, and are the ones shown below. `run_server.sh` starts the second run, with the same networks, and writes to `results/study2/` and `figures/study2/`. The files have the same names in both.

| Where | What |
|---|---|
| `results/study/<dataset>_results.json` | Every run of the main comparison: settings found, accuracy, energy, saving after every try; code fingerprint, library versions and GPU |
| `results/study/<dataset>_<part>_results.json` | The same for the smaller parts: `net2`, `net3`, `net4` (DVS128 Gesture), `floor0.5`, `floor2`, `budget0.6`, `budget0.9`, `noband` |
| `results/study/traces/` | Log of every single try of every run. Not in this repository (96 MB); every row of the results files holds the checksum of its log |
| `results/study/networks/` | The trained networks. Keep them: retraining on another GPU can give slightly different ones |
| `results/study/report.md` | Tables: fitness, gap to the best known answer, Wilcoxon tests, ablation |
| `figures/study/` | Convergence curves, boxplots and two more figures as SVG, PDF and PNG |

## Results of the First Run

1,737 searches on eleven trained networks. Network 2 of DVS128 Gesture was searched on Kaggle (Tesla T4), all others on one RTX 3090. Tables with every method, ablation and test are in [`results/study/report.md`](results/study/report.md), figures in [`figures/study/`](figures/study/).

Median tries until a search first comes within one point of PSO's final saving (at most 620 tries), and what AFDC's final answer does on unseen clips:

| Dataset | Network | AFDC | DE | PSO | BO | CMA-ES | AFDC: energy saved % | AFDC: accuracy lost (points) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| N-MNIST | 1 | **96** | over 620 | 286 | 296 | 232 | 12.0 | 0.40 |
| N-MNIST | 2 | **72** | 378 | 291 | 222 | 254 | 26.4 | 0.86 |
| N-MNIST | 3 | **165** | over 620 | 344 | 282 | 209 | 23.5 | 0.59 |
| SHD | 1 | **59** | over 620 | 336 | 529 | 451 | 21.0 | 8.23 |
| SHD | 2 | **50** | 534 | 286 | 362 | 393 | 14.1 | 1.51 |
| SHD | 3 | **40** | 470 | 326 | 230 | 334 | 16.3 | -0.07 |
| DVS128 Gesture | 1 | **78** | 539 | 505 | 179 | 364 | 47.1 | 6.09 |
| DVS128 Gesture | 2 | **108** | over 620 | 383 | 232 | 377 | 37.3 | 8.06 |
| Fashion-MNIST | 1 | **151** | over 620 | 376 | 612 | 267 | 28.2 | 2.74 |
| Fashion-MNIST | 2 | **114** | over 620 | 337 | over 620 | 360 | 28.3 | 3.77 |
| Fashion-MNIST | 3 | **144** | over 620 | 402 | over 620 | 456 | 25.3 | 2.97 |

- AFDC has the lowest median on all eleven networks, significantly lower than all four rivals on seven of them.
- The accuracy floor of one point holds on validation. On unseen clips the mean loss is above one point on seven of the eleven networks for AFDC and on six for each of the four rivals; AFDC loses 0.8 to 1.1 points more than they do on average.
- Energy is an estimate from internal synaptic operations, without the input layer. With it, AFDC saves 1 to 3 % on N-MNIST, 8 to 12 % on SHD, 35 and 42 % on DVS128 Gesture and 19 to 23 % on Fashion-MNIST.
- Network 2 of DVS128 Gesture has training seed 950. Its results are in `results/study/dvs128_950_results.json`, because the name `dvs128_net2` belongs to the planned network with seed 1211, which has the same recipe ([`docs/analysis_plan.md`](docs/analysis_plan.md)).

To repeat the second run from the start, move `results/study2/` to another place first and keep its `networks/` folder.

## Archived Results of the First Version

These results are from the first version of the paper, with its own trained networks and AFDC without foresight (`no_foresight` in the new benchmark). Their DVS128 data had on/off frames that ended after six seconds and validation clips from the same recordings as the training clips, so they are not comparable with the benchmark above.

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

- `run_server.sh` — Download, build, train, run and report with one command
- `src/foresight.py` — AFDC with foresight, and the same foresight inside PSO and random search
- `src/afdc_optimizer.py` — First version of AFDC, Deb feasibility rules, and derivative-free baselines (Standard DE, PSO, Constrained BO)
- `src/feasibility_step.py` — Local least-squares fit used by foresight, and an earlier mutation step that is no longer part of the benchmark
- `src/snn_eval.py` — SNN models, fixed data splits, exact pre-scoring batch-wise firing-rate screen, and SOP counters
- `src/train_networks.py` — The networks of each dataset, trained with fixed recipes
- `src/study_plan.py` — What the study consists of: datasets, methods, networks, limits, numbers of searches
- `src/rivals.py` — CMA-ES, NSGA-II, one factor for all thresholds, and threshold balancing
- `src/run_benchmark.py` — Resumable benchmark runner: searches side by side, data/code protocol hashing and surrogate-gradient threshold comparator
- `src/study_report.py` — Tables, paired tests and figures of the benchmark
- `src/benchmark_report.py`, `src/plot_results.py` — Tables and figures of the archived results
- `src/statsutil.py` — Exact Wilcoxon signed-rank and Holm step-down statistical utilities
- `tests/` — Unit tests for the optimizer, firing-rate screen, statistical reporter, and resumable runner
- `notebooks/benchmark.ipynb` — Networks 2 and 3 of DVS128 on Kaggle, while the server does the rest

## Tests and Archived Tables

Run from the repository root (Python 3.12; install a CUDA-compatible PyTorch/torchvision build on GPU machines):

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 -m unittest discover -s tests -v
python3 src/benchmark_report.py --results-dir results/benchmark
python3 src/plot_results.py --results-dir results/benchmark --fig-dir figures
```
