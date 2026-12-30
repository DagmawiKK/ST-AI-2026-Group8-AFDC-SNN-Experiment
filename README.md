# Post-Training Calibration of Spiking Neural Networks via Feasibility-Constrained Evolutionary Search of Layer-Wise Thresholds and Leak

Code, trained networks and results of the paper, which is here in two layouts with the same text: [IEEE Access](docs/AFDC_Paper_IEEEAccess.pdf) ([Overleaf package](docs/AFDC_Paper_IEEEAccess_Overleaf.zip)) and [Springer Nature](docs/AFDC_Paper_Springer.pdf) ([Overleaf package](docs/AFDC_Paper_Springer_Overleaf.zip)).

Adaptive Feasibility-Driven Calibration (AFDC) tunes the firing threshold ($\vartheta_\ell$) and the membrane leak ($\beta_\ell$) of every layer of a trained spiking neural network. The weights stay frozen and no gradient is needed. AFDC looks for the setting with the fewest synaptic operations (SOPs) that loses at most one percentage point of validation accuracy and keeps the firing rate of every layer between 2% and 35%.

## Method

AFDC is a differential evolution with *foresight*. With $b$ the incumbent, every agent $z$ forms one child with **every** ordered pair $(r_1, r_2)$ of other agents, 342 in all,

$$m = z + F_t\,(b - z) + F_t\,(r_1 - r_2),$$

followed by layer-paired crossover and bound repair. Before anything is run, the result of every child is forecast from the evaluations made so far:

- **correct answers**, from two forecasts: one from the class votes of every validation example, one from the number of correct answers at the 40 nearest settings. Both are corrected by their mean error over the last 20 comparisons and weighted by how exact they were;
- **SOPs and firing rates** of every layer, as linear functions on a log scale.

Only the child with the largest *forecast saving × probability to hold the accuracy floor* is run on the network. A wrong forecast can waste an evaluation, but the returned setting always keeps the accuracy floor and the firing band on the validation split, because only measured values decide that. The method is one file, [`src/foresight.py`](src/foresight.py).

## Results

1,737 searches with at most 620 evaluations each, on eleven trained networks. Network 2 of DVS128 Gesture was searched on a Tesla T4, all others on an RTX 3090. The table gives the median number of evaluations until a search first comes within one point of PSO's final saving, and what the setting returned by AFDC does on test data. Bold: fewest evaluations.

| Dataset | Network | AFDC | DE | PSO | BO | CMA-ES | SOPs saved by AFDC (%) | Accuracy lost by AFDC (points) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| N-MNIST | 1 | **96** | >620 | 286 | 296 | 232 | 12.0 | 0.40 |
| N-MNIST | 2 | **72** | 378 | 291 | 222 | 254 | 26.4 | 0.86 |
| N-MNIST | 3 | **165** | >620 | 344 | 282 | 209 | 23.5 | 0.59 |
| SHD | 1 | **59** | >620 | 336 | 529 | 451 | 21.0 | 8.23 |
| SHD | 2 | **50** | 534 | 286 | 362 | 393 | 14.1 | 1.51 |
| SHD | 3 | **40** | 470 | 326 | 230 | 334 | 16.3 | -0.07 |
| DVS128 Gesture | 1 | **78** | 539 | 505 | 179 | 364 | 47.1 | 6.09 |
| DVS128 Gesture | 2 | **108** | >620 | 383 | 232 | 377 | 37.3 | 8.06 |
| Fashion-MNIST | 1 | **151** | >620 | 376 | 612 | 267 | 28.2 | 2.74 |
| Fashion-MNIST | 2 | **114** | >620 | 337 | >620 | 360 | 28.3 | 3.77 |
| Fashion-MNIST | 3 | **144** | >620 | 402 | >620 | 456 | 25.3 | 2.97 |

- AFDC has the lowest median on all eleven networks, significantly lower than all four rivals on seven of them.
- The accuracy floor of one point holds on validation data. On test data the mean loss is above one point on seven of the eleven networks for AFDC and on six for each of the four rivals; AFDC loses 0.8 to 1.1 points more than they do on average. A calibrated network should be checked on separate data before use.
- Savings are internal SOPs. With the input layer counted, AFDC saves 1 to 3% on N-MNIST, 8 to 12% on SHD, 35 and 42% on DVS128 Gesture and 19 to 23% on Fashion-MNIST.

All methods, ablations and tests are in [`results/study/report.md`](results/study/report.md), figures in [`figures/study/`](figures/study/).

![Saving against the number of evaluations](figures/study/saving_by_tries.png)

## Reducing the accuracy loss

Measuring every setting on all validation examples and as many training examples cuts the mean loss on test data in half (Section 5.6 of the paper, V-F in the IEEE layout). This second run was made after the results above were known. It has 1,764 searches on twelve networks: the ten networks above other than network 2 of DVS128 Gesture, and two further networks of DVS128 Gesture (training seeds 1211 and 1212). Means over the twelve networks, searches 0 to 9, on test data:

| Method | SOPs saved (%), validation only | Accuracy lost (points) | SOPs saved (%), with training examples | Accuracy lost (points) |
|---|---:|---:|---:|---:|
| AFDC | 25.0 | 3.30 | 22.0 | 1.54 |
| DE | 20.9 | 2.11 | 18.4 | 0.98 |
| PSO | 22.8 | 2.40 | 20.2 | 1.21 |
| BO | 22.7 | 2.34 | 19.8 | 1.05 |
| CMA-ES | 23.0 | 2.51 | 19.9 | 1.23 |

AFDC has the lowest median number of evaluations on all twelve networks in this run as well. All results are in [`results/with_training_examples/`](results/with_training_examples/), with a [report](results/with_training_examples/report.md) of their own.

The code of this run is commit [`c3336a8`](../../tree/c3336a8eda88a62f7e7d1d4218a47076c0352e18) in the history of this repository. To repeat the run, check it out next to this folder, give it the trained networks and start it:

```bash
git worktree add ../second-run c3336a8
cp results/with_training_examples/networks/*.pt ../second-run/results/study/networks/
rm ../second-run/results/study/*_results.json
cd ../second-run && bash run_server.sh
```

## Repository

| Path | Content |
|---|---|
| `src/foresight.py` | AFDC, and the same foresight inside PSO and Gaussian mutation |
| `src/afdc_optimizer.py` | Shared search code, DE, PSO, Bayesian optimization, and AFDC without foresight |
| `src/feasibility_step.py` | Least-squares fit used by the forecasts |
| `src/rivals.py` | CMA-ES, NSGA-II, one factor for all thresholds, threshold balancing |
| `src/snn_eval.py`, `src/torch_conv.py`, `src/lif.py` | Network models, firing-rate screen, spike and SOP counters |
| `src/data.py` | Fixed fit, validation and test splits from the official files |
| `src/train_networks.py` | Training of the frozen networks |
| `src/train_dvs128_network2.py` | Training of network 2 of DVS128 Gesture, which has a recipe of its own |
| `src/study_plan.py` | Datasets, methods, networks, limits and numbers of searches |
| `src/run_benchmark.py` | Runs the searches side by side and records settings, data, network and code of each |
| `src/study_report.py`, `src/statsutil.py` | Tables, paired tests and figures |
| `results/study/*_results.json` | Every search: settings found, accuracy, SOPs, saving after every evaluation |
| `results/study/networks/` | The trained networks; the number is the training seed |
| `results/with_training_examples/` | The second run in the same format. Here `dvs128_net2` and `dvs128_net3` are the networks with training seeds 1211 and 1212; `validation_only/` holds their searches on validation examples only, `networks/` the two networks |
| `docs/` | The paper in both layouts, Overleaf packages with the LaTeX sources, and the early drafts of Sections 3 and 4 |
| `src/make_tables.py` | Writes every results table and figure of the paper from `results/` to `output/` |
| `tests/` | Unit tests |

The results files are named `<dataset>_<part>_results.json`: no part for the main comparison on network 1, `net2` and `net3` for the other networks, `floor0.5` and `floor2` for other accuracy floors, `budget0.6` and `budget0.9` for other SOP budgets, `noband` for AFDC without the firing-rate band. The logs of the single evaluations (96 MB) are available upon request; every search holds the checksum of its log.

## Reproduce

Use the saved results in `results/study/` to regenerate the tables and figures without retraining or repeating the searches (Python 3.10 or newer). The last command runs the unit tests.

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 src/study_report.py       # prints the report to stdout and saves figures in figures/study/
python3 src/make_tables.py        # tables and figures of the paper
python3 -m unittest discover -s tests
```

To compile the paper, upload an Overleaf package from `docs/` to Overleaf; the template files are inside.

**DVS128 Gesture, network 2:** We trained the [published checkpoint](results/study/networks/dvs128_950.pt) separately with [`src/train_dvs128_network2.py`](src/train_dvs128_network2.py) using seed 950 and 400 epochs. The standard runner starts with seed 1201 and uses a 200-epoch schedule. It does not automatically select this checkpoint. To reproduce the paper's tables, use the [saved search results](results/study/dvs128_net2_results.json).

To run the default benchmark from the official data, choose one command below. Before starting a fresh study, move `results/study/` to a safe location. Resuming completed searches requires their evaluation logs, which are not included in the repository.

```bash
bash run_server.sh pilot                    # skips Fashion-MNIST training and searches
nohup bash run_server.sh > run.log 2>&1 &   # download, build, train, search, report
bash run_server.sh dvs128                   # one dataset only
```

It needs `curl`, about 25 GB of disk space and, for DVS128 Gesture and Fashion-MNIST, an NVIDIA GPU. It can be stopped at any time; the same command continues where it stopped. Other options are explained at the top of the script.

| Dataset | Official files | Fit / validation / test | Input |
|---|---|---|---|
| [N-MNIST](https://data.mendeley.com/datasets/468j46mzdv/1) | `Train.zip`, `Test.zip` | 54,001 / 5,999 / 10,000 | 10 frames of 30 ms, 17 x 17 x 2 |
| [SHD](https://zenkelab.org/datasets/) | `shd_train.h5`, `shd_test.h5` | 6,150 / 2,006 / 1,840, different speakers | 16 equal bins, 140 channels |
| [DVS128 Gesture](http://research.ibm.com/dvsgesture/) | `DvsGesture.tar.gz` | 960 / 216 / 288, different people | 10 equal bins (16 for network 2), 64 x 64 x 2 |
| Fashion-MNIST | `FashionMNIST/raw/` | 54,000 / 1,000 / 10,000 | 28 x 28 pixels |
