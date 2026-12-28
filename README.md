# Post-Training Calibration of Spiking Neural Networks via Feasibility-Constrained Evolutionary Search of Layer-Wise Thresholds and Leak

Code, trained networks and results of the paper, which is here in two layouts with the same text: [IEEE](docs/AFDC_Paper_IEEE.pdf) ([Overleaf package](docs/AFDC_Paper_IEEE_Overleaf.zip)) and [Springer Nature](docs/AFDC_Paper_Springer.pdf) ([Overleaf package](docs/AFDC_Paper_Springer_Overleaf.zip)).

Adaptive Feasibility-Driven Calibration (AFDC) tunes the firing threshold ($\vartheta_\ell$) and the membrane leak ($\beta_\ell$) of every layer of a trained spiking neural network. The weights stay frozen and no gradient is needed. AFDC looks for the setting with the fewest synaptic operations (SOPs) that loses at most one percentage point of accuracy on the calibration data and keeps the firing rate of every layer between 2% and 35%.

## Method

AFDC is a differential evolution with *foresight*. With $b$ the incumbent, every agent $z$ forms one child with **every** ordered pair $(r_1, r_2)$ of other agents, 342 in all,

$$m = z + F_t\,(b - z) + F_t\,(r_1 - r_2),$$

followed by layer-paired crossover and bound repair. Before anything is run, the result of every child is forecast from the evaluations made so far:

- **correct answers**, from two forecasts: one from the class votes of every calibration example, one from the number of correct answers at the 40 nearest settings. Both are corrected by their mean error over the last 20 comparisons and weighted by how exact they were;
- **SOPs and firing rates** of every layer, as linear functions on a log scale.

Only the child with the largest *forecast saving × probability to hold the accuracy floor* is run on the network. A wrong forecast can waste an evaluation, but the returned setting always keeps the accuracy floor and the firing band on the calibration data, because only measured values decide that. The method is one file, [`src/foresight.py`](src/foresight.py).

## Benchmark

| | |
|---|---|
| Datasets | N-MNIST, SHD, DVS128 Gesture, Fashion-MNIST |
| Networks | three trained networks per dataset, in `results/study/networks/` |
| Methods | AFDC; DE, PSO, Bayesian optimization, surrogate-gradient thresholds, CMA-ES, NSGA-II, one factor for all thresholds, threshold balancing; five versions of AFDC with one part taken out; PSO with foresight |
| Searches | ten per method on every network, 30 per method and dataset, with at most 620 evaluations each |
| Calibration data | every evaluation uses all validation examples and as many training examples, drawn once; test data are read only for the returned settings |
| Other limits | accuracy floors of 0.5 and 2 points and SOP budgets of 0.6 and 0.9 on N-MNIST and Fashion-MNIST; AFDC without the firing-rate band on every dataset |

`bash run_server.sh` runs all of it and writes the report with every table and test to `results/study/report.md`, figures to `figures/study/`, and the tables and figures of the paper to `output/`.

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
| `src/study_plan.py` | Datasets, methods, networks, limits and numbers of searches |
| `src/run_benchmark.py` | Runs the searches side by side and records settings, data, network and code of each |
| `src/study_report.py`, `src/statsutil.py` | Tables, paired tests and figures |
| `results/study/*_results.json` | Every search: settings found, accuracy, SOPs, saving after every evaluation |
| `results/study/networks/` | The trained networks; the number is the training seed |
| `docs/` | The paper in both layouts, Overleaf packages with the LaTeX sources, and the early drafts of Sections 3 and 4 |
| `src/make_tables.py` | Writes every results table and figure of the paper from `results/study/` to `output/` |
| `tests/` | Unit tests |

The results files are named `<dataset>_<part>_results.json`: no part for network 1, `net2` and `net3` for the other networks, `floor0.5` and `floor2` for other accuracy floors, `budget0.6` and `budget0.9` for other SOP budgets, `noband` for AFDC without the firing-rate band. The logs of the single evaluations (96 MB) are available upon request; every search holds the checksum of its log.

## Reproduce

One command downloads the official data, builds the splits, loads the trained networks, runs every method on every network and writes all tables and figures:

```bash
nohup bash run_server.sh > run.log 2>&1 &   # follow it with: tail -f run.log
```

It makes its own Python environment in `.venv` (Python 3.10 or newer). Parts of it:

```bash
bash run_server.sh pilot                    # short test of the whole chain on other networks
bash run_server.sh calibration              # AFDC and PSO only, on every network
bash run_server.sh dvs128                   # one dataset only
NETWORKS="2 3" bash run_server.sh dvs128    # some networks only
.venv/bin/python src/study_report.py        # tables of everything finished so far
.venv/bin/python -m unittest discover -s tests
```

The networks are not trained again. To train them as well, remove `results/study/networks/*.pt` first; another GPU can give slightly different ones.

To compile the paper, upload an Overleaf package from `docs/` to Overleaf; the template files are inside.

It needs `curl`, about 25 GB of disk space and, for DVS128 Gesture and Fashion-MNIST, an NVIDIA GPU. It can be stopped at any time; the same command continues where it stopped. Other options are explained at the top of the script.

| Dataset | Official files | Fit / validation / test | Input |
|---|---|---|---|
| [N-MNIST](https://data.mendeley.com/datasets/468j46mzdv/1) | `Train.zip`, `Test.zip` | 54,001 / 5,999 / 10,000 | 10 frames of 30 ms, 17 x 17 x 2 |
| [SHD](https://zenkelab.org/datasets/) | `shd_train.h5`, `shd_test.h5` | 6,150 / 2,006 / 1,840, different speakers | 16 equal bins, 140 channels |
| [DVS128 Gesture](http://research.ibm.com/dvsgesture/) | `DvsGesture.tar.gz` | 960 / 216 / 288, different people | 10 equal bins (16 for networks 2 and 3), 64 x 64 x 2 |
| Fashion-MNIST | `FashionMNIST/raw/` | 54,000 / 1,000 / 10,000 | 28 x 28 pixels |
