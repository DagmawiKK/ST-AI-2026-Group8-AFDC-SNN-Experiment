# Analysis plan of the benchmark

Written on 25 December 2026 and last revised on 27 December 2026, before any run of the study. Nothing below changes after the first full run, except that seeds may be added as described under *Runs*.

## Design

The design is that of the first version of the paper: one frozen network per dataset, many independent searches on it.

- **Datasets.** N-MNIST, DVS128 Gesture and, last, Fashion-MNIST. Fashion-MNIST was not used while the method was developed and is run once, with the code unchanged.
- **Network.** One per dataset, trained once with a fixed recipe, a fixed number of epochs and training seed 1200 (`src/train_networks.py`); the last epoch is kept. No search ever ran on these networks before. Networks from other training seeds were used while the method was developed, and the pilot uses seed 900.
- **Replacement.** A network that starts outside the 2–35 % firing band gives no method a valid start. It is replaced by training seed 2200 (then 3200, …) before any search runs, and the seed used is reported.
- **Runs.** 30 independent searches per method on N-MNIST and 15 each on DVS128 and Fashion-MNIST, with search seeds 0, 1, 2, … A search seed sets every random choice of a method. Seeds may be added later, up to 30 per dataset. They are then added for all methods, every run is reported, and the text says that the number was raised after the first results were known.
- **Freezing.** Weights and batch normalization are fixed after training. A search changes one threshold and one leak per layer.
- **Budget.** 620 tries per search. Rejected tries and gradient updates count.
- **Limits.** Validation accuracy at most one point below the start, every layer's firing rate within 2–35 %, and the SOP budget (0.75 of the start on N-MNIST and Fashion-MNIST, 0.80 on DVS128).
- **Returned answer.** Every method returns its lowest-energy try that keeps the accuracy floor and the firing band. The start always qualifies. If that answer misses the SOP budget, this is reported.
- **Data.** Built from the official recordings by `src/data.py`, with fixed fit, validation and test splits. A search sees validation clips only; the test clips are read once per returned answer.
- **DVS128 rebuilt.** The first version of the paper used on/off frames that ended after six seconds and took validation clips from the same recordings as the training clips. Here every labelled gesture is used from start to end in 10 equal time bins of event counts. People 1, 4, 15 and 18 form the validation set (216 clips), and IBM's own test people 24 to 29 the test set (288 clips).
- **Side by side.** Several searches run at once, each in its own process. They share nothing, so this changes the waiting time and not the results. The pilot checks that.

## Methods

| Group | Methods |
|---|---|
| Proposed | AFDC (differential evolution with foresight) |
| Standard | DE, PSO, Bayesian optimization, surrogate-gradient thresholds |
| AFDC with one part taken out | thresholds only, threshold and leak not paired in crossover, static penalty instead of Deb's rules, no foresight (AFDC as first published), no evolution (random children around the best agent) |
| Standard with our foresight | PSO + foresight, from AFDC's starting agents |

The first three parts taken out are the ablations of the first version, now taken from the present AFDC. The jDE and WOA hybrids of the first version are not repeated.

Bayesian optimization learns from rejected tries: its limit model counts each one as the worst violation seen so far.

Settings of the foresight: 40 nearest tries and ridge 0.001 for the accuracy count, the last 20 children for its correction. They are the same on all datasets and in all methods that use it. AFDC with foresight selects by the accuracy floor, the firing band and energy; the SOP budget does not enter its selection and is reported as a limit held or missed.

## Measures

1. **Tries to goal (primary).** Tries until a search's best limit-keeping saving is within one point of standard PSO's final saving with the same search seed. A run that never gets there is charged 1240 tries. The energy of tries that break the accuracy floor or the firing band does not count.
2. **Saving on validation** after 100, 200 and 620 tries, and its average over the search.
3. **Energy saved and accuracy lost on unseen clips**, and the number of runs that lose more than one point there.
4. **Fitness** for comparison with other optimization papers: energy left on validation in percent of the start, counting only tries that keep the accuracy floor and the firing band. The true optimum is unknown, so the optimality gap is measured to the best answer of any run of any method.
5. Limits kept, worst accuracy loss, saving with the input layer included, and computing time. Descriptive only. Speed is claimed in tries, never in seconds.

## Tests

Paired two-sided Wilcoxon signed-rank tests over the search seeds, AFDC against every other method, on tries to goal, final validation saving, unseen saving and unseen accuracy loss. Holm correction within each group of methods and each measure. Effect size: rank-biserial correlation. Every comparison is reported, including losses.

**What the tests can show.** With one network per dataset they cover the luck of the search on that network. They do not show that a result carries over to other networks. Evidence on several networks exists only from the smaller local tests below.

## How this plan came about

1. **Returned answer and Bayesian optimization.** The first N-MNIST pilot led to two changes. Methods used to return the best try under their own ranking, which could lie below the accuracy floor. Bayesian optimization ignored rejected tries, and 603 of its 620 tries were rejected; it now learns from them, which made it stronger in most practice runs.
2. **Foresight.** The version planned on 25 December used a feasibility-driven mutation step. It was replaced by foresight after two tests with rules written down in advance, on networks outside the study. In the first, on 8 networks each of N-MNIST and SHD, foresight from clip votes alone passed on SHD and failed on N-MNIST. The present version, with both memories, was chosen on those networks. In the second, on 8 new networks each of N-MNIST and SHD and 4 of DVS128, it needed 5.2, 3.6 and 6.0 times fewer tries than PSO and 7.8, 8.8 and 7.6 times fewer than DE. Two more searches of AFDC on each DVS128 network lowered the DVS128 figures to 4.5 times against PSO and 5.7 times against DE. After the first test the pass mark was lowered from 2 to 1.5 times fewer tries, against PSO and DE only.
3. **Evolution is not shown to be the cause.** With the same foresight, random children around the best agent were as fast on N-MNIST and DVS128 and 1.2 times slower on SHD. PSO with foresight was faster on SHD, and on DVS128 its deficit did not repeat with new search seeds. Both controls are part of the study.
4. **Size.** A plan with thirty networks per dataset and SHD as a fourth dataset was dropped before any full run, because it would have taken about twice the computing time available. The arms "accuracy count only", "clip votes only" and "DE + foresight" were dropped with it.

## What would count against the method

- AFDC does not need fewer tries than standard PSO and DE, or needs fewer only by losing more accuracy on unseen clips.
- AFDC without foresight does as well as AFDC.

PSO with our foresight and random children with our foresight are expected to come close to AFDC. The claim is about foresight, not about differential evolution as its carrier. On DVS128 every method lost 5 to 6 points on unseen people in the local test although the validation floor held, and the same is expected here.

## Added after the study

Written on 27 December 2026, after the results of N-MNIST, DVS128 and Fashion-MNIST above were known and before any of the runs below, in answer to a review of the paper. The finished searches stay as they are and are not repeated. `src/study_plan.py` lists every part; everything not named here follows the rules above.

| Part | What runs | Searches per method |
|---|---|---|
| Main comparison | Four more standard methods on network 1, and all methods on SHD | as many as AFDC has there: 30 on N-MNIST, 15 on the others |
| Networks 2 and 3 | AFDC and the standard methods except surrogate-gradient thresholds, on two more networks per dataset | 10 |
| Accuracy limits | 0.5 and 2 points instead of 1: AFDC, DE, PSO, BO on network 1 of N-MNIST and Fashion-MNIST | 10 |
| Energy budgets | 0.6 and 0.9 of the start: DE, PSO, BO on network 1 of N-MNIST and Fashion-MNIST | 10 |
| No firing-rate check | AFDC on network 1 without the 2–35 % band | 10 |

- **Added methods.** CMA-ES and NSGA-II with the settings of their authors, written for this study (`src/rivals.py`). Two rules that tune one number in at most 31 tries: one common factor for all thresholds, and percentile threshold balancing (Diehl et al. 2015; Rueckauer et al. 2017), which sets every threshold to the same percentile of its layer's membrane potentials. The percentiles are measured once on 1,000 training clips without labels; this is not counted as a try. Both rules make no random choice, so one search stands for every seed. The added methods form their own group for the Holm correction, so the p-values of the first comparison do not change.
- **Networks 2 and 3.** Training seeds 1201 and 1202. DVS128 gets 16 time bins instead of 10, wider deep layers, ten output neurons per class, mirrored and shifted training clips and 200 epochs: on practice networks most errors were between clockwise and counter-clockwise circles, which bins of about 0.6 s blur. Fashion-MNIST gets mirrored and shifted images and 40 epochs. In both, firing rates outside 4–30 % cost extra during training. N-MNIST and SHD keep the recipe of network 1. The new recipes were written without a test run.
- **Target accuracy.** Networks 2 and 3 need 90 % on validation on N-MNIST, DVS128 and Fashion-MNIST. A network below the target gets no search and is reported; it is not replaced by a luckier seed. SHD has no target: new speakers are much harder there, and practice networks stayed well below 90 % on validation.
- **Left out to save time.** Surrogate-gradient thresholds are the slowest method and saved the least energy of the four standard methods on network 1 of all three datasets, so they do not run on networks 2 and 3. Other limits are tried on one event dataset and one image dataset only. Both choices were made before any of these runs.
- **Energy budgets.** The budget does not enter AFDC's search. Its searches of the main comparison, seeds 0 to 9, are therefore compared under every budget.
- **Fashion-MNIST with the input layer.** The first layer multiplies real-valued pixels, 107,584 multiply-and-adds per image. They are counted at 4.6 pJ against 0.9 pJ per SOP (45 nm; Horowitz 2014). This is an estimate, like all energies here.
- **Adding to finished results.** New searches join a finished file only if data split, network, settings, library versions and GPU are the same and one saved try of every finished method, measured again, gives exactly the saved numbers. Every row records the code that made it.
- **Two machines.** Networks 2 and 3 of DVS128 may run on another GPU type (Kaggle, T4) than the rest (RTX 3090). All searches on one network use the same GPU type, and the results file names it.
- **Order.** Standard methods run before AFDC and its variants. If AFDC changes later, only its own searches have to be repeated, and the changed version gets a new name.
- **SHD.** Speakers 6, 7 and 8 form the validation set (2,006 clips); speakers 4 and 5, who appear only in the official test file, the test set (1,840 clips). SOP budget 0.80. SHD was used while AFDC was developed, so it is not an unseen dataset for AFDC. On practice networks every method lost several points on new speakers although the validation floor held, and the same is expected here.

### DVS128 networks 2 and 3, second recipe

Written on 27 December 2026, before the two networks below were trained. The first recipe above gave 82.4 % (training seed 1201) and 84.7 % (1202) on validation, below the target of 90 %, so no search ran on them. Five recipes were then compared on one network each, training seed 950, with validation clips only: no search and no test clips.

| Change to the first recipe | Validation accuracy |
|---|---|
| Clips also played backwards | 80.6 % |
| Every clip with its own zoom (up to 20 %), turn (up to 10 degrees) and shift | 84.7 % |
| Both | 80.1 % |
| Both, wider first layers | 82.4 % |
| **Both, 400 instead of 200 epochs** | **90.7 %** |

A sixth recipe, with 400 epochs and wider first layers, finished after this choice was made: 91.7 %, two more of the 216 clips right, in 151 instead of 82 minutes of training. The choice was not changed.

- **Networks.** Networks 2 and 3 of DVS128 are trained anew with the recipe in bold and the training seeds 1211 and 1212. They, and not the networks of the comparison, count among the three networks per dataset.
- **The two networks with 400 epochs.** Added before any search on them: both networks of the comparison that passed 90 % (training seed 950) are searched as well, on Kaggle (T4), with the same methods and 10 searches each. They were seen before they were chosen, so they are reported separately, whatever the results are. Change after the results (27 December 2026): the paper lists the network with 90.7 % as network 2 of DVS128, says how it was chosen, and gives the sign test with and without it.
- **No target.** Both are searched and reported whatever accuracy they reach. This replaces the target of 90 % for DVS128 only.
- **Machine.** They run on the same server as the rest (RTX 3090).
- Everything else stays as planned: AFDC and the standard methods except surrogate-gradient thresholds, 10 searches each.

## Second run: calibration on validation and training clips

Written on 28 December 2026, after all results of the first run were known and before any search of the second run. The first run left a gap: the floor of one point held on validation, but AFDC lost more than that on unseen clips of DVS128, Fashion-MNIST and network 1 of SHD.

- **The change.** Every try is measured on all validation clips plus as many training clips, drawn once (`calibration_clips` in `src/snn_eval.py`). The floor of one point, the firing band and the energy count all of these clips. Everything else is the same: networks, methods, 620 tries, limits, search seeds, test clips. It applies to all methods alike.
- **Why.** On practice networks, answers that held the floor on validation had lost far more on the training clips, 6 to 10 points on DVS128. The trained network has nearly all training clips right, so damage shows there and cannot be hidden by lucky gains on other clips.
- **Clips per try.** Twice as many as in the first run. The number of tries is the same, the computing time is up to twice as long.
- **How the mix was chosen.** AFDC with 140 tries on practice networks outside the study. Energy saved % / points lost on people or clips that neither training nor search had seen:

| Practice networks | Validation clips only | Same number, half of them training clips | All validation clips and as many training clips |
|---|---:|---:|---:|
| DVS128 (6) | 25.9 / 3.12 | 24.4 / 3.52 | 21.7 / 1.45 |
| SHD (5) | 21.6 / 6.79 | 19.2 / 3.75 | 18.4 / 3.10 |
| N-MNIST, 1,000 validation clips (3) | 32.5 / 2.29 | 29.3 / 1.61 | 28.2 / 1.19 |

- **Expected.** Less accuracy lost than in the first run and 3 to 4 points less energy saved. The mean loss stayed above one point on the practice networks, most of all on SHD, so the same is expected here. PSO was not part of this comparison; whether AFDC keeps its lead is open.
- **Fashion-MNIST.** No local test used it. Its loss in the first run was known when the change was made, so it is no longer an unseen dataset for this change.
- **Networks.** The thirteen networks of the first run, not trained again: three per dataset and, on DVS128, training seed 950 as network 4. A network is replaced only if it starts outside the firing band, on the validation clips or on the calibration clips.
- **Results.** In `results/study2/`. The first run stays in `results/study/`, and both are reported.
- **Order.** AFDC and PSO run first on every network.
