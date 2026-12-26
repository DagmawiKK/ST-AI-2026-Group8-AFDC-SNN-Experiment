# Analysis plan of the thirty-network benchmark

Written on 25 December 2026 and revised on 27 December 2026, before any full run. Nothing below changes after the first full run.

## Design

- **Networks.** Thirty per dataset, so every method has 30 independent runs. Seed *s* trains one network with a fixed recipe and a fixed number of epochs (`src/train_networks.py`); the last epoch is kept. Training seeds are 1200 to 1229. Seeds below 1000, 1000 and 1090 to 1121 were used while the method was developed and are not part of the study; the pilot uses 900 and 901.
- **Replacement.** A network that starts outside the 2–35 % firing band gives no method a valid start. It is replaced by the training seed 1000 higher (2200 + *s*, 3200 + *s*, …) before any search runs, and the training seed used is reported. No network is left out for any other reason.
- **Freezing.** Weights and batch normalization are fixed after training. A search changes one threshold and one leak per layer.
- **Budget.** 620 tries per method and network. Rejected tries and gradient updates count.
- **Limits.** Validation accuracy at most one point below the start, every layer's firing rate within 2–35 %, and the SOP budget (0.75 of the start on N-MNIST and Fashion-MNIST, 0.80 on SHD and DVS128).
- **Returned answer.** Every method returns its lowest-energy try that keeps the accuracy floor and the firing band. The start always qualifies. If that answer misses the SOP budget, this is reported.
- **Data.** Built from the official recordings by `src/data.py`, with fixed fit, validation and test splits. A search sees validation clips only; the test clips are read once per returned answer. On SHD and DVS128 the fit, validation and test clips come from different people.
- **DVS128 rebuilt.** The first version of the paper used on/off frames that ended after six seconds and took validation clips from the same recordings as the training clips. Here every labelled gesture is used from start to end in 10 equal time bins of event counts. People 1, 4, 15 and 18 form the validation set (216 clips), and IBM's own test people 24 to 29 the test set (288 clips). This was decided before any DVS128 search of the study.
- **Order.** N-MNIST, SHD and DVS128, then Fashion-MNIST. Fashion-MNIST was not used while the method was developed and is run once, with the code unchanged.

## Methods

| Group | Methods |
|---|---|
| Proposed | AFDC (differential evolution with foresight) |
| Standard | DE, PSO, Bayesian optimization, surrogate-gradient thresholds |
| Standard with our foresight | DE + foresight, PSO + foresight, both from AFDC's starting agents |
| AFDC with one part taken out | no foresight (first version of AFDC), no evolution (random children around the best agent), accuracy count only, clip votes only, thresholds only |

Bayesian optimization learns from rejected tries: its limit model counts each one as the worst violation seen so far.

Settings of the foresight: 40 nearest tries and ridge 0.001 for the accuracy count, the last 20 children for its correction. They are the same on all datasets and in all methods that use it. AFDC with foresight selects by the accuracy floor, the firing band and energy; the SOP budget does not enter its selection and is reported as a limit held or missed.

## Measures

1. **Tries to goal (primary).** Tries until a method's best limit-keeping saving is within one point of standard PSO's final saving on the same network. A run that never gets there is charged 1240 tries. The energy of tries that break the accuracy floor or the firing band does not count.
2. **Saving on validation** after 100, 200 and 620 tries, and its average over the search.
3. **Energy saved and accuracy lost on unseen clips**, and the number of runs that lose more than one point there.
4. **Fitness** for comparison with other optimization papers: energy left on validation in percent of the start, counting only tries that keep the accuracy floor and the firing band. The true optimum is unknown, so the optimality gap is measured to the best answer any method found on the same network.
5. Limits kept, worst accuracy loss, saving with the input layer included, and computing time. Descriptive only. Speed is claimed in tries, never in seconds.

## Tests

Paired two-sided Wilcoxon signed-rank tests over the thirty networks, AFDC against every other method, on tries to goal, final validation saving, unseen saving and unseen accuracy loss. Holm correction within each group of methods and each measure. Effect size: rank-biserial correlation. Every comparison is reported, including losses.

## Changes after the first pilot

The first N-MNIST pilot (one network, all methods) led to two changes, made before any full run. Its results are not used.

1. **Returned answer.** Methods used to return the best try under their own ranking, which could lie below the accuracy floor. This happened when the SOP budget was out of reach, and to DE also when it was not.
2. **Bayesian optimization.** It ignored rejected tries, and 603 of its 620 tries were rejected. It now learns from them, which made it stronger in most practice runs.

## Change of the method after local tests

The version planned on 25 December used a feasibility-driven mutation step. It was replaced by foresight before any full run, for these reasons and with these limits:

1. **Evidence.** Two tests with rules written down in advance, on networks outside the study. In the first, on 8 networks each of N-MNIST and SHD, foresight from clip votes alone passed on SHD and failed on N-MNIST. The present version, with both memories, was chosen on those networks. In the second, on 8 new networks each of N-MNIST and SHD and 4 of DVS128, it needed 5.2, 3.6 and 6.0 times fewer tries than PSO and 7.8, 8.8 and 7.6 times fewer than DE. Two more searches of AFDC on each DVS128 network lowered the DVS128 figures to 4.5 times against PSO and 5.7 times against DE. After the first test the pass mark was lowered from 2 to 1.5 times fewer tries, against PSO and DE only.
2. **Not explained by evolution alone.** With the same foresight, random children around the best agent were as fast on N-MNIST and DVS128 and 1.2 times slower on SHD. PSO with foresight was faster on SHD, and on DVS128 its deficit did not repeat with new search seeds. These controls are part of the study.
3. **Larger and unseen.** The study was planned with ten networks from training seed 1000. That seed was used in pilots of the replaced version, and the course assignment behind this paper asks for thirty independent runs. It now has thirty networks from training seed 1200, on which no search ever ran.

## What would count against the method

- AFDC does not need fewer tries than standard PSO and DE, or needs fewer only by losing more accuracy on unseen clips.
- AFDC without foresight does as well as AFDC.

PSO with our foresight and random children with our foresight are expected to come close to AFDC. The claim is about foresight, not about differential evolution as its carrier. On DVS128 every method lost 5 to 6 points on unseen people in the local test although the validation floor held, and the same is expected here.
