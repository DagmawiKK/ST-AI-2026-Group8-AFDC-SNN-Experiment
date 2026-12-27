# Changes of the paper

## IEEE version: what differs from the Springer version

`AFDC_Paper_IEEE.pdf` has the same text, numbers, captions and 41 references as the Springer version (`AFDC_Paper_Springer.pdf`). A word-by-word comparison finds only the points below. The changes of the text since the last version on this branch follow below.

| Place | Springer version | IEEE version |
|---|---|---|
| Layout | Springer Nature `sn-jnl`, 32 pages | standard IEEE two-column layout (`IEEEtran`, conference), 15 pages, the layout of Perdigao et al. (ICIST 2026) |
| Authors | one shared affiliation | one block per author, corresponding author as a note on the first page |
| Section numbers | 3.2 | III-B, same headings in the same order |
| Tables | Table 1; the table of the appendix is Table A1 | TABLE I, bold column heads; the table of the appendix is TABLE XV |
| Figures | Figure 2 | Fig. 2, Times letters |
| References | full names | IEEE style: abbreviated names, place, month, DOI |
| Funding, competing interests | in the declarations | not part of this layout |

## Changes since the last version

### References checked against the official records (27 December 2026)

Every cited reference was compared with its Crossref record; the ones without a DOI with the proceedings or arXiv. Corrected:

| Reference | Before | After |
|---|---|---|
| `gelbart2014` | arXiv:1403.5607 | Proceedings of the 30th Conference on Uncertainty in Artificial Intelligence (UAI), pp. 250-259 |
| `hansen2001` (new, CMA-ES) | only the arXiv tutorial was cited | Hansen and Ostermeier, Evolutionary Computation 9(2), 159-195, 2001. The tutorial (`hansen2016`) stays as the source of the default settings |
| `fang2021plif` | pp. 2661-2671 | pp. 2641-2651 |
| `hassan2024` | Hassan, A. | Hasssan, A. (the spelling in the author's publications) |
| `zhang2025dalif`, `zhao2025threshold` | no pages | pp. 1-5, pp. 1-10 |
| `baronig2025`, `hirano2026`, `shen2023eslsnns` | no issue number | issue 1 |
| `abdennadher2025lightsnn`, `sun2025ilif`, `zhang2025dalif`, `zhao2025threshold`, `akremi2026dynamic`, `aliyev2026surrogates`, `hao2023iclr`, `shen2023eslsnns` | database names of the conferences | official names |
| Titles | mixed capitals ("for Event-Based vision") | uniform |

Two arXiv references remain, `xiao2017` (Fashion-MNIST) and `hansen2016`: no other publication of them was found. Section 4: "CMA-ES [hansen2016] runs with its default settings" is now "CMA-ES [hansen2001] runs with its default settings [hansen2016]". The ten entries that are not cited were removed from `references.bib`. The paper now has 41 references.

### Line-by-line review (27 December 2026)

No result changed. Decisions of the authors: DVS128 Gesture is described with its one network, and AFDC always means the method with foresight.

**Citations.** Both papers were read in full.

| Reference | Before | After |
|---|---|---|
| Perdigao et al. (`perdigao2026posttraining`) | "scales thresholds", judged from the abstract | one factor between 0.5 and 1 for all thresholds, to restore spiking on the Speck chip, whose neurons have no leak; note "a" under Table 1 removed |
| Wang et al. (`wang2025aaai`) | named for one part only | layer-wise threshold ratios of a converted network that minimize energy under a preset limit on the change of the output; no leak; layers treated as independent. New row in Table 1 |
| Horowitz (`horowitz2014`) | general statement | an accumulate costs about a fifth of a multiply-accumulate in 45 nm |

**Structure.** "Experimental Evaluation" is now two sections, "Experimental Setup" (with Reproducibility) and "Results and Discussion". Shorter headings: Methodology, Problem Formulation, Generating Children, Complexity, Numerical Example, Algorithm. The introduction groups earlier methods into three groups and says what each leaves open.

**Removed.** Table 2 (properties of the method, a repetition), the screening example, the floating-point guard, the comparison with our own Bayesian optimizer's complexity, "Why foresight helps", "Saving and accuracy", protocol identifiers, the number of screened studies, attempts with further DVS128 networks, the words "first version" and "no evolution".

**Moved.** SOP budget from the constraints of AFDC (which does not use it) to the comparison methods. Silent single neurons and the number of networks with a significantly larger loss to Limitations.

**Added.** How every method starts its search (IV-B). The mean differences without DVS128 Gesture: 2.5, 1.2, 2.1 and 0.9 points (V-B). The methods in each Holm group by name. Which analyses were added after the first results, in one place (IV-B).

**Corrected.** "1.3 to 5.8 times fewer than the fastest rival" is now "the fastest rival needed 1.3 to 5.8 times as many". Deb's rules against the static penalty: significant on N-MNIST and Fashion-MNIST, not on the other two. Data statement: code, networks and results of all 1,675 searches are in the repository; the analysis plan and the logs of single evaluations upon request.

### Full names, order, e-mail addresses, corresponding author (27 December 2026)

Order as given by the authors: Abel Tesfa Awel, Eyasu Getaneh Ayele, Dagmawi Kassa Kebede, Tsedeke Techane Molla, Feven Issayas Mulugeta, Abenezer Solomon Tibebe, Beakal Gizachew Assefa. Every author has an e-mail address. Corresponding author: Beakal Gizachew Assefa.

### Springer version brought in line with the IEEE version (27 December 2026)

Presentation only. The contributions are numbered; the bold paragraph titles are now numbered headings, so III-B in the IEEE version is 3.2 here; SHD, CMA-ES and NSGA-II are written out at first use. Bold table heads stay in the IEEE version only, because they make the narrower Springer tables too wide.

### No comments in the sources (27 December 2026)

All `%` comments were removed from the tex and bib files of all versions, and from the table files that `make_tables.py` writes. The text of the papers is unchanged.

### Unused packages (27 December 2026)

Packages that the paper never uses were removed: multirow, amsthm, mathrsfs, mathtools, textcomp, manyfoot, algorithmicx and listings from the Springer version, multirow, mathtools and textcomp from the IEEE version. Every page looks the same as before.

### One IEEE version (27 December 2026)

The version in the IEEE Access journal template had the same text and was deleted. `docs/AFDC_Paper_IEEE.pdf` is the IEEE version.

### Spelling (27 December 2026)

American spelling throughout: neighboring, labeled (twice), favors.

### Second DVS128 network (27 December 2026)

DVS128 Gesture now has two networks, so the paper covers eleven networks and 1,737 searches. Network 2 (training seed 950, 90.7 % on validation, 93.8 % on test) was searched on Kaggle (Tesla T4) with 8 methods, 10 searches each; all 62 logs match the results file, and the code fingerprint is that of the study.

- **Tables:** one new row each in the tables of networks, evaluations to target, saving after 100 evaluations and test results. All other rows are unchanged.
- **Result:** AFDC 108 median evaluations (BO 232, CMA-ES 377, PSO 383, DE above 620), 37.3 % saved on test (BO 34.3, CMA-ES 31.8, PSO 30.9, DE 29.7), 8.06 points lost (5.49, 5.45, 5.10, 4.06). The lead in evaluations is significant against CMA-ES only, the lead in saving against all four.
- **Text:** all counts and averages over networks in the abstract, Sections 1, 4 to 7 and the availability statement. Average saving 2.0 to 3.8 points above each rival (was 1.7 to 3.5), average loss 0.8 to 1.1 points higher (was 0.6 to 0.8).
- **Disclosed in Section 4:** the training recipe was chosen by validation accuracy among six, before any search and without test clips; the analysis plan sets this network apart, so the sign test is also given without it.
- **Limitations:** the loss on both DVS128 networks, and both test accuracies.
