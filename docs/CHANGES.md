# IEEE Access version: what differs from the Springer version

The Springer version (`AFDC_Full_Paper_SpringerNature.pdf`) was not changed. The IEEE version (`AFDC_Full_Paper_IEEEAccess.pdf`) is a second version with the same text, numbers, captions and references. A word-by-word comparison shows only the differences below.

## Words

| Place | Springer version | IEEE version | Why |
|---|---|---|---|
| Section I, first paragraph | Spiking Heidelberg Digits | Spiking Heidelberg Digits (SHD) | The checklist asks for every abbreviation to be defined in the text |
| Section I, contributions | CMA-ES | the covariance matrix adaptation evolution strategy (CMA-ES) | same |
| Section IV-B | NSGA-II | The nondominated sorting genetic algorithm II (NSGA-II) | same |
| Whole text | Figure 2 | Fig. 2 | IEEE rule, also at the start of a sentence |
| Table 2 | Eq. (12) | Equation (12) | IEEE rule at the start of a sentence |
| Section III-D | Section 2 | Section II | IEEE numbers sections with Roman numerals |
| Reference 36 | Fashion-MNIST, 2017 | the same with arXiv:1708.07747 | The IEEE style did not print the arXiv number |

## Layout

- Official IEEE Access template (29 April 2024), two columns, 17 pages. The journal recommends fewer than 20.
- Bold paragraph titles are now numbered subsections, because the template has no such titles.
- Equations 8, 14 and 19 are split over two lines to fit a column.
- Tables fit one or two columns and stand close to their text. Tables 1 to 15 keep their numbers; the appendix table is Table 16 instead of A1.
- Fig. 1 is a separate file (`figures/pipeline.pdf`, source next to it). Figs. 2 to 4 show the same data in Arial, which IEEE accepts.
- Keywords are in alphabetical order.
- Funding stands in the footnote on page 1. Data availability and competing interests stand before the references.
- `biographies.tex` (in the zip) is new: the journal requires a short biography of every author. It holds only name and affiliation so far.

## Rebuild

`pdflatex main`, `bibtex main`, `pdflatex main` twice, or upload `AFDC_Full_Paper_IEEEAccess_Overleaf.zip` to Overleaf (compiler: pdfLaTeX).
