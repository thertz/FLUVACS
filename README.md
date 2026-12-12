# FLUVACS antibody-microarray correlates paper: code and data for the figures

This repository holds the data and the code that produce the figure panels of

> *Serum IgA as an independent correlate of risk for influenza infection: a retrospective
> case-control study of the FLUVACS trial* (Hertz Lab, Ben-Gurion University of the Negev,
> with the University of Michigan).

The study measured serum IgG and IgA binding to recombinant influenza HA proteins and to whole
influenza viruses on an antigen microarray, before and 30 days after vaccination, in 165
participants of the FLUVACS trial (placebo, inactivated vaccine TIV, live attenuated vaccine
LAIV), and related the responses to laboratory-confirmed influenza infection during the season.

## Quick start

Python 3.10 or later with the packages in `requirements.txt`:

```
pip install -r requirements.txt
jupyter notebook FLUVACS_paper_figures.ipynb
```

Open the notebook from the repository folder and choose **Run All**. It takes a few minutes and
saves every panel to `figures/` as PNG (300 dpi) and PDF. The output folder and the resolution
can be changed in the first code cell (`SAVEFIG_DIR`, `DPI`).

## Contents

| path | content |
|---|---|
| `FLUVACS_paper_figures.ipynb` | The notebook: one code cell per panel, for main Figures 1-7 and Supplementary Figures S2-S16. Each cell draws and saves the panel and prints the group sizes and the tests. |
| `fluvacs/data.py` | Loads the data and derives the summary statistics (magnitude, breadth). |
| `fluvacs/stats.py` | The statistical tests and the quartile (response, BIH) groups. |
| `fluvacs/plots.py` | The drawing functions and the colours. |
| `fluvacs/panels.py` | One function per kind of panel. |
| `data/` | Input data; see `data/README.md`. |
| `figures/` | Output of the notebook: every panel as PNG and PDF, plus `panel_group_sizes.csv` (the number of individuals in every group plotted) and `panel_statistics.csv` (every test drawn). |

Supplementary Figure S1 is the trial flow diagram and is not produced here.

## Data processing

The notebook starts from the MFI tables in `data/` (Supplementary Tables 10-13 of the paper).
For every spot, the local background was subtracted; the median of the triplicate spots of each
antigen was taken; the median of the negative-control spots of the same array was subtracted;
values below 20 were set to 20.

## Definitions

* **MFI**: median fluorescence intensity of an antigen over its replicate spots.
* **Magnitude** of a subtype (H1N1, H3N2, B): the sum of the MFIs of the subtype's HA proteins
  (or whole viruses).
* **Breadth**: the number of the subtype's antigens with an MFI above 2,000 (HA proteins) or
  200 (whole viruses).
* **Response groups / BIH groups**: subjects are ranked by a variable and split at its 25th and
  75th percentiles into low, mid and high groups. BIH = baseline immune history (the ranking
  uses pre-vaccination values). Groups are defined within each arm, except in Figures 3A, 4,
  S12 and S13, which rank all subjects together.
* **Tests**: Wilcoxon signed-rank test for pre versus post samples of the same subjects,
  Wilcoxon rank-sum test between independent groups, Fisher's exact test for infection counts,
  Spearman correlation. The odds ratios of Figures 2E and 7 come from logistic-regression
  models fitted by the study statisticians and are read from files in `data/`.

## Licence

The code is released under the MIT licence (`LICENSE`); the data files under CC BY 4.0
(`data/LICENSE`). Please cite the paper when using either.
