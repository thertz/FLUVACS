# Data files

| file | content | source |
|---|---|---|
| `FluVacs_IgG_proteins_MFI.csv` | IgG MFI of 20 HA proteins and 1 NA protein, 320 samples (160 subjects, pre and post) | Supplementary Table 10 |
| `FluVacs_IgA_proteins_MFI.csv` | IgA, same antigens, 330 samples (165 subjects) | Supplementary Table 11 |
| `FluVacs_IgG_viruses_MFI.csv` | IgG MFI of 33 whole viruses, 326 samples (163 subjects) | Supplementary Table 12 |
| `FluVacs_IgA_viruses_MFI.csv` | IgA, same viruses, 328 samples (164 subjects) | Supplementary Table 13 |
| `FluVacs_serology_titers.csv` | HAI, MN and NAI titers to A/Wisconsin/67/2005 before and after vaccination, per subject | FLUVACS trial serology |
| `antigens_proteins.csv`, `antigens_viruses.csv` | Subtype, strain name, year, spider-plot label, vaccine strain and full-length HA flags of every antigen | Supplementary Table 1 |
| `odds_ratios_primary_baseline.csv` | Odds ratios of the 8 primary-analysis baseline markers, per arm (Figure 2E) | statistical analysis report |
| `odds_ratios_tertiary_baseline.csv` | Odds ratios of all 134 baseline markers, per arm (Figure 7A, Supplementary Table 7) | statistical analysis report |
| `odds_ratios_combined_markers.csv` | Odds ratios of the combined baseline IgA and post-vaccination IgG markers (Figure 7B) | statistical analysis report |

Columns of the MFI tables: `ptid` (sample id: subject id, underscore, 1 = pre-vaccination or
2 = post-vaccination), `orig_ptid` (subject id), `treatment`, `timepoint`, `group` (arm and
timepoint), `age`, `male` (1 = male), `caucasian` (1 = Caucasian), `FLUPOS` (1 = PCR-confirmed
influenza infection during the season), `PCR_AB_R` and `PCR_H1H3` (influenza type and subtype
detected), then one column per antigen holding the median MFI over its replicate spots.

In the odds-ratio files a marker is named `<antigen or summary statistic>.<isotype>`, and the
three blocks of columns hold the odds ratio with its p-value, the Benjamini-Hochberg adjusted
p-value and the 95% confidence interval for the Placebo, LAIV (live) and TIV (inactivated) arms.

`export_from_lab_files.py` records how these files were produced from the laboratory's
internal files; it is not needed to run the notebook.
