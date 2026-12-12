"""
Load the FLUVACS data files and derive the per-sample summary statistics.

All files live in the ``data`` folder next to this package:

* ``FluVacs_<isotype>_<antigen_type>_MFI.csv`` - median fluorescence intensity (MFI)
  of every antigen for every serum sample (Supplementary Tables 10-13).
  Sample ids are ``<subject>_1`` (pre-vaccination) and ``<subject>_2``
  (day 30 post-vaccination).
* ``antigens_<antigen_type>.csv`` - strain, subtype and year of every antigen.
* ``FluVacs_serology_titers.csv`` - HAI, MN and NAI titers per subject.
* ``odds_ratios_*.csv`` - logistic-regression results from the statistical analysis.

``load_study()`` reads everything at once and is what the notebook uses.
"""
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / 'data'

ARMS = ['Placebo', 'Fluzone', 'Flumist']                          # arm names in the data files
ARM_LABELS = {'Placebo': 'Placebo', 'Fluzone': 'TIV', 'Flumist': 'LAIV'}   # names used in the paper
TIMEPOINTS = ['Pre', 'Post']


def arm_name(arm):
    """Name of an arm in the data files, given that name or the name used in the paper ('TIV' -> 'Fluzone', 'LAIV' -> 'Flumist')."""
    names = {label: name for name, label in ARM_LABELS.items()}
    if arm in ARM_LABELS:
        return arm
    if arm in names:
        return names[arm]
    raise ValueError(f"unknown arm {arm!r}; expected one of {sorted(set(ARM_LABELS) | set(names))}")
SUBTYPES = ['H1N1', 'H3N2', 'B']

# An antigen is counted as recognised (for breadth) when its MFI is above this value.
POSITIVE_THRESHOLD = {'proteins': 2000, 'viruses': 200}

# Titer at or above which a serum is considered protected (Figures 4, S12, S13).
PROTECTIVE_TITER = {'HAI': 40, 'MN': 200, 'NAI': 40}

NA_AICHI = 'rNA_48_H3N2_A/Aichi/2/1968'


def load_antigens(antigen_type):
    """Antigen annotation table indexed by antigen (column) name."""
    return pd.read_csv(DATA_DIR / f'antigens_{antigen_type}.csv', index_col='antigen')


def subtype_antigens(antigens, subtype, full_HA_only=False):
    """
    HA protein or whole-virus antigens of one subtype, in the order of the annotation table
    (by year). The NA protein is never part of a subtype's magnitude or breadth.
    """
    rows = antigens[(antigens['subtype'] == subtype) & (antigens['antigen_type'] != 'NA protein')]
    if full_HA_only:
        rows = rows[rows['full_HA']]
    return list(rows.index)


def vaccine_strain(antigens, subtype):
    """Column name of the vaccine strain of a subtype."""
    rows = antigens[(antigens['subtype'] == subtype) & antigens['vaccine_strain']]
    return rows.index[0]


def load_mfi(isotype, antigen_type):
    """
    One row per serum sample with sample metadata, antigen MFIs and summary statistics.

    Added columns, per subtype (H1N1, H3N2, B):

    * ``<subtype>_magnitude`` - sum of the MFIs of the subtype's antigens.
    * ``<subtype>_breadth`` - number of the subtype's antigens above the positive threshold.
    * ``<subtype>_full_HA_breadth`` (proteins only) - breadth over full-length HA proteins.

    On post-vaccination rows, ``<column>_increase`` is the post minus pre value of the same
    subject, for every antigen and every magnitude.
    """
    df = pd.read_csv(DATA_DIR / f'FluVacs_{isotype}_{antigen_type}_MFI.csv', index_col='ptid')
    df = df.rename(columns={'orig_ptid': 'subject', 'FLUPOS': 'infected'})
    df['subject'] = df['subject'].astype(str)
    df['arm'] = df['group'].str.split('_').str[0]

    antigens = load_antigens(antigen_type)
    for subtype in SUBTYPES:
        columns = subtype_antigens(antigens, subtype)
        df[f'{subtype}_magnitude'] = df[columns].sum(axis=1)
        df[f'{subtype}_breadth'] = (df[columns] > POSITIVE_THRESHOLD[antigen_type]).sum(axis=1)
        if antigen_type == 'proteins':
            full = subtype_antigens(antigens, subtype, full_HA_only=True)
            df[f'{subtype}_full_HA_breadth'] = (df[full] > POSITIVE_THRESHOLD[antigen_type]).sum(axis=1)

    value_columns = list(antigens.index) + [f'{s}_magnitude' for s in SUBTYPES]
    pre = df[df['timepoint'] == 'Pre'].set_index('subject')[value_columns]
    post = df[df['timepoint'] == 'Post']
    increase = post.set_index('subject')[value_columns] - pre.loc[post['subject']]
    increase.index = post.index
    return df.join(increase.add_suffix('_increase'))


def load_serology():
    """HAI, MN and NAI titers to the H3N2 vaccine strain, indexed by subject."""
    titers = pd.read_csv(DATA_DIR / 'FluVacs_serology_titers.csv', dtype={'orig_ptid': str})
    return titers.rename(columns={'orig_ptid': 'subject'}).set_index('subject')


def load_odds_ratios(analysis):
    """
    Logistic-regression odds ratios in long format: one row per marker and arm.

    ``analysis`` is ``'primary_baseline'``, ``'tertiary_baseline'`` or ``'combined_markers'``.
    Columns: marker, arm (Placebo / TIV / LAIV), OR, ci_low, ci_high, p, adj_p (when available).
    """
    path = DATA_DIR / f'odds_ratios_{analysis}.csv'
    if analysis == 'combined_markers':
        table = pd.read_csv(path, encoding='utf-8-sig')
        table = table.rename(columns={'antigen': 'marker', 'treatment': 'arm', 'est': 'OR',
                                      'CI_lower': 'ci_low', 'CI_upper': 'ci_high', 'p-value': 'p'})
        table['arm'] = table['arm'].map({'Placebo': 'Placebo', 'Live': 'LAIV', 'Inactivated': 'TIV'})
        return table

    # The other two files have three blocks of columns, one per arm, in the order below.
    raw = pd.read_csv(path)
    raw.columns = ['marker'] + [f'{arm}|{c}' for arm in ['Placebo', 'LAIV', 'TIV'] for c in ['OR(p)', 'adj_p', 'CI']]
    rows = []
    for _, r in raw.iterrows():
        for arm in ['Placebo', 'LAIV', 'TIV']:
            if pd.isna(r[f'{arm}|OR(p)']) or pd.isna(r[f'{arm}|CI']):
                continue                       # no confidence interval reported for this arm
            odds_p = r[f'{arm}|OR(p)'].replace('(', '').replace(')', '').split()
            odds = 100.0 if odds_p[0].startswith('>') else float(odds_p[0])   # '>100' means the model diverged
            p = float(odds_p[1]) if len(odds_p) > 1 else float('nan')
            ci_low, ci_high = r[f'{arm}|CI'].replace('(', '').replace(')', '').split(',')
            rows.append({'marker': r['marker'], 'arm': arm, 'OR': odds, 'p': p,
                         'adj_p': float(r[f'{arm}|adj_p']), 'ci_low': float(ci_low), 'ci_high': float(ci_high)})
    return pd.DataFrame(rows)


def marker_label(marker, antigens_proteins, antigens_viruses):
    """Readable name for a marker id of the regression files, e.g. 'rha_8_a.wisconsin.67.2005.iga'."""
    name, isotype = marker.rsplit('.', 1)
    isotype = {'iga': 'IgA', 'igg': 'IgG'}.get(isotype, isotype)
    for antigens, prefix in [(antigens_proteins, 'HA'), (antigens_viruses, 'Virus')]:
        for antigen, row in antigens.iterrows():
            if antigen.replace('/', '.').lower() == name:
                kind = 'NA' if antigen.startswith('rNA') else prefix
                return f'{kind} {row["strain"]} {isotype}'
    words = name.replace('_', ' ').replace('h1n1', 'H1N1').replace('h3n2', 'H3N2')
    return f'{words[0].upper()}{words[1:]} {isotype}'


def scaled_responses(df, columns):
    """
    Responses scaled to 0-1 per antigen (min-max over all samples of the table), so that
    antigens with different signal ranges share one radial axis in the spider plots.
    """
    values = df[columns]
    return (values - values.min()) / (values.max() - values.min())


# ------------------------------------------------------------------ everything at once
@dataclass
class Study:
    """
    All data of the paper in one object, as returned by ``load_study()``.

    * ``mfi[(isotype, antigen_type)]`` - sample table of ``load_mfi`` for isotype 'IgG' or 'IgA'
      and antigen_type 'proteins' or 'viruses'.
    * ``antigens[antigen_type]`` - antigen annotation table.
    * ``serology`` - HAI, MN and NAI titers per subject.
    """
    mfi: dict
    antigens: dict
    serology: pd.DataFrame

    @property
    def ha_proteins(self):
        """Annotation of the 20 HA proteins (the NA protein left out), in spider-plot order."""
        proteins = self.antigens['proteins']
        return proteins[proteins['antigen_type'] == 'HA protein']

    @property
    def h3n2_proteins(self):
        """Annotation of the nine H3N2 HA proteins, by year."""
        return self.ha_proteins[self.ha_proteins['subtype'] == 'H3N2']

    @property
    def wis05_ha(self):
        """Column name of the H3N2 vaccine strain HA protein, A/Wisconsin/67/2005."""
        return vaccine_strain(self.antigens['proteins'], 'H3N2')

    @property
    def wis05_virus(self):
        """Column name of the H3N2 vaccine strain whole virus, A/Wisconsin/67/2005."""
        return vaccine_strain(self.antigens['viruses'], 'H3N2')

    def samples(self, isotype, antigen_type='proteins', timepoint=None, arm=None):
        """
        Sample table of one isotype, optionally restricted to a timepoint ('Pre' / 'Post') and an arm
        ('Placebo', 'TIV' or 'LAIV'; the names of the data files, 'Fluzone' and 'Flumist', work too).
        """
        df = self.mfi[(isotype, antigen_type)]
        if timepoint is not None:
            df = df[df['timepoint'] == timepoint]
        if arm is not None:
            df = df[df['arm'] == arm_name(arm)]
        return df

    def sample_counts(self):
        """Number of samples and subjects per table and arm (the n of every figure starts here)."""
        rows = []
        for (isotype, antigen_type), df in self.mfi.items():
            pre = df[df['timepoint'] == 'Pre']
            row = {'isotype': isotype, 'antigens': antigen_type, 'samples': len(df), 'subjects': df['subject'].nunique()}
            row.update({ARM_LABELS[arm]: int((pre['arm'] == arm).sum()) for arm in ARMS})
            rows.append(row)
        return pd.DataFrame(rows).set_index(['isotype', 'antigens'])


def load_study():
    """Read all data files of the ``data`` folder into a ``Study``."""
    mfi = {(isotype, antigen_type): load_mfi(isotype, antigen_type)
           for isotype in ['IgG', 'IgA'] for antigen_type in ['proteins', 'viruses']}
    antigens = {antigen_type: load_antigens(antigen_type) for antigen_type in ['proteins', 'viruses']}
    return Study(mfi=mfi, antigens=antigens, serology=load_serology())


# ------------------------------------------------- marker tables of the forest plots
# Rows of Figure 2E, top to bottom: the eight baseline markers of the primary analysis.
PRIMARY_MARKER_ORDER = ['H3N2 proteins magnitude IgA', 'H3N2 proteins magnitude IgG',
                        'H3N2 viruses magnitude IgA', 'H3N2 viruses magnitude IgG',
                        'Virus A/wisconsin/67/2005 IgA', 'Virus A/wisconsin/67/2005 IgG',
                        'HA A/Wisconsin/67/2005 IgA', 'HA A/Wisconsin/67/2005 IgG']

# Rows of Figure 7B, top to bottom: marker id in the file -> label in the figure.
COMBINED_MARKER_LABELS = {'H3N2_proteins_magnitude': 'H3N2 proteins magnitude',
                          'rHA_8_A.Wisconsin.67.2005': 'HA A/Wisconsin/67/2005',
                          'H3N2_NA_magnitude': 'NA A/Aichi/2/1968'}

# A marker enters Figure 7A when its Benjamini-Hochberg adjusted p-value is below this in at least one arm.
TERTIARY_ADJUSTED_P = 0.1


def primary_markers(study):
    """Odds ratios of the eight primary-analysis baseline markers (Figure 2E) and their row order."""
    table = load_odds_ratios('primary_baseline')
    table['label'] = [marker_label(m, study.antigens['proteins'], study.antigens['viruses']) for m in table['marker']]
    return table, PRIMARY_MARKER_ORDER


def tertiary_markers(study):
    """
    Odds ratios of the baseline markers of the tertiary analysis that have an adjusted p-value
    below ``TERTIARY_ADJUSTED_P`` in at least one arm (Figure 7A), and their row order
    (alphabetical). The two NA summary statistics are not shown in the figure.
    """
    table = load_odds_ratios('tertiary_baseline')
    table = table[~table['marker'].str.contains('na_breadth|na_magnitude')]
    significant = table.loc[table['adj_p'] < TERTIARY_ADJUSTED_P, 'marker'].unique()
    table = table[table['marker'].isin(significant)].copy()
    table['label'] = [marker_label(m, study.antigens['proteins'], study.antigens['viruses']) for m in table['marker']]
    return table, sorted(table['label'].unique())


def combined_markers():
    """Odds ratios of the combined baseline IgA and post-vaccination IgG markers (Figure 7B) and their row order."""
    table = load_odds_ratios('combined_markers')
    table = table[table['marker'].isin(COMBINED_MARKER_LABELS)].copy()
    table['label'] = table['marker'].map(COMBINED_MARKER_LABELS)
    return table, list(COMBINED_MARKER_LABELS.values())
