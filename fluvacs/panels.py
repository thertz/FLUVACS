"""
The figure panels of the paper.

Each function here draws ONE panel of the paper as a figure of its own (for example
Figure 1C, or the three spider plots that make up Figure 1A) and returns a ``Panel`` with

* ``figure``     - the matplotlib figure;
* ``groups``     - the number of individuals in every group plotted: isotype, antigens,
                   timepoint, arm, response group, n, and the infected (cases) and uninfected
                   (controls) among them;
* ``statistics`` - the tests drawn in the panel (group sizes, test, p-value, stars), or None;
* ``table``      - for panels that are tables (Figures 4C, S12B, S12C, S13C), the table itself.

The notebook calls one of these functions per panel. The drawing itself is done by the
functions of ``plots``; the functions here choose the samples, call the test-and-draw function
and count the individuals.
"""
from dataclasses import dataclass
from typing import Optional

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

from . import data, plots, stats
from .data import ARMS, ARM_LABELS, PROTECTIVE_TITER, SUBTYPES, TIMEPOINTS
from .plots import styled

ISOTYPES = ['IgG', 'IgA']                 # column order wherever both isotypes are shown
SUBTYPE_ROWS = ['H3N2', 'H1N1', 'B']      # row order wherever the three subtypes are shown
ASSAYS = ['HAI', 'MN', 'NAI']             # serology assays, to the H3N2 vaccine strain
VACCINATED_ARMS = ['Fluzone', 'Flumist']  # arms shown in post-vaccination panels
TIV = 'Fluzone'                           # name of the TIV arm in the data files

# Radius of the outer polygon of the mean spider plots (scaled response, 0-1), chosen per
# isotype and antigen type so that the mean profiles fill the plot.
SPIDER_MAX = {('IgG', 'proteins'): 0.75, ('IgA', 'proteins'): 0.55, ('IgG', 'viruses'): 1.0, ('IgA', 'viruses'): 0.65}

# TIV-vaccinated subjects shown as individual spider plots. Four subjects were picked by hand
# from each baseline-immune-history (BIH) group so that infected and uninfected subjects appear.
IGA_BIH_SUBJECTS = {'low': ['40862', '80385', '80392', '40703'],          # Figure 3B-D: groups by IgA-BIH
                    'mid': ['40882', '40878', '40669', '71065'],
                    'high': ['80683', '90379', '71296', '40779']}
IGG_BIH_SUBJECTS = {'low': ['80658', '40816', '70894', '40520'],          # Figure S9: groups by IgG-BIH
                    'mid': ['40778', '40804', '70733', '80551'],
                    'high': ['40732', '90425', '70757', '71236']}

GROUP_COLUMNS = ['isotype', 'antigens', 'timepoint', 'arm', 'group', 'n', 'infected', 'uninfected']
TIMEPOINT_NAMES = {'Pre': 'baseline', 'Post': 'post-vaccination', 'Both': 'baseline and post-vaccination (paired)'}
ANTIGEN_NAMES = {'proteins': 'HA proteins', 'viruses': 'whole viruses'}
TEXT_SCALE = 1.1                          # text size of the panels relative to seaborn's 'paper' sizes


@dataclass
class Panel:
    """What a panel function returns; see the module description."""
    figure: plt.Figure
    groups: pd.DataFrame
    statistics: Optional[pd.DataFrame] = None
    table: Optional[pd.DataFrame] = None


# ====================================================================== counting individuals
def individuals(study, isotype, antigen_type='proteins', timepoint='Pre', arms=ARMS, both_isotypes=False):
    """
    One row per individual plotted: the samples of one isotype, antigen type and timepoint in the
    given arms. timepoint 'Both' keeps the individuals that have a pre- and a post-vaccination
    sample. ``both_isotypes`` keeps the individuals measured for IgG and for IgA.
    """
    df = study.mfi[(isotype, antigen_type)]
    rows = df[(df['timepoint'] == ('Pre' if timepoint == 'Both' else timepoint)) & df['arm'].isin(arms)]
    if timepoint == 'Both':
        rows = rows[rows['subject'].isin(df.loc[df['timepoint'] == 'Post', 'subject'])]
    if both_isotypes:
        other = study.mfi[('IgA' if isotype == 'IgG' else 'IgG', antigen_type)]
        rows = rows[rows['subject'].isin(other['subject'])]
    return rows


def count_groups(rows, isotype, antigen_type, timepoint, group_column=None, pooled=False,
                 groups_shown=('high', 'mid', 'low'), prefix='', group_label=None):
    """
    Count the individuals of ``rows`` per arm (or over all arms together when ``pooled``), with the
    number of infected and uninfected among them. With ``group_column`` each arm (or the pooled
    set) is first split into its response groups by that column, exactly as the panels do.
    """
    out = []
    units = [('All arms', rows)] if pooled else [(ARM_LABELS[arm], rows[rows['arm'] == arm]) for arm in ARMS
                                                 if (rows['arm'] == arm).any()]
    for arm_label, unit in units:
        if group_column is None:
            parts = [(group_label or 'all', unit)]
        else:
            groups = stats.response_groups(unit[group_column])
            parts = [(prefix + g, unit[groups == g]) for g in groups_shown]
        for group, part in parts:
            out.append({'isotype': isotype, 'antigens': ANTIGEN_NAMES[antigen_type], 'timepoint': TIMEPOINT_NAMES[timepoint],
                        'arm': arm_label, 'group': group, 'n': len(part),
                        'infected': int((part['infected'] == 1).sum()), 'uninfected': int((part['infected'] == 0).sum())})
    return pd.DataFrame(out, columns=GROUP_COLUMNS)


def available_for_models(study, antigen_types=('proteins', 'viruses')):
    """
    Individuals with baseline data per isotype, antigen type and arm: the samples available to the
    logistic-regression models of the study statisticians (Figures 2E and 7A).
    """
    return pd.concat([count_groups(individuals(study, isotype, antigen_type, 'Pre'), isotype, antigen_type, 'Pre',
                                   group_label='available for the regression models')
                      for antigen_type in antigen_types for isotype in ['IgA', 'IgG']], ignore_index=True)


def measured_for_both_isotypes(study):
    """Individuals with baseline IgA and post-vaccination IgG to the HA proteins (the combined markers of Figure 7B)."""
    table = count_groups(individuals(study, 'IgG', 'proteins', 'Post', both_isotypes=True), 'IgA and IgG', 'proteins', 'Post',
                         group_label='measured for both isotypes')
    table['timepoint'] = 'baseline IgA and post-vaccination IgG'
    return table


def with_variable(table, variable):
    """Add the name of the variable plotted as the first column of a statistics table."""
    table = table.copy()
    table.insert(0, 'variable', variable)
    return table


# ================================================================== spider plots of arm means
@styled(TEXT_SCALE)
def mean_spiders(study, isotype, antigen_type='proteins'):
    """
    Figures 1A, 1B, S2A, S2B. Mean response of each arm to every antigen before (blue) and after
    (orange) vaccination, one spider plot per arm. Every antigen is scaled to 0-1 over all samples.
    """
    antigens = study.ha_proteins if antigen_type == 'proteins' else study.antigens['viruses']
    df = study.mfi[(isotype, antigen_type)]
    scaled = data.scaled_responses(df, list(antigens.index))
    plots.radar_projection(len(antigens))
    figure, axes = plt.subplots(1, 3, figsize=(10.5, 4.1), subplot_kw={'projection': 'radar'})
    for ax, arm in zip(axes, ARMS):
        values = {tp: scaled.loc[df.index[(df['arm'] == arm) & (df['timepoint'] == tp)]].mean().values for tp in TIMEPOINTS}
        plots.spider_plot(ax, values, antigens, SPIDER_MAX[(isotype, antigen_type)], title=f'{ARM_LABELS[arm]} ({isotype})',
                          spoke_fontsize=8 if antigen_type == 'proteins' else 6.5, ring_fontsize=9.5, title_fontsize=12,
                          title_y=1.27)
    figure.subplots_adjust(left=0.07, right=0.93, top=0.82, bottom=0.24, wspace=0.75)
    figure.legend(handles=plots.timepoint_handles(), loc='lower center', ncol=2, frameon=False)
    return Panel(figure, count_groups(individuals(study, isotype, antigen_type, 'Both'), isotype, antigen_type, 'Both'))


@styled(TEXT_SCALE)
def subject_spiders(study, subjects, group):
    """
    Figures 3B-D and S9A-C. IgG (top row) and IgA (bottom row) responses of individual subjects to
    the 20 HA proteins before (blue) and after (orange) vaccination. ``group`` names their BIH group.
    """
    antigens = study.ha_proteins
    plots.radar_projection(len(antigens))
    figure, axes = plt.subplots(2, len(subjects), figsize=(2.9 * len(subjects), 7.6), subplot_kw={'projection': 'radar'})
    for r, isotype in enumerate(ISOTYPES):
        df = study.mfi[(isotype, 'proteins')]
        scaled = data.scaled_responses(df, list(antigens.index))
        for c, subject in enumerate(subjects):
            values = {'Pre': scaled.loc[f'{subject}_1'].values, 'Post': scaled.loc[f'{subject}_2'].values}
            infected = 'Infected' if df.loc[f'{subject}_1', 'infected'] == 1 else 'Uninfected'
            plots.spider_plot(axes[r, c], values, antigens, 1.0, title=f'{subject} - {infected} ({isotype})',
                              spoke_fontsize=6, ring_fontsize=7.5, title_fontsize=9, ring_width=0.14, spoke_pad=1, title_y=1.33)
    figure.suptitle(f'{group}-BIH', y=0.99, fontsize=13)
    figure.subplots_adjust(left=0.07, right=0.94, top=0.84, bottom=0.14, hspace=1.0, wspace=0.8)
    figure.legend(handles=plots.timepoint_handles(), loc='lower center', ncol=2, frameon=False)
    pre = study.samples('IgA', timepoint='Pre')
    groups = count_groups(pre[pre['subject'].isin(subjects)], 'IgG and IgA', 'proteins', 'Both',
                          group_label=f'{group}-BIH (selected individuals)')
    return Panel(figure, groups)


# ============================================================ pre versus post vaccination
@styled(TEXT_SCALE)
def pre_post(study, isotype, antigen_type, column, title, kind='swarm', ylabel='MFI'):
    """
    Figures 1C-F, S2C-F, S3, S4 (kind='swarm') and S5-S7 (kind='violin'). One variable in the three
    arms before and after vaccination; Wilcoxon signed-rank test, pre versus post, within each arm.
    """
    figure, ax = plt.subplots(figsize=(6, 5))
    table = plots.pre_post_plot(ax, study.mfi[(isotype, antigen_type)], column, title=f'{title} ({isotype})', kind=kind,
                                ylabel=ylabel)
    if kind == 'violin':
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))       # breadth is a count
    figure.subplots_adjust(left=0.16, right=0.97, top=0.92, bottom=0.17)
    groups = count_groups(individuals(study, isotype, antigen_type, 'Both'), isotype, antigen_type, 'Both')
    return Panel(figure, groups, with_variable(table, f'{title} ({isotype})'))


# ====================================================== infected versus uninfected subjects
@styled(TEXT_SCALE)
def infection_status(study, isotype, timepoint, antigen_type, columns, row_labels):
    """
    Figures 2A-D and S8A-D. The variables of ``columns`` (one row each) in uninfected and infected
    subjects of each arm; Wilcoxon rank-sum test within each arm. Baseline panels show the three
    arms, post-vaccination panels the two vaccinated arms.
    """
    arms = ARMS if timepoint == 'Pre' else VACCINATED_ARMS
    df = study.mfi[(isotype, antigen_type)]
    figure, axes = plt.subplots(len(columns), 1, figsize=(1.6 * len(arms) + 1.7, 4.0 * len(columns) + 0.6), squeeze=False)
    tables = []
    for ax, column, label in zip(axes[:, 0], columns, row_labels):
        ylim = (-0.03 * df[column].max(), 1.25 * df[column].max())      # the same y-range at baseline and post-vaccination
        table = plots.infection_boxplots(ax, df[df['timepoint'] == timepoint], column, arms, ylabel=f'{label} (MFI)', ylim=ylim)
        tables.append(with_variable(table, f'{isotype} {label}'))
    axes[0, 0].set_title(f"{isotype} {'Baseline' if timepoint == 'Pre' else 'Post-vaccination'}")
    figure.tight_layout(rect=(0, 0.06, 1, 1))
    figure.legend(handles=plots.infection_handles(), loc='lower center', ncol=2, frameon=False)
    groups = count_groups(individuals(study, isotype, antigen_type, timepoint, arms), isotype, antigen_type, timepoint)
    return Panel(figure, groups, pd.concat(tables, ignore_index=True))


@styled(TEXT_SCALE)
def response_group_counts(study, isotype, column, label):
    """
    Figures S15A, S15B. Number of low- and high-BIH subjects among the uninfected and the infected
    subjects of each arm; groups by the baseline value of ``column`` within the arm. Fisher's exact test.
    """
    figure, axes = plt.subplots(1, 3, figsize=(11.4, 3.8))
    rows = []
    for c, (ax, arm) in enumerate(zip(axes, ARMS)):
        subjects = study.samples(isotype, timepoint='Pre', arm=arm)
        counts, p = plots.response_group_counts(ax, stats.response_groups(subjects[column]), subjects['infected'],
                                                title=f'{ARM_LABELS[arm]} (n={len(subjects)})',
                                                ylabel=f'{isotype}-BIH counts\n{label}' if c == 0 else '')
        rows.append({'variable': label, 'comparison': f'{ARM_LABELS[arm]}: low vs high by infection',
                     'n': int(counts.values.sum()), 'test': "Fisher's exact", 'p': p, 'stars': stats.stars(p),
                     'detail': f"uninfected: low {counts.loc[0, 'low']}, high {counts.loc[0, 'high']}; "
                               f"infected: low {counts.loc[1, 'low']}, high {counts.loc[1, 'high']}"})
    figure.legend(handles=[Patch(color=plots.RESPONSE_COLORS[g], label=g) for g in ['high', 'low']], loc='upper right',
                  bbox_to_anchor=(0.995, 0.9), frameon=False)
    figure.subplots_adjust(left=0.08, right=0.9, top=0.88, bottom=0.16, wspace=0.3)
    groups = count_groups(individuals(study, isotype, 'proteins', 'Pre'), isotype, 'proteins', 'Pre', column,
                          groups_shown=('high', 'low'))
    return Panel(figure, groups, pd.DataFrame(rows))


# ======================================================================== forest plots
@styled(TEXT_SCALE)
def forest(table, row_order, groups):
    """
    Figures 2E, 7A, 7B. Odds ratios with 95% confidence intervals per marker and arm, as fitted by
    the study statisticians. ``groups`` is the table of individuals behind the models.
    """
    figure, ax = plt.subplots(figsize=(8.4, 0.62 * len(row_order) + 1.3))
    plots.forest_plot(ax, table, row_order)
    handles = [plt.Line2D([], [], color='black', lw=1.2, marker=marker, markerfacecolor=color, markeredgecolor=color,
                          ms=7, label=arm) for arm, (color, marker) in plots.FOREST_STYLE.items()]
    ax.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, -0.62 / (0.62 * len(row_order) + 0.4)), ncol=3,
              frameon=False)
    figure.subplots_adjust(left=0.36, right=0.8, top=0.97, bottom=1.0 / (0.62 * len(row_order) + 1.3))
    return Panel(figure, groups, table=table.pivot(index='label', columns='arm', values='OR').loc[
        row_order, list(plots.FOREST_STYLE)])


# ============================================================= immune history (stacked bars)
@styled(TEXT_SCALE)
def immune_history(study, isotype, timepoint='Pre', arm=None):
    """
    Figures 3A (all arms), 5A-C (one arm, baseline) and 6A-B (TIV, post-vaccination). One stacked bar
    per subject for the nine H3N2 HA proteins, sorted by their sum; bands mark the high, mid and low
    response groups, defined over the subjects shown.
    """
    arm = None if arm is None else data.arm_name(arm)
    rows = study.samples(isotype, timepoint=timepoint, arm=arm)
    groups = stats.response_groups(rows['H3N2_magnitude'])
    figure, ax = plt.subplots(figsize=(12, 6) if arm is None else (7.5, 4.5))
    plots.immune_history_bars(ax, rows, study.h3n2_proteins, groups, ylim=200000,
                              ylabel=f'{isotype} magnitude to H3N2 HA (MFI)',
                              title=None if arm is None else f'{ARM_LABELS[arm]} (n={len(rows)})')
    figure.tight_layout()
    counts = pd.concat([count_groups(rows, isotype, 'proteins', timepoint, pooled=arm is None),
                        count_groups(rows, isotype, 'proteins', timepoint, 'H3N2_magnitude', pooled=arm is None)],
                       ignore_index=True)
    return Panel(figure, counts)


# ============================================================== infection rate by response group
def _rate_rows(rates, p_values, variable):
    rows = []
    for (a, b), p in p_values.items():
        ra, rb = rates.loc[a], rates.loc[b]
        rows.append({'variable': variable, 'comparison': f'{a} vs {b}', 'n': f"{int(ra['n'])} vs {int(rb['n'])}",
                     'test': "Fisher's exact", 'p': p, 'stars': stats.stars(p),
                     'detail': f"infected {int(ra['infected'])}/{int(ra['n'])} ({ra['rate']:.0%}) vs "
                               f"{int(rb['infected'])}/{int(rb['n'])} ({rb['rate']:.0%})"})
    return pd.DataFrame(rows)


@styled(TEXT_SCALE)
def infection_rates(study, isotype, column, xlabel, arm, timepoint='Pre'):
    """
    Figures 5D-I and 6C-F. Infection rate in the high, mid and low response groups of one arm, the
    groups being the quartile groups of ``column`` at ``timepoint`` within the arm; every pair of
    groups is compared with Fisher's exact test.
    """
    arm = data.arm_name(arm)
    rows = study.samples(isotype, timepoint=timepoint, arm=arm)
    groups = stats.response_groups(rows[column])
    figure, ax = plt.subplots(figsize=(5.25, 4.5))
    rates, p_values = plots.infection_rate_bars(ax, groups, rows['infected'], ['high', 'mid', 'low'], plots.RESPONSE_COLORS,
                                                xlabel=xlabel, title=f'{ARM_LABELS[arm]} (n={len(rows)})')
    figure.tight_layout()
    variable = xlabel.replace('\n', ' ')
    return Panel(figure, count_groups(rows, isotype, 'proteins', timepoint, column),
                 _rate_rows(rates, p_values, f'{ARM_LABELS[arm]}: infection rate by {variable}'))


@styled(TEXT_SCALE)
def infection_rates_by_arm(study, isotype, column, xlabel):
    """Figures S16A, S16B. As ``infection_rates`` at baseline, the three arms side by side."""
    figure, axes = plt.subplots(1, 3, figsize=(15.75, 4.5))
    tables = []
    for ax, arm in zip(axes, ARMS):
        rows = study.samples(isotype, timepoint='Pre', arm=arm)
        rates, p_values = plots.infection_rate_bars(ax, stats.response_groups(rows[column]), rows['infected'],
                                                    ['high', 'mid', 'low'], plots.RESPONSE_COLORS, xlabel=xlabel,
                                                    title=f'{ARM_LABELS[arm]} (n={len(rows)})')
        tables.append(_rate_rows(rates, p_values, f'{ARM_LABELS[arm]}: infection rate by {xlabel}'))
    figure.tight_layout()
    return Panel(figure, count_groups(individuals(study, isotype, 'proteins', 'Pre'), isotype, 'proteins', 'Pre', column),
                 pd.concat(tables, ignore_index=True))


# ============================================================================ correlations
def pre_post_correlations(study):
    """
    Spearman correlation between the pre- and post-vaccination values of TIV subjects, for the
    HA magnitude of each subtype and the HA of each vaccine strain, per isotype (Figure 3E).
    """
    proteins = study.antigens['proteins']
    variables = {f'{s}_magnitude': f'{s} HA magnitude' for s in SUBTYPES}
    variables.update({data.vaccine_strain(proteins, s): f'{s} vaccine strain HA' for s in SUBTYPES})
    rows = []
    for isotype in ['IgA', 'IgG']:
        for column, label in variables.items():
            r, p = stats.spearman_pre_post(study.mfi[(isotype, 'proteins')], column, TIV)
            rows.append({'variable': label, 'isotype': isotype, 'r': r, 'p': p,
                         'n': study.samples(isotype, timepoint='Post', arm=TIV)['subject'].nunique()})
    return pd.DataFrame(rows)


@styled(TEXT_SCALE)
def pre_post_correlation_bars(study):
    """Figure 3E. The Spearman correlations of ``pre_post_correlations`` as bars, with stars down to p <= 1e-8."""
    correlations = pre_post_correlations(study)
    figure, ax = plt.subplots(figsize=(8, 5))
    plots.spearman_bars(ax, correlations)
    figure.tight_layout()
    table = correlations.rename(columns={'r': 'statistic'})
    table['comparison'] = table['isotype'] + ', TIV: post vs pre'
    table['test'] = 'Spearman'
    table['stars'] = table['p'].map(stats.extended_stars)
    groups = pd.concat([count_groups(individuals(study, isotype, 'proteins', 'Both', [TIV]), isotype, 'proteins', 'Both')
                        for isotype in ['IgA', 'IgG']], ignore_index=True)
    return Panel(figure, groups, table[['variable', 'comparison', 'n', 'test', 'statistic', 'p', 'stars']])


@styled(TEXT_SCALE)
def isotype_scatter(study):
    """
    Figure S10. IgA against IgG magnitude to the HA proteins of each subtype (rows) in TIV subjects
    measured for both isotypes, at baseline (left) and post-vaccination (right). Spearman correlation.
    """
    figure, axes = plt.subplots(3, 2, figsize=(9.5, 12))
    rows, counts = [], []
    for c, (timepoint, label) in enumerate([('Pre', 'Baseline'), ('Post', 'Post-vaccination')]):
        igg = individuals(study, 'IgG', 'proteins', timepoint, [TIV], both_isotypes=True).set_index('subject')
        iga = individuals(study, 'IgA', 'proteins', timepoint, [TIV], both_isotypes=True).set_index('subject').loc[igg.index]
        counts.append(count_groups(igg.reset_index(), 'IgG and IgA', 'proteins', timepoint))
        for r, subtype in enumerate(SUBTYPE_ROWS):
            rho, p, n = plots.correlation_scatter(axes[r, c], igg[f'{subtype}_magnitude'], iga[f'{subtype}_magnitude'],
                                                  f'{label} IgG magnitude to {subtype} HA proteins',
                                                  f'{label} IgA magnitude to {subtype} HA proteins')
            rows.append({'variable': f'{subtype} HA magnitude, {label.lower()}', 'comparison': 'TIV: IgA vs IgG', 'n': n,
                         'test': 'Spearman', 'statistic': rho, 'p': p, 'stars': stats.stars(p)})
    figure.tight_layout()
    return Panel(figure, pd.concat(counts, ignore_index=True), pd.DataFrame(rows))


@styled(TEXT_SCALE)
def pre_post_scatter(study, variable):
    """
    Figures S11A (variable='magnitude') and S11B (variable='vaccine strain'). Post-vaccination against
    baseline values of TIV subjects: rows H3N2, H1N1, B; columns IgG, IgA. Spearman correlation.
    """
    proteins = study.antigens['proteins']
    column_of = {s: f'{s}_magnitude' if variable == 'magnitude' else data.vaccine_strain(proteins, s) for s in SUBTYPE_ROWS}
    title = 'HA magnitude' if variable == 'magnitude' else 'Vaccine strains HA proteins'
    figure, axes = plt.subplots(3, 2, figsize=(9.5, 12))
    rows = []
    for r, subtype in enumerate(SUBTYPE_ROWS):
        for c, isotype in enumerate(ISOTYPES):
            df = study.samples(isotype, arm=TIV)
            pre = df[df['timepoint'] == 'Pre'].set_index('subject')[column_of[subtype]]
            post = df[df['timepoint'] == 'Post'].set_index('subject')[column_of[subtype]]
            rho, p, n = plots.correlation_scatter(axes[r, c], pre, post.loc[pre.index], f'Baseline {isotype}',
                                                  f'Post-vaccination {isotype}', title=f'{subtype} {isotype}')
            rows.append({'variable': f'{isotype} {subtype} {title}', 'comparison': 'TIV: post vs pre', 'n': n,
                         'test': 'Spearman', 'statistic': rho, 'p': p, 'stars': stats.stars(p)})
    figure.suptitle(title, fontsize=14)
    figure.tight_layout()
    groups = pd.concat([count_groups(individuals(study, isotype, 'proteins', 'Both', [TIV]), isotype, 'proteins', 'Both')
                        for isotype in ISOTYPES], ignore_index=True)
    return Panel(figure, groups, pd.DataFrame(rows))


# ======================================================================== serology titers
def _pair_panel(frame, groups, variable):
    n = frame.shape[1]
    figure = plt.figure(figsize=(2.5 * n + 0.6, 2.5 * n + 0.6))
    grid = figure.add_gridspec(n, n, left=0.13, right=0.98, top=0.98, bottom=0.11, hspace=0.07, wspace=0.07)
    table = plots.correlation_pairgrid(figure, grid, frame)
    table['comparison'] = table['comparison'].str.replace('\n', ' ')
    return Panel(figure, groups, with_variable(table, variable))


@styled(TEXT_SCALE)
def baseline_titer_correlations(study, isotype):
    """
    Figures 4A (IgG) and S12A (IgA). Pairwise Spearman correlations of the baseline HAI, MN and NAI
    titers and the baseline magnitude of one isotype to the H3N2 HA proteins; all arms, log10 values.
    """
    pre = study.samples(isotype, timepoint='Pre').set_index('subject')
    frame = study.serology.loc[pre.index, [f'{a}_pre' for a in ASSAYS]].rename(columns=lambda c: c.replace('_pre', ''))
    frame[f'H3N2 {isotype}-BIH\nmagnitude'] = pre['H3N2_magnitude']
    groups = count_groups(pre.reset_index(), isotype, 'proteins', 'Pre', pooled=True)
    return _pair_panel(frame, groups, 'log10 baseline values, all arms')


@styled(TEXT_SCALE)
def post_titer_correlations(study):
    """
    Figure S14. Pairwise Spearman correlations of the post-vaccination titers and the post-vaccination
    IgG and IgA magnitudes to the H3N2 HA proteins in TIV subjects measured for both isotypes; log10 values.
    """
    igg = individuals(study, 'IgG', 'proteins', 'Post', [TIV], both_isotypes=True).set_index('subject')
    iga = study.samples('IgA', timepoint='Post', arm=TIV).set_index('subject').loc[igg.index]
    frame = study.serology.loc[igg.index, [f'{a}_post' for a in ASSAYS]].rename(columns=lambda c: c.replace('_post', ''))
    frame['H3N2 IgG\nmagnitude'] = igg['H3N2_magnitude']
    frame['H3N2 IgA\nmagnitude'] = iga['H3N2_magnitude']
    groups = count_groups(igg.reset_index(), 'IgG and IgA', 'proteins', 'Post')
    return _pair_panel(frame, groups, 'log10 post-vaccination values, TIV')


def _titer_groups(study, isotype, subtype):
    """Baseline samples of all arms, their low/high groups by the subtype's HA magnitude, and their baseline titers."""
    pre = study.samples(isotype, timepoint='Pre').set_index('subject')
    groups = stats.response_groups(pre[f'{subtype}_magnitude'])
    titers = study.serology.loc[pre.index].rename(columns=lambda c: c.replace('_pre', ''))[ASSAYS]
    counts = count_groups(pre.reset_index(), isotype, 'proteins', 'Pre', f'{subtype}_magnitude', pooled=True,
                          groups_shown=('low', 'high'))
    counts['group'] = counts['group'] + f' {subtype} {isotype}-BIH'
    return groups, titers, counts


@styled(TEXT_SCALE)
def titer_boxes(study, isotype, subtype):
    """
    Figures 4B, S13A, S13B. Baseline HAI, MN and NAI titers in the low and high BIH groups (quartiles
    of the baseline magnitude to the subtype's HA proteins over all arms). Group means are printed
    above the boxes; the dashed line is the protective titer. Wilcoxon rank-sum test.
    """
    groups, titers, counts = _titer_groups(study, isotype, subtype)
    figure, axes = plt.subplots(1, 3, figsize=(12, 4.4))
    rows = []
    for ax, assay in zip(axes, ASSAYS):
        means, p, sizes = plots.titer_boxplot(ax, titers[assay], groups, assay, PROTECTIVE_TITER[assay])
        rows.append({'variable': f'{assay} titer, baseline', 'comparison': f'low vs high {subtype} {isotype}-BIH',
                     'n': f"{sizes['low']} vs {sizes['high']}", 'test': 'Wilcoxon rank-sum', 'p': p,
                     'stars': stats.stars(p) or 'ns', 'detail': f"mean {means['low']:.1f} vs {means['high']:.1f}"})
    figure.suptitle(f'{subtype} {isotype}-BIH', fontsize=13)
    figure.tight_layout()
    return Panel(figure, counts, pd.DataFrame(rows))


@styled(TEXT_SCALE)
def below_threshold(study, isotype, subtypes):
    """
    Figures 4C and S13C. Percentage of subjects below the protective titer in the low and high BIH
    groups of ``titer_boxes``, with Fisher's exact p-value, drawn as a table.
    """
    tables, counts = {}, []
    for subtype in subtypes:
        groups, titers, count = _titer_groups(study, isotype, subtype)
        tables[f'{subtype} {isotype}-BIH'] = plots.below_threshold_table(titers, groups, ASSAYS, PROTECTIVE_TITER)
        counts.append(count)
    table = pd.concat(tables, axis=1) if len(subtypes) > 1 else tables[f'{subtypes[0]} {isotype}-BIH']
    shown = table.copy()
    if len(subtypes) > 1:
        shown.columns = [f'{group}\n{column}' for group, column in shown.columns]
    figure, ax = plt.subplots(figsize=(2.2 + 1.7 * shown.shape[1], 1.9))
    drawn = plots.table_panel(ax, shown.reset_index(), fontsize=9)
    if len(subtypes) > 1:
        for column in range(shown.shape[1] + 1):
            drawn[0, column].set_height(drawn[0, column].get_height() * 1.7)
    return Panel(figure, pd.concat(counts, ignore_index=True), table=table)


@styled(TEXT_SCALE)
def titer_summary(study, isotype, which):
    """
    Figures S12B (which='means') and S12C (which='below threshold'), drawn as tables. Low and high
    BIH groups by the baseline magnitude to the HA proteins of each subtype, over all arms:
    mean baseline titers with the Wilcoxon rank-sum test, or the percentage of subjects below the
    protective titer with Fisher's exact test.
    """
    pre = study.samples(isotype, timepoint='Pre').set_index('subject')
    groups = {f'Baseline {s}\nHA magnitude': stats.response_groups(pre[f'{s}_magnitude']) for s in SUBTYPES}
    titers = study.serology.loc[pre.index].rename(columns=lambda c: c.replace('_pre', ''))[ASSAYS]
    means, below = plots.titer_summary_tables(titers, groups, ASSAYS, PROTECTIVE_TITER)
    table, p_column, widths = ((means, 'p (RankSum)', [0.25, 0.1, 0.19, 0.19, 0.15, 0.14]) if which == 'means' else
                               (below, 'p (Fisher)', [0.2, 0.09, 0.13, 0.22, 0.22, 0.1]))
    shown = table.copy()
    shown.columns = [c.replace(' titers in ', ' titers\nin ').replace('Threshold for ', 'Threshold for\n') for c in shown.columns]
    shown['BIH groups'] = shown['BIH groups'].where(shown['Sero Stat'] == 'MN', '')         # group name once, on its middle row
    shown[p_column] = shown[p_column].map('{:.4f}'.format)
    bold = [(i, 5) for i in range(len(table)) if table[p_column].iloc[i] <= 0.05]
    figure, ax = plt.subplots(figsize=(8.6, 3.4))
    drawn = plots.table_panel(ax, shown, fontsize=8.5, col_widths=widths, bold_cells=bold, row_height=1.45)
    for column in range(shown.shape[1]):
        drawn[0, column].set_height(drawn[0, column].get_height() * 1.6)                     # two-line header
    for row in range(1, len(shown) + 1):                                                    # one box per BIH group
        drawn[row, 0].visible_edges = {0: 'LRT', 1: 'LR', 2: 'LRB'}[(row - 1) % 3]
    table = table.copy()
    table['BIH groups'] = table['BIH groups'].str.replace('\n', ' ')
    counts = pd.concat([_titer_groups(study, isotype, s)[2] for s in SUBTYPES], ignore_index=True)
    return Panel(figure, counts, table=table)
