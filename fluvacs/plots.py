"""
Panel-level plotting functions.

Every function draws ONE panel into a matplotlib Axes that the caller creates, runs the
statistical test that belongs to the panel, draws its significance stars, and returns the
numbers it drew (group sizes, p-values, correlation coefficients), so that the figure code
in ``paper_figures`` can lay panels out freely and report the statistics behind them.

Colours and star sizes used across figures are defined once, at the top of this file.
"""
import functools
import warnings
from pathlib import Path as FilePath

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import font_manager
from matplotlib.patches import Patch, RegularPolygon
from matplotlib.path import Path
from matplotlib.projections import register_projection
from matplotlib.projections.polar import PolarAxes
from matplotlib.spines import Spine
from matplotlib.transforms import Affine2D

from . import stats
from .data import ARMS, ARM_LABELS, TIMEPOINTS

# seaborn 0.13 calls matplotlib's boxplot with an argument that matplotlib 3.11 announces it will rename;
# the plots are unaffected, so the notice is not shown.
warnings.filterwarnings('ignore', message='vert: bool', category=PendingDeprecationWarning)

# ------------------------------------------------------------------ colours
# Arm and timepoint in the pre/post plots (Figures 1C-F, S2C-F, S3-S7).
ARM_COLORS = {('Placebo', 'Pre'): '#6699CC', ('Placebo', 'Post'): '#004488',
              ('Fluzone', 'Pre'): '#EE99AA', ('Fluzone', 'Post'): '#994455',
              ('Flumist', 'Pre'): '#7FBF7B', ('Flumist', 'Post'): '#1B7837'}
# Pre- and post-vaccination profiles in the spider plots.
TIMEPOINT_COLORS = {'Pre': '#0173B2', 'Post': '#DE8F05'}
# Subtype ring of the spider plots.
SUBTYPE_COLORS = {'H1N1': '#3776AB', 'H3N2': '#75AB37', 'B': '#AB3776'}
# Infection status (Figures 2A-D, S8).
INFECTION_COLORS = {0: '#377EB8', 1: '#E41A1C'}
INFECTION_LABELS = {0: 'Uninfected', 1: 'Infected'}
# High, mid and low response (BIH) groups. These are the colours of the published
# Figures 4-6 and S16, so that every figure showing the groups uses the same three.
RESPONSE_COLORS = {'high': '#851313', 'mid': '#DE7D62', 'low': '#F2D5AE'}
ISOTYPE_COLORS = {'IgA': '#1F77B4', 'IgG': '#FF7F0E'}
# Points, regression lines and densities of every correlation plot (Figures 4A, S10-S12, S14).
SCATTER_COLOR = '#1F77B4'
# Colour and marker of each arm in the forest plots, in the order the arms are drawn
# within a marker, top to bottom (Figures 2E and 7).
FOREST_STYLE = {'Placebo': ('#E69F00', 'o'), 'LAIV': ('#009E73', 'D'), 'TIV': ('#56B4E9', 's')}

# Font size of the significance stars. Stars are small glyphs, so they are drawn larger
# than the surrounding text.
STAR_FONTSIZE = 14


# Text is set in Arial where it is installed (macOS, Windows) and otherwise in a font with the same
# letter widths, so that labels take the same space on every machine. Only installed fonts are kept.
PREFERRED_FONTS = ['Arial', 'Helvetica', 'Liberation Sans', 'Arimo', 'DejaVu Sans']
FONTS = [font for font in PREFERRED_FONTS if font in {f.name for f in font_manager.fontManager.ttflist}] or ['sans-serif']


# --------------------------------------------------------------------- style and saving
def styled(font_scale):
    """
    Decorator: draw a figure with the seaborn 'white' style and 'paper' text sizes multiplied
    by ``font_scale``, in the fonts of ``FONTS``.
    """
    def decorator(function):
        @functools.wraps(function)
        def wrapper(*args, **kwargs):
            with sns.axes_style('white', rc={'font.family': FONTS}), sns.plotting_context('paper', font_scale=font_scale):
                return function(*args, **kwargs)
        return wrapper
    return decorator


def save(figure, name, folder='figures', dpi=300):
    """
    Write a figure to ``folder`` as ``<name>.png`` at ``dpi`` and as ``<name>.pdf`` (vector, with
    editable text). The folder is created if it does not exist. Returns the two paths.
    """
    folder = FilePath(folder)
    folder.mkdir(parents=True, exist_ok=True)
    paths = folder / f'{name}.png', folder / f'{name}.pdf'
    with plt.rc_context({'pdf.fonttype': 42}):
        figure.savefig(paths[0], dpi=dpi, bbox_inches='tight', facecolor='white')
        figure.savefig(paths[1], bbox_inches='tight', facecolor='white')
    return paths


# ------------------------------------------------------------ significance brackets
def add_brackets(ax, brackets, start=None, fontsize=None):
    """
    Draw significance brackets above the plotted data and make room for them inside the axes.

    brackets: list of (x1, x2, text). Brackets that overlap horizontally are stacked; the
    others share the lowest level. ``start`` is the data value above which the first level is
    drawn (default: the current top of the y-axis). Works on linear and log y-axes.
    ``fontsize`` defaults to ``STAR_FONTSIZE`` for stars and a smaller size for words ('ns').
    """
    if not brackets:
        return
    log = ax.get_yscale() == 'log'
    to_axis = np.log10 if log else (lambda v: v)
    from_axis = (lambda v: 10 ** v) if log else (lambda v: v)
    y0, y1 = (to_axis(v) for v in ax.get_ylim())
    base = to_axis(start) if start is not None else y1
    span = y1 - y0
    levels = []                                     # x ranges occupied per level
    for x1, x2, text in sorted(brackets, key=lambda b: min(b[0], b[1])):
        lo, hi = min(x1, x2), max(x1, x2)
        level = next((i for i, used in enumerate(levels) if all(hi < a or lo > b for a, b in used)), len(levels))
        if level == len(levels):
            levels.append([])
        levels[level].append((lo - 0.2, hi + 0.2))
        y = base + span * (0.04 + 0.14 * level)
        ax.plot([x1, x1, x2, x2], [from_axis(v) for v in (y, y + 0.02 * span, y + 0.02 * span, y)], color='black', lw=1)
        is_stars = set(text) == {'*'}
        size = fontsize if fontsize is not None else (STAR_FONTSIZE if is_stars else 0.75 * STAR_FONTSIZE)
        # a star glyph sits in the upper half of its text line, so it is lowered onto the bracket
        ax.text((x1 + x2) / 2, from_axis(y + (0.0 if is_stars else 0.03) * span), text, ha='center', va='bottom',
                fontsize=size)
    top = base + span * (0.04 + 0.14 * len(levels) + 0.02)
    ax.set_ylim(from_axis(y0), from_axis(max(y1, top)))


# ------------------------------------------------- pre / post per arm (Figures 1, S2-S7)
def pre_post_plot(ax, df, column, title=None, ylabel='MFI', kind='swarm', xlabels=True, arm_fontsize=12):
    """
    Values of one column per arm and timepoint: Placebo, TIV and LAIV, pre and post
    vaccination, as a swarm plot (kind='swarm') or a violin plot with points (kind='violin').
    A black line marks each median. Pre versus post is compared per arm with the
    Wilcoxon signed-rank test; significant pairs get a bracket with stars.

    Every sample is drawn (marker size 4). Where a swarm is too crowded for that size,
    seaborn stacks the surplus points at the swarm's edge instead of leaving them out; its
    warning about this is switched off (warn_thresh=1) because the choice is deliberate.

    Returns a table with one row per arm: number of paired subjects, medians, p-value, stars.
    """
    positions = {(arm, tp): 3 * i + j for i, arm in enumerate(ARMS) for j, tp in enumerate(TIMEPOINTS)}
    plot_df = df[['arm', 'timepoint', column]].copy()
    plot_df['position'] = [positions[key] for key in zip(plot_df['arm'], plot_df['timepoint'])]
    palette = {positions[key]: color for key, color in ARM_COLORS.items()}
    order = sorted(positions.values())

    if kind == 'violin':
        sns.violinplot(data=plot_df, x='position', y=column, order=order, hue='position', palette=palette,
                       legend=False, inner='box', inner_kws={'color': 'black'}, linewidth=1, ax=ax, native_scale=True)
        sns.stripplot(data=plot_df, x='position', y=column, order=order, hue='position', palette=palette,
                      legend=False, size=3, alpha=0.4, edgecolor='black', linewidth=0.4, ax=ax, native_scale=True)
    else:
        sns.swarmplot(data=plot_df, x='position', y=column, order=order, hue='position', palette=palette,
                      legend=False, size=4, warn_thresh=1, ax=ax, native_scale=True)
    medians = plot_df.groupby('position')[column].median()
    ax.hlines(medians.values, medians.index - 0.35, medians.index + 0.35, color='black', lw=2, zorder=5)

    rows, brackets = [], []
    for arm in ARMS:
        p, n = stats.paired_test(df, column, arm, return_n=True)
        if p <= 0.05:
            brackets.append((positions[(arm, 'Pre')], positions[(arm, 'Post')], stats.stars(p)))
        rows.append({'comparison': f'{ARM_LABELS[arm]}: pre vs post', 'n': n, 'test': 'Wilcoxon signed-rank',
                     'p': p, 'stars': stats.stars(p),
                     'detail': f"median {medians[positions[(arm, 'Pre')]]:g} -> {medians[positions[(arm, 'Post')]]:g}"})
    add_brackets(ax, brackets)

    ax.set_xticks(order)
    ax.set_xticklabels(['Pre', 'Post'] * 3 if xlabels else [])
    if xlabels:
        for i, arm in enumerate(ARMS):
            ax.text(3 * i + 0.5, -0.16, ARM_LABELS[arm], ha='center', va='top', transform=ax.get_xaxis_transform(),
                    fontsize=arm_fontsize)
    ax.set_xlabel('')
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title)
    return pd.DataFrame(rows)


# ------------------------------------------------------------- spider plots
def radar_projection(n_spokes):
    """
    Register a 'radar' polar projection with n_spokes equally spaced axes, a polygon
    frame and closed lines. Adapted from the matplotlib gallery radar-chart example.
    Must be called before axes with ``projection='radar'`` are created. Returns the spoke angles.
    """
    theta = np.linspace(0, 2 * np.pi, n_spokes, endpoint=False)

    class RadarAxes(PolarAxes):
        name = 'radar'

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.set_theta_zero_location('N')

        def fill(self, *args, closed=True, **kwargs):
            return super().fill(closed=closed, *args, **kwargs)

        def plot(self, *args, **kwargs):
            lines = super().plot(*args, **kwargs)
            for line in lines:
                x, y = line.get_data()
                if x[0] != x[-1]:
                    line.set_data(np.append(x, x[0]), np.append(y, y[0]))
            return lines

        def _gen_axes_patch(self):
            return RegularPolygon((0.5, 0.5), n_spokes, radius=0.5, edgecolor='k')

        def _gen_axes_spines(self):
            spine = Spine(axes=self, spine_type='circle', path=Path.unit_regular_polygon(n_spokes))
            spine.set_transform(Affine2D().scale(0.5).translate(0.5, 0.5) + self.transAxes)
            return {'polar': spine}

        def draw(self, renderer):
            for gridline in self.yaxis.get_gridlines():
                gridline.get_path()._interpolation_steps = n_spokes
            super().draw(renderer)

    register_projection(RadarAxes)
    return theta


def spider_plot(ax, values, antigens, max_value, title=None, spoke_fontsize=7, ring_fontsize=8, title_fontsize=10,
                ring_width=0.08, ring_radius=1.5, spoke_pad=5.5, title_y=1.25):
    """
    Spider (radar) plot of scaled responses to the antigens of one antigen type.

    values: dict timepoint -> array of values in the order of ``antigens``
    antigens: annotation table of the antigens plotted, in spoke order
    max_value: radius of the outer polygon
    A coloured ring outside the plot marks the subtype of each spoke and a dot marks
    each vaccine strain; ``ring_radius`` and ``ring_width`` are its inner radius and
    thickness as fractions of ``max_value``. ``spoke_pad`` is the gap, in points,
    between the polygon and the spoke labels (the last two digits of the strain's year).
    """
    n = len(antigens)
    theta = radar_projection(n)
    for timepoint, row in values.items():
        color = TIMEPOINT_COLORS[timepoint]
        ax.plot(theta, row, color=color, lw=1)
        ax.fill(theta, row, color=color, alpha=0.25)
    ax.set_ylim(0, max_value)
    ax.set_rgrids(np.linspace(0, max_value, 5)[1:], labels=[])
    ax.set_thetagrids(np.degrees(theta), antigens['spoke_label'], fontsize=spoke_fontsize)
    ax.tick_params(pad=spoke_pad, length=0)

    # Subtype ring outside the spoke labels: one continuous wedge per run of consecutive spokes of the
    # same subtype. Each wedge starts on the first spoke of its run and ends one step past its last.
    # The subtype name sits just outside the ring at the middle
    # of its wedge, running away from the plot like the labels of a pie chart.
    ring_radius, ring_width = ring_radius * max_value, ring_width * max_value
    step = 2 * np.pi / n
    subtypes = antigens['subtype'].values
    start = 0
    while start < n:
        end = start
        while end + 1 < n and subtypes[end + 1] == subtypes[start]:
            end += 1
        spokes = np.arange(start, end + 1)
        color = SUBTYPE_COLORS[subtypes[start]]
        middle = theta[spokes].mean() + step / 2
        ax.bar(middle, ring_width, width=step * len(spokes), bottom=ring_radius, color=color,
               edgecolor=color, linewidth=0.3, clip_on=False, zorder=0)
        angle = ax.get_theta_offset() + ax.get_theta_direction() * middle
        side, up = np.cos(angle), np.sin(angle)
        ax.text(middle, ring_radius + ring_width + 0.08 * max_value, subtypes[start],
                ha='center' if abs(side) < 0.05 else ('left' if side > 0 else 'right'),
                va='center' if abs(up) <= 0.5 else ('bottom' if up > 0 else 'top'),
                fontsize=ring_fontsize, clip_on=False)
        start = end + 1
    for spoke in np.flatnonzero(antigens['vaccine_strain'].values):
        ax.plot(theta[spoke], 1.06 * max_value, 'o', ms=4, color=SUBTYPE_COLORS[antigens['subtype'].iloc[spoke]],
                clip_on=False)
    if title:
        ax.set_title(title, y=title_y, fontsize=title_fontsize)


def timepoint_handles():
    """Legend handles of the pre- and post-vaccination colours of the spider plots."""
    return [Patch(facecolor=color, edgecolor=color, alpha=0.4, label=f'{tp}-vaccination')
            for tp, color in TIMEPOINT_COLORS.items()]


# ------------------------------------------- sorted stacked bars (Figures 3A, 5A-C, 6A-B)
def immune_history_bars(ax, df, antigens, groups, ylim=None, ylabel='MFI', title=None, legend=True, legend_fontsize=8):
    """
    One stacked bar per sample, sorted by the total of the antigens given, coloured
    blue for strains older than the vaccine strain, red for the vaccine strain and
    green for later strains. Background bands mark the high (darker) and mid (lighter)
    response groups; the low group has a white background.

    Returns the number of samples drawn and the size of each response group.
    """
    vaccine_year = antigens.loc[antigens['vaccine_strain'], 'year'].iloc[0]
    older, newer = (antigens['year'] < vaccine_year).sum(), (antigens['year'] > vaccine_year).sum()
    colors = sns.color_palette('Blues', older) + [(0.98, 0.41, 0.29)] + sns.color_palette('Greens', newer)

    values = df[list(antigens.index)]
    values = values.loc[values.sum(axis=1).sort_values(ascending=False).index]

    n_high = (groups.loc[values.index] == 'high').sum()
    n_low = (groups.loc[values.index] == 'low').sum()
    ax.axvspan(-0.5, n_high - 0.5, color='dimgray', alpha=0.2, lw=0, zorder=0)
    ax.axvspan(n_high - 0.5, len(values) - n_low - 0.5, color='darkgray', alpha=0.2, lw=0, zorder=0)

    bottom = np.zeros(len(values))
    x = np.arange(len(values))
    for antigen, color in zip(antigens.index, colors):
        # each bar is outlined in its own colour: without the outline, neighbouring bars leave
        # hairline white gaps that wash the colours out when the panel is small
        ax.bar(x, values[antigen], bottom=bottom, color=color, edgecolor=color, linewidth=0.4, width=1.0,
               label=antigens.loc[antigen, 'strain'], zorder=2)
        bottom += values[antigen].values
    ax.set_xlim(-0.5, len(values) - 0.5)
    ax.set_xticks([])
    ax.set_xlabel('Subjects')
    ax.set_ylabel(ylabel)
    if ylim:
        ax.set_ylim(0, ylim)
    if title:
        ax.set_title(title)
    if legend:
        ax.legend(fontsize=legend_fontsize, loc='upper right', frameon=False, markerfirst=False, handlelength=1.6)
    return pd.Series({'n': len(values), 'high': int(n_high), 'mid': int(len(values) - n_high - n_low), 'low': int(n_low)})


# ---------------------------------------------- infection rate bars (Figures 5, 6, S16)
def infection_rate_bars(ax, groups, infected, order, colors, xlabel='', title=None, ylabel='Infection rate'):
    """
    Infection rate per response group with the percentage printed on each bar.
    Every pair of groups is compared with Fisher's exact test; significant pairs get a
    bracket with stars. Returns the table of rates (n, infected, rate per group) and the
    p-values of the three pairs.
    """
    rates = stats.infection_rates(groups, infected).reindex(order)
    ax.bar(order, rates['rate'], color=[colors[g] for g in order], width=0.8)
    for i, g in enumerate(order):
        rate = rates.loc[g, 'rate']
        if rate > 0.12:      # printed inside the bar; yellow on the dark bar of the first group
            ax.text(i, rate - 0.02, f'{rate:.0%}', ha='center', va='top',
                    color='yellow' if g == order[0] else 'black')
        else:
            ax.text(i, rate + 0.02, f'{rate:.0%}', ha='center', va='bottom')

    p_values, brackets = {}, []
    for a, b in [(order[0], order[1]), (order[1], order[2]), (order[0], order[2])]:
        p_values[(a, b)] = p = stats.fisher_test(groups, infected, a, b)
        if p <= 0.05:
            brackets.append((order.index(a), order.index(b), stats.stars(p)))
    ax.set_ylim(0, 1.0)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    add_brackets(ax, brackets, start=rates['rate'].max() + 0.02)
    ax.set_ylim(0, max(ax.get_ylim()[1], 1.2))
    ax.set_ylabel(ylabel)
    ax.set_xlabel(xlabel)
    if title:
        ax.set_title(title)
    return rates, p_values


def response_group_counts(ax, groups, infected, title=None, ylabel='BIH group count'):
    """
    Number of low and high responders among uninfected and infected subjects (Figure S15),
    with Fisher's exact p-value. Returns the 2 x 2 table of counts and the p-value.
    """
    counts = pd.crosstab(infected, groups).reindex(index=[0, 1], columns=['low', 'high'], fill_value=0)
    x = np.arange(2)
    for j, g in enumerate(['low', 'high']):
        ax.bar(x + (j - 0.5) * 0.4, counts[g], width=0.4, color=RESPONSE_COLORS[g], label=g)
    p = stats.fisher_test(groups, infected, 'low', 'high')
    ax.text(0.5, 0.95, f'Fisher p = {p:.4f}', ha='center', va='top', transform=ax.transAxes)
    ax.set_xticks(x)
    ax.set_xticklabels(['uninfected', 'infected'])
    ax.set_xlabel('Infection status')
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, 16)
    ax.set_yticks(np.arange(0, 15, 2))
    if title:
        ax.set_title(title)
    return counts, p


# -------------------------------------------- infected vs uninfected (Figures 2, S8)
def infection_boxplots(ax, df, column, arms, title=None, ylabel=None, ylim=None):
    """
    Box plots of one column for uninfected and infected subjects of each arm, with all
    points shown. Uninfected versus infected is compared per arm with the Wilcoxon
    rank-sum test; significant arms get a bracket with stars.

    Returns a table with one row per arm: group sizes, p-value, stars.
    """
    plot_df = df[df['arm'].isin(arms)]
    sns.boxplot(data=plot_df, x='arm', y=column, hue='infected', order=arms, hue_order=[0, 1],
                palette=INFECTION_COLORS, boxprops={'alpha': 0.4}, showfliers=False, linewidth=1, ax=ax)
    sns.stripplot(data=plot_df, x='arm', y=column, hue='infected', order=arms, hue_order=[0, 1],
                  palette=INFECTION_COLORS, dodge=True, size=4, alpha=0.9, edgecolor='black', linewidth=0.7, ax=ax)
    ax.legend_.remove()

    rows, brackets = [], []
    for i, arm in enumerate(arms):
        arm_rows = plot_df[plot_df['arm'] == arm]
        uninfected = arm_rows.loc[arm_rows['infected'] == 0, column]
        infected = arm_rows.loc[arm_rows['infected'] == 1, column]
        p = stats.unpaired_test(uninfected, infected)
        if p <= 0.05:
            brackets.append((i - 0.2, i + 0.2, stats.stars(p)))
        rows.append({'comparison': f'{ARM_LABELS[arm]}: uninfected vs infected', 'n': f'{len(uninfected)} vs {len(infected)}',
                     'test': 'Wilcoxon rank-sum', 'p': p, 'stars': stats.stars(p),
                     'detail': f'median {uninfected.median():g} vs {infected.median():g}'})
    if ylim:
        ax.set_ylim(ylim)
    add_brackets(ax, brackets, start=plot_df[column].max())
    ax.set_xticks(range(len(arms)))
    ax.set_xticklabels([ARM_LABELS[a] for a in arms])
    ax.set_xlabel('')
    ax.set_ylabel(ylabel if ylabel else '')
    if title:
        ax.set_title(title)
    return pd.DataFrame(rows)


def infection_handles():
    """Legend handles of the infection-status colours (boxes as drawn, without points)."""
    return [Patch(facecolor=color, alpha=0.4, edgecolor='black', label=INFECTION_LABELS[k])
            for k, color in INFECTION_COLORS.items()]


# ------------------------------------------------ serology titers (Figures 4, S12, S13)
def titer_boxplot(ax, titers, groups, assay, threshold):
    """
    Titers of one assay in the low and high response groups on a log scale, with the
    group means printed above the boxes and a dashed line at the protective threshold.
    The groups are compared with the Wilcoxon rank-sum test. Returns the group means,
    the p-value and the group sizes.
    """
    frame = pd.DataFrame({'group': groups, 'titer': titers}).dropna()
    frame = frame[frame['group'].isin(['low', 'high'])]
    order = ['low', 'high']
    ax.set_yscale('log')
    sns.stripplot(data=frame, x='group', y='titer', order=order, color='black', size=4, jitter=0.1, alpha=0.8, ax=ax)
    sns.boxplot(data=frame, x='group', y='titer', order=order, hue='group', hue_order=order, legend=False,
                palette={'low': RESPONSE_COLORS['low'], 'high': RESPONSE_COLORS['high']}, width=0.3,
                showfliers=False, linewidth=1, ax=ax)
    ax.axhline(threshold, ls='--', color='black', lw=1)
    means = frame.groupby('group')['titer'].mean()
    top = frame['titer'].max()
    for i, g in enumerate(order):
        ax.text(i, top * 1.4, f'{means[g]:.1f}', ha='center', va='bottom', fontsize='small')
    p = stats.unpaired_test(frame.loc[frame['group'] == 'low', 'titer'], frame.loc[frame['group'] == 'high', 'titer'])
    ax.set_ylim(top=top * 2.5)
    add_brackets(ax, [(0, 1, stats.stars(p) or 'ns')], start=top * 2.5)
    ax.set_xlabel('')
    ax.set_ylabel(f'{assay} titer')
    return means, p, frame['group'].value_counts()


def below_threshold_table(titers, groups, assays, thresholds):
    """
    Percentage of subjects below the protective titer in the low and high response
    groups, with Fisher's exact p-value (the tables of Figures 4C and S13C).
    """
    rows = []
    for assay in assays:
        below = titers[assay] < thresholds[assay]
        table = pd.crosstab(groups, below).reindex(index=['low', 'high'], columns=[True, False], fill_value=0)
        p = stats.fisher_test(groups, below.astype(int), 'low', 'high')
        rows.append({'Titer': f'{assay} < {thresholds[assay]}',
                     'Low': f"{table.loc['low', True] / table.loc['low'].sum():.0%}",
                     'High': f"{table.loc['high', True] / table.loc['high'].sum():.0%}",
                     "Fisher's test p value": f'{p:.2g}'})
    return pd.DataFrame(rows).set_index('Titer')


def titer_summary_tables(titers, groups_by_subtype, assays, thresholds):
    """
    Two tables comparing serology titers between low and high response groups, for
    several response-group definitions (Figures S12B and S12C):

    * means: mean titer in the low and high groups with the Wilcoxon rank-sum statistic and p-value;
    * below: percentage of subjects below the protective titer in each group with Fisher's exact p-value.
    """
    means, below = [], []
    for name, groups in groups_by_subtype.items():
        for assay in assays:
            low = titers.loc[groups.index[groups == 'low'], assay]
            high = titers.loc[groups.index[groups == 'high'], assay]
            statistic, p = stats.rank_sum(low, high)
            means.append({'BIH groups': name, 'Sero Stat': assay, 'Low BIH mean titer': round(low.mean(), 2),
                          'High BIH mean titer': round(high.mean(), 2), 'Rho (RankSum)': round(statistic, 2),
                          'p (RankSum)': round(p, 4)})
            is_low = (titers.loc[groups.index, assay] < thresholds[assay]).astype(int)
            below.append({'BIH groups': name, 'Sero Stat': assay, 'Threshold for low titers': thresholds[assay],
                          '% low titers in low-BIH group': f'{(low < thresholds[assay]).mean():.0%}',
                          '% low titers in high-BIH group': f'{(high < thresholds[assay]).mean():.0%}',
                          'p (Fisher)': round(stats.fisher_test(groups, is_low, 'low', 'high'), 4)})
    return pd.DataFrame(means), pd.DataFrame(below)


def table_panel(ax, table, fontsize=8, col_widths=None, bold_cells=(), row_height=1.5):
    """
    Draw a DataFrame as a table filling an axes (Figures 4C, S12B-C, S13C). The header row is
    bold; ``bold_cells`` is a list of (row, column) positions of body cells to print in bold.
    """
    ax.axis('off')
    drawn = ax.table(cellText=table.astype(str).values, colLabels=list(table.columns), loc='center', cellLoc='center',
                     colWidths=col_widths)
    drawn.auto_set_font_size(False)
    drawn.set_fontsize(fontsize)
    drawn.scale(1, row_height)
    for (row, column), cell in drawn.get_celld().items():
        cell.set_linewidth(0.6)
        if row == 0 or (row - 1, column) in bold_cells:
            cell.set_text_props(fontweight='bold')
    return drawn


# --------------------------------------------- correlation plots (Figures 4A, S10-S12, S14)
def correlation_pairgrid(figure, gridspec, frame, annotation_fontsize=9):
    """
    Pairwise scatter plots of the columns of ``frame`` (lower triangle) with a regression
    line and the Spearman correlation, and a density estimate of every column on the
    diagonal. Values are log10 transformed and every axis label says so: '<column> (log)'.

    ``gridspec`` is an n x n GridSpec of ``figure``, n being the number of columns.
    Correlations above 0.5 are printed in bold. Returns a table of r, p and n per pair.
    """
    values = np.log10(frame)
    columns = list(frame.columns)
    labels = {c: f'{c} (log)' for c in columns}
    n = len(columns)
    axes = {}
    for j, column in enumerate(columns):                        # diagonal first: it sets the x-range of its column
        ax = axes[(j, j)] = figure.add_subplot(gridspec[j, j])
        sns.kdeplot(x=values[column], fill=True, color=SCATTER_COLOR, ax=ax)
        ax.set_ylabel('')
        ax.set_yticks([])
        sns.despine(ax=ax, left=True)
    rows = []
    for i, y_column in enumerate(columns):
        for j, x_column in enumerate(columns[:i]):
            ax = axes[(i, j)] = figure.add_subplot(gridspec[i, j])
            sns.regplot(x=values[x_column], y=values[y_column], ax=ax, color=SCATTER_COLOR,
                        scatter_kws={'alpha': 0.6, 's': 15})
            ax.set_xlim(axes[(j, j)].get_xlim())
            r, p = stats.spearman(values[x_column], values[y_column])
            ax.annotate(f'r={r:.2f}\np={p:.3e}', xy=(0.05, 0.97), xycoords='axes fraction', va='top',
                        fontsize=annotation_fontsize, fontweight='bold' if r > 0.5 else 'normal',
                        bbox={'facecolor': 'white', 'alpha': 0.75, 'linewidth': 0, 'pad': 1.5})   # readable over points
            rows.append({'comparison': f'{y_column} vs {x_column}', 'n': len(values), 'test': 'Spearman',
                         'statistic': r, 'p': p, 'stars': stats.stars(p)})
            sns.despine(ax=ax)
    for (i, j), ax in axes.items():
        ax.set_xlabel(labels[columns[j]] if i == n - 1 else '')
        if i < n - 1:
            ax.tick_params(labelbottom=False)
        if i != j:
            ax.set_ylabel(labels[columns[i]] if j == 0 else '')
            if j > 0:
                ax.tick_params(labelleft=False)
    return pd.DataFrame(rows)


def correlation_scatter(ax, x, y, xlabel, ylabel, title=None, annotation_fontsize=10):
    """
    Scatter plot with a regression line (and its 95% confidence band) and the Spearman
    correlation printed in the top left corner. Returns r, p and the number of points.
    """
    sns.regplot(x=x, y=y, ax=ax, color=SCATTER_COLOR, scatter_kws={'s': 20, 'alpha': 0.7})
    r, p = stats.spearman(x, y)
    ax.annotate(f'r = {r:.2f}\np = {p:.2e}', xy=(0.05, 0.85), xycoords='axes fraction', fontsize=annotation_fontsize,
                bbox={'facecolor': 'white', 'alpha': 0.75, 'linewidth': 0, 'pad': 1.5})           # readable over points
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title)
    return r, p, len(x)


def spearman_bars(ax, table, star_fontsize=8):
    """
    Horizontal bars of Spearman correlations by variable and isotype with significance
    stars beside each bar (Figure 3E). ``table`` has columns variable, isotype, r, p.
    """
    variables = list(dict.fromkeys(table['variable']))
    for isotype in ['IgA', 'IgG']:
        rows = table[table['isotype'] == isotype].set_index('variable').loc[variables]
        y = np.arange(len(variables)) + (0.2 if isotype == 'IgA' else -0.2)
        ax.barh(y, rows['r'], height=0.4, color=ISOTYPE_COLORS[isotype], label=isotype)
        for yi, (r, p) in zip(y, zip(rows['r'], rows['p'])):
            ax.text(r + 0.01, yi, stats.extended_stars(p), va='center', fontsize=star_fontsize)
    ax.set_yticks(np.arange(len(variables)))
    ax.set_yticklabels(variables)
    ax.set_ylim(len(variables) + 0.4, -0.6)          # inverted, with an empty strip below the last bar
    ax.set_xlim(0, 1.2)
    ax.set_xticks(np.arange(0, 1.01, 0.2))
    ax.set_xlabel('Spearman r')
    ax.legend(loc='lower right', ncol=2, frameon=True, fontsize=8, borderpad=0.4)


# ------------------------------------------------------------ forest plots (Figures 2E, 7)
def forest_plot(ax, table, row_order, arms=tuple(FOREST_STYLE), value_fontsize=8):
    """
    Odds ratios with 95% confidence intervals per marker (rows) and arm.

    ``table`` has columns label, arm, OR, ci_low, ci_high. Within every marker the arms are
    drawn top to bottom in the order of ``arms`` (default Placebo, LAIV, TIV), and the odds
    ratio with its interval is printed to the right of the frame on the same line.
    """
    offsets = {arm: offset for arm, offset in zip(arms, [0.25, 0.0, -0.25])}
    for i, label in enumerate(row_order):
        y0 = len(row_order) - 1 - i
        for arm in arms:
            row = table[(table['label'] == label) & (table['arm'] == arm)]
            if row.empty:
                continue
            row = row.iloc[0]
            y = y0 + offsets[arm]
            color, marker = FOREST_STYLE[arm]
            ax.hlines(y, row['ci_low'], row['ci_high'], color='black', lw=1.2)
            ax.plot(row['OR'], y, marker=marker, color=color, ms=7, ls='none')
            # the numbers a fixed 6% of the axis width to the right of the frame (x in axes fraction, y in data)
            ax.text(1.06, y, f"{row['OR']:g} ({row['ci_low']:g}, {row['ci_high']:g})", va='center', fontsize=value_fontsize,
                    transform=ax.get_yaxis_transform(), clip_on=False)
    ax.axvline(1, ls='--', color='gray', lw=1)
    ax.set_yticks(range(len(row_order)))
    ax.set_yticklabels(row_order[::-1])
    ax.set_ylim(-0.6, len(row_order) - 0.4)
    ax.set_xlim(-0.2, table['ci_high'].max() + 0.1)
    ax.set_xlabel('Odds ratio (95% CI)')
