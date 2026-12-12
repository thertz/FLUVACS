"""
Statistical tests used in the figures.

The tests are the ones reported in the paper: Wilcoxon signed-rank test for
pre- versus post-vaccination samples of the same subjects, Wilcoxon rank-sum
test between independent groups, Fisher's exact test for infection counts,
and Spearman correlation.
"""
import numpy as np
import pandas as pd
import scipy.stats


def stars(p):
    """Significance stars: * p<=0.05, ** p<=0.01, *** p<=0.001, **** p<=0.0001."""
    for threshold, text in [(1e-4, '****'), (1e-3, '***'), (1e-2, '**'), (0.05, '*')]:
        if p <= threshold:
            return text
    return ''


def extended_stars(p):
    """Stars down to p<=1e-8 (up to eight stars), as used in Figure 3E."""
    for exponent in range(8, 1, -1):
        if p <= 10 ** -exponent:
            return '*' * exponent
    return '*' if p <= 0.05 else ''


def paired_test(df, column, arm, return_n=False):
    """
    Wilcoxon signed-rank p-value comparing pre and post samples of the subjects of one arm.
    With ``return_n=True`` the number of paired subjects is returned as well: (p, n).
    """
    rows = df[df['arm'] == arm]
    pre = rows[rows['timepoint'] == 'Pre'].set_index('subject')[column]
    post = rows[rows['timepoint'] == 'Post'].set_index('subject')[column]
    subjects = pre.index.intersection(post.index)
    p = scipy.stats.wilcoxon(pre[subjects], post[subjects]).pvalue
    return (p, len(subjects)) if return_n else p


def rank_sum(x, y):
    """Wilcoxon rank-sum statistic and p-value between two independent samples."""
    result = scipy.stats.ranksums(x, y)
    return result.statistic, result.pvalue


def unpaired_test(x, y):
    """Wilcoxon rank-sum p-value between two independent samples."""
    return rank_sum(x, y)[1]


def spearman(x, y):
    """Spearman correlation coefficient and p-value."""
    result = scipy.stats.spearmanr(x, y)
    return result.statistic, result.pvalue


def response_groups(values):
    """
    Split samples into 'low' (below the 25th percentile), 'high' (above the 75th)
    and 'mid' (the rest) by the value of one variable.
    """
    low, high = values.quantile([0.25, 0.75])
    groups = pd.Series('mid', index=values.index)
    groups[values < low] = 'low'
    groups[values > high] = 'high'
    return groups


def infection_rates(groups, infected):
    """Number of subjects, number infected and infection rate per response group."""
    table = pd.DataFrame({'group': groups, 'infected': infected})
    summary = table.groupby('group')['infected'].agg(n='size', infected='sum')
    summary['rate'] = summary['infected'] / summary['n']
    return summary


def fisher_test(groups, infected, group_a, group_b):
    """Fisher's exact p-value comparing infection counts of two response groups."""
    counts = pd.crosstab(groups, infected).reindex(columns=[0, 1], fill_value=0)
    return scipy.stats.fisher_exact(counts.loc[[group_a, group_b]].values).pvalue


def spearman_pre_post(df, column, arm):
    """Spearman correlation between the pre and post values of the subjects of one arm."""
    rows = df[df['arm'] == arm]
    pre = rows[rows['timepoint'] == 'Pre'].set_index('subject')[column]
    post = rows[rows['timepoint'] == 'Post'].set_index('subject')[column]
    subjects = pre.index.intersection(post.index)
    return spearman(pre[subjects], post[subjects])
