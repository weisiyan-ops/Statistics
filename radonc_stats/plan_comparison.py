"""
Plan Comparison Module
======================

Functions for paired treatment plan analysis, Bland-Altman plots,
and DVH comparison for techniques like IMRT vs VMAT.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt


@dataclass
class PairedComparisonResult:
    """Results from paired plan comparison."""

    variable: str
    plan1_name: str
    plan2_name: str
    n: int
    plan1_mean: float
    plan1_std: float
    plan2_mean: float
    plan2_std: float
    mean_diff: float
    std_diff: float
    ci_lower: float
    ci_upper: float
    test_statistic: float
    pvalue: float
    test_name: str
    effect_size: float | None = None


@dataclass
class BlandAltmanResult:
    """Results from Bland-Altman analysis."""

    mean_diff: float
    std_diff: float
    loa_lower: float
    loa_upper: float
    ci_mean_diff: tuple[float, float]
    ci_loa_lower: tuple[float, float]
    ci_loa_upper: tuple[float, float]
    n: int
    percent_within_loa: float


def paired_comparison(
    df: pd.DataFrame,
    plan1_col: str,
    plan2_col: str,
    variable_name: str | None = None,
    method: Literal["auto", "ttest", "wilcoxon"] = "auto",
    normality_alpha: float = 0.05,
) -> PairedComparisonResult:
    """
    Perform paired comparison between two treatment plans.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame with paired measurements.
    plan1_col : str
        Column name for plan 1 values.
    plan2_col : str
        Column name for plan 2 values.
    variable_name : str, optional
        Name of the variable being compared.
    method : {'auto', 'ttest', 'wilcoxon'}, default 'auto'
        Statistical test method. 'auto' selects based on normality.
    normality_alpha : float, default 0.05
        Significance level for normality test.

    Returns
    -------
    PairedComparisonResult
        Comparison results with test statistics and confidence intervals.
    """
    data = df[[plan1_col, plan2_col]].dropna()
    x1 = data[plan1_col].values
    x2 = data[plan2_col].values
    diff = x1 - x2
    n = len(diff)

    if variable_name is None:
        variable_name = f"{plan1_col} vs {plan2_col}"

    # Check normality of differences if auto
    if method == "auto":
        if n >= 3:
            _, normality_p = stats.shapiro(diff[:min(5000, n)])
            method = "ttest" if normality_p > normality_alpha else "wilcoxon"
        else:
            method = "ttest"

    # Perform test
    if method == "ttest":
        stat, pvalue = stats.ttest_rel(x1, x2)
        test_name = "Paired t-test"
        # Cohen's d for paired samples
        effect_size = diff.mean() / diff.std() if diff.std() > 0 else 0
    else:
        stat, pvalue = stats.wilcoxon(x1, x2)
        test_name = "Wilcoxon signed-rank test"
        # Rank-biserial correlation
        n_nonzero = np.sum(diff != 0)
        effect_size = 1 - (2 * stat) / (n_nonzero * (n_nonzero + 1) / 2) if n_nonzero > 0 else 0

    # 95% CI for mean difference
    se = diff.std() / np.sqrt(n)
    t_crit = stats.t.ppf(0.975, n - 1)
    ci_lower = diff.mean() - t_crit * se
    ci_upper = diff.mean() + t_crit * se

    return PairedComparisonResult(
        variable=variable_name,
        plan1_name=plan1_col,
        plan2_name=plan2_col,
        n=n,
        plan1_mean=float(x1.mean()),
        plan1_std=float(x1.std()),
        plan2_mean=float(x2.mean()),
        plan2_std=float(x2.std()),
        mean_diff=float(diff.mean()),
        std_diff=float(diff.std()),
        ci_lower=float(ci_lower),
        ci_upper=float(ci_upper),
        test_statistic=float(stat),
        pvalue=float(pvalue),
        test_name=test_name,
        effect_size=float(effect_size),
    )


def bland_altman(
    df: pd.DataFrame,
    method1_col: str,
    method2_col: str,
    confidence: float = 0.95,
) -> BlandAltmanResult:
    """
    Perform Bland-Altman analysis for method agreement.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    method1_col : str
        Column name for method 1 values.
    method2_col : str
        Column name for method 2 values.
    confidence : float, default 0.95
        Confidence level for intervals.

    Returns
    -------
    BlandAltmanResult
        Bland-Altman analysis results.
    """
    data = df[[method1_col, method2_col]].dropna()
    x1 = data[method1_col].values
    x2 = data[method2_col].values

    n = len(x1)
    diff = x1 - x2
    mean_diff = diff.mean()
    std_diff = diff.std()

    # Limits of agreement (1.96 * SD for 95%)
    z = stats.norm.ppf((1 + confidence) / 2)
    loa_lower = mean_diff - z * std_diff
    loa_upper = mean_diff + z * std_diff

    # Confidence intervals for mean difference and LOA
    se_mean = std_diff / np.sqrt(n)
    t_crit = stats.t.ppf((1 + confidence) / 2, n - 1)

    ci_mean_diff = (
        mean_diff - t_crit * se_mean,
        mean_diff + t_crit * se_mean,
    )

    # SE for LOA (approximate)
    se_loa = np.sqrt(3 * std_diff**2 / n)
    ci_loa_lower = (
        loa_lower - t_crit * se_loa,
        loa_lower + t_crit * se_loa,
    )
    ci_loa_upper = (
        loa_upper - t_crit * se_loa,
        loa_upper + t_crit * se_loa,
    )

    # Percentage within LOA
    within_loa = np.sum((diff >= loa_lower) & (diff <= loa_upper))
    percent_within = within_loa / n * 100

    return BlandAltmanResult(
        mean_diff=float(mean_diff),
        std_diff=float(std_diff),
        loa_lower=float(loa_lower),
        loa_upper=float(loa_upper),
        ci_mean_diff=ci_mean_diff,
        ci_loa_lower=ci_loa_lower,
        ci_loa_upper=ci_loa_upper,
        n=n,
        percent_within_loa=float(percent_within),
    )


def bland_altman_plot(
    df: pd.DataFrame | None = None,
    method1_col: str | None = None,
    method2_col: str | None = None,
    result: BlandAltmanResult | None = None,
    ax: plt.Axes | None = None,
    title: str = "Bland-Altman Plot",
    xlabel: str = "Mean of Two Methods",
    ylabel: str = "Difference (Method 1 - Method 2)",
    show_ci: bool = True,
    figsize: tuple[float, float] = (8, 6),
    **kwargs: Any,
) -> plt.Axes:
    """
    Create Bland-Altman plot.

    Parameters
    ----------
    df : pd.DataFrame, optional
        Input DataFrame.
    method1_col : str, optional
        Column for method 1.
    method2_col : str, optional
        Column for method 2.
    result : BlandAltmanResult, optional
        Pre-computed Bland-Altman result.
    ax : matplotlib.axes.Axes, optional
        Axes to plot on.
    title : str, default 'Bland-Altman Plot'
        Plot title.
    xlabel : str
        X-axis label.
    ylabel : str
        Y-axis label.
    show_ci : bool, default True
        Show confidence intervals for LOA.
    figsize : tuple, default (8, 6)
        Figure size.
    **kwargs
        Additional plotting arguments.

    Returns
    -------
    matplotlib.axes.Axes
        The axes with the plot.
    """
    if result is None:
        if df is None or method1_col is None or method2_col is None:
            raise ValueError("Either result or (df, method1_col, method2_col) required")
        result = bland_altman(df, method1_col, method2_col)
        data = df[[method1_col, method2_col]].dropna()
        x1 = data[method1_col].values
        x2 = data[method2_col].values
    else:
        if df is not None and method1_col is not None and method2_col is not None:
            data = df[[method1_col, method2_col]].dropna()
            x1 = data[method1_col].values
            x2 = data[method2_col].values
        else:
            raise ValueError("Data required for plotting")

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)

    # Calculate means and differences
    means = (x1 + x2) / 2
    diffs = x1 - x2

    # Scatter plot
    ax.scatter(means, diffs, alpha=0.6, **kwargs)

    # Mean difference line
    ax.axhline(y=result.mean_diff, color="blue", linestyle="-", linewidth=1.5,
               label=f"Mean: {result.mean_diff:.2f}")

    # Limits of agreement
    ax.axhline(y=result.loa_upper, color="red", linestyle="--", linewidth=1.5,
               label=f"+1.96 SD: {result.loa_upper:.2f}")
    ax.axhline(y=result.loa_lower, color="red", linestyle="--", linewidth=1.5,
               label=f"-1.96 SD: {result.loa_lower:.2f}")

    # Zero line
    ax.axhline(y=0, color="gray", linestyle=":", alpha=0.5)

    # Confidence intervals
    if show_ci:
        ax.fill_between(
            ax.get_xlim(),
            [result.ci_loa_lower[0]] * 2,
            [result.ci_loa_lower[1]] * 2,
            alpha=0.1, color="red"
        )
        ax.fill_between(
            ax.get_xlim(),
            [result.ci_loa_upper[0]] * 2,
            [result.ci_loa_upper[1]] * 2,
            alpha=0.1, color="red"
        )
        ax.fill_between(
            ax.get_xlim(),
            [result.ci_mean_diff[0]] * 2,
            [result.ci_mean_diff[1]] * 2,
            alpha=0.1, color="blue"
        )

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(loc="upper right")

    return ax


def dvh_comparison(
    df: pd.DataFrame,
    plan1_prefix: str,
    plan2_prefix: str,
    metrics: list[str],
    plan1_name: str = "Plan 1",
    plan2_name: str = "Plan 2",
) -> pd.DataFrame:
    """
    Compare DVH metrics between two treatment plans.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame with DVH metrics.
    plan1_prefix : str
        Column prefix for plan 1 metrics (e.g., 'IMRT_').
    plan2_prefix : str
        Column prefix for plan 2 metrics (e.g., 'VMAT_').
    metrics : list of str
        List of metric names (without prefix).
    plan1_name : str, default 'Plan 1'
        Display name for plan 1.
    plan2_name : str, default 'Plan 2'
        Display name for plan 2.

    Returns
    -------
    pd.DataFrame
        Comparison table with statistics for each metric.
    """
    results = []

    for metric in metrics:
        plan1_col = f"{plan1_prefix}{metric}"
        plan2_col = f"{plan2_prefix}{metric}"

        if plan1_col not in df.columns or plan2_col not in df.columns:
            continue

        comparison = paired_comparison(df, plan1_col, plan2_col, metric)

        results.append(
            {
                "Metric": metric,
                f"{plan1_name} Mean (SD)": f"{comparison.plan1_mean:.2f} ({comparison.plan1_std:.2f})",
                f"{plan2_name} Mean (SD)": f"{comparison.plan2_mean:.2f} ({comparison.plan2_std:.2f})",
                "Difference (95% CI)": f"{comparison.mean_diff:.2f} ({comparison.ci_lower:.2f} to {comparison.ci_upper:.2f})",
                "p-value": comparison.pvalue,
                "Test": comparison.test_name,
            }
        )

    result_df = pd.DataFrame(results)

    # Format p-values
    result_df["p-value"] = result_df["p-value"].apply(
        lambda p: "<0.001" if p < 0.001 else f"{p:.3f}"
    )

    return result_df


def summary_table(
    df: pd.DataFrame,
    plan1_cols: list[str],
    plan2_cols: list[str],
    metric_names: list[str] | None = None,
    plan1_name: str = "Plan 1",
    plan2_name: str = "Plan 2",
) -> pd.DataFrame:
    """
    Create summary comparison table for multiple DVH metrics.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    plan1_cols : list of str
        Column names for plan 1 metrics.
    plan2_cols : list of str
        Column names for plan 2 metrics.
    metric_names : list of str, optional
        Display names for metrics.
    plan1_name : str, default 'Plan 1'
        Display name for plan 1.
    plan2_name : str, default 'Plan 2'
        Display name for plan 2.

    Returns
    -------
    pd.DataFrame
        Summary table.
    """
    if metric_names is None:
        metric_names = plan1_cols

    if len(plan1_cols) != len(plan2_cols) or len(plan1_cols) != len(metric_names):
        raise ValueError("plan1_cols, plan2_cols, and metric_names must have same length")

    results = []

    for plan1_col, plan2_col, name in zip(plan1_cols, plan2_cols, metric_names):
        comparison = paired_comparison(df, plan1_col, plan2_col, name)

        results.append(
            {
                "Metric": name,
                plan1_name: f"{comparison.plan1_mean:.2f} ± {comparison.plan1_std:.2f}",
                plan2_name: f"{comparison.plan2_mean:.2f} ± {comparison.plan2_std:.2f}",
                "Diff": f"{comparison.mean_diff:.2f}",
                "95% CI": f"[{comparison.ci_lower:.2f}, {comparison.ci_upper:.2f}]",
                "p": "<0.001" if comparison.pvalue < 0.001 else f"{comparison.pvalue:.3f}",
            }
        )

    return pd.DataFrame(results)


def multi_comparison_plot(
    df: pd.DataFrame,
    plan1_cols: list[str],
    plan2_cols: list[str],
    metric_names: list[str] | None = None,
    plan1_name: str = "Plan 1",
    plan2_name: str = "Plan 2",
    figsize: tuple[float, float] | None = None,
    **kwargs: Any,
) -> tuple[plt.Figure, np.ndarray]:
    """
    Create multi-panel comparison plot with box plots and Bland-Altman.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    plan1_cols : list of str
        Plan 1 column names.
    plan2_cols : list of str
        Plan 2 column names.
    metric_names : list of str, optional
        Display names for metrics.
    plan1_name : str, default 'Plan 1'
        Plan 1 display name.
    plan2_name : str, default 'Plan 2'
        Plan 2 display name.
    figsize : tuple, optional
        Figure size.
    **kwargs
        Additional plotting arguments.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure.
    axes : ndarray of Axes
        Array of axes.
    """
    if metric_names is None:
        metric_names = plan1_cols

    n_metrics = len(plan1_cols)
    if figsize is None:
        figsize = (4 * n_metrics, 4)

    fig, axes = plt.subplots(1, n_metrics, figsize=figsize)
    if n_metrics == 1:
        axes = [axes]

    for i, (p1_col, p2_col, name) in enumerate(zip(plan1_cols, plan2_cols, metric_names)):
        ax = axes[i]
        data = df[[p1_col, p2_col]].dropna()

        # Create box plot
        box_data = [data[p1_col].values, data[p2_col].values]
        bp = ax.boxplot(box_data, labels=[plan1_name, plan2_name], patch_artist=True)

        # Color boxes
        colors = ["lightblue", "lightgreen"]
        for patch, color in zip(bp["boxes"], colors):
            patch.set_facecolor(color)

        # Add individual points
        for j, (col, color) in enumerate(zip([p1_col, p2_col], ["blue", "green"])):
            x = np.random.normal(j + 1, 0.04, size=len(data))
            ax.scatter(x, data[col], alpha=0.4, color=color, s=20)

        # Connect paired points
        for idx in range(len(data)):
            ax.plot(
                [1, 2],
                [data[p1_col].iloc[idx], data[p2_col].iloc[idx]],
                "k-",
                alpha=0.1,
                linewidth=0.5,
            )

        # Add p-value
        comparison = paired_comparison(df, p1_col, p2_col, name)
        pval_text = "p < 0.001" if comparison.pvalue < 0.001 else f"p = {comparison.pvalue:.3f}"
        ax.text(
            0.5, 0.95, pval_text, transform=ax.transAxes,
            ha="center", va="top", fontsize=10,
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.8)
        )

        ax.set_ylabel(name)
        ax.set_title(name)

    plt.tight_layout()
    return fig, np.array(axes)


def correlation_comparison(
    df: pd.DataFrame,
    plan1_col: str,
    plan2_col: str,
    ax: plt.Axes | None = None,
    figsize: tuple[float, float] = (6, 6),
    **kwargs: Any,
) -> plt.Axes:
    """
    Create correlation plot comparing two plans.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    plan1_col : str
        Plan 1 column.
    plan2_col : str
        Plan 2 column.
    ax : matplotlib.axes.Axes, optional
        Axes to plot on.
    figsize : tuple, default (6, 6)
        Figure size.
    **kwargs
        Additional plotting arguments.

    Returns
    -------
    matplotlib.axes.Axes
        The axes with the plot.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)

    data = df[[plan1_col, plan2_col]].dropna()
    x = data[plan1_col].values
    y = data[plan2_col].values

    # Scatter plot
    ax.scatter(x, y, alpha=0.6, **kwargs)

    # Identity line
    lims = [
        min(x.min(), y.min()),
        max(x.max(), y.max()),
    ]
    ax.plot(lims, lims, "k--", alpha=0.5, label="Identity")

    # Regression line
    slope, intercept, r, p, se = stats.linregress(x, y)
    x_line = np.array(lims)
    y_line = slope * x_line + intercept
    ax.plot(x_line, y_line, "r-", alpha=0.8, label=f"r = {r:.3f}")

    # Correlation coefficient annotation
    ax.text(
        0.05, 0.95,
        f"r = {r:.3f}\np {'< 0.001' if p < 0.001 else f'= {p:.3f}'}",
        transform=ax.transAxes,
        va="top",
        fontsize=10,
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
    )

    ax.set_xlabel(plan1_col)
    ax.set_ylabel(plan2_col)
    ax.legend(loc="lower right")
    ax.set_aspect("equal")

    return ax
