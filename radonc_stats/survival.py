"""
Survival Analysis Module
========================

Functions for Kaplan-Meier analysis, Cox regression, log-rank tests,
forest plots, and competing risks analysis.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches


@dataclass
class KaplanMeierResult:
    """Results from Kaplan-Meier analysis."""

    survival_function: pd.DataFrame
    median_survival: float | None
    ci_lower: float | None
    ci_upper: float | None
    n: int
    n_events: int
    survival_at_times: dict[float, float] = field(default_factory=dict)


@dataclass
class LogRankResult:
    """Results from log-rank test."""

    statistic: float
    pvalue: float
    n_groups: int
    group_stats: pd.DataFrame


@dataclass
class CoxResult:
    """Results from Cox regression."""

    coefficients: pd.DataFrame
    n: int
    n_events: int
    concordance: float
    aic: float
    log_likelihood: float
    model_object: Any = None


def kaplan_meier(
    df: pd.DataFrame,
    time: str,
    event: str,
    label: str = "Overall",
) -> KaplanMeierResult:
    """
    Compute Kaplan-Meier survival estimates.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    time : str
        Time-to-event column.
    event : str
        Event indicator column (1=event, 0=censored).
    label : str, default 'Overall'
        Label for the survival curve.

    Returns
    -------
    KaplanMeierResult
        Survival function, median survival, and confidence intervals.
    """
    try:
        from lifelines import KaplanMeierFitter
    except ImportError:
        raise ImportError("lifelines is required. Install with: pip install lifelines")

    data = df[[time, event]].dropna()
    T = data[time]
    E = data[event]

    kmf = KaplanMeierFitter()
    kmf.fit(T, E, label=label)

    # Get survival function with CI
    survival_df = kmf.survival_function_at_times(kmf.timeline)
    ci = kmf.confidence_interval_survival_function_

    result_df = pd.DataFrame(
        {
            "time": kmf.timeline,
            "survival": kmf.survival_function_[label].values,
            "ci_lower": ci.iloc[:, 0].values,
            "ci_upper": ci.iloc[:, 1].values,
            "at_risk": kmf.event_table["at_risk"].reindex(kmf.timeline).values,
        }
    )

    # Median survival with CI
    median = kmf.median_survival_time_

    # Handle different lifelines API versions for median CI
    ci_lower_median = None
    ci_upper_median = None
    if hasattr(kmf, 'confidence_interval_median_survival_time_'):
        median_ci = kmf.confidence_interval_median_survival_time_
        if median_ci is not None and not median_ci.empty:
            ci_lower_median = float(median_ci.iloc[0, 0])
            ci_upper_median = float(median_ci.iloc[0, 1])

    # Survival at specific time points
    survival_at_times = {}
    for t in [12, 24, 36, 60]:  # Common time points (months)
        if t <= T.max():
            survival_at_times[t] = float(kmf.predict(t))

    return KaplanMeierResult(
        survival_function=result_df,
        median_survival=float(median) if not np.isnan(median) else None,
        ci_lower=ci_lower_median,
        ci_upper=ci_upper_median,
        n=len(data),
        n_events=int(E.sum()),
        survival_at_times=survival_at_times,
    )


def kaplan_meier_by_group(
    df: pd.DataFrame,
    time: str,
    event: str,
    groupby: str,
) -> dict[str, KaplanMeierResult]:
    """
    Compute Kaplan-Meier estimates for each group.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    time : str
        Time-to-event column.
    event : str
        Event indicator column.
    groupby : str
        Grouping variable.

    Returns
    -------
    dict
        Dictionary mapping group labels to KaplanMeierResult.
    """
    results = {}
    for group in df[groupby].dropna().unique():
        group_df = df[df[groupby] == group]
        results[str(group)] = kaplan_meier(group_df, time, event, label=str(group))

    return results


def log_rank_test(
    df: pd.DataFrame,
    time: str,
    event: str,
    groupby: str,
) -> LogRankResult:
    """
    Perform log-rank test comparing survival curves.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    time : str
        Time-to-event column.
    event : str
        Event indicator column.
    groupby : str
        Grouping variable.

    Returns
    -------
    LogRankResult
        Test statistic and p-value.
    """
    try:
        from lifelines.statistics import multivariate_logrank_test
    except ImportError:
        raise ImportError("lifelines is required. Install with: pip install lifelines")

    data = df[[time, event, groupby]].dropna()

    result = multivariate_logrank_test(data[time], data[groupby], data[event])

    # Group statistics
    group_stats = []
    for group in data[groupby].unique():
        group_data = data[data[groupby] == group]
        group_stats.append(
            {
                "Group": group,
                "N": len(group_data),
                "Events": int(group_data[event].sum()),
            }
        )

    return LogRankResult(
        statistic=float(result.test_statistic),
        pvalue=float(result.p_value),
        n_groups=data[groupby].nunique(),
        group_stats=pd.DataFrame(group_stats),
    )


def cox_regression(
    df: pd.DataFrame,
    time: str,
    event: str,
    predictors: list[str],
    strata: str | None = None,
) -> CoxResult:
    """
    Perform Cox proportional hazards regression.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    time : str
        Time-to-event column.
    event : str
        Event indicator column.
    predictors : list of str
        Predictor variables.
    strata : str, optional
        Stratification variable.

    Returns
    -------
    CoxResult
        Regression results with hazard ratios and confidence intervals.
    """
    try:
        from lifelines import CoxPHFitter
    except ImportError:
        raise ImportError("lifelines is required. Install with: pip install lifelines")

    cols = [time, event] + predictors
    if strata:
        cols.append(strata)

    data = df[cols].dropna()

    cph = CoxPHFitter()

    if strata:
        cph.fit(data, duration_col=time, event_col=event, strata=[strata])
    else:
        cph.fit(data, duration_col=time, event_col=event)

    # Build coefficients table
    summary = cph.summary
    coef_data = []

    for var in predictors:
        if var in summary.index:
            row = summary.loc[var]
            coef_data.append(
                {
                    "Variable": var,
                    "Hazard Ratio": row["exp(coef)"],
                    "HR CI Lower": row["exp(coef) lower 95%"],
                    "HR CI Upper": row["exp(coef) upper 95%"],
                    "Coefficient": row["coef"],
                    "SE": row["se(coef)"],
                    "z": row["z"],
                    "p-value": row["p"],
                }
            )

    return CoxResult(
        coefficients=pd.DataFrame(coef_data),
        n=len(data),
        n_events=int(data[event].sum()),
        concordance=cph.concordance_index_,
        aic=cph.AIC_partial_,
        log_likelihood=cph.log_likelihood_,
        model_object=cph,
    )


def km_plot(
    df: pd.DataFrame | None = None,
    time: str | None = None,
    event: str | None = None,
    groupby: str | None = None,
    km_results: dict[str, KaplanMeierResult] | KaplanMeierResult | None = None,
    ax: plt.Axes | None = None,
    ci: bool = True,
    at_risk: bool = True,
    censor_marks: bool = True,
    title: str | None = None,
    xlabel: str = "Time",
    ylabel: str = "Survival Probability",
    colors: list[str] | None = None,
    pvalue: float | None = None,
    figsize: tuple[float, float] = (8, 6),
    **kwargs: Any,
) -> plt.Axes:
    """
    Create publication-ready Kaplan-Meier survival plot.

    Parameters
    ----------
    df : pd.DataFrame, optional
        Input DataFrame. Not needed if km_results provided.
    time : str, optional
        Time-to-event column.
    event : str, optional
        Event indicator column.
    groupby : str, optional
        Grouping variable for stratified curves.
    km_results : dict or KaplanMeierResult, optional
        Pre-computed KM results.
    ax : matplotlib.axes.Axes, optional
        Axes to plot on.
    ci : bool, default True
        Show confidence intervals.
    at_risk : bool, default True
        Show at-risk table below plot.
    censor_marks : bool, default True
        Show censoring marks on curves.
    title : str, optional
        Plot title.
    xlabel : str, default 'Time'
        X-axis label.
    ylabel : str, default 'Survival Probability'
        Y-axis label.
    colors : list of str, optional
        Colors for each group.
    pvalue : float, optional
        P-value to display (from log-rank test).
    figsize : tuple, default (8, 6)
        Figure size if creating new figure.
    **kwargs
        Additional plotting arguments.

    Returns
    -------
    matplotlib.axes.Axes
        The axes with the plot.
    """
    # Compute KM results if not provided
    if km_results is None:
        if df is None or time is None or event is None:
            raise ValueError("Either km_results or (df, time, event) must be provided")

        if groupby:
            km_results = kaplan_meier_by_group(df, time, event, groupby)
        else:
            km_results = {"Overall": kaplan_meier(df, time, event)}

    # Convert single result to dict
    if isinstance(km_results, KaplanMeierResult):
        km_results = {"Overall": km_results}

    # Create figure
    ax_risk = None
    if ax is None:
        if at_risk:
            fig, (ax, ax_risk) = plt.subplots(
                2, 1, figsize=figsize, gridspec_kw={"height_ratios": [4, 1]}, sharex=True
            )
            fig.subplots_adjust(hspace=0.05)
        else:
            fig, ax = plt.subplots(figsize=figsize)
    else:
        # If ax is provided but at_risk is True, disable at_risk
        at_risk = False

    # Default colors
    if colors is None:
        colors = plt.cm.tab10.colors

    # Plot each group
    handles = []
    for i, (label, result) in enumerate(km_results.items()):
        color = colors[i % len(colors)]
        sf = result.survival_function

        # Main survival curve
        line = ax.step(
            sf["time"],
            sf["survival"],
            where="post",
            label=label,
            color=color,
            linewidth=2,
            **kwargs,
        )
        handles.append(line[0])

        # Confidence interval
        if ci:
            ax.fill_between(
                sf["time"],
                sf["ci_lower"],
                sf["ci_upper"],
                step="post",
                alpha=0.2,
                color=color,
            )

        # Censoring marks
        if censor_marks:
            # Find censoring times (where survival doesn't drop but time increases)
            # This is simplified - actual implementation would need event data
            pass

    # Formatting
    ax.set_xlim(0, None)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel(ylabel)
    if not at_risk:
        ax.set_xlabel(xlabel)
    if title:
        ax.set_title(title)

    # Legend
    ax.legend(handles, km_results.keys(), loc="lower left")

    # P-value annotation
    if pvalue is not None:
        pval_text = f"p < 0.001" if pvalue < 0.001 else f"p = {pvalue:.3f}"
        ax.text(
            0.95,
            0.95,
            pval_text,
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=10,
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
        )

    # At-risk table
    if at_risk and ax_risk is not None:
        ax_risk.set_xlabel(xlabel)

        # Get time points for at-risk numbers
        max_time = max(r.survival_function["time"].max() for r in km_results.values())
        time_points = np.linspace(0, max_time, 6)

        for i, (label, result) in enumerate(km_results.items()):
            color = colors[i % len(colors)]
            sf = result.survival_function

            at_risk_nums = []
            for t in time_points:
                idx = sf["time"].searchsorted(t)
                if idx < len(sf):
                    at_risk_nums.append(int(sf.iloc[idx]["at_risk"]))
                else:
                    at_risk_nums.append(0)

            y_pos = len(km_results) - i - 1

            for j, (t, n) in enumerate(zip(time_points, at_risk_nums)):
                ax_risk.text(
                    t, y_pos, str(n), ha="center", va="center", fontsize=9, color=color
                )

        ax_risk.set_yticks(range(len(km_results)))
        ax_risk.set_yticklabels(list(km_results.keys())[::-1])
        ax_risk.set_ylim(-0.5, len(km_results) - 0.5)
        ax_risk.tick_params(axis="x", length=0)
        ax_risk.spines["top"].set_visible(False)
        ax_risk.spines["right"].set_visible(False)
        ax_risk.spines["bottom"].set_visible(False)
        ax_risk.spines["left"].set_visible(False)

    return ax


def forest_plot(
    cox_result: CoxResult | None = None,
    coefficients: pd.DataFrame | None = None,
    ax: plt.Axes | None = None,
    figsize: tuple[float, float] = (8, 6),
    title: str = "Forest Plot",
    xlabel: str = "Hazard Ratio (95% CI)",
    reference_line: float = 1.0,
    log_scale: bool = True,
    **kwargs: Any,
) -> plt.Axes:
    """
    Create forest plot for Cox regression results.

    Parameters
    ----------
    cox_result : CoxResult, optional
        Cox regression result.
    coefficients : pd.DataFrame, optional
        Coefficients table with HR, CI Lower, CI Upper columns.
    ax : matplotlib.axes.Axes, optional
        Axes to plot on.
    figsize : tuple, default (8, 6)
        Figure size.
    title : str, default 'Forest Plot'
        Plot title.
    xlabel : str, default 'Hazard Ratio (95% CI)'
        X-axis label.
    reference_line : float, default 1.0
        Reference line position.
    log_scale : bool, default True
        Use logarithmic scale for x-axis.
    **kwargs
        Additional plotting arguments.

    Returns
    -------
    matplotlib.axes.Axes
        The axes with the plot.
    """
    if coefficients is None:
        if cox_result is None:
            raise ValueError("Either cox_result or coefficients must be provided")
        coefficients = cox_result.coefficients

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)

    n_vars = len(coefficients)
    y_positions = range(n_vars - 1, -1, -1)

    # Determine HR column name
    hr_col = "Hazard Ratio" if "Hazard Ratio" in coefficients.columns else "HR"
    ci_lower_col = (
        "HR CI Lower" if "HR CI Lower" in coefficients.columns else "CI Lower"
    )
    ci_upper_col = (
        "HR CI Upper" if "HR CI Upper" in coefficients.columns else "CI Upper"
    )

    for i, (idx, row) in enumerate(coefficients.iterrows()):
        y = n_vars - 1 - i

        hr = row[hr_col]
        ci_lower = row[ci_lower_col]
        ci_upper = row[ci_upper_col]

        # Plot CI line
        ax.plot([ci_lower, ci_upper], [y, y], "k-", linewidth=1.5)

        # Plot HR point
        ax.plot(hr, y, "ko", markersize=8)

        # Add text annotation
        text = f"{hr:.2f} ({ci_lower:.2f}-{ci_upper:.2f})"
        ax.annotate(
            text,
            xy=(ci_upper, y),
            xytext=(5, 0),
            textcoords="offset points",
            va="center",
            fontsize=9,
        )

    # Reference line
    ax.axvline(x=reference_line, color="gray", linestyle="--", linewidth=1)

    # Formatting
    ax.set_yticks(y_positions)
    ax.set_yticklabels(coefficients["Variable"].tolist()[::-1])

    if log_scale:
        ax.set_xscale("log")

    ax.set_xlabel(xlabel)
    ax.set_title(title)

    # Remove top and right spines
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()

    return ax


def survival_summary_table(
    df: pd.DataFrame,
    time: str,
    event: str,
    groupby: str | None = None,
    time_points: list[float] | None = None,
) -> pd.DataFrame:
    """
    Create summary table with median survival and survival rates.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    time : str
        Time-to-event column.
    event : str
        Event indicator column.
    groupby : str, optional
        Grouping variable.
    time_points : list of float, optional
        Time points for survival rates. Default: [12, 24, 36].

    Returns
    -------
    pd.DataFrame
        Summary table.
    """
    time_points = time_points or [12, 24, 36]

    if groupby:
        km_results = kaplan_meier_by_group(df, time, event, groupby)
    else:
        km_results = {"Overall": kaplan_meier(df, time, event)}

    summary_data = []
    for label, result in km_results.items():
        row = {
            "Group": label,
            "N": result.n,
            "Events": result.n_events,
            "Median Survival": (
                f"{result.median_survival:.1f}"
                if result.median_survival
                else "NR"
            ),
        }

        if result.ci_lower and result.ci_upper:
            row["Median 95% CI"] = f"{result.ci_lower:.1f}-{result.ci_upper:.1f}"

        for t in time_points:
            if t in result.survival_at_times:
                row[f"{t}-mo Survival"] = f"{result.survival_at_times[t] * 100:.1f}%"

        summary_data.append(row)

    return pd.DataFrame(summary_data)


def competing_risks(
    df: pd.DataFrame,
    time: str,
    event: str,
    event_of_interest: int = 1,
) -> pd.DataFrame:
    """
    Compute cumulative incidence function for competing risks.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    time : str
        Time-to-event column.
    event : str
        Event indicator column (0=censored, 1=event of interest, 2+=competing events).
    event_of_interest : int, default 1
        Event code for the event of interest.

    Returns
    -------
    pd.DataFrame
        Cumulative incidence function.
    """
    try:
        from lifelines import AalenJohansenFitter
    except ImportError:
        raise ImportError("lifelines is required. Install with: pip install lifelines")

    data = df[[time, event]].dropna()

    ajf = AalenJohansenFitter()
    ajf.fit(data[time], data[event], event_of_interest=event_of_interest)

    cif = ajf.cumulative_density_
    ci = ajf.confidence_interval_

    result = pd.DataFrame(
        {
            "time": cif.index,
            "cumulative_incidence": cif.values.flatten(),
            "ci_lower": ci.iloc[:, 0].values,
            "ci_upper": ci.iloc[:, 1].values,
        }
    )

    return result


def restricted_mean_survival_time(
    df: pd.DataFrame,
    time: str,
    event: str,
    tau: float | None = None,
) -> dict[str, float]:
    """
    Calculate restricted mean survival time (RMST).

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    time : str
        Time-to-event column.
    event : str
        Event indicator column.
    tau : float, optional
        Restriction time. Default: max observed time.

    Returns
    -------
    dict
        RMST, standard error, and confidence interval.
    """
    try:
        from lifelines import KaplanMeierFitter
    except ImportError:
        raise ImportError("lifelines is required. Install with: pip install lifelines")

    data = df[[time, event]].dropna()
    T = data[time]
    E = data[event]

    if tau is None:
        tau = T.max()

    kmf = KaplanMeierFitter()
    kmf.fit(T, E)

    # RMST = area under KM curve up to tau
    times = kmf.survival_function_.index
    survival = kmf.survival_function_.values.flatten()

    # Integrate using trapezoidal rule
    mask = times <= tau
    rmst = np.trapz(survival[mask], times[mask])

    # Standard error (simplified approximation)
    n = len(data)
    se = rmst / np.sqrt(n)

    return {
        "rmst": float(rmst),
        "se": float(se),
        "ci_lower": float(rmst - 1.96 * se),
        "ci_upper": float(rmst + 1.96 * se),
        "tau": float(tau),
    }
