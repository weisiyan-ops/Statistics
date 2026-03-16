"""
Subgroup Analysis Module
========================

Functions for subgroup analyses, interaction testing, and forest plots.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt


@dataclass
class SubgroupResult:
    """Results from subgroup analysis."""

    subgroup_var: str
    subgroup_level: str
    n: int
    n_events: int | None
    effect: float
    ci_lower: float
    ci_upper: float
    pvalue: float
    interaction_pvalue: float | None = None


def subgroup_analysis(
    df: pd.DataFrame,
    outcome: str,
    predictor: str,
    subgroup_var: str,
    outcome_type: Literal["continuous", "binary", "survival"] = "continuous",
    time_var: str | None = None,
    event_var: str | None = None,
) -> list[SubgroupResult]:
    """
    Perform subgroup analysis for an outcome by levels of a subgroup variable.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    outcome : str
        Outcome variable.
    predictor : str
        Main predictor of interest.
    subgroup_var : str
        Variable defining subgroups.
    outcome_type : {'continuous', 'binary', 'survival'}, default 'continuous'
        Type of outcome.
    time_var : str, optional
        Time variable for survival outcomes.
    event_var : str, optional
        Event variable for survival outcomes.

    Returns
    -------
    list of SubgroupResult
        Results for each subgroup level.
    """
    results = []
    subgroup_levels = df[subgroup_var].dropna().unique()

    # Calculate interaction p-value
    interaction_p = interaction_test(
        df, outcome, predictor, subgroup_var, outcome_type, time_var, event_var
    )

    for level in subgroup_levels:
        subgroup_df = df[df[subgroup_var] == level]
        n = len(subgroup_df)

        if outcome_type == "continuous":
            result = _analyze_continuous_subgroup(subgroup_df, outcome, predictor)
        elif outcome_type == "binary":
            result = _analyze_binary_subgroup(subgroup_df, outcome, predictor)
        else:  # survival
            result = _analyze_survival_subgroup(
                subgroup_df, predictor, time_var, event_var
            )

        results.append(
            SubgroupResult(
                subgroup_var=subgroup_var,
                subgroup_level=str(level),
                n=n,
                n_events=result.get("n_events"),
                effect=result["effect"],
                ci_lower=result["ci_lower"],
                ci_upper=result["ci_upper"],
                pvalue=result["pvalue"],
                interaction_pvalue=interaction_p,
            )
        )

    return results


def _analyze_continuous_subgroup(
    df: pd.DataFrame,
    outcome: str,
    predictor: str,
) -> dict:
    """Analyze continuous outcome in subgroup."""
    import statsmodels.api as sm

    data = df[[outcome, predictor]].dropna()
    if len(data) < 10:
        return {
            "effect": np.nan,
            "ci_lower": np.nan,
            "ci_upper": np.nan,
            "pvalue": np.nan,
        }

    X = sm.add_constant(data[predictor])
    model = sm.OLS(data[outcome], X).fit()

    coef = model.params[predictor]
    ci = model.conf_int().loc[predictor]
    pvalue = model.pvalues[predictor]

    return {
        "effect": float(coef),
        "ci_lower": float(ci[0]),
        "ci_upper": float(ci[1]),
        "pvalue": float(pvalue),
    }


def _analyze_binary_subgroup(
    df: pd.DataFrame,
    outcome: str,
    predictor: str,
) -> dict:
    """Analyze binary outcome in subgroup."""
    import statsmodels.api as sm

    data = df[[outcome, predictor]].dropna()
    if len(data) < 10 or data[outcome].nunique() < 2:
        return {
            "effect": np.nan,
            "ci_lower": np.nan,
            "ci_upper": np.nan,
            "pvalue": np.nan,
            "n_events": 0,
        }

    X = sm.add_constant(data[predictor])
    try:
        model = sm.Logit(data[outcome], X).fit(disp=0)
        coef = model.params[predictor]
        ci = model.conf_int().loc[predictor]
        pvalue = model.pvalues[predictor]

        # Return odds ratio
        or_val = np.exp(coef)
        or_ci = np.exp(ci)

        return {
            "effect": float(or_val),
            "ci_lower": float(or_ci[0]),
            "ci_upper": float(or_ci[1]),
            "pvalue": float(pvalue),
            "n_events": int(data[outcome].sum()),
        }
    except Exception:
        return {
            "effect": np.nan,
            "ci_lower": np.nan,
            "ci_upper": np.nan,
            "pvalue": np.nan,
            "n_events": int(data[outcome].sum()),
        }


def _analyze_survival_subgroup(
    df: pd.DataFrame,
    predictor: str,
    time_var: str,
    event_var: str,
) -> dict:
    """Analyze survival outcome in subgroup."""
    try:
        from lifelines import CoxPHFitter
    except ImportError:
        return {
            "effect": np.nan,
            "ci_lower": np.nan,
            "ci_upper": np.nan,
            "pvalue": np.nan,
            "n_events": 0,
        }

    data = df[[time_var, event_var, predictor]].dropna()
    if len(data) < 10 or data[event_var].sum() < 5:
        return {
            "effect": np.nan,
            "ci_lower": np.nan,
            "ci_upper": np.nan,
            "pvalue": np.nan,
            "n_events": int(data[event_var].sum()),
        }

    try:
        cph = CoxPHFitter()
        cph.fit(data, duration_col=time_var, event_col=event_var)
        summary = cph.summary

        hr = summary.loc[predictor, "exp(coef)"]
        ci_lower = summary.loc[predictor, "exp(coef) lower 95%"]
        ci_upper = summary.loc[predictor, "exp(coef) upper 95%"]
        pvalue = summary.loc[predictor, "p"]

        return {
            "effect": float(hr),
            "ci_lower": float(ci_lower),
            "ci_upper": float(ci_upper),
            "pvalue": float(pvalue),
            "n_events": int(data[event_var].sum()),
        }
    except Exception:
        return {
            "effect": np.nan,
            "ci_lower": np.nan,
            "ci_upper": np.nan,
            "pvalue": np.nan,
            "n_events": int(data[event_var].sum()),
        }


def interaction_test(
    df: pd.DataFrame,
    outcome: str,
    predictor: str,
    modifier: str,
    outcome_type: Literal["continuous", "binary", "survival"] = "continuous",
    time_var: str | None = None,
    event_var: str | None = None,
) -> float:
    """
    Test for interaction between predictor and modifier.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    outcome : str
        Outcome variable.
    predictor : str
        Main predictor.
    modifier : str
        Effect modifier (subgroup variable).
    outcome_type : {'continuous', 'binary', 'survival'}, default 'continuous'
        Type of outcome.
    time_var : str, optional
        Time variable for survival outcomes.
    event_var : str, optional
        Event variable for survival outcomes.

    Returns
    -------
    float
        P-value for interaction term.
    """
    import statsmodels.api as sm

    # Create interaction term
    data = df.copy()

    # Convert modifier to numeric if categorical
    if not pd.api.types.is_numeric_dtype(data[modifier]):
        data[modifier] = pd.Categorical(data[modifier]).codes

    data["interaction"] = data[predictor] * data[modifier]

    if outcome_type == "continuous":
        model_data = data[[outcome, predictor, modifier, "interaction"]].dropna()
        X = sm.add_constant(model_data[[predictor, modifier, "interaction"]])
        model = sm.OLS(model_data[outcome], X).fit()
        return float(model.pvalues["interaction"])

    elif outcome_type == "binary":
        model_data = data[[outcome, predictor, modifier, "interaction"]].dropna()
        X = sm.add_constant(model_data[[predictor, modifier, "interaction"]])
        try:
            model = sm.Logit(model_data[outcome], X).fit(disp=0)
            return float(model.pvalues["interaction"])
        except Exception:
            return np.nan

    else:  # survival
        try:
            from lifelines import CoxPHFitter

            model_data = data[[time_var, event_var, predictor, modifier, "interaction"]].dropna()
            cph = CoxPHFitter()
            cph.fit(model_data, duration_col=time_var, event_col=event_var)
            return float(cph.summary.loc["interaction", "p"])
        except Exception:
            return np.nan


def forest_plot(
    results: list[SubgroupResult],
    ax: plt.Axes | None = None,
    figsize: tuple[float, float] = (10, 8),
    title: str = "Subgroup Analysis",
    xlabel: str = "Effect (95% CI)",
    reference_line: float = 1.0,
    log_scale: bool = False,
    show_interaction: bool = True,
    **kwargs: Any,
) -> plt.Axes:
    """
    Create forest plot for subgroup analysis.

    Parameters
    ----------
    results : list of SubgroupResult
        Subgroup analysis results.
    ax : matplotlib.axes.Axes, optional
        Axes to plot on.
    figsize : tuple, default (10, 8)
        Figure size.
    title : str, default 'Subgroup Analysis'
        Plot title.
    xlabel : str, default 'Effect (95% CI)'
        X-axis label.
    reference_line : float, default 1.0
        Reference line position.
    log_scale : bool, default False
        Use logarithmic scale.
    show_interaction : bool, default True
        Show interaction p-value.
    **kwargs
        Additional plotting arguments.

    Returns
    -------
    matplotlib.axes.Axes
        The axes with the plot.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)

    n_results = len(results)
    y_positions = range(n_results - 1, -1, -1)

    # Group results by subgroup variable
    current_var = None

    for i, (result, y) in enumerate(zip(results, y_positions)):
        # Add subgroup variable header
        if result.subgroup_var != current_var:
            current_var = result.subgroup_var
            # Add header text
            ax.text(
                -0.1, y + 0.5, f"{current_var}",
                transform=ax.get_yaxis_transform(),
                fontweight="bold",
                fontsize=10,
                va="bottom",
            )

        if not np.isnan(result.effect):
            # Plot confidence interval
            ax.plot(
                [result.ci_lower, result.ci_upper],
                [y, y],
                "k-",
                linewidth=1.5,
                **kwargs,
            )

            # Plot point estimate
            ax.plot(result.effect, y, "ko", markersize=8)

            # Add text annotation
            text = f"{result.effect:.2f} ({result.ci_lower:.2f}-{result.ci_upper:.2f})"
            ax.annotate(
                text,
                xy=(max(result.ci_upper, reference_line * 1.5), y),
                xytext=(5, 0),
                textcoords="offset points",
                va="center",
                fontsize=9,
            )
        else:
            ax.text(
                reference_line, y, "N/A",
                ha="center", va="center",
                fontsize=9, style="italic",
            )

    # Reference line
    ax.axvline(x=reference_line, color="gray", linestyle="--", linewidth=1)

    # Y-axis labels
    labels = [f"  {r.subgroup_level} (n={r.n})" for r in results]
    ax.set_yticks(y_positions)
    ax.set_yticklabels(labels[::-1])

    # Show interaction p-value
    if show_interaction and results[0].interaction_pvalue is not None:
        p_int = results[0].interaction_pvalue
        p_text = f"p-interaction = {p_int:.3f}" if p_int >= 0.001 else "p-interaction < 0.001"
        ax.text(
            0.95, 0.02, p_text,
            transform=ax.transAxes,
            ha="right", va="bottom",
            fontsize=10,
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
        )

    if log_scale:
        ax.set_xscale("log")

    ax.set_xlabel(xlabel)
    ax.set_title(title)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    return ax


def stratified_analysis(
    df: pd.DataFrame,
    outcome: str,
    predictor: str,
    strata: list[str],
    outcome_type: Literal["continuous", "binary", "survival"] = "continuous",
    time_var: str | None = None,
    event_var: str | None = None,
) -> pd.DataFrame:
    """
    Perform stratified analysis across multiple subgroup variables.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    outcome : str
        Outcome variable.
    predictor : str
        Main predictor.
    strata : list of str
        List of stratification variables.
    outcome_type : {'continuous', 'binary', 'survival'}, default 'continuous'
        Type of outcome.
    time_var : str, optional
        Time variable for survival outcomes.
    event_var : str, optional
        Event variable for survival outcomes.

    Returns
    -------
    pd.DataFrame
        Stratified analysis results table.
    """
    all_results = []

    for stratum in strata:
        results = subgroup_analysis(
            df, outcome, predictor, stratum, outcome_type, time_var, event_var
        )

        for result in results:
            all_results.append(
                {
                    "Subgroup Variable": result.subgroup_var,
                    "Subgroup Level": result.subgroup_level,
                    "N": result.n,
                    "Events": result.n_events if result.n_events else "-",
                    "Effect": round(result.effect, 2) if not np.isnan(result.effect) else "-",
                    "95% CI": f"{result.ci_lower:.2f}-{result.ci_upper:.2f}"
                    if not np.isnan(result.ci_lower)
                    else "-",
                    "p-value": f"{result.pvalue:.3f}" if not np.isnan(result.pvalue) else "-",
                    "p-interaction": f"{result.interaction_pvalue:.3f}"
                    if result.interaction_pvalue and not np.isnan(result.interaction_pvalue)
                    else "-",
                }
            )

    return pd.DataFrame(all_results)


def subgroup_summary_table(
    results: list[SubgroupResult],
) -> pd.DataFrame:
    """
    Create summary table from subgroup results.

    Parameters
    ----------
    results : list of SubgroupResult
        Subgroup analysis results.

    Returns
    -------
    pd.DataFrame
        Summary table.
    """
    table_data = []

    for result in results:
        table_data.append(
            {
                "Subgroup": f"{result.subgroup_var}: {result.subgroup_level}",
                "N": result.n,
                "Events": result.n_events if result.n_events else "-",
                "Effect (95% CI)": f"{result.effect:.2f} ({result.ci_lower:.2f}-{result.ci_upper:.2f})"
                if not np.isnan(result.effect)
                else "-",
                "p-value": "<0.001" if result.pvalue < 0.001 else f"{result.pvalue:.3f}"
                if not np.isnan(result.pvalue)
                else "-",
            }
        )

    # Add interaction p-value as footer note
    if results and results[0].interaction_pvalue is not None:
        p_int = results[0].interaction_pvalue
        footer = f"p-interaction = {p_int:.3f}" if p_int >= 0.001 else "p-interaction < 0.001"
    else:
        footer = None

    df = pd.DataFrame(table_data)
    return df
