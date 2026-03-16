"""
ROC/AUC Analysis Module
=======================

Functions for ROC curve analysis, model comparison, optimal cutoffs,
decision curves, and calibration.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
from sklearn.metrics import (
    roc_curve,
    roc_auc_score,
    precision_recall_curve,
    average_precision_score,
    confusion_matrix,
    classification_report,
)
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression


@dataclass
class ROCResult:
    """Results from ROC analysis."""

    fpr: np.ndarray
    tpr: np.ndarray
    thresholds: np.ndarray
    auc: float
    auc_ci_lower: float
    auc_ci_upper: float
    n: int
    n_positive: int
    optimal_threshold: float | None = None
    sensitivity_at_optimal: float | None = None
    specificity_at_optimal: float | None = None


@dataclass
class ModelComparisonResult:
    """Results from ROC model comparison."""

    model_results: dict[str, ROCResult]
    delong_pvalues: pd.DataFrame | None = None
    best_model: str | None = None


def roc_analysis(
    df: pd.DataFrame,
    outcome: str,
    predictor: str | list[str],
    positive_label: int | str = 1,
    n_bootstraps: int = 1000,
    confidence: float = 0.95,
    random_state: int = 42,
) -> ROCResult:
    """
    Perform ROC analysis with AUC and confidence intervals.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    outcome : str
        Binary outcome variable.
    predictor : str or list of str
        Predictor variable(s). If list, fits logistic regression.
    positive_label : int or str, default 1
        Label for positive class.
    n_bootstraps : int, default 1000
        Number of bootstrap samples for CI.
    confidence : float, default 0.95
        Confidence level for CI.
    random_state : int, default 42
        Random seed.

    Returns
    -------
    ROCResult
        ROC analysis results.
    """
    data = df.copy()

    # Handle multiple predictors
    if isinstance(predictor, list):
        # Fit logistic regression
        pred_data = data[predictor + [outcome]].dropna()
        X = pred_data[predictor]
        y = (pred_data[outcome] == positive_label).astype(int)

        lr = LogisticRegression(max_iter=1000, random_state=random_state)
        lr.fit(X, y)
        y_score = lr.predict_proba(X)[:, 1]
    else:
        pred_data = data[[predictor, outcome]].dropna()
        y = (pred_data[outcome] == positive_label).astype(int)
        y_score = pred_data[predictor].values

    # Compute ROC curve
    fpr, tpr, thresholds = roc_curve(y, y_score)
    auc_value = roc_auc_score(y, y_score)

    # Bootstrap CI for AUC
    rng = np.random.RandomState(random_state)
    auc_bootstraps = []

    for _ in range(n_bootstraps):
        indices = rng.randint(0, len(y), len(y))
        if len(np.unique(y.iloc[indices] if hasattr(y, 'iloc') else y[indices])) < 2:
            continue
        y_boot = y.iloc[indices] if hasattr(y, 'iloc') else y[indices]
        score_boot = y_score[indices]
        auc_bootstraps.append(roc_auc_score(y_boot, score_boot))

    alpha = 1 - confidence
    ci_lower = np.percentile(auc_bootstraps, alpha / 2 * 100)
    ci_upper = np.percentile(auc_bootstraps, (1 - alpha / 2) * 100)

    # Find optimal cutoff (Youden's J)
    j_scores = tpr - fpr
    optimal_idx = np.argmax(j_scores)
    optimal_threshold = thresholds[optimal_idx]
    sensitivity = tpr[optimal_idx]
    specificity = 1 - fpr[optimal_idx]

    return ROCResult(
        fpr=fpr,
        tpr=tpr,
        thresholds=thresholds,
        auc=auc_value,
        auc_ci_lower=ci_lower,
        auc_ci_upper=ci_upper,
        n=len(y),
        n_positive=int(y.sum()),
        optimal_threshold=float(optimal_threshold),
        sensitivity_at_optimal=float(sensitivity),
        specificity_at_optimal=float(specificity),
    )


def optimal_cutoff(
    df: pd.DataFrame,
    outcome: str,
    predictor: str,
    method: Literal["youden", "sensitivity", "specificity", "closest_topleft"] = "youden",
    target_value: float | None = None,
) -> dict[str, float]:
    """
    Find optimal cutoff for a predictor.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    outcome : str
        Binary outcome variable.
    predictor : str
        Predictor variable.
    method : str, default 'youden'
        Method for optimal cutoff selection:
        - 'youden': Maximize Youden's J (sensitivity + specificity - 1)
        - 'sensitivity': Achieve target sensitivity
        - 'specificity': Achieve target specificity
        - 'closest_topleft': Closest point to top-left corner
    target_value : float, optional
        Target sensitivity or specificity (for 'sensitivity' or 'specificity' methods).

    Returns
    -------
    dict
        Optimal cutoff, sensitivity, specificity, and related metrics.
    """
    data = df[[predictor, outcome]].dropna()
    y = data[outcome].values
    scores = data[predictor].values

    fpr, tpr, thresholds = roc_curve(y, scores)

    if method == "youden":
        j_scores = tpr - fpr
        optimal_idx = np.argmax(j_scores)
    elif method == "sensitivity":
        if target_value is None:
            target_value = 0.80
        # Find threshold achieving target sensitivity
        valid_idx = np.where(tpr >= target_value)[0]
        if len(valid_idx) > 0:
            optimal_idx = valid_idx[np.argmax(1 - fpr[valid_idx])]
        else:
            optimal_idx = 0
    elif method == "specificity":
        if target_value is None:
            target_value = 0.80
        # Find threshold achieving target specificity
        specificity = 1 - fpr
        valid_idx = np.where(specificity >= target_value)[0]
        if len(valid_idx) > 0:
            optimal_idx = valid_idx[np.argmax(tpr[valid_idx])]
        else:
            optimal_idx = len(thresholds) - 1
    else:  # closest_topleft
        distances = np.sqrt(fpr**2 + (1 - tpr) ** 2)
        optimal_idx = np.argmin(distances)

    threshold = thresholds[optimal_idx]
    sensitivity = tpr[optimal_idx]
    specificity = 1 - fpr[optimal_idx]

    # Calculate additional metrics at this threshold
    y_pred = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, y_pred).ravel()

    ppv = tp / (tp + fp) if (tp + fp) > 0 else 0
    npv = tn / (tn + fn) if (tn + fn) > 0 else 0

    return {
        "threshold": float(threshold),
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
        "ppv": float(ppv),
        "npv": float(npv),
        "accuracy": float((tp + tn) / len(y)),
        "youden_j": float(sensitivity + specificity - 1),
    }


def compare_models(
    df: pd.DataFrame,
    outcome: str,
    models: dict[str, list[str]],
    positive_label: int | str = 1,
) -> ModelComparisonResult:
    """
    Compare multiple predictive models using ROC analysis.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    outcome : str
        Binary outcome variable.
    models : dict
        Dictionary mapping model names to lists of predictor variables.
    positive_label : int or str, default 1
        Label for positive class.

    Returns
    -------
    ModelComparisonResult
        Comparison results with ROC for each model and DeLong p-values.
    """
    results = {}

    for model_name, predictors in models.items():
        if len(predictors) == 1:
            results[model_name] = roc_analysis(
                df, outcome, predictors[0], positive_label
            )
        else:
            results[model_name] = roc_analysis(
                df, outcome, predictors, positive_label
            )

    # DeLong test for comparing AUCs (simplified implementation)
    model_names = list(models.keys())
    n_models = len(model_names)
    pvalue_matrix = np.ones((n_models, n_models))

    for i in range(n_models):
        for j in range(i + 1, n_models):
            auc1 = results[model_names[i]].auc
            auc2 = results[model_names[j]].auc
            se1 = (results[model_names[i]].auc_ci_upper - results[model_names[i]].auc_ci_lower) / 3.92
            se2 = (results[model_names[j]].auc_ci_upper - results[model_names[j]].auc_ci_lower) / 3.92

            # Z-test for difference (simplified)
            z = (auc1 - auc2) / np.sqrt(se1**2 + se2**2)
            p = 2 * (1 - stats.norm.cdf(abs(z)))
            pvalue_matrix[i, j] = p
            pvalue_matrix[j, i] = p

    pvalue_df = pd.DataFrame(
        pvalue_matrix, index=model_names, columns=model_names
    )

    # Find best model
    best_model = max(results.keys(), key=lambda k: results[k].auc)

    return ModelComparisonResult(
        model_results=results,
        delong_pvalues=pvalue_df,
        best_model=best_model,
    )


def plot_roc(
    roc_result: ROCResult | None = None,
    df: pd.DataFrame | None = None,
    outcome: str | None = None,
    predictor: str | None = None,
    ax: plt.Axes | None = None,
    label: str | None = None,
    color: str | None = None,
    show_ci: bool = False,
    show_optimal: bool = True,
    figsize: tuple[float, float] = (6, 6),
    **kwargs: Any,
) -> plt.Axes:
    """
    Plot ROC curve.

    Parameters
    ----------
    roc_result : ROCResult, optional
        Pre-computed ROC result.
    df : pd.DataFrame, optional
        Input DataFrame (used if roc_result not provided).
    outcome : str, optional
        Outcome variable.
    predictor : str, optional
        Predictor variable.
    ax : matplotlib.axes.Axes, optional
        Axes to plot on.
    label : str, optional
        Curve label.
    color : str, optional
        Line color.
    show_ci : bool, default False
        Show confidence band.
    show_optimal : bool, default True
        Mark optimal threshold point.
    figsize : tuple, default (6, 6)
        Figure size.
    **kwargs
        Additional plotting arguments.

    Returns
    -------
    matplotlib.axes.Axes
        The axes with the plot.
    """
    if roc_result is None:
        if df is None or outcome is None or predictor is None:
            raise ValueError("Either roc_result or (df, outcome, predictor) must be provided")
        roc_result = roc_analysis(df, outcome, predictor)

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)

    # Create label with AUC
    if label is None:
        label = f"AUC = {roc_result.auc:.3f} ({roc_result.auc_ci_lower:.3f}-{roc_result.auc_ci_upper:.3f})"
    else:
        label = f"{label}: AUC = {roc_result.auc:.3f}"

    # Plot ROC curve
    ax.plot(roc_result.fpr, roc_result.tpr, label=label, color=color, linewidth=2, **kwargs)

    # Plot optimal point
    if show_optimal and roc_result.optimal_threshold is not None:
        optimal_fpr = 1 - roc_result.specificity_at_optimal
        optimal_tpr = roc_result.sensitivity_at_optimal
        ax.scatter(
            [optimal_fpr], [optimal_tpr], marker="o", s=100, zorder=5,
            color=color or "red", edgecolors="black"
        )

    # Reference line
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Reference (AUC = 0.5)")

    # Formatting
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("1 - Specificity (False Positive Rate)")
    ax.set_ylabel("Sensitivity (True Positive Rate)")
    ax.set_title("ROC Curve")
    ax.legend(loc="lower right")
    ax.set_aspect("equal")

    return ax


def plot_comparison(
    comparison_result: ModelComparisonResult | None = None,
    df: pd.DataFrame | None = None,
    outcome: str | None = None,
    models: dict[str, list[str]] | None = None,
    ax: plt.Axes | None = None,
    figsize: tuple[float, float] = (7, 7),
    colors: list[str] | None = None,
    **kwargs: Any,
) -> plt.Axes:
    """
    Plot multiple ROC curves for model comparison.

    Parameters
    ----------
    comparison_result : ModelComparisonResult, optional
        Pre-computed comparison results.
    df : pd.DataFrame, optional
        Input DataFrame.
    outcome : str, optional
        Outcome variable.
    models : dict, optional
        Models to compare.
    ax : matplotlib.axes.Axes, optional
        Axes to plot on.
    figsize : tuple, default (7, 7)
        Figure size.
    colors : list of str, optional
        Colors for each model.
    **kwargs
        Additional plotting arguments.

    Returns
    -------
    matplotlib.axes.Axes
        The axes with the plot.
    """
    if comparison_result is None:
        if df is None or outcome is None or models is None:
            raise ValueError("Either comparison_result or (df, outcome, models) required")
        comparison_result = compare_models(df, outcome, models)

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)

    if colors is None:
        colors = plt.cm.tab10.colors

    for i, (model_name, result) in enumerate(comparison_result.model_results.items()):
        color = colors[i % len(colors)]
        label = f"{model_name}: AUC = {result.auc:.3f} ({result.auc_ci_lower:.3f}-{result.auc_ci_upper:.3f})"
        ax.plot(result.fpr, result.tpr, label=label, color=color, linewidth=2, **kwargs)

    # Reference line
    ax.plot([0, 1], [0, 1], "k--", linewidth=1)

    # Formatting
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("1 - Specificity (False Positive Rate)")
    ax.set_ylabel("Sensitivity (True Positive Rate)")
    ax.set_title("ROC Curve Comparison")
    ax.legend(loc="lower right")
    ax.set_aspect("equal")

    return ax


def decision_curve(
    df: pd.DataFrame,
    outcome: str,
    models: dict[str, list[str]],
    thresholds: np.ndarray | None = None,
    ax: plt.Axes | None = None,
    figsize: tuple[float, float] = (8, 6),
    **kwargs: Any,
) -> plt.Axes:
    """
    Create decision curve analysis plot.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    outcome : str
        Binary outcome variable.
    models : dict
        Dictionary mapping model names to predictor lists.
    thresholds : np.ndarray, optional
        Threshold probabilities to evaluate. Default: 0.01 to 0.99.
    ax : matplotlib.axes.Axes, optional
        Axes to plot on.
    figsize : tuple, default (8, 6)
        Figure size.
    **kwargs
        Additional plotting arguments.

    Returns
    -------
    matplotlib.axes.Axes
        The axes with the plot.
    """
    if thresholds is None:
        thresholds = np.linspace(0.01, 0.99, 99)

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)

    data = df[list(set().union(*models.values())) + [outcome]].dropna()
    y = data[outcome].values
    prevalence = y.mean()
    n = len(y)

    # Treat All strategy
    net_benefit_all = prevalence - (1 - prevalence) * thresholds / (1 - thresholds)
    ax.plot(thresholds, net_benefit_all, "k--", label="Treat All", linewidth=1.5)

    # Treat None (always 0)
    ax.axhline(y=0, color="gray", linestyle="-", label="Treat None", linewidth=1.5)

    colors = plt.cm.tab10.colors

    for i, (model_name, predictors) in enumerate(models.items()):
        color = colors[i % len(colors)]

        # Fit model and get predicted probabilities
        X = data[predictors]
        lr = LogisticRegression(max_iter=1000)
        lr.fit(X, y)
        y_prob = lr.predict_proba(X)[:, 1]

        net_benefits = []
        for thresh in thresholds:
            y_pred = (y_prob >= thresh).astype(int)
            tp = np.sum((y_pred == 1) & (y == 1))
            fp = np.sum((y_pred == 1) & (y == 0))

            net_benefit = (tp / n) - (fp / n) * thresh / (1 - thresh)
            net_benefits.append(net_benefit)

        ax.plot(thresholds, net_benefits, label=model_name, color=color, linewidth=2, **kwargs)

    ax.set_xlim(0, 1)
    ax.set_ylim(-0.1, max(0.5, prevalence + 0.1))
    ax.set_xlabel("Threshold Probability")
    ax.set_ylabel("Net Benefit")
    ax.set_title("Decision Curve Analysis")
    ax.legend(loc="upper right")

    return ax


def calibration_plot(
    df: pd.DataFrame,
    outcome: str,
    predictor: str | list[str],
    n_bins: int = 10,
    ax: plt.Axes | None = None,
    figsize: tuple[float, float] = (6, 6),
    **kwargs: Any,
) -> plt.Axes:
    """
    Create calibration plot (predicted vs observed probabilities).

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    outcome : str
        Binary outcome variable.
    predictor : str or list of str
        Predictor variable(s).
    n_bins : int, default 10
        Number of bins for calibration.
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

    if isinstance(predictor, list):
        data = df[predictor + [outcome]].dropna()
        X = data[predictor]
        y = data[outcome].values

        lr = LogisticRegression(max_iter=1000)
        lr.fit(X, y)
        y_prob = lr.predict_proba(X)[:, 1]
    else:
        data = df[[predictor, outcome]].dropna()
        y = data[outcome].values
        y_prob = data[predictor].values

    # Compute calibration curve
    prob_true, prob_pred = calibration_curve(y, y_prob, n_bins=n_bins)

    # Plot
    ax.plot(prob_pred, prob_true, "o-", label="Model", linewidth=2, markersize=8, **kwargs)
    ax.plot([0, 1], [0, 1], "k--", label="Perfect Calibration", linewidth=1)

    # Add histogram of predicted probabilities
    ax2 = ax.twinx()
    ax2.hist(y_prob, bins=n_bins, alpha=0.3, color="gray")
    ax2.set_ylabel("Count")

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Observed Proportion")
    ax.set_title("Calibration Plot")
    ax.legend(loc="lower right")
    ax.set_aspect("equal")

    return ax


def roc_summary_table(
    comparison_result: ModelComparisonResult,
) -> pd.DataFrame:
    """
    Create summary table from ROC comparison results.

    Parameters
    ----------
    comparison_result : ModelComparisonResult
        Model comparison results.

    Returns
    -------
    pd.DataFrame
        Summary table with AUC, CI, and optimal cutoff metrics.
    """
    summary_data = []

    for model_name, result in comparison_result.model_results.items():
        summary_data.append(
            {
                "Model": model_name,
                "AUC": round(result.auc, 3),
                "95% CI": f"{result.auc_ci_lower:.3f}-{result.auc_ci_upper:.3f}",
                "Optimal Cutoff": round(result.optimal_threshold, 3) if result.optimal_threshold else "-",
                "Sensitivity": f"{result.sensitivity_at_optimal * 100:.1f}%" if result.sensitivity_at_optimal else "-",
                "Specificity": f"{result.specificity_at_optimal * 100:.1f}%" if result.specificity_at_optimal else "-",
                "N": result.n,
                "Events": result.n_positive,
            }
        )

    return pd.DataFrame(summary_data)
