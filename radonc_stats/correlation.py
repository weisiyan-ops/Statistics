"""
Correlation Analysis Module
===========================

Functions for correlation analysis, partial correlations, and heatmaps.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
import seaborn as sns


@dataclass
class CorrelationResult:
    """Results from pairwise correlation analysis."""

    var1: str
    var2: str
    correlation: float
    pvalue: float
    n: int
    method: str


def correlation_matrix(
    df: pd.DataFrame,
    columns: list[str] | None = None,
    method: Literal["pearson", "spearman", "kendall"] = "pearson",
) -> pd.DataFrame:
    """
    Compute correlation matrix.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    columns : list of str, optional
        Columns to include. If None, uses all numeric columns.
    method : {'pearson', 'spearman', 'kendall'}, default 'pearson'
        Correlation method.

    Returns
    -------
    pd.DataFrame
        Correlation matrix.
    """
    if columns is None:
        columns = df.select_dtypes(include=[np.number]).columns.tolist()

    return df[columns].corr(method=method)


def significance_matrix(
    df: pd.DataFrame,
    columns: list[str] | None = None,
    method: Literal["pearson", "spearman", "kendall"] = "pearson",
) -> pd.DataFrame:
    """
    Compute p-value matrix for correlations.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    columns : list of str, optional
        Columns to include. If None, uses all numeric columns.
    method : {'pearson', 'spearman', 'kendall'}, default 'pearson'
        Correlation method.

    Returns
    -------
    pd.DataFrame
        P-value matrix.
    """
    if columns is None:
        columns = df.select_dtypes(include=[np.number]).columns.tolist()

    data = df[columns].dropna()
    n_cols = len(columns)
    pvalues = np.zeros((n_cols, n_cols))

    for i in range(n_cols):
        for j in range(n_cols):
            if i == j:
                pvalues[i, j] = 0.0
            else:
                x = data[columns[i]]
                y = data[columns[j]]

                if method == "pearson":
                    _, p = stats.pearsonr(x, y)
                elif method == "spearman":
                    _, p = stats.spearmanr(x, y)
                else:  # kendall
                    _, p = stats.kendalltau(x, y)

                pvalues[i, j] = p

    return pd.DataFrame(pvalues, index=columns, columns=columns)


def pairwise_correlation(
    df: pd.DataFrame,
    var1: str,
    var2: str,
    method: Literal["pearson", "spearman", "kendall"] = "pearson",
) -> CorrelationResult:
    """
    Compute correlation between two variables.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    var1 : str
        First variable.
    var2 : str
        Second variable.
    method : {'pearson', 'spearman', 'kendall'}, default 'pearson'
        Correlation method.

    Returns
    -------
    CorrelationResult
        Correlation result with coefficient, p-value, and sample size.
    """
    # Drop rows with missing values in either variable
    data = df[[var1, var2]].dropna()
    x = data[var1]
    y = data[var2]
    n = len(data)

    if method == "pearson":
        r, p = stats.pearsonr(x, y)
    elif method == "spearman":
        r, p = stats.spearmanr(x, y)
    else:  # kendall
        r, p = stats.kendalltau(x, y)

    return CorrelationResult(
        var1=var1,
        var2=var2,
        correlation=float(r),
        pvalue=float(p),
        n=n,
        method=method,
    )


def correlation_table(
    df: pd.DataFrame,
    columns: list[str],
    method: Literal["pearson", "spearman", "kendall"] = "pearson",
) -> pd.DataFrame:
    """
    Generate correlation table with p-values for all pairs.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    columns : list of str
        Columns to correlate.
    method : {'pearson', 'spearman', 'kendall'}, default 'pearson'
        Correlation method.

    Returns
    -------
    pd.DataFrame
        Table with variable pairs, correlations, and p-values.
    """
    results = []

    for i, var1 in enumerate(columns):
        for var2 in columns[i + 1 :]:
            result = pairwise_correlation(df, var1, var2, method)
            results.append(
                {
                    "Variable 1": result.var1,
                    "Variable 2": result.var2,
                    "r": round(result.correlation, 3),
                    "p-value": result.pvalue,
                    "N": result.n,
                }
            )

    table = pd.DataFrame(results)
    table = table.sort_values("p-value")

    return table


def partial_correlation(
    df: pd.DataFrame,
    var1: str,
    var2: str,
    controlling: list[str],
    method: Literal["pearson", "spearman"] = "pearson",
) -> CorrelationResult:
    """
    Compute partial correlation controlling for other variables.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    var1 : str
        First variable.
    var2 : str
        Second variable.
    controlling : list of str
        Variables to control for.
    method : {'pearson', 'spearman'}, default 'pearson'
        Correlation method.

    Returns
    -------
    CorrelationResult
        Partial correlation result.
    """
    all_vars = [var1, var2] + controlling
    data = df[all_vars].dropna()
    n = len(data)

    if method == "spearman":
        # Convert to ranks for Spearman
        data = data.rank()

    # Residualize var1 and var2 on controlling variables
    from sklearn.linear_model import LinearRegression

    X = data[controlling].values

    # Residuals of var1
    reg1 = LinearRegression().fit(X, data[var1].values)
    resid1 = data[var1].values - reg1.predict(X)

    # Residuals of var2
    reg2 = LinearRegression().fit(X, data[var2].values)
    resid2 = data[var2].values - reg2.predict(X)

    # Correlation of residuals
    r, p = stats.pearsonr(resid1, resid2)

    return CorrelationResult(
        var1=var1,
        var2=var2,
        correlation=float(r),
        pvalue=float(p),
        n=n,
        method=f"partial_{method}",
    )


def partial_correlation_matrix(
    df: pd.DataFrame,
    columns: list[str],
    controlling: list[str],
    method: Literal["pearson", "spearman"] = "pearson",
) -> pd.DataFrame:
    """
    Compute partial correlation matrix.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    columns : list of str
        Variables to correlate.
    controlling : list of str
        Variables to control for.
    method : {'pearson', 'spearman'}, default 'pearson'
        Correlation method.

    Returns
    -------
    pd.DataFrame
        Partial correlation matrix.
    """
    n_cols = len(columns)
    matrix = np.zeros((n_cols, n_cols))

    for i in range(n_cols):
        for j in range(n_cols):
            if i == j:
                matrix[i, j] = 1.0
            elif i < j:
                result = partial_correlation(
                    df, columns[i], columns[j], controlling, method
                )
                matrix[i, j] = result.correlation
                matrix[j, i] = result.correlation

    return pd.DataFrame(matrix, index=columns, columns=columns)


def heatmap(
    df: pd.DataFrame | None = None,
    corr_matrix: pd.DataFrame | None = None,
    columns: list[str] | None = None,
    method: Literal["pearson", "spearman", "kendall"] = "pearson",
    annot: bool = True,
    cmap: str = "RdBu_r",
    vmin: float = -1,
    vmax: float = 1,
    mask_upper: bool = False,
    figsize: tuple[float, float] = (10, 8),
    ax: plt.Axes | None = None,
    **kwargs: Any,
) -> plt.Axes:
    """
    Generate publication-ready correlation heatmap.

    Parameters
    ----------
    df : pd.DataFrame, optional
        Input DataFrame. Either df or corr_matrix must be provided.
    corr_matrix : pd.DataFrame, optional
        Pre-computed correlation matrix.
    columns : list of str, optional
        Columns to include (only used if df is provided).
    method : {'pearson', 'spearman', 'kendall'}, default 'pearson'
        Correlation method (only used if df is provided).
    annot : bool, default True
        Annotate cells with correlation values.
    cmap : str, default 'RdBu_r'
        Color map.
    vmin : float, default -1
        Minimum value for color scale.
    vmax : float, default 1
        Maximum value for color scale.
    mask_upper : bool, default False
        Mask upper triangle.
    figsize : tuple, default (10, 8)
        Figure size if creating new figure.
    ax : matplotlib.axes.Axes, optional
        Axes to plot on.
    **kwargs
        Additional arguments passed to seaborn.heatmap.

    Returns
    -------
    matplotlib.axes.Axes
        The axes with the heatmap.
    """
    # Compute correlation matrix if needed
    if corr_matrix is None:
        if df is None:
            raise ValueError("Either df or corr_matrix must be provided")
        corr_matrix = correlation_matrix(df, columns, method)

    # Create mask for upper triangle
    mask = None
    if mask_upper:
        mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)

    # Create figure if needed
    if ax is None:
        _, ax = plt.subplots(figsize=figsize)

    # Create heatmap
    sns.heatmap(
        corr_matrix,
        mask=mask,
        annot=annot,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        center=0,
        square=True,
        linewidths=0.5,
        cbar_kws={"shrink": 0.8},
        fmt=".2f",
        ax=ax,
        **kwargs,
    )

    ax.set_title(f"Correlation Matrix ({method.capitalize()})")

    return ax


def scatter_matrix(
    df: pd.DataFrame,
    columns: list[str],
    hue: str | None = None,
    figsize: tuple[float, float] | None = None,
    **kwargs: Any,
) -> sns.PairGrid:
    """
    Create scatter plot matrix.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    columns : list of str
        Columns to include.
    hue : str, optional
        Variable for color coding.
    figsize : tuple, optional
        Figure size.
    **kwargs
        Additional arguments passed to seaborn.pairplot.

    Returns
    -------
    seaborn.PairGrid
        The pair grid object.
    """
    if figsize:
        height = figsize[1] / len(columns)
    else:
        height = 2.5

    g = sns.pairplot(
        df[columns + ([hue] if hue and hue not in columns else [])],
        hue=hue,
        height=height,
        diag_kind="kde",
        plot_kws={"alpha": 0.6},
        **kwargs,
    )

    return g


def correlation_with_target(
    df: pd.DataFrame,
    target: str,
    predictors: list[str] | None = None,
    method: Literal["pearson", "spearman", "kendall"] = "pearson",
) -> pd.DataFrame:
    """
    Compute correlations of all variables with a target variable.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    target : str
        Target variable name.
    predictors : list of str, optional
        Predictor variables. If None, uses all numeric columns except target.
    method : {'pearson', 'spearman', 'kendall'}, default 'pearson'
        Correlation method.

    Returns
    -------
    pd.DataFrame
        Correlations with target, sorted by absolute correlation.
    """
    if predictors is None:
        predictors = [
            col
            for col in df.select_dtypes(include=[np.number]).columns
            if col != target
        ]

    results = []
    for pred in predictors:
        result = pairwise_correlation(df, target, pred, method)
        results.append(
            {
                "Variable": pred,
                "Correlation": round(result.correlation, 3),
                "Abs Correlation": abs(result.correlation),
                "p-value": result.pvalue,
                "N": result.n,
            }
        )

    table = pd.DataFrame(results)
    table = table.sort_values("Abs Correlation", ascending=False)
    table = table.drop("Abs Correlation", axis=1)

    return table


def correlation_ci(
    df: pd.DataFrame,
    var1: str,
    var2: str,
    confidence: float = 0.95,
    method: Literal["pearson", "spearman"] = "pearson",
) -> tuple[float, float, float]:
    """
    Compute correlation with confidence interval using Fisher's z-transformation.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    var1 : str
        First variable.
    var2 : str
        Second variable.
    confidence : float, default 0.95
        Confidence level.
    method : {'pearson', 'spearman'}, default 'pearson'
        Correlation method.

    Returns
    -------
    tuple
        (correlation, lower_ci, upper_ci)
    """
    data = df[[var1, var2]].dropna()
    n = len(data)

    if method == "pearson":
        r, _ = stats.pearsonr(data[var1], data[var2])
    else:
        r, _ = stats.spearmanr(data[var1], data[var2])

    # Fisher's z-transformation
    z = np.arctanh(r)
    se = 1 / np.sqrt(n - 3)

    # Confidence interval in z-space
    z_crit = stats.norm.ppf((1 + confidence) / 2)
    z_lower = z - z_crit * se
    z_upper = z + z_crit * se

    # Transform back to correlation space
    r_lower = np.tanh(z_lower)
    r_upper = np.tanh(z_upper)

    return float(r), float(r_lower), float(r_upper)


def compare_correlations(
    df: pd.DataFrame,
    var1: str,
    var2: str,
    var3: str,
    method: Literal["pearson", "spearman"] = "pearson",
) -> dict[str, float]:
    """
    Compare correlation of var1-var2 vs var1-var3 (Williams' test for dependent correlations).

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    var1 : str
        Common variable.
    var2 : str
        First comparison variable.
    var3 : str
        Second comparison variable.
    method : {'pearson', 'spearman'}, default 'pearson'
        Correlation method.

    Returns
    -------
    dict
        Dictionary with r12, r13, r23, t-statistic, and p-value.
    """
    data = df[[var1, var2, var3]].dropna()
    n = len(data)

    if method == "spearman":
        data = data.rank()

    r12, _ = stats.pearsonr(data[var1], data[var2])
    r13, _ = stats.pearsonr(data[var1], data[var3])
    r23, _ = stats.pearsonr(data[var2], data[var3])

    # Williams' test
    r_avg = (r12 + r13) / 2
    det = 1 - r12**2 - r13**2 - r23**2 + 2 * r12 * r13 * r23

    numerator = (r12 - r13) * np.sqrt((n - 1) * (1 + r23))
    denominator = np.sqrt(
        2 * ((n - 1) / (n - 3)) * det + (r_avg**2) * (1 - r23) ** 3
    )

    t_stat = numerator / denominator if denominator != 0 else 0
    p_value = 2 * (1 - stats.t.cdf(abs(t_stat), n - 3))

    return {
        "r12": round(r12, 3),
        "r13": round(r13, 3),
        "r23": round(r23, 3),
        "t_statistic": round(t_stat, 3),
        "p_value": p_value,
    }
