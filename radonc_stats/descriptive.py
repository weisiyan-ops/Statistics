"""
Descriptive Statistics Module
=============================

Functions for summary statistics, distribution analysis, and data exploration.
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
class DistributionResult:
    """Results from distribution analysis."""

    variable: str
    n: int
    mean: float
    std: float
    median: float
    q1: float
    q3: float
    min_val: float
    max_val: float
    skewness: float
    kurtosis: float
    shapiro_stat: float | None
    shapiro_pvalue: float | None
    is_normal: bool


def summary(
    df: pd.DataFrame,
    columns: list[str] | None = None,
    percentiles: list[float] | None = None,
) -> pd.DataFrame:
    """
    Generate comprehensive summary statistics.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    columns : list of str, optional
        Columns to summarize. If None, uses all numeric columns.
    percentiles : list of float, optional
        Percentiles to include. Default: [0.25, 0.5, 0.75].

    Returns
    -------
    pd.DataFrame
        Summary statistics table.
    """
    if columns is None:
        columns = df.select_dtypes(include=[np.number]).columns.tolist()

    percentiles = percentiles or [0.25, 0.5, 0.75]
    data = df[columns]

    # Basic describe
    desc = data.describe(percentiles=percentiles).T

    # Add additional statistics
    desc["missing"] = data.isna().sum()
    desc["missing_pct"] = (data.isna().sum() / len(data) * 100).round(1)
    desc["skewness"] = data.skew()
    desc["kurtosis"] = data.kurtosis()
    desc["iqr"] = desc["75%"] - desc["25%"]
    desc["range"] = desc["max"] - desc["min"]

    # Reorder columns
    col_order = [
        "count",
        "missing",
        "missing_pct",
        "mean",
        "std",
        "min",
        "25%",
        "50%",
        "75%",
        "max",
        "iqr",
        "range",
        "skewness",
        "kurtosis",
    ]
    desc = desc[[c for c in col_order if c in desc.columns]]

    return desc


def summary_by_group(
    df: pd.DataFrame,
    columns: list[str],
    groupby: str,
    stats_funcs: list[str] | None = None,
) -> pd.DataFrame:
    """
    Generate summary statistics stratified by group.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    columns : list of str
        Columns to summarize.
    groupby : str
        Column to group by.
    stats_funcs : list of str, optional
        Statistics to compute. Default: ['count', 'mean', 'std', 'median'].

    Returns
    -------
    pd.DataFrame
        Summary statistics by group.
    """
    stats_funcs = stats_funcs or ["count", "mean", "std", "median"]

    result = df.groupby(groupby)[columns].agg(stats_funcs)

    # Flatten column names
    result.columns = ["_".join(col).strip() for col in result.columns.values]

    return result


def distribution(
    df: pd.DataFrame,
    column: str,
    alpha: float = 0.05,
) -> DistributionResult:
    """
    Analyze distribution of a single variable.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    column : str
        Column to analyze.
    alpha : float, default 0.05
        Significance level for normality test.

    Returns
    -------
    DistributionResult
        Distribution analysis results.
    """
    data = df[column].dropna()
    n = len(data)

    # Basic statistics
    mean_val = float(data.mean())
    std_val = float(data.std())
    median_val = float(data.median())
    q1 = float(data.quantile(0.25))
    q3 = float(data.quantile(0.75))
    min_val = float(data.min())
    max_val = float(data.max())

    # Shape statistics
    skewness = float(stats.skew(data))
    kurtosis = float(stats.kurtosis(data))

    # Normality test (Shapiro-Wilk for n <= 5000, otherwise use D'Agostino)
    shapiro_stat = None
    shapiro_pvalue = None

    if n >= 3:
        if n <= 5000:
            shapiro_stat, shapiro_pvalue = stats.shapiro(data)
        else:
            # Use D'Agostino and Pearson's test for larger samples
            shapiro_stat, shapiro_pvalue = stats.normaltest(data)

    is_normal = shapiro_pvalue > alpha if shapiro_pvalue is not None else False

    return DistributionResult(
        variable=column,
        n=n,
        mean=mean_val,
        std=std_val,
        median=median_val,
        q1=q1,
        q3=q3,
        min_val=min_val,
        max_val=max_val,
        skewness=skewness,
        kurtosis=kurtosis,
        shapiro_stat=shapiro_stat,
        shapiro_pvalue=shapiro_pvalue,
        is_normal=is_normal,
    )


def distribution_table(
    df: pd.DataFrame,
    columns: list[str],
    alpha: float = 0.05,
) -> pd.DataFrame:
    """
    Generate distribution analysis for multiple variables.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    columns : list of str
        Columns to analyze.
    alpha : float, default 0.05
        Significance level for normality test.

    Returns
    -------
    pd.DataFrame
        Distribution analysis table.
    """
    results = []
    for col in columns:
        result = distribution(df, col, alpha)
        results.append(
            {
                "Variable": result.variable,
                "N": result.n,
                "Mean": round(result.mean, 2),
                "SD": round(result.std, 2),
                "Median": round(result.median, 2),
                "IQR": f"{round(result.q1, 2)}-{round(result.q3, 2)}",
                "Range": f"{round(result.min_val, 2)}-{round(result.max_val, 2)}",
                "Skewness": round(result.skewness, 2),
                "Kurtosis": round(result.kurtosis, 2),
                "Normality p": round(result.shapiro_pvalue, 3) if result.shapiro_pvalue else None,
                "Normal": "Yes" if result.is_normal else "No",
            }
        )

    return pd.DataFrame(results)


def missing_summary(
    df: pd.DataFrame,
    columns: list[str] | None = None,
) -> pd.DataFrame:
    """
    Generate summary of missing data patterns.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    columns : list of str, optional
        Columns to analyze. If None, uses all columns.

    Returns
    -------
    pd.DataFrame
        Missing data summary.
    """
    if columns is None:
        columns = df.columns.tolist()

    data = df[columns]
    n_total = len(data)

    missing_data = []
    for col in columns:
        n_missing = data[col].isna().sum()
        pct_missing = n_missing / n_total * 100

        missing_data.append(
            {
                "Variable": col,
                "N Missing": n_missing,
                "N Complete": n_total - n_missing,
                "% Missing": round(pct_missing, 1),
                "% Complete": round(100 - pct_missing, 1),
            }
        )

    result = pd.DataFrame(missing_data)
    result = result.sort_values("N Missing", ascending=False)

    return result


def missing_pattern(
    df: pd.DataFrame,
    columns: list[str] | None = None,
) -> pd.DataFrame:
    """
    Analyze missing data patterns (combinations of missing values).

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    columns : list of str, optional
        Columns to analyze. If None, uses all columns.

    Returns
    -------
    pd.DataFrame
        Missing pattern counts.
    """
    if columns is None:
        columns = df.columns.tolist()

    # Create binary missing indicator
    missing_indicator = df[columns].isna().astype(int)

    # Get unique patterns
    patterns = missing_indicator.groupby(columns, dropna=False).size()
    patterns = patterns.reset_index(name="Count")
    patterns = patterns.sort_values("Count", ascending=False)

    return patterns


def outlier_detection(
    df: pd.DataFrame,
    column: str,
    method: Literal["iqr", "zscore", "both"] = "both",
    iqr_multiplier: float = 1.5,
    zscore_threshold: float = 3.0,
) -> pd.DataFrame:
    """
    Detect outliers in a numeric column.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    column : str
        Column to analyze.
    method : {'iqr', 'zscore', 'both'}, default 'both'
        Outlier detection method.
    iqr_multiplier : float, default 1.5
        IQR multiplier for outlier bounds.
    zscore_threshold : float, default 3.0
        Z-score threshold for outliers.

    Returns
    -------
    pd.DataFrame
        DataFrame with original data and outlier flags.
    """
    result = df[[column]].copy()
    result["index"] = df.index
    data = df[column].dropna()

    if method in ("iqr", "both"):
        q1 = data.quantile(0.25)
        q3 = data.quantile(0.75)
        iqr = q3 - q1
        lower_bound = q1 - iqr_multiplier * iqr
        upper_bound = q3 + iqr_multiplier * iqr
        result["outlier_iqr"] = (df[column] < lower_bound) | (df[column] > upper_bound)

    if method in ("zscore", "both"):
        mean_val = data.mean()
        std_val = data.std()
        if std_val > 0:
            z_scores = np.abs((df[column] - mean_val) / std_val)
            result["zscore"] = z_scores
            result["outlier_zscore"] = z_scores > zscore_threshold
        else:
            result["zscore"] = 0
            result["outlier_zscore"] = False

    if method == "both":
        result["outlier_any"] = result["outlier_iqr"] | result["outlier_zscore"]

    return result


def outlier_summary(
    df: pd.DataFrame,
    columns: list[str],
    method: Literal["iqr", "zscore"] = "iqr",
    iqr_multiplier: float = 1.5,
    zscore_threshold: float = 3.0,
) -> pd.DataFrame:
    """
    Summarize outliers across multiple columns.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    columns : list of str
        Columns to analyze.
    method : {'iqr', 'zscore'}, default 'iqr'
        Outlier detection method.
    iqr_multiplier : float, default 1.5
        IQR multiplier for outlier bounds.
    zscore_threshold : float, default 3.0
        Z-score threshold for outliers.

    Returns
    -------
    pd.DataFrame
        Summary of outliers per column.
    """
    summary_data = []

    for col in columns:
        data = df[col].dropna()
        n = len(data)

        if method == "iqr":
            q1 = data.quantile(0.25)
            q3 = data.quantile(0.75)
            iqr = q3 - q1
            lower = q1 - iqr_multiplier * iqr
            upper = q3 + iqr_multiplier * iqr
            n_outliers = ((data < lower) | (data > upper)).sum()
        else:  # zscore
            z_scores = np.abs(stats.zscore(data))
            n_outliers = (z_scores > zscore_threshold).sum()
            lower = data.mean() - zscore_threshold * data.std()
            upper = data.mean() + zscore_threshold * data.std()

        summary_data.append(
            {
                "Variable": col,
                "N": n,
                "N Outliers": n_outliers,
                "% Outliers": round(n_outliers / n * 100, 1) if n > 0 else 0,
                "Lower Bound": round(lower, 2),
                "Upper Bound": round(upper, 2),
            }
        )

    return pd.DataFrame(summary_data)


def frequency_table(
    df: pd.DataFrame,
    column: str,
    normalize: bool = True,
    dropna: bool = False,
) -> pd.DataFrame:
    """
    Generate frequency table for categorical variable.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    column : str
        Column to analyze.
    normalize : bool, default True
        Include percentages.
    dropna : bool, default False
        Exclude missing values.

    Returns
    -------
    pd.DataFrame
        Frequency table.
    """
    counts = df[column].value_counts(dropna=dropna)
    result = pd.DataFrame({"Category": counts.index, "Count": counts.values})

    if normalize:
        result["Percent"] = (result["Count"] / result["Count"].sum() * 100).round(1)
        result["Cumulative %"] = result["Percent"].cumsum().round(1)

    return result


def crosstab(
    df: pd.DataFrame,
    row: str,
    col: str,
    normalize: Literal["all", "index", "columns"] | bool = False,
    margins: bool = True,
) -> pd.DataFrame:
    """
    Generate cross-tabulation of two categorical variables.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    row : str
        Row variable.
    col : str
        Column variable.
    normalize : {'all', 'index', 'columns'} or bool, default False
        Normalization method. False for no normalization.
    margins : bool, default True
        Include row/column totals.

    Returns
    -------
    pd.DataFrame
        Cross-tabulation table.
    """
    return pd.crosstab(
        df[row],
        df[col],
        normalize=normalize,
        margins=margins,
    )


def histogram(
    df: pd.DataFrame,
    column: str,
    bins: int | str = "auto",
    kde: bool = True,
    ax: plt.Axes | None = None,
    **kwargs: Any,
) -> plt.Axes:
    """
    Plot histogram with optional KDE.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    column : str
        Column to plot.
    bins : int or str, default 'auto'
        Number of bins or binning strategy.
    kde : bool, default True
        Overlay kernel density estimate.
    ax : matplotlib.axes.Axes, optional
        Axes to plot on.
    **kwargs
        Additional arguments passed to seaborn.histplot.

    Returns
    -------
    matplotlib.axes.Axes
        The axes with the plot.
    """
    if ax is None:
        _, ax = plt.subplots()

    sns.histplot(
        data=df,
        x=column,
        bins=bins,
        kde=kde,
        ax=ax,
        **kwargs,
    )

    ax.set_xlabel(column)
    ax.set_ylabel("Frequency")

    return ax


def boxplot(
    df: pd.DataFrame,
    column: str,
    groupby: str | None = None,
    ax: plt.Axes | None = None,
    **kwargs: Any,
) -> plt.Axes:
    """
    Plot boxplot, optionally grouped.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    column : str
        Column to plot.
    groupby : str, optional
        Grouping variable.
    ax : matplotlib.axes.Axes, optional
        Axes to plot on.
    **kwargs
        Additional arguments passed to seaborn.boxplot.

    Returns
    -------
    matplotlib.axes.Axes
        The axes with the plot.
    """
    if ax is None:
        _, ax = plt.subplots()

    if groupby:
        sns.boxplot(data=df, x=groupby, y=column, ax=ax, **kwargs)
    else:
        sns.boxplot(data=df, y=column, ax=ax, **kwargs)

    return ax


def qq_plot(
    df: pd.DataFrame,
    column: str,
    ax: plt.Axes | None = None,
    **kwargs: Any,
) -> plt.Axes:
    """
    Generate Q-Q plot for normality assessment.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    column : str
        Column to plot.
    ax : matplotlib.axes.Axes, optional
        Axes to plot on.
    **kwargs
        Additional arguments passed to scipy.stats.probplot.

    Returns
    -------
    matplotlib.axes.Axes
        The axes with the plot.
    """
    if ax is None:
        _, ax = plt.subplots()

    data = df[column].dropna()
    stats.probplot(data, dist="norm", plot=ax, **kwargs)

    ax.set_title(f"Q-Q Plot: {column}")

    return ax
