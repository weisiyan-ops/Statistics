"""
Table 1 Module
==============

Functions for creating demographics and baseline characteristics tables
commonly used as "Table 1" in clinical research papers.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy import stats


def create(
    df: pd.DataFrame,
    groupby: str | None = None,
    continuous: list[str] | None = None,
    categorical: list[str] | None = None,
    continuous_format: Literal["mean_sd", "median_iqr", "both"] = "mean_sd",
    show_pvalues: bool = True,
    show_n: bool = True,
    show_missing: bool = False,
    decimal_places: int = 1,
    overall_column: bool = True,
) -> pd.DataFrame:
    """
    Create Table 1 (demographics and baseline characteristics).

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    groupby : str, optional
        Column to stratify by. If None, creates single-column table.
    continuous : list of str, optional
        Continuous variable columns.
    categorical : list of str, optional
        Categorical variable columns.
    continuous_format : {'mean_sd', 'median_iqr', 'both'}, default 'mean_sd'
        Format for continuous variables.
    show_pvalues : bool, default True
        Show p-values for group comparisons.
    show_n : bool, default True
        Show sample size in column headers.
    show_missing : bool, default False
        Show missing value counts.
    decimal_places : int, default 1
        Decimal places for numeric values.
    overall_column : bool, default True
        Include overall column when groupby is specified.

    Returns
    -------
    pd.DataFrame
        Table 1 as a DataFrame.
    """
    continuous = continuous or []
    categorical = categorical or []

    rows = []

    # Get groups
    if groupby:
        groups = df[groupby].dropna().unique()
        groups = sorted(groups, key=lambda x: str(x))
    else:
        groups = []

    # Build column headers
    if groupby and show_n:
        headers = {}
        if overall_column:
            headers["Overall"] = f"Overall (n={len(df)})"
        for g in groups:
            n = (df[groupby] == g).sum()
            headers[g] = f"{g} (n={n})"
    else:
        headers = {}
        if overall_column or not groupby:
            headers["Overall"] = "Overall"
        for g in groups:
            headers[g] = str(g)

    # Process continuous variables
    for var in continuous:
        row = _process_continuous(
            df, var, groupby, groups, continuous_format, decimal_places,
            show_pvalues, show_missing, overall_column
        )
        rows.append(row)

    # Process categorical variables
    for var in categorical:
        cat_rows = _process_categorical(
            df, var, groupby, groups, decimal_places,
            show_pvalues, show_missing, overall_column
        )
        rows.extend(cat_rows)

    # Create DataFrame
    if not rows:
        return pd.DataFrame()

    result = pd.DataFrame(rows)

    # Rename columns with headers
    rename_map = {"Variable": "Variable"}
    if overall_column or not groupby:
        rename_map["Overall"] = headers.get("Overall", "Overall")
    for g in groups:
        rename_map[str(g)] = headers.get(g, str(g))
    if show_pvalues and groupby:
        rename_map["p-value"] = "p-value"

    # Only rename columns that exist
    result = result.rename(columns={k: v for k, v in rename_map.items() if k in result.columns})

    return result


def _process_continuous(
    df: pd.DataFrame,
    var: str,
    groupby: str | None,
    groups: list,
    format_type: str,
    decimals: int,
    show_pvalues: bool,
    show_missing: bool,
    overall_column: bool,
) -> dict:
    """Process a continuous variable for Table 1."""
    row = {"Variable": var}

    def format_stats(data: pd.Series) -> str:
        data = data.dropna()
        if len(data) == 0:
            return "-"

        mean = data.mean()
        std = data.std()
        median = data.median()
        q1 = data.quantile(0.25)
        q3 = data.quantile(0.75)

        if format_type == "mean_sd":
            return f"{mean:.{decimals}f} ({std:.{decimals}f})"
        elif format_type == "median_iqr":
            return f"{median:.{decimals}f} [{q1:.{decimals}f}-{q3:.{decimals}f}]"
        else:  # both
            return f"{mean:.{decimals}f} ({std:.{decimals}f}) / {median:.{decimals}f} [{q1:.{decimals}f}-{q3:.{decimals}f}]"

    # Overall statistics
    if overall_column or not groupby:
        row["Overall"] = format_stats(df[var])

    # Group statistics
    if groupby:
        for g in groups:
            group_data = df[df[groupby] == g][var]
            row[str(g)] = format_stats(group_data)

        # P-value
        if show_pvalues and len(groups) >= 2:
            group_data_list = [df[df[groupby] == g][var].dropna() for g in groups]
            group_data_list = [g for g in group_data_list if len(g) > 0]

            if len(group_data_list) >= 2:
                if len(groups) == 2:
                    # Check normality
                    try:
                        all_data = pd.concat(group_data_list)
                        _, norm_p = stats.shapiro(all_data[:min(5000, len(all_data))])
                        if norm_p > 0.05:
                            _, p = stats.ttest_ind(*group_data_list)
                        else:
                            _, p = stats.mannwhitneyu(*group_data_list)
                    except Exception:
                        p = np.nan
                else:
                    # ANOVA or Kruskal-Wallis
                    try:
                        _, p = stats.kruskal(*group_data_list)
                    except Exception:
                        p = np.nan

                row["p-value"] = _format_pvalue(p)

    return row


def _process_categorical(
    df: pd.DataFrame,
    var: str,
    groupby: str | None,
    groups: list,
    decimals: int,
    show_pvalues: bool,
    show_missing: bool,
    overall_column: bool,
) -> list[dict]:
    """Process a categorical variable for Table 1."""
    rows = []

    # Get all categories
    categories = df[var].dropna().unique()
    categories = sorted(categories, key=lambda x: str(x))

    # Variable name row
    header_row = {"Variable": f"{var}, n (%)"}
    if overall_column or not groupby:
        header_row["Overall"] = ""
    for g in groups:
        header_row[str(g)] = ""

    # P-value for categorical variable
    if show_pvalues and groupby and len(groups) >= 2:
        try:
            contingency = pd.crosstab(df[var], df[groupby])
            if contingency.shape[0] >= 2 and contingency.shape[1] >= 2:
                # Use Fisher's exact for 2x2, chi-square otherwise
                if contingency.shape == (2, 2):
                    _, p = stats.fisher_exact(contingency)
                else:
                    chi2, p, _, _ = stats.chi2_contingency(contingency)
                header_row["p-value"] = _format_pvalue(p)
            else:
                header_row["p-value"] = "-"
        except Exception:
            header_row["p-value"] = "-"

    rows.append(header_row)

    # Category rows
    for cat in categories:
        row = {"Variable": f"  {cat}"}

        # Overall
        if overall_column or not groupby:
            n_total = len(df)
            n_cat = (df[var] == cat).sum()
            pct = n_cat / n_total * 100 if n_total > 0 else 0
            row["Overall"] = f"{n_cat} ({pct:.{decimals}f}%)"

        # By group
        if groupby:
            for g in groups:
                group_df = df[df[groupby] == g]
                n_total = len(group_df)
                n_cat = (group_df[var] == cat).sum()
                pct = n_cat / n_total * 100 if n_total > 0 else 0
                row[str(g)] = f"{n_cat} ({pct:.{decimals}f}%)"

            if show_pvalues:
                row["p-value"] = ""  # P-value shown on header row

        rows.append(row)

    return rows


def _format_pvalue(p: float) -> str:
    """Format p-value for display."""
    if pd.isna(p):
        return "-"
    if p < 0.001:
        return "<0.001"
    return f"{p:.3f}"


def add_pvalues(
    table1: pd.DataFrame,
    df: pd.DataFrame,
    groupby: str,
    continuous: list[str] | None = None,
    categorical: list[str] | None = None,
) -> pd.DataFrame:
    """
    Add p-values to an existing Table 1.

    Parameters
    ----------
    table1 : pd.DataFrame
        Existing Table 1 DataFrame.
    df : pd.DataFrame
        Original data DataFrame.
    groupby : str
        Grouping variable.
    continuous : list of str, optional
        Continuous variables.
    categorical : list of str, optional
        Categorical variables.

    Returns
    -------
    pd.DataFrame
        Table 1 with p-value column added.
    """
    # This is a simplified implementation
    # Full implementation would match rows and compute appropriate tests
    if "p-value" in table1.columns:
        return table1

    pvalues = []
    groups = df[groupby].dropna().unique()

    for _, row in table1.iterrows():
        var_name = row["Variable"].strip()

        # Check if this is a continuous variable or categorical header
        if continuous and var_name in continuous:
            group_data = [df[df[groupby] == g][var_name].dropna() for g in groups]
            group_data = [g for g in group_data if len(g) > 0]
            if len(group_data) >= 2:
                try:
                    _, p = stats.mannwhitneyu(*group_data[:2])
                    pvalues.append(_format_pvalue(p))
                except Exception:
                    pvalues.append("-")
            else:
                pvalues.append("-")
        else:
            pvalues.append("")

    table1["p-value"] = pvalues
    return table1


def to_word(
    table1: pd.DataFrame,
    filepath: str | Path,
    title: str = "Table 1. Patient Characteristics",
    **kwargs: Any,
) -> None:
    """
    Export Table 1 to Word document.

    Parameters
    ----------
    table1 : pd.DataFrame
        Table 1 DataFrame.
    filepath : str or Path
        Output file path (.docx).
    title : str, default 'Table 1. Patient Characteristics'
        Table title.
    **kwargs
        Additional arguments passed to tables.to_word.
    """
    from . import tables

    tables.to_word(table1, filepath, title=title, **kwargs)


def to_latex(
    table1: pd.DataFrame,
    filepath: str | Path | None = None,
    caption: str = "Patient Characteristics",
    label: str = "tab:table1",
    **kwargs: Any,
) -> str:
    """
    Export Table 1 to LaTeX format.

    Parameters
    ----------
    table1 : pd.DataFrame
        Table 1 DataFrame.
    filepath : str or Path, optional
        Output file path (.tex).
    caption : str, default 'Patient Characteristics'
        Table caption.
    label : str, default 'tab:table1'
        LaTeX label.
    **kwargs
        Additional arguments passed to tables.to_latex.

    Returns
    -------
    str
        LaTeX table string.
    """
    from . import tables

    return tables.to_latex(table1, filepath, caption=caption, label=label, **kwargs)


def to_csv(
    table1: pd.DataFrame,
    filepath: str | Path,
    **kwargs: Any,
) -> None:
    """
    Export Table 1 to CSV file.

    Parameters
    ----------
    table1 : pd.DataFrame
        Table 1 DataFrame.
    filepath : str or Path
        Output file path (.csv).
    **kwargs
        Additional arguments passed to tables.to_csv.
    """
    from . import tables

    tables.to_csv(table1, filepath, **kwargs)


def to_html(
    table1: pd.DataFrame,
    filepath: str | Path | None = None,
    title: str = "Table 1. Patient Characteristics",
    **kwargs: Any,
) -> str:
    """
    Export Table 1 to HTML.

    Parameters
    ----------
    table1 : pd.DataFrame
        Table 1 DataFrame.
    filepath : str or Path, optional
        Output file path (.html).
    title : str, default 'Table 1. Patient Characteristics'
        Table title.
    **kwargs
        Additional arguments passed to tables.to_html.

    Returns
    -------
    str
        HTML string.
    """
    from . import tables

    return tables.to_html(table1, filepath, title=title, **kwargs)


def auto_detect_types(
    df: pd.DataFrame,
    columns: list[str],
    max_categories: int = 10,
) -> tuple[list[str], list[str]]:
    """
    Automatically detect continuous vs categorical variables.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    columns : list of str
        Columns to classify.
    max_categories : int, default 10
        Maximum unique values for categorical classification.

    Returns
    -------
    tuple
        (continuous_vars, categorical_vars)
    """
    continuous = []
    categorical = []

    for col in columns:
        if col not in df.columns:
            continue

        n_unique = df[col].nunique()
        is_numeric = pd.api.types.is_numeric_dtype(df[col])

        if is_numeric and n_unique > max_categories:
            continuous.append(col)
        else:
            categorical.append(col)

    return continuous, categorical


def standardized_mean_difference(
    df: pd.DataFrame,
    variable: str,
    groupby: str,
) -> float:
    """
    Calculate standardized mean difference (SMD) for a variable.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    variable : str
        Variable to analyze.
    groupby : str
        Binary grouping variable.

    Returns
    -------
    float
        Standardized mean difference.
    """
    groups = df[groupby].dropna().unique()
    if len(groups) != 2:
        raise ValueError("SMD requires exactly 2 groups")

    group1 = df[df[groupby] == groups[0]][variable].dropna()
    group2 = df[df[groupby] == groups[1]][variable].dropna()

    mean1, mean2 = group1.mean(), group2.mean()
    var1, var2 = group1.var(), group2.var()
    n1, n2 = len(group1), len(group2)

    # Pooled standard deviation
    pooled_var = ((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2)
    pooled_std = np.sqrt(pooled_var)

    if pooled_std == 0:
        return 0.0

    smd = (mean1 - mean2) / pooled_std
    return float(smd)


def smd_table(
    df: pd.DataFrame,
    groupby: str,
    continuous: list[str],
) -> pd.DataFrame:
    """
    Create table of standardized mean differences.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    groupby : str
        Binary grouping variable.
    continuous : list of str
        Continuous variables.

    Returns
    -------
    pd.DataFrame
        SMD table.
    """
    results = []
    for var in continuous:
        try:
            smd = standardized_mean_difference(df, var, groupby)
            results.append(
                {
                    "Variable": var,
                    "SMD": round(smd, 3),
                    "Balanced": "Yes" if abs(smd) < 0.1 else "No",
                }
            )
        except Exception:
            results.append(
                {
                    "Variable": var,
                    "SMD": "-",
                    "Balanced": "-",
                }
            )

    return pd.DataFrame(results)
