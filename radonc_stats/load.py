"""
Data Loading, Validation, and Preprocessing Module
===================================================

Functions for loading clinical data, validating outcomes and predictors,
and preprocessing for statistical analysis.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


def read_csv(
    filepath: str | Path,
    date_columns: list[str] | None = None,
    categorical_columns: list[str] | None = None,
    **kwargs: Any,
) -> pd.DataFrame:
    """
    Load a CSV file with intelligent type inference.

    Parameters
    ----------
    filepath : str or Path
        Path to the CSV file.
    date_columns : list of str, optional
        Columns to parse as dates.
    categorical_columns : list of str, optional
        Columns to convert to categorical dtype.
    **kwargs
        Additional arguments passed to pd.read_csv.

    Returns
    -------
    pd.DataFrame
        Loaded DataFrame with appropriate dtypes.
    """
    parse_dates = date_columns if date_columns else False
    df = pd.read_csv(filepath, parse_dates=parse_dates, **kwargs)

    if categorical_columns:
        for col in categorical_columns:
            if col in df.columns:
                df[col] = df[col].astype("category")

    return df


def read_excel(
    filepath: str | Path,
    sheet_name: str | int = 0,
    date_columns: list[str] | None = None,
    categorical_columns: list[str] | None = None,
    **kwargs: Any,
) -> pd.DataFrame:
    """
    Load an Excel file with intelligent type inference.

    Parameters
    ----------
    filepath : str or Path
        Path to the Excel file.
    sheet_name : str or int, default 0
        Sheet name or index to read.
    date_columns : list of str, optional
        Columns to parse as dates.
    categorical_columns : list of str, optional
        Columns to convert to categorical dtype.
    **kwargs
        Additional arguments passed to pd.read_excel.

    Returns
    -------
    pd.DataFrame
        Loaded DataFrame with appropriate dtypes.
    """
    parse_dates = date_columns if date_columns else False
    df = pd.read_excel(
        filepath, sheet_name=sheet_name, parse_dates=parse_dates, **kwargs
    )

    if categorical_columns:
        for col in categorical_columns:
            if col in df.columns:
                df[col] = df[col].astype("category")

    return df


def validate_outcomes(
    df: pd.DataFrame,
    outcomes: list[str],
    allow_missing: bool = False,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Validate that outcome columns exist and contain valid data.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    outcomes : list of str
        Names of outcome columns to validate.
    allow_missing : bool, default False
        If False, raises error when outcomes have missing values.
    verbose : bool, default True
        Print validation summary.

    Returns
    -------
    pd.DataFrame
        Original DataFrame (unchanged if validation passes).

    Raises
    ------
    ValueError
        If outcome columns are missing or contain invalid data.
    """
    missing_cols = [col for col in outcomes if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Outcome columns not found: {missing_cols}")

    issues = []
    for col in outcomes:
        n_missing = df[col].isna().sum()
        n_total = len(df)

        if verbose:
            print(f"Outcome '{col}': {n_total - n_missing}/{n_total} valid values")

        if n_missing > 0 and not allow_missing:
            issues.append(f"'{col}' has {n_missing} missing values")

    if issues:
        raise ValueError("Outcome validation failed:\n  - " + "\n  - ".join(issues))

    return df


def validate_predictors(
    df: pd.DataFrame,
    predictors: list[str],
    max_missing_pct: float = 0.2,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Validate predictor columns for analysis readiness.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    predictors : list of str
        Names of predictor columns to validate.
    max_missing_pct : float, default 0.2
        Maximum allowed proportion of missing values (0-1).
    verbose : bool, default True
        Print validation summary.

    Returns
    -------
    pd.DataFrame
        Original DataFrame (unchanged if validation passes).

    Raises
    ------
    ValueError
        If predictor columns are missing or have too many missing values.
    """
    missing_cols = [col for col in predictors if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Predictor columns not found: {missing_cols}")

    issues = []
    for col in predictors:
        n_missing = df[col].isna().sum()
        n_total = len(df)
        pct_missing = n_missing / n_total

        if verbose:
            print(
                f"Predictor '{col}': {n_total - n_missing}/{n_total} valid "
                f"({pct_missing:.1%} missing)"
            )

        if pct_missing > max_missing_pct:
            issues.append(
                f"'{col}' has {pct_missing:.1%} missing (max {max_missing_pct:.1%})"
            )

    if issues:
        raise ValueError(
            "Predictor validation failed:\n  - " + "\n  - ".join(issues)
        )

    return df


def preprocess(
    df: pd.DataFrame,
    continuous: list[str] | None = None,
    categorical: list[str] | None = None,
    impute_continuous: Literal["mean", "median", "none"] = "median",
    impute_categorical: Literal["mode", "missing", "none"] = "mode",
    encode_categorical: bool = False,
    standardize: bool = False,
    drop_na: bool = False,
) -> pd.DataFrame:
    """
    Preprocess DataFrame for statistical analysis.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    continuous : list of str, optional
        Continuous variable columns.
    categorical : list of str, optional
        Categorical variable columns.
    impute_continuous : {'mean', 'median', 'none'}, default 'median'
        Imputation method for continuous variables.
    impute_categorical : {'mode', 'missing', 'none'}, default 'mode'
        Imputation method for categorical variables.
    encode_categorical : bool, default False
        If True, one-hot encode categorical variables.
    standardize : bool, default False
        If True, standardize continuous variables (z-score).
    drop_na : bool, default False
        If True, drop rows with any remaining missing values.

    Returns
    -------
    pd.DataFrame
        Preprocessed DataFrame.
    """
    df = df.copy()
    continuous = continuous or []
    categorical = categorical or []

    # Impute continuous variables
    if continuous and impute_continuous != "none":
        for col in continuous:
            if col in df.columns and df[col].isna().any():
                if impute_continuous == "mean":
                    df[col] = df[col].fillna(df[col].mean())
                elif impute_continuous == "median":
                    df[col] = df[col].fillna(df[col].median())

    # Impute categorical variables
    if categorical and impute_categorical != "none":
        for col in categorical:
            if col in df.columns and df[col].isna().any():
                if impute_categorical == "mode":
                    mode_val = df[col].mode()
                    if len(mode_val) > 0:
                        df[col] = df[col].fillna(mode_val[0])
                elif impute_categorical == "missing":
                    df[col] = df[col].fillna("Missing")

    # Standardize continuous variables
    if standardize and continuous:
        for col in continuous:
            if col in df.columns:
                mean_val = df[col].mean()
                std_val = df[col].std()
                if std_val > 0:
                    df[col] = (df[col] - mean_val) / std_val

    # One-hot encode categorical variables
    if encode_categorical and categorical:
        df = pd.get_dummies(df, columns=categorical, drop_first=True)

    # Drop remaining NaN rows
    if drop_na:
        df = df.dropna()

    return df


def split_data(
    df: pd.DataFrame,
    test_size: float = 0.2,
    stratify_by: str | None = None,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split data into training and test sets.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    test_size : float, default 0.2
        Proportion of data for test set (0-1).
    stratify_by : str, optional
        Column name to stratify by (for classification tasks).
    random_state : int, default 42
        Random seed for reproducibility.

    Returns
    -------
    tuple of pd.DataFrame
        (train_df, test_df)
    """
    stratify = df[stratify_by] if stratify_by else None

    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        stratify=stratify,
        random_state=random_state,
    )

    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)


def detect_variable_types(
    df: pd.DataFrame,
    max_categories: int = 10,
) -> dict[str, list[str]]:
    """
    Automatically detect continuous vs categorical variables.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    max_categories : int, default 10
        Maximum unique values for a column to be considered categorical.

    Returns
    -------
    dict
        Dictionary with keys 'continuous', 'categorical', 'binary', 'datetime'.
    """
    result: dict[str, list[str]] = {
        "continuous": [],
        "categorical": [],
        "binary": [],
        "datetime": [],
    }

    for col in df.columns:
        dtype = df[col].dtype
        n_unique = df[col].nunique()

        if pd.api.types.is_datetime64_any_dtype(dtype):
            result["datetime"].append(col)
        elif pd.api.types.is_bool_dtype(dtype) or n_unique == 2:
            result["binary"].append(col)
        elif pd.api.types.is_numeric_dtype(dtype) and n_unique > max_categories:
            result["continuous"].append(col)
        else:
            result["categorical"].append(col)

    return result


def create_survival_data(
    df: pd.DataFrame,
    time_col: str,
    event_col: str,
    censor_value: int | str = 0,
) -> pd.DataFrame:
    """
    Prepare DataFrame for survival analysis.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    time_col : str
        Name of the time-to-event column.
    event_col : str
        Name of the event/censoring indicator column.
    censor_value : int or str, default 0
        Value indicating censoring (event=0 or 'Censored').

    Returns
    -------
    pd.DataFrame
        DataFrame with standardized survival columns:
        - 'time': numeric time values (non-negative)
        - 'event': binary indicator (1=event, 0=censored)
    """
    df = df.copy()

    # Ensure time is numeric and non-negative
    df["time"] = pd.to_numeric(df[time_col], errors="coerce")
    df.loc[df["time"] < 0, "time"] = np.nan

    # Standardize event indicator to binary
    if df[event_col].dtype == object:
        df["event"] = (df[event_col] != censor_value).astype(int)
    else:
        df["event"] = (df[event_col] != censor_value).astype(int)

    return df


def filter_complete_cases(
    df: pd.DataFrame,
    columns: list[str] | None = None,
) -> pd.DataFrame:
    """
    Filter to complete cases for specified columns.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    columns : list of str, optional
        Columns to check for completeness. If None, checks all columns.

    Returns
    -------
    pd.DataFrame
        DataFrame with only complete cases.
    """
    if columns is None:
        return df.dropna()

    mask = df[columns].notna().all(axis=1)
    return df[mask].copy()


def summary_info(df: pd.DataFrame) -> pd.DataFrame:
    """
    Generate a summary of DataFrame columns.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.

    Returns
    -------
    pd.DataFrame
        Summary with column name, dtype, non-null count, null count, unique values.
    """
    info_data = []
    for col in df.columns:
        info_data.append(
            {
                "Column": col,
                "Dtype": str(df[col].dtype),
                "Non-Null": df[col].notna().sum(),
                "Null": df[col].isna().sum(),
                "Null %": f"{df[col].isna().mean() * 100:.1f}%",
                "Unique": df[col].nunique(),
            }
        )

    return pd.DataFrame(info_data)
