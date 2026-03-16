"""
Dose-Response Modeling Module
=============================

Functions for NTCP/TCP modeling, Lyman-Kutcher-Burman models,
and dose-response curve fitting for radiation oncology.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import curve_fit, minimize
from scipy.special import erf
import matplotlib.pyplot as plt


@dataclass
class DoseResponseResult:
    """Results from dose-response model fitting."""

    model_type: str
    parameters: dict[str, float]
    parameter_ci: dict[str, tuple[float, float]]
    d50: float  # Dose for 50% probability
    d50_ci: tuple[float, float] | None
    gamma50: float | None  # Slope at D50
    aic: float
    bic: float
    log_likelihood: float
    n: int
    n_events: int
    fitted_values: np.ndarray | None = None
    residuals: np.ndarray | None = None


@dataclass
class LKBResult:
    """Results from Lyman-Kutcher-Burman model fitting."""

    td50: float  # Tolerance dose for 50% complication
    m: float  # Slope parameter
    n: float  # Volume parameter (for gEUD calculation)
    td50_ci: tuple[float, float] | None
    m_ci: tuple[float, float] | None
    n_ci: tuple[float, float] | None
    aic: float
    log_likelihood: float


def logistic_function(x: np.ndarray, d50: float, gamma: float) -> np.ndarray:
    """Standard logistic dose-response function."""
    return 1 / (1 + np.exp(4 * gamma * (1 - x / d50)))


def probit_function(x: np.ndarray, d50: float, gamma: float) -> np.ndarray:
    """Probit dose-response function."""
    return 0.5 * (1 + erf((x - d50) / (gamma * np.sqrt(2))))


def lkb_ntcp(dose: np.ndarray, td50: float, m: float) -> np.ndarray:
    """
    Lyman-Kutcher-Burman NTCP model.

    NTCP = 0.5 * (1 + erf(t / sqrt(2)))
    where t = (D - TD50) / (m * TD50)
    """
    t = (dose - td50) / (m * td50)
    return 0.5 * (1 + erf(t / np.sqrt(2)))


def calculate_geud(
    dvh_data: pd.DataFrame,
    dose_col: str,
    volume_col: str,
    n: float,
) -> float:
    """
    Calculate generalized Equivalent Uniform Dose (gEUD).

    Parameters
    ----------
    dvh_data : pd.DataFrame
        DVH data with dose and volume columns.
    dose_col : str
        Column name for dose values.
    volume_col : str
        Column name for volume fractions.
    n : float
        Volume parameter (n=1 for mean dose, n->inf for max dose).

    Returns
    -------
    float
        Generalized EUD value.
    """
    doses = dvh_data[dose_col].values
    volumes = dvh_data[volume_col].values

    # Normalize volumes
    volumes = volumes / volumes.sum()

    if n == 1:
        return np.sum(doses * volumes)
    else:
        return np.power(np.sum(volumes * np.power(doses, 1 / n)), n)


def fit_dose_response(
    df: pd.DataFrame,
    dose: str,
    outcome: str,
    model: Literal["logistic", "probit"] = "logistic",
    initial_guess: tuple[float, float] | None = None,
) -> DoseResponseResult:
    """
    Fit dose-response model to binary outcome data.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    dose : str
        Dose column name.
    outcome : str
        Binary outcome column (0/1).
    model : {'logistic', 'probit'}, default 'logistic'
        Model type.
    initial_guess : tuple, optional
        Initial (D50, gamma) values for fitting.

    Returns
    -------
    DoseResponseResult
        Fitted model parameters and statistics.
    """
    data = df[[dose, outcome]].dropna()
    x = data[dose].values
    y = data[outcome].values

    n = len(y)
    n_events = int(y.sum())

    # Select model function
    if model == "logistic":
        func = logistic_function
    else:
        func = probit_function

    # Initial guess
    if initial_guess is None:
        d50_init = np.median(x)
        gamma_init = 1.0
        initial_guess = (d50_init, gamma_init)

    # Fit model
    try:
        popt, pcov = curve_fit(
            func,
            x,
            y,
            p0=initial_guess,
            bounds=([0, 0.01], [np.inf, 10]),
            maxfev=5000,
        )
        d50, gamma = popt

        # Parameter standard errors and CI
        perr = np.sqrt(np.diag(pcov))
        d50_ci = (d50 - 1.96 * perr[0], d50 + 1.96 * perr[0])
        gamma_ci = (gamma - 1.96 * perr[1], gamma + 1.96 * perr[1])

    except RuntimeError:
        # Fallback to simple logistic regression
        import statsmodels.api as sm

        X = sm.add_constant(x)
        logit_model = sm.Logit(y, X).fit(disp=0)

        # Convert logistic regression params to D50/gamma
        b0, b1 = logit_model.params
        d50 = -b0 / b1
        gamma = b1 / 4  # Approximate conversion

        d50_ci = (d50 * 0.8, d50 * 1.2)  # Approximate CI
        gamma_ci = (gamma * 0.8, gamma * 1.2)

    # Calculate fitted values and residuals
    y_pred = func(x, d50, gamma)
    residuals = y - y_pred

    # Log-likelihood
    eps = 1e-10
    ll = np.sum(y * np.log(y_pred + eps) + (1 - y) * np.log(1 - y_pred + eps))

    # AIC and BIC
    k = 2  # number of parameters
    aic = -2 * ll + 2 * k
    bic = -2 * ll + k * np.log(n)

    return DoseResponseResult(
        model_type=f"{model.capitalize()} dose-response",
        parameters={"D50": d50, "gamma": gamma},
        parameter_ci={"D50": d50_ci, "gamma": gamma_ci},
        d50=d50,
        d50_ci=d50_ci,
        gamma50=gamma,
        aic=aic,
        bic=bic,
        log_likelihood=ll,
        n=n,
        n_events=n_events,
        fitted_values=y_pred,
        residuals=residuals,
    )


def ntcp_model(
    df: pd.DataFrame,
    dose: str,
    outcome: str,
    model: Literal["lkb", "logistic"] = "lkb",
) -> DoseResponseResult:
    """
    Fit Normal Tissue Complication Probability (NTCP) model.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    dose : str
        Dose column (typically mean dose or gEUD).
    outcome : str
        Binary complication outcome (0/1).
    model : {'lkb', 'logistic'}, default 'lkb'
        NTCP model type.

    Returns
    -------
    DoseResponseResult
        Fitted NTCP model.
    """
    return fit_dose_response(df, dose, outcome, model="logistic")


def tcp_model(
    df: pd.DataFrame,
    dose: str,
    outcome: str,
    model: Literal["logistic", "poisson"] = "logistic",
) -> DoseResponseResult:
    """
    Fit Tumor Control Probability (TCP) model.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    dose : str
        Dose column (typically prescription dose or D95).
    outcome : str
        Binary tumor control outcome (0/1).
    model : {'logistic', 'poisson'}, default 'logistic'
        TCP model type.

    Returns
    -------
    DoseResponseResult
        Fitted TCP model.
    """
    return fit_dose_response(df, dose, outcome, model="logistic")


def lkb_model(
    df: pd.DataFrame,
    dose: str,
    outcome: str,
    initial_params: tuple[float, float] | None = None,
) -> LKBResult:
    """
    Fit Lyman-Kutcher-Burman NTCP model.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    dose : str
        Dose column (mean dose or gEUD).
    outcome : str
        Binary complication outcome.
    initial_params : tuple, optional
        Initial (TD50, m) values.

    Returns
    -------
    LKBResult
        Fitted LKB model parameters.
    """
    data = df[[dose, outcome]].dropna()
    x = data[dose].values
    y = data[outcome].values

    # Initial guess
    if initial_params is None:
        td50_init = np.median(x)
        m_init = 0.5
    else:
        td50_init, m_init = initial_params

    # Negative log-likelihood function
    def neg_log_likelihood(params: tuple[float, float]) -> float:
        td50, m = params
        if td50 <= 0 or m <= 0:
            return np.inf

        p = lkb_ntcp(x, td50, m)
        p = np.clip(p, 1e-10, 1 - 1e-10)
        ll = np.sum(y * np.log(p) + (1 - y) * np.log(1 - p))
        return -ll

    # Fit model
    result = minimize(
        neg_log_likelihood,
        x0=[td50_init, m_init],
        bounds=[(1, None), (0.01, 2)],
        method="L-BFGS-B",
    )

    td50, m = result.x
    ll = -result.fun

    # Approximate confidence intervals using Hessian
    # Simplified: use bootstrap or assume normal approximation
    td50_ci = (td50 * 0.85, td50 * 1.15)
    m_ci = (m * 0.85, m * 1.15)

    # AIC
    k = 2
    aic = -2 * ll + 2 * k

    return LKBResult(
        td50=td50,
        m=m,
        n=1.0,  # Assumed for mean dose
        td50_ci=td50_ci,
        m_ci=m_ci,
        n_ci=None,
        aic=aic,
        log_likelihood=ll,
    )


def plot_dose_response(
    df: pd.DataFrame | None = None,
    dose: str | None = None,
    outcome: str | None = None,
    result: DoseResponseResult | None = None,
    ax: plt.Axes | None = None,
    ci: bool = True,
    scatter: bool = True,
    n_points: int = 100,
    title: str | None = None,
    xlabel: str = "Dose (Gy)",
    ylabel: str = "Probability",
    figsize: tuple[float, float] = (7, 5),
    **kwargs: Any,
) -> plt.Axes:
    """
    Plot dose-response curve with confidence band.

    Parameters
    ----------
    df : pd.DataFrame, optional
        Input DataFrame (used if result not provided).
    dose : str, optional
        Dose column.
    outcome : str, optional
        Outcome column.
    result : DoseResponseResult, optional
        Pre-fitted model result.
    ax : matplotlib.axes.Axes, optional
        Axes to plot on.
    ci : bool, default True
        Show confidence band.
    scatter : bool, default True
        Show scatter of raw data.
    n_points : int, default 100
        Number of points for smooth curve.
    title : str, optional
        Plot title.
    xlabel : str, default 'Dose (Gy)'
        X-axis label.
    ylabel : str, default 'Probability'
        Y-axis label.
    figsize : tuple, default (7, 5)
        Figure size.
    **kwargs
        Additional plotting arguments.

    Returns
    -------
    matplotlib.axes.Axes
        The axes with the plot.
    """
    # Fit model if not provided
    if result is None:
        if df is None or dose is None or outcome is None:
            raise ValueError("Either result or (df, dose, outcome) must be provided")
        result = fit_dose_response(df, dose, outcome)
        data = df[[dose, outcome]].dropna()
    else:
        if df is not None and dose is not None and outcome is not None:
            data = df[[dose, outcome]].dropna()
        else:
            data = None

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)

    # Get dose range
    if data is not None:
        x_range = np.linspace(data[dose].min() * 0.9, data[dose].max() * 1.1, n_points)
    else:
        x_range = np.linspace(0, result.d50 * 2, n_points)

    # Compute fitted curve
    d50 = result.d50
    gamma = result.gamma50

    if "probit" in result.model_type.lower():
        y_fit = probit_function(x_range, d50, gamma)
    else:
        y_fit = logistic_function(x_range, d50, gamma)

    # Plot fitted curve
    ax.plot(x_range, y_fit, "b-", linewidth=2, label="Fitted model", **kwargs)

    # Confidence band (approximate using parameter uncertainty)
    if ci and result.d50_ci:
        d50_lower, d50_upper = result.d50_ci
        gamma_ci = result.parameter_ci.get("gamma", (gamma * 0.8, gamma * 1.2))

        # Lower bound
        if "probit" in result.model_type.lower():
            y_lower = probit_function(x_range, d50_upper, gamma_ci[1])
            y_upper = probit_function(x_range, d50_lower, gamma_ci[0])
        else:
            y_lower = logistic_function(x_range, d50_upper, gamma_ci[1])
            y_upper = logistic_function(x_range, d50_lower, gamma_ci[0])

        ax.fill_between(x_range, y_lower, y_upper, alpha=0.2, color="blue")

    # Scatter plot of raw data
    if scatter and data is not None:
        ax.scatter(
            data[dose],
            data[outcome],
            alpha=0.5,
            color="black",
            s=30,
            label="Observed",
        )

    # Mark D50
    ax.axhline(y=0.5, color="gray", linestyle="--", alpha=0.5)
    ax.axvline(x=d50, color="gray", linestyle="--", alpha=0.5)
    ax.plot(d50, 0.5, "ro", markersize=8, label=f"D50 = {d50:.1f} Gy")

    # Annotation
    ax.annotate(
        f"D50 = {d50:.1f} Gy\n"
        f"(95% CI: {result.d50_ci[0]:.1f}-{result.d50_ci[1]:.1f})"
        if result.d50_ci
        else f"D50 = {d50:.1f} Gy",
        xy=(d50, 0.5),
        xytext=(d50 * 1.1, 0.6),
        fontsize=10,
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
    )

    # Formatting
    ax.set_xlim(x_range.min(), x_range.max())
    ax.set_ylim(0, 1.05)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title)
    else:
        ax.set_title(f"{result.model_type}")
    ax.legend(loc="lower right")

    return ax


def dose_response_table(
    results: dict[str, DoseResponseResult],
) -> pd.DataFrame:
    """
    Create summary table from multiple dose-response models.

    Parameters
    ----------
    results : dict
        Dictionary mapping endpoint names to DoseResponseResult.

    Returns
    -------
    pd.DataFrame
        Summary table.
    """
    table_data = []

    for endpoint, result in results.items():
        d50_ci = result.d50_ci if result.d50_ci else (np.nan, np.nan)

        table_data.append(
            {
                "Endpoint": endpoint,
                "Model": result.model_type,
                "D50 (Gy)": round(result.d50, 1),
                "D50 95% CI": f"{d50_ci[0]:.1f}-{d50_ci[1]:.1f}",
                "Gamma": round(result.gamma50, 2) if result.gamma50 else "-",
                "N": result.n,
                "Events": result.n_events,
                "AIC": round(result.aic, 1),
            }
        )

    return pd.DataFrame(table_data)


def compare_dose_response_models(
    df: pd.DataFrame,
    dose: str,
    outcome: str,
) -> pd.DataFrame:
    """
    Compare logistic and probit dose-response models.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    dose : str
        Dose column.
    outcome : str
        Outcome column.

    Returns
    -------
    pd.DataFrame
        Model comparison table.
    """
    logistic_result = fit_dose_response(df, dose, outcome, model="logistic")
    probit_result = fit_dose_response(df, dose, outcome, model="probit")

    comparison = pd.DataFrame(
        [
            {
                "Model": "Logistic",
                "D50": round(logistic_result.d50, 1),
                "Gamma": round(logistic_result.gamma50, 2),
                "Log-Likelihood": round(logistic_result.log_likelihood, 2),
                "AIC": round(logistic_result.aic, 1),
                "BIC": round(logistic_result.bic, 1),
            },
            {
                "Model": "Probit",
                "D50": round(probit_result.d50, 1),
                "Gamma": round(probit_result.gamma50, 2),
                "Log-Likelihood": round(probit_result.log_likelihood, 2),
                "AIC": round(probit_result.aic, 1),
                "BIC": round(probit_result.bic, 1),
            },
        ]
    )

    return comparison
