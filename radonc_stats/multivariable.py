"""
Multivariable Regression Module
===============================

Functions for multivariable linear, logistic, and Cox regression with diagnostics.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor


@dataclass
class RegressionResult:
    """Results from regression analysis."""

    model_type: str
    coefficients: pd.DataFrame
    n: int
    n_events: int | None = None
    r_squared: float | None = None
    adj_r_squared: float | None = None
    pseudo_r_squared: float | None = None
    aic: float | None = None
    bic: float | None = None
    log_likelihood: float | None = None
    f_statistic: float | None = None
    f_pvalue: float | None = None
    concordance: float | None = None
    model_object: Any = None
    diagnostics: dict = field(default_factory=dict)


def linear_regression(
    df: pd.DataFrame,
    outcome: str,
    predictors: list[str],
    add_constant: bool = True,
    robust: bool = False,
) -> RegressionResult:
    """
    Perform multivariable linear regression (OLS).

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    outcome : str
        Continuous outcome variable.
    predictors : list of str
        Predictor variables.
    add_constant : bool, default True
        Add intercept term.
    robust : bool, default False
        Use heteroscedasticity-robust standard errors (HC3).

    Returns
    -------
    RegressionResult
        Regression results with coefficients, CIs, and diagnostics.
    """
    data = df[[outcome] + predictors].dropna()
    y = data[outcome]
    X = data[predictors]

    if add_constant:
        X = sm.add_constant(X)

    model = sm.OLS(y, X).fit()

    if robust:
        model = model.get_robustcov_results(cov_type="HC3")

    # Build coefficients table
    coef_data = []
    for var in model.params.index:
        if var == "const":
            continue
        coef_data.append(
            {
                "Variable": var,
                "Coefficient": model.params[var],
                "Std Error": model.bse[var],
                "t-value": model.tvalues[var],
                "p-value": model.pvalues[var],
                "CI Lower": model.conf_int().loc[var, 0],
                "CI Upper": model.conf_int().loc[var, 1],
            }
        )

    coef_df = pd.DataFrame(coef_data)

    return RegressionResult(
        model_type="Linear Regression (OLS)",
        coefficients=coef_df,
        n=len(data),
        r_squared=model.rsquared,
        adj_r_squared=model.rsquared_adj,
        aic=model.aic,
        bic=model.bic,
        log_likelihood=model.llf,
        f_statistic=model.fvalue,
        f_pvalue=model.f_pvalue,
        model_object=model,
        diagnostics={
            "intercept": model.params.get("const", None),
            "residuals": model.resid.values,
        },
    )


def logistic_regression(
    df: pd.DataFrame,
    outcome: str,
    predictors: list[str],
    add_constant: bool = True,
) -> RegressionResult:
    """
    Perform multivariable logistic regression.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    outcome : str
        Binary outcome variable (0/1).
    predictors : list of str
        Predictor variables.
    add_constant : bool, default True
        Add intercept term.

    Returns
    -------
    RegressionResult
        Regression results with odds ratios, CIs, and diagnostics.
    """
    data = df[[outcome] + predictors].dropna()
    y = data[outcome]
    X = data[predictors]

    if add_constant:
        X = sm.add_constant(X)

    model = sm.Logit(y, X).fit(disp=0)

    # Build coefficients table with odds ratios
    coef_data = []
    for var in model.params.index:
        if var == "const":
            continue

        or_val = np.exp(model.params[var])
        ci = np.exp(model.conf_int().loc[var])

        coef_data.append(
            {
                "Variable": var,
                "Coefficient": model.params[var],
                "Odds Ratio": or_val,
                "Std Error": model.bse[var],
                "z-value": model.tvalues[var],
                "p-value": model.pvalues[var],
                "OR CI Lower": ci[0],
                "OR CI Upper": ci[1],
            }
        )

    coef_df = pd.DataFrame(coef_data)

    # Calculate concordance (C-statistic)
    from sklearn.metrics import roc_auc_score

    y_pred_prob = model.predict(X)
    try:
        concordance = roc_auc_score(y, y_pred_prob)
    except Exception:
        concordance = None

    return RegressionResult(
        model_type="Logistic Regression",
        coefficients=coef_df,
        n=len(data),
        n_events=int(y.sum()),
        pseudo_r_squared=model.prsquared,
        aic=model.aic,
        bic=model.bic,
        log_likelihood=model.llf,
        concordance=concordance,
        model_object=model,
        diagnostics={
            "intercept": model.params.get("const", None),
        },
    )


def cox_regression(
    df: pd.DataFrame,
    time: str,
    event: str,
    predictors: list[str],
    strata: str | None = None,
) -> RegressionResult:
    """
    Perform Cox proportional hazards regression.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    time : str
        Time-to-event variable.
    event : str
        Event indicator (1=event, 0=censored).
    predictors : list of str
        Predictor variables.
    strata : str, optional
        Stratification variable.

    Returns
    -------
    RegressionResult
        Regression results with hazard ratios, CIs, and diagnostics.
    """
    try:
        from lifelines import CoxPHFitter
    except ImportError:
        raise ImportError("lifelines is required for Cox regression. Install with: pip install lifelines")

    data = df[[time, event] + predictors].dropna()

    if strata:
        data = df[[time, event, strata] + predictors].dropna()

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
                    "Coefficient": row["coef"],
                    "Hazard Ratio": row["exp(coef)"],
                    "Std Error": row["se(coef)"],
                    "z-value": row["z"],
                    "p-value": row["p"],
                    "HR CI Lower": row["exp(coef) lower 95%"],
                    "HR CI Upper": row["exp(coef) upper 95%"],
                }
            )

    coef_df = pd.DataFrame(coef_data)

    return RegressionResult(
        model_type="Cox Proportional Hazards",
        coefficients=coef_df,
        n=len(data),
        n_events=int(data[event].sum()),
        concordance=cph.concordance_index_,
        aic=cph.AIC_partial_,
        log_likelihood=cph.log_likelihood_,
        model_object=cph,
        diagnostics={
            "proportional_hazards_test": cph.check_assumptions(data, show_plots=False)
            if hasattr(cph, "check_assumptions")
            else None,
        },
    )


def vif(
    df: pd.DataFrame,
    predictors: list[str],
) -> pd.DataFrame:
    """
    Calculate Variance Inflation Factors for multicollinearity assessment.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    predictors : list of str
        Predictor variables to check.

    Returns
    -------
    pd.DataFrame
        VIF values for each predictor.
    """
    data = df[predictors].dropna()
    X = sm.add_constant(data)

    vif_data = []
    for i, col in enumerate(X.columns):
        if col == "const":
            continue
        vif_val = variance_inflation_factor(X.values, i)
        vif_data.append(
            {
                "Variable": col,
                "VIF": round(vif_val, 2),
                "Tolerance": round(1 / vif_val, 3) if vif_val > 0 else np.nan,
                "Collinearity": "High" if vif_val > 10 else ("Moderate" if vif_val > 5 else "Low"),
            }
        )

    return pd.DataFrame(vif_data)


def model_selection(
    df: pd.DataFrame,
    outcome: str,
    predictors: list[str],
    method: Literal["forward", "backward", "stepwise"] = "backward",
    criterion: Literal["aic", "bic", "pvalue"] = "aic",
    pvalue_threshold: float = 0.05,
    outcome_type: Literal["continuous", "binary"] = "continuous",
) -> RegressionResult:
    """
    Perform stepwise variable selection.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    outcome : str
        Outcome variable.
    predictors : list of str
        Candidate predictor variables.
    method : {'forward', 'backward', 'stepwise'}, default 'backward'
        Selection method.
    criterion : {'aic', 'bic', 'pvalue'}, default 'aic'
        Selection criterion.
    pvalue_threshold : float, default 0.05
        P-value threshold for entry/removal (only used if criterion='pvalue').
    outcome_type : {'continuous', 'binary'}, default 'continuous'
        Type of outcome variable.

    Returns
    -------
    RegressionResult
        Final model results.
    """
    data = df[[outcome] + predictors].dropna()

    if method == "backward":
        selected = list(predictors)

        while True:
            if outcome_type == "continuous":
                result = linear_regression(data, outcome, selected)
            else:
                result = logistic_regression(data, outcome, selected)

            if len(selected) == 0:
                break

            # Find worst predictor
            if criterion == "pvalue":
                pvals = result.coefficients.set_index("Variable")["p-value"]
                worst_var = pvals.idxmax()
                worst_pval = pvals.max()
                if worst_pval <= pvalue_threshold:
                    break
            else:
                # Try removing each variable
                current_criterion = result.aic if criterion == "aic" else result.bic
                best_removal = None
                best_criterion = current_criterion

                for var in selected:
                    test_vars = [v for v in selected if v != var]
                    if len(test_vars) == 0:
                        continue

                    if outcome_type == "continuous":
                        test_result = linear_regression(data, outcome, test_vars)
                    else:
                        test_result = logistic_regression(data, outcome, test_vars)

                    test_criterion = test_result.aic if criterion == "aic" else test_result.bic

                    if test_criterion < best_criterion:
                        best_criterion = test_criterion
                        best_removal = var

                if best_removal is None:
                    break
                worst_var = best_removal

            selected.remove(worst_var)

    elif method == "forward":
        selected = []
        remaining = list(predictors)

        while remaining:
            best_addition = None
            best_criterion = np.inf

            for var in remaining:
                test_vars = selected + [var]

                if outcome_type == "continuous":
                    test_result = linear_regression(data, outcome, test_vars)
                else:
                    test_result = logistic_regression(data, outcome, test_vars)

                if criterion == "pvalue":
                    pval = test_result.coefficients.set_index("Variable").loc[var, "p-value"]
                    if pval < best_criterion and pval <= pvalue_threshold:
                        best_criterion = pval
                        best_addition = var
                else:
                    test_criterion = test_result.aic if criterion == "aic" else test_result.bic
                    if test_criterion < best_criterion:
                        best_criterion = test_criterion
                        best_addition = var

            if best_addition is None:
                break

            selected.append(best_addition)
            remaining.remove(best_addition)

    else:  # stepwise
        # Start with forward selection, then do backward elimination
        selected = []
        remaining = list(predictors)

        while True:
            # Forward step
            best_addition = None
            best_criterion = np.inf

            for var in remaining:
                test_vars = selected + [var]

                if outcome_type == "continuous":
                    test_result = linear_regression(data, outcome, test_vars)
                else:
                    test_result = logistic_regression(data, outcome, test_vars)

                test_criterion = test_result.aic if criterion == "aic" else test_result.bic

                if test_criterion < best_criterion:
                    best_criterion = test_criterion
                    best_addition = var

            if best_addition:
                selected.append(best_addition)
                remaining.remove(best_addition)

                # Backward step
                while len(selected) > 1:
                    if outcome_type == "continuous":
                        current_result = linear_regression(data, outcome, selected)
                    else:
                        current_result = logistic_regression(data, outcome, selected)

                    current_criterion = (
                        current_result.aic if criterion == "aic" else current_result.bic
                    )

                    best_removal = None
                    best_remove_criterion = current_criterion

                    for var in selected:
                        test_vars = [v for v in selected if v != var]

                        if outcome_type == "continuous":
                            test_result = linear_regression(data, outcome, test_vars)
                        else:
                            test_result = logistic_regression(data, outcome, test_vars)

                        test_criterion = (
                            test_result.aic if criterion == "aic" else test_result.bic
                        )

                        if test_criterion < best_remove_criterion:
                            best_remove_criterion = test_criterion
                            best_removal = var

                    if best_removal:
                        selected.remove(best_removal)
                        remaining.append(best_removal)
                    else:
                        break
            else:
                break

    # Fit final model
    if outcome_type == "continuous":
        return linear_regression(data, outcome, selected)
    else:
        return logistic_regression(data, outcome, selected)


def residual_diagnostics(
    result: RegressionResult,
) -> dict[str, Any]:
    """
    Compute regression diagnostics.

    Parameters
    ----------
    result : RegressionResult
        Regression result with model object.

    Returns
    -------
    dict
        Diagnostic statistics and test results.
    """
    model = result.model_object

    if model is None or result.model_type != "Linear Regression (OLS)":
        return {}

    residuals = model.resid
    fitted = model.fittedvalues

    # Normality test of residuals
    _, normality_pvalue = stats.shapiro(residuals[:min(5000, len(residuals))])

    # Heteroscedasticity test (Breusch-Pagan)
    from statsmodels.stats.diagnostic import het_breuschpagan

    bp_stat, bp_pvalue, _, _ = het_breuschpagan(residuals, model.model.exog)

    # Durbin-Watson test for autocorrelation
    from statsmodels.stats.stattools import durbin_watson

    dw_stat = durbin_watson(residuals)

    return {
        "residual_normality_pvalue": normality_pvalue,
        "breusch_pagan_statistic": bp_stat,
        "breusch_pagan_pvalue": bp_pvalue,
        "durbin_watson": dw_stat,
        "residual_mean": residuals.mean(),
        "residual_std": residuals.std(),
    }


def compare_models(
    models: list[RegressionResult],
    model_names: list[str] | None = None,
) -> pd.DataFrame:
    """
    Compare multiple regression models.

    Parameters
    ----------
    models : list of RegressionResult
        Models to compare.
    model_names : list of str, optional
        Names for each model.

    Returns
    -------
    pd.DataFrame
        Comparison table with fit statistics.
    """
    if model_names is None:
        model_names = [f"Model {i + 1}" for i in range(len(models))]

    comparison_data = []
    for name, model in zip(model_names, models):
        row = {
            "Model": name,
            "N": model.n,
            "Variables": len(model.coefficients),
        }

        if model.r_squared is not None:
            row["R²"] = round(model.r_squared, 3)
        if model.adj_r_squared is not None:
            row["Adj R²"] = round(model.adj_r_squared, 3)
        if model.pseudo_r_squared is not None:
            row["Pseudo R²"] = round(model.pseudo_r_squared, 3)
        if model.concordance is not None:
            row["C-statistic"] = round(model.concordance, 3)
        if model.aic is not None:
            row["AIC"] = round(model.aic, 1)
        if model.bic is not None:
            row["BIC"] = round(model.bic, 1)
        if model.log_likelihood is not None:
            row["Log-Likelihood"] = round(model.log_likelihood, 1)

        comparison_data.append(row)

    return pd.DataFrame(comparison_data)


def likelihood_ratio_test(
    model_reduced: RegressionResult,
    model_full: RegressionResult,
) -> dict[str, float]:
    """
    Perform likelihood ratio test comparing nested models.

    Parameters
    ----------
    model_reduced : RegressionResult
        Reduced (null) model.
    model_full : RegressionResult
        Full (alternative) model.

    Returns
    -------
    dict
        Test statistic, degrees of freedom, and p-value.
    """
    ll_reduced = model_reduced.log_likelihood
    ll_full = model_full.log_likelihood

    if ll_reduced is None or ll_full is None:
        raise ValueError("Models must have log-likelihood values")

    lr_stat = 2 * (ll_full - ll_reduced)
    df = len(model_full.coefficients) - len(model_reduced.coefficients)
    pvalue = 1 - stats.chi2.cdf(lr_stat, df)

    return {
        "lr_statistic": lr_stat,
        "degrees_of_freedom": df,
        "p_value": pvalue,
    }


def coefficients_table(
    result: RegressionResult | Any,
    exponentiate: bool | None = None,
) -> pd.DataFrame:
    """
    Format coefficients table for publication.

    Parameters
    ----------
    result : RegressionResult or CoxResult
        Regression result (from multivariable or survival module).
    exponentiate : bool, optional
        Exponentiate coefficients (OR/HR). Auto-detected if None.

    Returns
    -------
    pd.DataFrame
        Formatted coefficients table.
    """
    coef_df = result.coefficients.copy()

    # Determine if exponentiation is appropriate
    if exponentiate is None:
        # Check if model_type attribute exists (RegressionResult)
        if hasattr(result, 'model_type'):
            exponentiate = result.model_type in ("Logistic Regression", "Cox Proportional Hazards")
        else:
            # Auto-detect based on available columns
            exponentiate = "Hazard Ratio" in coef_df.columns or "Odds Ratio" in coef_df.columns

    # Format based on model type
    if exponentiate and "Odds Ratio" in coef_df.columns:
        coef_df["Effect (95% CI)"] = coef_df.apply(
            lambda row: f"{row['Odds Ratio']:.2f} ({row['OR CI Lower']:.2f}-{row['OR CI Upper']:.2f})",
            axis=1,
        )
    elif exponentiate and "Hazard Ratio" in coef_df.columns:
        coef_df["Effect (95% CI)"] = coef_df.apply(
            lambda row: f"{row['Hazard Ratio']:.2f} ({row['HR CI Lower']:.2f}-{row['HR CI Upper']:.2f})",
            axis=1,
        )
    else:
        coef_df["Effect (95% CI)"] = coef_df.apply(
            lambda row: f"{row['Coefficient']:.3f} ({row['CI Lower']:.3f}-{row['CI Upper']:.3f})",
            axis=1,
        )

    # Format p-values
    coef_df["p-value"] = coef_df["p-value"].apply(
        lambda p: "<0.001" if p < 0.001 else f"{p:.3f}"
    )

    return coef_df[["Variable", "Effect (95% CI)", "p-value"]]
