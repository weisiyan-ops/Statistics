"""
Univariate Analysis Module
==========================

Functions for univariate statistical tests and comparisons.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm


@dataclass
class TestResult:
    """Results from a statistical test."""

    test_name: str
    statistic: float
    pvalue: float
    effect_size: float | None = None
    ci_lower: float | None = None
    ci_upper: float | None = None
    n1: int | None = None
    n2: int | None = None
    additional_info: dict | None = None


def ttest(
    df: pd.DataFrame,
    variable: str,
    groupby: str,
    equal_var: bool = True,
    alternative: Literal["two-sided", "less", "greater"] = "two-sided",
) -> TestResult:
    """
    Perform independent samples t-test.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    variable : str
        Continuous variable to compare.
    groupby : str
        Binary grouping variable.
    equal_var : bool, default True
        Assume equal variances (Student's t). If False, uses Welch's t-test.
    alternative : str, default 'two-sided'
        Alternative hypothesis.

    Returns
    -------
    TestResult
        Test results with statistic, p-value, and effect size (Cohen's d).
    """
    groups = df[groupby].dropna().unique()
    if len(groups) != 2:
        raise ValueError(f"Grouping variable must have exactly 2 groups, found {len(groups)}")

    group1 = df[df[groupby] == groups[0]][variable].dropna()
    group2 = df[df[groupby] == groups[1]][variable].dropna()

    # Perform t-test
    stat, pvalue = stats.ttest_ind(
        group1, group2, equal_var=equal_var, alternative=alternative
    )

    # Cohen's d effect size
    pooled_std = np.sqrt(
        ((len(group1) - 1) * group1.std() ** 2 + (len(group2) - 1) * group2.std() ** 2)
        / (len(group1) + len(group2) - 2)
    )
    cohens_d = (group1.mean() - group2.mean()) / pooled_std if pooled_std > 0 else 0

    # 95% CI for mean difference
    mean_diff = group1.mean() - group2.mean()
    se_diff = np.sqrt(group1.var() / len(group1) + group2.var() / len(group2))
    t_crit = stats.t.ppf(0.975, len(group1) + len(group2) - 2)
    ci_lower = mean_diff - t_crit * se_diff
    ci_upper = mean_diff + t_crit * se_diff

    test_name = "Student's t-test" if equal_var else "Welch's t-test"

    return TestResult(
        test_name=test_name,
        statistic=float(stat),
        pvalue=float(pvalue),
        effect_size=float(cohens_d),
        ci_lower=float(ci_lower),
        ci_upper=float(ci_upper),
        n1=len(group1),
        n2=len(group2),
        additional_info={
            "mean1": float(group1.mean()),
            "mean2": float(group2.mean()),
            "std1": float(group1.std()),
            "std2": float(group2.std()),
            "group_labels": list(groups),
        },
    )


def paired_ttest(
    df: pd.DataFrame,
    var1: str,
    var2: str,
    alternative: Literal["two-sided", "less", "greater"] = "two-sided",
) -> TestResult:
    """
    Perform paired samples t-test.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    var1 : str
        First measurement variable.
    var2 : str
        Second measurement variable (paired with var1).
    alternative : str, default 'two-sided'
        Alternative hypothesis.

    Returns
    -------
    TestResult
        Test results with statistic and p-value.
    """
    data = df[[var1, var2]].dropna()
    x1 = data[var1]
    x2 = data[var2]

    stat, pvalue = stats.ttest_rel(x1, x2, alternative=alternative)

    # Effect size (Cohen's d for paired samples)
    diff = x1 - x2
    cohens_d = diff.mean() / diff.std() if diff.std() > 0 else 0

    # CI for mean difference
    se = diff.std() / np.sqrt(len(diff))
    t_crit = stats.t.ppf(0.975, len(diff) - 1)
    ci_lower = diff.mean() - t_crit * se
    ci_upper = diff.mean() + t_crit * se

    return TestResult(
        test_name="Paired t-test",
        statistic=float(stat),
        pvalue=float(pvalue),
        effect_size=float(cohens_d),
        ci_lower=float(ci_lower),
        ci_upper=float(ci_upper),
        n1=len(data),
        additional_info={
            "mean_diff": float(diff.mean()),
            "std_diff": float(diff.std()),
        },
    )


def mannwhitneyu(
    df: pd.DataFrame,
    variable: str,
    groupby: str,
    alternative: Literal["two-sided", "less", "greater"] = "two-sided",
) -> TestResult:
    """
    Perform Mann-Whitney U test (Wilcoxon rank-sum test).

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    variable : str
        Continuous variable to compare.
    groupby : str
        Binary grouping variable.
    alternative : str, default 'two-sided'
        Alternative hypothesis.

    Returns
    -------
    TestResult
        Test results with U statistic, p-value, and rank-biserial correlation.
    """
    groups = df[groupby].dropna().unique()
    if len(groups) != 2:
        raise ValueError(f"Grouping variable must have exactly 2 groups, found {len(groups)}")

    group1 = df[df[groupby] == groups[0]][variable].dropna()
    group2 = df[df[groupby] == groups[1]][variable].dropna()

    stat, pvalue = stats.mannwhitneyu(group1, group2, alternative=alternative)

    # Rank-biserial correlation as effect size
    n1, n2 = len(group1), len(group2)
    r = 1 - (2 * stat) / (n1 * n2)

    return TestResult(
        test_name="Mann-Whitney U test",
        statistic=float(stat),
        pvalue=float(pvalue),
        effect_size=float(r),
        n1=n1,
        n2=n2,
        additional_info={
            "median1": float(group1.median()),
            "median2": float(group2.median()),
            "group_labels": list(groups),
        },
    )


def wilcoxon(
    df: pd.DataFrame,
    var1: str,
    var2: str,
    alternative: Literal["two-sided", "less", "greater"] = "two-sided",
) -> TestResult:
    """
    Perform Wilcoxon signed-rank test (paired non-parametric test).

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    var1 : str
        First measurement variable.
    var2 : str
        Second measurement variable (paired with var1).
    alternative : str, default 'two-sided'
        Alternative hypothesis.

    Returns
    -------
    TestResult
        Test results with statistic and p-value.
    """
    data = df[[var1, var2]].dropna()
    x1 = data[var1]
    x2 = data[var2]

    stat, pvalue = stats.wilcoxon(x1, x2, alternative=alternative)

    # Effect size: matched-pairs rank biserial correlation
    diff = x1 - x2
    n = len(diff[diff != 0])
    r = 1 - (2 * stat) / (n * (n + 1) / 2) if n > 0 else 0

    return TestResult(
        test_name="Wilcoxon signed-rank test",
        statistic=float(stat),
        pvalue=float(pvalue),
        effect_size=float(r),
        n1=len(data),
        additional_info={
            "median_diff": float((x1 - x2).median()),
        },
    )


def chi2(
    df: pd.DataFrame,
    var1: str,
    var2: str,
    correction: bool = True,
) -> TestResult:
    """
    Perform chi-square test of independence.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    var1 : str
        First categorical variable.
    var2 : str
        Second categorical variable.
    correction : bool, default True
        Apply Yates' correction for 2x2 tables.

    Returns
    -------
    TestResult
        Test results with chi-square statistic, p-value, and Cramer's V.
    """
    # Create contingency table
    contingency = pd.crosstab(df[var1], df[var2])

    # Perform chi-square test
    chi2_stat, pvalue, dof, expected = stats.chi2_contingency(
        contingency, correction=correction
    )

    # Cramer's V effect size
    n = contingency.sum().sum()
    min_dim = min(contingency.shape) - 1
    cramers_v = np.sqrt(chi2_stat / (n * min_dim)) if min_dim > 0 else 0

    return TestResult(
        test_name="Chi-square test",
        statistic=float(chi2_stat),
        pvalue=float(pvalue),
        effect_size=float(cramers_v),
        n1=int(n),
        additional_info={
            "degrees_of_freedom": dof,
            "expected_frequencies": expected.tolist(),
            "contingency_table": contingency.to_dict(),
        },
    )


def fisher(
    df: pd.DataFrame,
    var1: str,
    var2: str,
    alternative: Literal["two-sided", "less", "greater"] = "two-sided",
) -> TestResult:
    """
    Perform Fisher's exact test for 2x2 contingency tables.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    var1 : str
        First binary categorical variable.
    var2 : str
        Second binary categorical variable.
    alternative : str, default 'two-sided'
        Alternative hypothesis.

    Returns
    -------
    TestResult
        Test results with odds ratio and p-value.
    """
    # Create contingency table
    contingency = pd.crosstab(df[var1], df[var2])

    if contingency.shape != (2, 2):
        raise ValueError("Fisher's exact test requires a 2x2 contingency table")

    # Perform Fisher's exact test
    odds_ratio, pvalue = stats.fisher_exact(contingency, alternative=alternative)

    # Calculate confidence interval for odds ratio
    a, b, c, d = contingency.values.flatten()
    log_or = np.log(odds_ratio) if odds_ratio > 0 else np.nan
    se_log_or = np.sqrt(1 / a + 1 / b + 1 / c + 1 / d) if min(a, b, c, d) > 0 else np.nan

    if not np.isnan(se_log_or):
        ci_lower = np.exp(log_or - 1.96 * se_log_or)
        ci_upper = np.exp(log_or + 1.96 * se_log_or)
    else:
        ci_lower = ci_upper = np.nan

    n = int(contingency.sum().sum())

    return TestResult(
        test_name="Fisher's exact test",
        statistic=float(odds_ratio),
        pvalue=float(pvalue),
        effect_size=float(odds_ratio),
        ci_lower=float(ci_lower),
        ci_upper=float(ci_upper),
        n1=n,
        additional_info={
            "contingency_table": contingency.to_dict(),
        },
    )


def anova(
    df: pd.DataFrame,
    variable: str,
    groupby: str,
) -> TestResult:
    """
    Perform one-way ANOVA.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    variable : str
        Continuous dependent variable.
    groupby : str
        Categorical grouping variable.

    Returns
    -------
    TestResult
        Test results with F-statistic, p-value, and eta-squared.
    """
    groups = df.groupby(groupby)[variable].apply(lambda x: x.dropna().values)
    groups = [g for g in groups if len(g) > 0]

    f_stat, pvalue = stats.f_oneway(*groups)

    # Eta-squared effect size
    all_data = df[variable].dropna()
    grand_mean = all_data.mean()

    ss_between = sum(len(g) * (g.mean() - grand_mean) ** 2 for g in groups)
    ss_total = sum((all_data - grand_mean) ** 2)
    eta_squared = ss_between / ss_total if ss_total > 0 else 0

    group_stats = df.groupby(groupby)[variable].agg(["count", "mean", "std"])

    return TestResult(
        test_name="One-way ANOVA",
        statistic=float(f_stat),
        pvalue=float(pvalue),
        effect_size=float(eta_squared),
        n1=len(all_data),
        additional_info={
            "group_statistics": group_stats.to_dict(),
            "n_groups": len(groups),
        },
    )


def kruskal(
    df: pd.DataFrame,
    variable: str,
    groupby: str,
) -> TestResult:
    """
    Perform Kruskal-Wallis H-test (non-parametric ANOVA).

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    variable : str
        Continuous dependent variable.
    groupby : str
        Categorical grouping variable.

    Returns
    -------
    TestResult
        Test results with H-statistic, p-value, and epsilon-squared.
    """
    groups = df.groupby(groupby)[variable].apply(lambda x: x.dropna().values)
    groups = [g for g in groups if len(g) > 0]

    h_stat, pvalue = stats.kruskal(*groups)

    # Epsilon-squared effect size
    n = sum(len(g) for g in groups)
    epsilon_squared = (h_stat - len(groups) + 1) / (n - len(groups))

    group_stats = df.groupby(groupby)[variable].agg(["count", "median"])

    return TestResult(
        test_name="Kruskal-Wallis H-test",
        statistic=float(h_stat),
        pvalue=float(pvalue),
        effect_size=float(epsilon_squared),
        n1=n,
        additional_info={
            "group_statistics": group_stats.to_dict(),
            "n_groups": len(groups),
        },
    )


def simple_linear_regression(
    df: pd.DataFrame,
    x: str,
    y: str,
) -> TestResult:
    """
    Perform simple linear regression.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    x : str
        Predictor variable.
    y : str
        Outcome variable.

    Returns
    -------
    TestResult
        Regression results with coefficient, p-value, and R-squared.
    """
    data = df[[x, y]].dropna()

    X = sm.add_constant(data[x])
    model = sm.OLS(data[y], X).fit()

    coef = model.params[x]
    pvalue = model.pvalues[x]
    ci = model.conf_int().loc[x]

    return TestResult(
        test_name="Simple linear regression",
        statistic=float(coef),
        pvalue=float(pvalue),
        effect_size=float(model.rsquared),
        ci_lower=float(ci[0]),
        ci_upper=float(ci[1]),
        n1=len(data),
        additional_info={
            "intercept": float(model.params["const"]),
            "r_squared": float(model.rsquared),
            "adj_r_squared": float(model.rsquared_adj),
            "f_statistic": float(model.fvalue),
            "f_pvalue": float(model.f_pvalue),
            "std_error": float(model.bse[x]),
        },
    )


def simple_logistic_regression(
    df: pd.DataFrame,
    x: str,
    y: str,
) -> TestResult:
    """
    Perform simple logistic regression.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    x : str
        Predictor variable.
    y : str
        Binary outcome variable (0/1).

    Returns
    -------
    TestResult
        Regression results with odds ratio, p-value, and confidence interval.
    """
    data = df[[x, y]].dropna()

    X = sm.add_constant(data[x])
    model = sm.Logit(data[y], X).fit(disp=0)

    coef = model.params[x]
    odds_ratio = np.exp(coef)
    pvalue = model.pvalues[x]
    ci = np.exp(model.conf_int().loc[x])

    return TestResult(
        test_name="Simple logistic regression",
        statistic=float(odds_ratio),
        pvalue=float(pvalue),
        effect_size=float(odds_ratio),
        ci_lower=float(ci[0]),
        ci_upper=float(ci[1]),
        n1=len(data),
        additional_info={
            "coefficient": float(coef),
            "intercept": float(model.params["const"]),
            "pseudo_r_squared": float(model.prsquared),
            "aic": float(model.aic),
            "bic": float(model.bic),
        },
    )


def normality_test(
    df: pd.DataFrame,
    column: str,
    method: Literal["shapiro", "dagostino", "anderson"] = "shapiro",
) -> TestResult:
    """
    Test for normality.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    column : str
        Column to test.
    method : {'shapiro', 'dagostino', 'anderson'}, default 'shapiro'
        Normality test method.

    Returns
    -------
    TestResult
        Test results.
    """
    data = df[column].dropna()

    if method == "shapiro":
        stat, pvalue = stats.shapiro(data)
        test_name = "Shapiro-Wilk test"
    elif method == "dagostino":
        stat, pvalue = stats.normaltest(data)
        test_name = "D'Agostino-Pearson test"
    else:  # anderson
        result = stats.anderson(data, dist="norm")
        stat = result.statistic
        # Use 5% significance level
        idx = list(result.significance_level).index(5.0)
        pvalue = 1.0 if stat < result.critical_values[idx] else 0.0
        test_name = "Anderson-Darling test"

    return TestResult(
        test_name=test_name,
        statistic=float(stat),
        pvalue=float(pvalue),
        n1=len(data),
    )


def levene_test(
    df: pd.DataFrame,
    variable: str,
    groupby: str,
    center: Literal["mean", "median", "trimmed"] = "median",
) -> TestResult:
    """
    Test for equality of variances (Levene's test).

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    variable : str
        Continuous variable.
    groupby : str
        Grouping variable.
    center : {'mean', 'median', 'trimmed'}, default 'median'
        Center function for computing deviations.

    Returns
    -------
    TestResult
        Test results.
    """
    groups = df.groupby(groupby)[variable].apply(lambda x: x.dropna().values)
    groups = [g for g in groups if len(g) > 0]

    stat, pvalue = stats.levene(*groups, center=center)

    return TestResult(
        test_name="Levene's test",
        statistic=float(stat),
        pvalue=float(pvalue),
        n1=sum(len(g) for g in groups),
        additional_info={
            "n_groups": len(groups),
        },
    )


def univariate_analysis(
    df: pd.DataFrame,
    outcome: str,
    predictors: list[str],
    outcome_type: Literal["continuous", "binary"] = "continuous",
    predictor_types: dict[str, Literal["continuous", "categorical"]] | None = None,
) -> pd.DataFrame:
    """
    Perform univariate analysis for multiple predictors.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    outcome : str
        Outcome variable.
    predictors : list of str
        Predictor variables.
    outcome_type : {'continuous', 'binary'}, default 'continuous'
        Type of outcome variable.
    predictor_types : dict, optional
        Dictionary mapping predictor names to types. Auto-detected if not provided.

    Returns
    -------
    pd.DataFrame
        Summary table of univariate analyses.
    """
    results = []

    for pred in predictors:
        # Determine predictor type
        if predictor_types and pred in predictor_types:
            pred_type = predictor_types[pred]
        else:
            # Auto-detect
            n_unique = df[pred].nunique()
            pred_type = "categorical" if n_unique <= 10 else "continuous"

        try:
            if outcome_type == "binary":
                if pred_type == "continuous":
                    result = simple_logistic_regression(df, pred, outcome)
                    results.append(
                        {
                            "Variable": pred,
                            "OR": round(result.statistic, 2),
                            "95% CI": f"{result.ci_lower:.2f}-{result.ci_upper:.2f}",
                            "p-value": result.pvalue,
                            "N": result.n1,
                        }
                    )
                else:
                    # Chi-square or Fisher for categorical
                    result = chi2(df, pred, outcome)
                    results.append(
                        {
                            "Variable": pred,
                            "OR": "-",
                            "95% CI": "-",
                            "p-value": result.pvalue,
                            "N": result.n1,
                        }
                    )
            else:  # continuous outcome
                if pred_type == "continuous":
                    result = simple_linear_regression(df, pred, outcome)
                    results.append(
                        {
                            "Variable": pred,
                            "Coefficient": round(result.statistic, 3),
                            "95% CI": f"{result.ci_lower:.3f}-{result.ci_upper:.3f}",
                            "p-value": result.pvalue,
                            "R²": round(result.effect_size, 3),
                            "N": result.n1,
                        }
                    )
                else:
                    # ANOVA for categorical predictor
                    result = anova(df, outcome, pred)
                    results.append(
                        {
                            "Variable": pred,
                            "Coefficient": "-",
                            "95% CI": "-",
                            "p-value": result.pvalue,
                            "R²": round(result.effect_size, 3),
                            "N": result.n1,
                        }
                    )
        except Exception as e:
            results.append(
                {
                    "Variable": pred,
                    "Error": str(e),
                }
            )

    return pd.DataFrame(results)
