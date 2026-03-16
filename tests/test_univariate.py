"""Tests for univariate module."""

import numpy as np
import pytest

from radonc_stats import univariate


class TestTTest:
    def test_independent_ttest(self, sample_clinical_data):
        """Test independent samples t-test."""
        result = univariate.ttest(
            sample_clinical_data,
            variable="age",
            groupby="sex",
        )

        assert result.test_name in ["Student's t-test", "Welch's t-test"]
        assert not np.isnan(result.statistic)
        assert 0 <= result.pvalue <= 1
        assert result.n1 > 0
        assert result.n2 > 0

    def test_welch_ttest(self, sample_clinical_data):
        """Test Welch's t-test."""
        result = univariate.ttest(
            sample_clinical_data,
            variable="mhd_gy",
            groupby="sex",
            equal_var=False,
        )

        assert result.test_name == "Welch's t-test"


class TestPairedTTest:
    def test_paired_ttest(self, sample_clinical_data):
        """Test paired samples t-test."""
        result = univariate.paired_ttest(
            sample_clinical_data,
            var1="alc_baseline",
            var2="alc_nadir",
        )

        assert result.test_name == "Paired t-test"
        assert not np.isnan(result.statistic)
        assert result.additional_info["mean_diff"] != 0


class TestMannWhitneyU:
    def test_mannwhitneyu(self, sample_clinical_data):
        """Test Mann-Whitney U test."""
        result = univariate.mannwhitneyu(
            sample_clinical_data,
            variable="mhd_gy",
            groupby="grade3_lymphopenia",
        )

        assert result.test_name == "Mann-Whitney U test"
        assert not np.isnan(result.statistic)
        assert 0 <= result.pvalue <= 1


class TestChiSquare:
    def test_chi2(self, sample_clinical_data):
        """Test chi-square test."""
        result = univariate.chi2(
            sample_clinical_data,
            var1="sex",
            var2="grade3_lymphopenia",
        )

        assert result.test_name == "Chi-square test"
        assert not np.isnan(result.statistic)
        assert result.effect_size >= 0  # Cramer's V


class TestFisherExact:
    def test_fisher(self, sample_clinical_data):
        """Test Fisher's exact test."""
        # Create binary version of stage
        sample_clinical_data["stage_binary"] = sample_clinical_data["stage"].isin(
            ["III", "IV"]
        ).astype(int)

        result = univariate.fisher(
            sample_clinical_data,
            var1="stage_binary",
            var2="grade3_lymphopenia",
        )

        assert result.test_name == "Fisher's exact test"
        assert result.effect_size > 0  # Odds ratio


class TestAnova:
    def test_anova(self, sample_clinical_data):
        """Test one-way ANOVA."""
        result = univariate.anova(
            sample_clinical_data,
            variable="mhd_gy",
            groupby="stage",
        )

        assert result.test_name == "One-way ANOVA"
        assert not np.isnan(result.statistic)
        assert result.additional_info["n_groups"] == 4


class TestKruskal:
    def test_kruskal(self, sample_clinical_data):
        """Test Kruskal-Wallis H-test."""
        result = univariate.kruskal(
            sample_clinical_data,
            variable="age",
            groupby="stage",
        )

        assert result.test_name == "Kruskal-Wallis H-test"
        assert not np.isnan(result.statistic)


class TestSimpleRegression:
    def test_linear_regression(self, sample_clinical_data):
        """Test simple linear regression."""
        result = univariate.simple_linear_regression(
            sample_clinical_data,
            x="mhd_gy",
            y="alc_nadir",
        )

        assert result.test_name == "Simple linear regression"
        assert not np.isnan(result.statistic)  # coefficient
        assert "r_squared" in result.additional_info

    def test_logistic_regression(self, sample_clinical_data):
        """Test simple logistic regression."""
        result = univariate.simple_logistic_regression(
            sample_clinical_data,
            x="edic_total",
            y="grade3_lymphopenia",
        )

        assert result.test_name == "Simple logistic regression"
        assert result.statistic > 0  # Odds ratio


class TestNormalityTest:
    def test_shapiro(self, sample_clinical_data):
        """Test Shapiro-Wilk normality test."""
        result = univariate.normality_test(
            sample_clinical_data,
            column="age",
            method="shapiro",
        )

        assert result.test_name == "Shapiro-Wilk test"
        assert 0 <= result.pvalue <= 1


class TestUnivariateAnalysis:
    def test_univariate_analysis(self, sample_clinical_data):
        """Test batch univariate analysis."""
        result = univariate.univariate_analysis(
            sample_clinical_data,
            outcome="grade3_lymphopenia",
            predictors=["age", "mhd_gy", "edic_total"],
            outcome_type="binary",
        )

        assert len(result) == 3
        assert "Variable" in result.columns
        assert "p-value" in result.columns
