"""Tests for survival module."""

import numpy as np
import pytest

from radonc_stats import survival


class TestKaplanMeier:
    def test_km_estimation(self, sample_survival_data):
        """Test Kaplan-Meier estimation."""
        result = survival.kaplan_meier(
            sample_survival_data,
            time="time",
            event="event",
        )

        assert result.n > 0
        assert result.n_events > 0
        assert len(result.survival_function) > 0
        assert result.survival_function["survival"].iloc[0] <= 1.0

    def test_km_by_group(self, sample_survival_data):
        """Test Kaplan-Meier by group."""
        results = survival.kaplan_meier_by_group(
            sample_survival_data,
            time="time",
            event="event",
            groupby="treatment",
        )

        assert "Standard" in results
        assert "Experimental" in results
        assert results["Standard"].n > 0


class TestLogRankTest:
    def test_log_rank(self, sample_survival_data):
        """Test log-rank test."""
        result = survival.log_rank_test(
            sample_survival_data,
            time="time",
            event="event",
            groupby="treatment",
        )

        assert not np.isnan(result.statistic)
        assert 0 <= result.pvalue <= 1
        assert result.n_groups == 2


class TestCoxRegression:
    def test_cox_regression(self, sample_survival_data):
        """Test Cox proportional hazards regression."""
        result = survival.cox_regression(
            sample_survival_data,
            time="time",
            event="event",
            predictors=["age", "biomarker"],
        )

        assert result.n > 0
        assert result.n_events > 0
        assert len(result.coefficients) == 2
        assert "Hazard Ratio" in result.coefficients.columns
        assert 0 < result.concordance < 1


class TestSurvivalSummaryTable:
    def test_summary_table(self, sample_survival_data):
        """Test survival summary table generation."""
        result = survival.survival_summary_table(
            sample_survival_data,
            time="time",
            event="event",
            groupby="treatment",
        )

        assert "Group" in result.columns
        assert "N" in result.columns
        assert "Events" in result.columns
        assert "Median Survival" in result.columns


class TestRMST:
    def test_rmst(self, sample_survival_data):
        """Test restricted mean survival time calculation."""
        result = survival.restricted_mean_survival_time(
            sample_survival_data,
            time="time",
            event="event",
            tau=36,
        )

        assert "rmst" in result
        assert "ci_lower" in result
        assert "ci_upper" in result
        assert result["tau"] == 36
