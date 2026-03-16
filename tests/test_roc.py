"""Tests for ROC module."""

import numpy as np
import pytest

from radonc_stats import roc


class TestROCAnalysis:
    def test_basic_roc(self, sample_roc_data):
        """Test basic ROC analysis."""
        result = roc.roc_analysis(
            sample_roc_data,
            outcome="sril",
            predictor="edic_total",
        )

        assert result.n > 0
        assert 0 <= result.auc <= 1
        assert result.auc_ci_lower < result.auc_ci_upper
        assert len(result.fpr) == len(result.tpr)

    def test_roc_with_multiple_predictors(self, sample_roc_data):
        """Test ROC with multiple predictors (logistic model)."""
        result = roc.roc_analysis(
            sample_roc_data,
            outcome="sril",
            predictor=["edic_total", "mhd_gy"],
        )

        assert result.n > 0
        assert 0 <= result.auc <= 1


class TestOptimalCutoff:
    def test_youden_cutoff(self, sample_roc_data):
        """Test Youden's J optimal cutoff."""
        result = roc.optimal_cutoff(
            sample_roc_data,
            outcome="sril",
            predictor="edic_total",
            method="youden",
        )

        assert "threshold" in result
        assert 0 <= result["sensitivity"] <= 1
        assert 0 <= result["specificity"] <= 1
        assert result["youden_j"] == result["sensitivity"] + result["specificity"] - 1


class TestCompareModels:
    def test_model_comparison(self, sample_roc_data):
        """Test model comparison."""
        result = roc.compare_models(
            sample_roc_data,
            outcome="sril",
            models={
                "EDIC": ["edic_total"],
                "MHD": ["mhd_gy"],
                "Combined": ["edic_total", "mhd_gy"],
            },
        )

        assert len(result.model_results) == 3
        assert "EDIC" in result.model_results
        assert result.best_model is not None
        assert result.delong_pvalues is not None


class TestROCSummaryTable:
    def test_summary_table(self, sample_roc_data):
        """Test ROC summary table generation."""
        comparison = roc.compare_models(
            sample_roc_data,
            outcome="sril",
            models={
                "Model1": ["edic_total"],
                "Model2": ["mhd_gy"],
            },
        )

        table = roc.roc_summary_table(comparison)

        assert "Model" in table.columns
        assert "AUC" in table.columns
        assert "95% CI" in table.columns
        assert len(table) == 2
