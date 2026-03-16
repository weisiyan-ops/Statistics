"""Tests for descriptive module."""

import numpy as np
import pandas as pd
import pytest

from radonc_stats import descriptive


class TestSummary:
    def test_basic_summary(self, sample_clinical_data):
        """Test basic summary statistics."""
        result = descriptive.summary(
            sample_clinical_data,
            columns=["age", "mhd_gy", "alc_nadir"],
        )

        assert "mean" in result.columns
        assert "std" in result.columns
        assert "50%" in result.columns
        assert len(result) == 3

    def test_summary_includes_missing(self, sample_clinical_data):
        """Test summary includes missing value info."""
        result = descriptive.summary(sample_clinical_data, columns=["mhd_gy"])

        assert "missing" in result.columns
        assert result.loc["mhd_gy", "missing"] > 0


class TestDistribution:
    def test_distribution_result(self, sample_clinical_data):
        """Test distribution analysis result."""
        result = descriptive.distribution(sample_clinical_data, "age")

        assert result.variable == "age"
        assert result.n > 0
        assert not np.isnan(result.mean)
        assert not np.isnan(result.std)
        assert result.shapiro_pvalue is not None

    def test_distribution_table(self, sample_clinical_data):
        """Test distribution table for multiple variables."""
        result = descriptive.distribution_table(
            sample_clinical_data,
            columns=["age", "mhd_gy"],
        )

        assert len(result) == 2
        assert "Variable" in result.columns
        assert "Normal" in result.columns


class TestMissingSummary:
    def test_missing_summary(self, sample_clinical_data):
        """Test missing data summary."""
        result = descriptive.missing_summary(sample_clinical_data)

        assert "Variable" in result.columns
        assert "N Missing" in result.columns
        assert "% Missing" in result.columns


class TestOutlierDetection:
    def test_iqr_outliers(self, sample_clinical_data):
        """Test IQR-based outlier detection."""
        result = descriptive.outlier_detection(
            sample_clinical_data,
            column="mhd_gy",
            method="iqr",
        )

        assert "outlier_iqr" in result.columns

    def test_zscore_outliers(self, sample_clinical_data):
        """Test Z-score based outlier detection."""
        result = descriptive.outlier_detection(
            sample_clinical_data,
            column="age",
            method="zscore",
        )

        assert "outlier_zscore" in result.columns
        assert "zscore" in result.columns


class TestFrequencyTable:
    def test_frequency_table(self, sample_clinical_data):
        """Test frequency table generation."""
        result = descriptive.frequency_table(sample_clinical_data, "sex")

        assert "Category" in result.columns
        assert "Count" in result.columns
        assert "Percent" in result.columns
        assert result["Count"].sum() == len(sample_clinical_data)


class TestCrosstab:
    def test_crosstab(self, sample_clinical_data):
        """Test cross-tabulation."""
        result = descriptive.crosstab(
            sample_clinical_data,
            row="sex",
            col="stage",
            normalize=False,
        )

        assert result.shape[0] >= 2
        assert result.shape[1] >= 2
