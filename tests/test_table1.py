"""Tests for table1 module."""

import pytest

from radonc_stats import table1


class TestCreate:
    def test_basic_table1(self, sample_clinical_data):
        """Test basic Table 1 creation."""
        result = table1.create(
            sample_clinical_data,
            continuous=["age", "mhd_gy"],
            categorical=["sex", "stage"],
        )

        assert "Variable" in result.columns
        assert len(result) > 0

    def test_table1_with_groupby(self, sample_clinical_data):
        """Test Table 1 with grouping."""
        result = table1.create(
            sample_clinical_data,
            groupby="grade3_lymphopenia",
            continuous=["age", "mhd_gy"],
            categorical=["sex"],
            show_pvalues=True,
        )

        assert "p-value" in result.columns
        # Should have columns for each group
        assert any("0" in str(col) or "1" in str(col) for col in result.columns)

    def test_table1_median_iqr(self, sample_clinical_data):
        """Test Table 1 with median/IQR format."""
        result = table1.create(
            sample_clinical_data,
            continuous=["age"],
            continuous_format="median_iqr",
        )

        # Check format contains brackets for IQR
        overall_col = [c for c in result.columns if "Overall" in str(c)][0]
        age_row = result[result["Variable"] == "age"].iloc[0]
        assert "[" in str(age_row[overall_col])


class TestAutoDetectTypes:
    def test_type_detection(self, sample_clinical_data):
        """Test automatic type detection."""
        continuous, categorical = table1.auto_detect_types(
            sample_clinical_data,
            columns=["age", "sex", "stage", "mhd_gy"],
        )

        assert "age" in continuous
        assert "mhd_gy" in continuous
        assert "sex" in categorical
        assert "stage" in categorical


class TestSMD:
    def test_smd_calculation(self, sample_clinical_data):
        """Test standardized mean difference calculation."""
        smd = table1.standardized_mean_difference(
            sample_clinical_data,
            variable="age",
            groupby="sex",
        )

        assert isinstance(smd, float)
        assert not abs(smd) > 10  # Should be reasonable range

    def test_smd_table(self, sample_clinical_data):
        """Test SMD table generation."""
        result = table1.smd_table(
            sample_clinical_data,
            groupby="grade3_lymphopenia",
            continuous=["age", "mhd_gy"],
        )

        assert "Variable" in result.columns
        assert "SMD" in result.columns
        assert "Balanced" in result.columns
