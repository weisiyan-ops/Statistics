"""Tests for load module."""

import numpy as np
import pandas as pd
import pytest

from radonc_stats import load


class TestValidateOutcomes:
    def test_valid_outcomes(self, sample_clinical_data):
        """Test validation passes for existing columns."""
        df = load.validate_outcomes(
            sample_clinical_data,
            outcomes=["alc_nadir", "os_months"],
            allow_missing=True,
            verbose=False,
        )
        assert df is not None
        assert len(df) == len(sample_clinical_data)

    def test_missing_outcome_column(self, sample_clinical_data):
        """Test validation fails for missing columns."""
        with pytest.raises(ValueError, match="not found"):
            load.validate_outcomes(
                sample_clinical_data,
                outcomes=["nonexistent_column"],
                verbose=False,
            )

    def test_no_missing_allowed(self, sample_clinical_data):
        """Test validation fails when missing values present and not allowed."""
        with pytest.raises(ValueError, match="missing values"):
            load.validate_outcomes(
                sample_clinical_data,
                outcomes=["alc_nadir"],  # Has missing values
                allow_missing=False,
                verbose=False,
            )


class TestValidatePredictors:
    def test_valid_predictors(self, sample_clinical_data):
        """Test validation passes for valid predictors."""
        df = load.validate_predictors(
            sample_clinical_data,
            predictors=["age", "mhd_gy"],
            max_missing_pct=0.5,
            verbose=False,
        )
        assert df is not None

    def test_too_many_missing(self, sample_clinical_data):
        """Test validation fails when too many missing values."""
        # Add column with many missing values
        sample_clinical_data["mostly_missing"] = np.nan
        sample_clinical_data.loc[:5, "mostly_missing"] = 1

        with pytest.raises(ValueError, match="missing"):
            load.validate_predictors(
                sample_clinical_data,
                predictors=["mostly_missing"],
                max_missing_pct=0.05,
                verbose=False,
            )


class TestPreprocess:
    def test_impute_median(self, sample_clinical_data):
        """Test median imputation for continuous variables."""
        df = load.preprocess(
            sample_clinical_data,
            continuous=["mhd_gy"],
            impute_continuous="median",
        )
        assert df["mhd_gy"].isna().sum() == 0

    def test_standardize(self, sample_clinical_data):
        """Test standardization of continuous variables."""
        df = load.preprocess(
            sample_clinical_data,
            continuous=["age"],
            standardize=True,
        )
        # Mean should be approximately 0, std approximately 1
        assert abs(df["age"].mean()) < 0.1
        assert abs(df["age"].std() - 1) < 0.1


class TestSplitData:
    def test_split_proportions(self, sample_clinical_data):
        """Test train/test split proportions."""
        train_df, test_df = load.split_data(
            sample_clinical_data,
            test_size=0.2,
        )
        total = len(train_df) + len(test_df)
        assert total == len(sample_clinical_data)
        assert abs(len(test_df) / total - 0.2) < 0.05

    def test_stratified_split(self, sample_clinical_data):
        """Test stratified splitting."""
        train_df, test_df = load.split_data(
            sample_clinical_data,
            test_size=0.3,
            stratify_by="grade3_lymphopenia",
        )
        # Check proportions are similar
        train_prop = train_df["grade3_lymphopenia"].mean()
        test_prop = test_df["grade3_lymphopenia"].mean()
        assert abs(train_prop - test_prop) < 0.1


class TestDetectVariableTypes:
    def test_type_detection(self, sample_clinical_data):
        """Test automatic variable type detection."""
        types = load.detect_variable_types(sample_clinical_data)

        assert "age" in types["continuous"]
        assert "sex" in types["categorical"] or "sex" in types["binary"]
        assert "grade3_lymphopenia" in types["binary"]


class TestSummaryInfo:
    def test_summary_info(self, sample_clinical_data):
        """Test summary info generation."""
        info = load.summary_info(sample_clinical_data)

        assert "Column" in info.columns
        assert "Dtype" in info.columns
        assert "Non-Null" in info.columns
        assert len(info) == len(sample_clinical_data.columns)
