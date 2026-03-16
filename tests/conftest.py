"""
Pytest fixtures for RadOnc Statistics Toolkit tests.

Provides sample datasets typical of radiation oncology research.
"""

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def sample_clinical_data():
    """Sample clinical dataset with demographics and outcomes."""
    np.random.seed(42)
    n = 100

    data = pd.DataFrame({
        # Demographics
        "patient_id": range(1, n + 1),
        "age": np.random.normal(65, 10, n).round(0).astype(int),
        "sex": np.random.choice(["Male", "Female"], n, p=[0.6, 0.4]),
        "stage": np.random.choice(["I", "II", "III", "IV"], n, p=[0.1, 0.3, 0.4, 0.2]),
        "histology": np.random.choice(
            ["Adenocarcinoma", "Squamous", "Other"], n, p=[0.5, 0.35, 0.15]
        ),
        "ecog_ps": np.random.choice([0, 1, 2], n, p=[0.4, 0.45, 0.15]),

        # Treatment
        "chemo_concurrent": np.random.choice([0, 1], n, p=[0.3, 0.7]),
        "rt_dose_gy": np.random.normal(60, 5, n).round(1),

        # Dosimetric parameters
        "mhd_gy": np.random.exponential(8, n).round(2),
        "lung_v20": np.random.normal(25, 8, n).round(1),
        "esophagus_mean": np.random.exponential(20, n).round(2),
        "edic_total": np.random.exponential(500, n).round(0),

        # Outcomes - continuous
        "alc_baseline": np.random.normal(1.5, 0.5, n).round(2).clip(0.3, 3.0),
        "alc_nadir": np.random.normal(0.6, 0.3, n).round(2).clip(0.1, 1.5),

        # Outcomes - binary
        "grade3_lymphopenia": np.random.choice([0, 1], n, p=[0.6, 0.4]),
        "sril": np.random.choice([0, 1], n, p=[0.7, 0.3]),
        "local_failure": np.random.choice([0, 1], n, p=[0.8, 0.2]),

        # Survival outcomes
        "os_months": np.random.exponential(24, n).round(1).clip(1, 60),
        "pfs_months": np.random.exponential(18, n).round(1).clip(1, 48),
    })

    # Event indicators (some censored)
    data["event_os"] = np.where(data["os_months"] < 36, 1, 0)
    data["event_pfs"] = np.where(data["pfs_months"] < 24, 1, 0)

    # Add some missing values
    data.loc[np.random.choice(n, 5, replace=False), "mhd_gy"] = np.nan
    data.loc[np.random.choice(n, 3, replace=False), "alc_nadir"] = np.nan

    return data


@pytest.fixture
def sample_dvh_data():
    """Sample DVH comparison data for plan comparison."""
    np.random.seed(42)
    n = 50

    # Base values
    ptv_d95_base = np.random.normal(58, 2, n)
    lung_v20_base = np.random.normal(25, 5, n)
    heart_mean_base = np.random.normal(12, 4, n)
    esoph_mean_base = np.random.normal(18, 5, n)

    data = pd.DataFrame({
        "patient_id": range(1, n + 1),

        # IMRT plan
        "imrt_ptv_d95": ptv_d95_base.round(2),
        "imrt_lung_v20": lung_v20_base.round(2),
        "imrt_heart_mean": heart_mean_base.round(2),
        "imrt_esoph_mean": esoph_mean_base.round(2),
        "imrt_mu": np.random.normal(800, 100, n).round(0),

        # VMAT plan (slightly different)
        "vmat_ptv_d95": (ptv_d95_base + np.random.normal(0.5, 0.5, n)).round(2),
        "vmat_lung_v20": (lung_v20_base - np.random.normal(1, 1, n)).round(2),
        "vmat_heart_mean": (heart_mean_base - np.random.normal(0.5, 0.5, n)).round(2),
        "vmat_esoph_mean": (esoph_mean_base + np.random.normal(0.2, 0.3, n)).round(2),
        "vmat_mu": np.random.normal(600, 80, n).round(0),
    })

    return data


@pytest.fixture
def sample_survival_data():
    """Sample survival data for Kaplan-Meier and Cox analysis."""
    np.random.seed(42)
    n = 150

    # Group assignment
    treatment = np.random.choice(["Standard", "Experimental"], n, p=[0.5, 0.5])

    # Base hazard differs by treatment
    base_time = np.where(
        treatment == "Experimental",
        np.random.exponential(30, n),
        np.random.exponential(20, n)
    )

    data = pd.DataFrame({
        "patient_id": range(1, n + 1),
        "treatment": treatment,
        "age": np.random.normal(62, 12, n).round(0).astype(int),
        "stage": np.random.choice(["Early", "Advanced"], n, p=[0.4, 0.6]),
        "time": base_time.round(1).clip(0.5, 60),
    })

    # Event indicator (censoring at random)
    data["event"] = np.where(
        (data["time"] < 48) & (np.random.random(n) > 0.2), 1, 0
    )

    # Continuous predictor
    data["biomarker"] = np.random.normal(100, 30, n).round(1)

    return data


@pytest.fixture
def sample_dose_response_data():
    """Sample dose-response data for NTCP modeling."""
    np.random.seed(42)
    n = 80

    # Mean dose
    mean_dose = np.random.uniform(10, 50, n)

    # Probability of complication increases with dose
    # Using logistic model: P = 1 / (1 + exp(-0.1*(dose - 30)))
    prob = 1 / (1 + np.exp(-0.15 * (mean_dose - 30)))
    complication = np.random.binomial(1, prob)

    data = pd.DataFrame({
        "patient_id": range(1, n + 1),
        "mean_dose_gy": mean_dose.round(2),
        "complication": complication,
        "age": np.random.normal(65, 10, n).round(0).astype(int),
    })

    return data


@pytest.fixture
def sample_roc_data():
    """Sample data for ROC analysis."""
    np.random.seed(42)
    n = 120

    # Predictors
    edic = np.random.exponential(400, n)
    mhd = np.random.exponential(8, n)
    age = np.random.normal(65, 10, n)

    # Outcome related to predictors
    logit = -2 + 0.002 * edic + 0.05 * mhd + 0.01 * age
    prob = 1 / (1 + np.exp(-logit))
    outcome = np.random.binomial(1, prob)

    data = pd.DataFrame({
        "patient_id": range(1, n + 1),
        "edic_total": edic.round(0),
        "mhd_gy": mhd.round(2),
        "age": age.round(0).astype(int),
        "sril": outcome,
    })

    return data


@pytest.fixture
def temp_output_dir(tmp_path):
    """Temporary directory for output files."""
    output_dir = tmp_path / "outputs"
    output_dir.mkdir()
    return output_dir
