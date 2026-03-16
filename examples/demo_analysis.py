#!/usr/bin/env python3
"""
RadOnc Statistics Toolkit - Demo Analysis
==========================================

This script demonstrates the main features of the radonc_stats toolkit
using simulated radiation oncology clinical data.

Run from the toolkit root directory:
    python examples/demo_analysis.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Add parent directory to path for development
sys.path.insert(0, str(Path(__file__).parent.parent))

from radonc_stats import (
    load,
    table1,
    descriptive,
    correlation,
    univariate,
    multivariable,
    survival,
    roc,
    figures,
    tables,
)


def create_sample_data(n: int = 150) -> pd.DataFrame:
    """Create simulated RadOnc clinical dataset."""
    np.random.seed(42)

    # Demographics
    age = np.random.normal(65, 10, n).round(0).astype(int)
    sex = np.random.choice(["Male", "Female"], n, p=[0.6, 0.4])
    stage = np.random.choice(["I", "II", "III", "IV"], n, p=[0.1, 0.3, 0.4, 0.2])

    # Treatment
    chemo = np.random.choice([0, 1], n, p=[0.3, 0.7])

    # Dosimetric parameters
    mhd_gy = np.random.exponential(8, n).round(2)
    edic_total = np.random.exponential(450, n).round(0)
    lung_v20 = np.random.normal(25, 7, n).round(1)

    # Outcomes based on predictors (with some noise)
    logit_lymph = -2 + 0.002 * edic_total + 0.04 * mhd_gy + 0.01 * age
    prob_lymph = 1 / (1 + np.exp(-logit_lymph))
    grade3_lymph = np.random.binomial(1, prob_lymph)

    # Survival - higher EDIC and older age = worse survival
    base_survival = 36 - 0.01 * edic_total - 0.2 * age + 5 * (1 - grade3_lymph)
    os_months = np.maximum(np.random.exponential(base_survival.clip(5, 50)), 1).round(1)
    os_months = os_months.clip(1, 60)
    event_os = np.where(os_months < 48, 1, 0)

    df = pd.DataFrame({
        "patient_id": range(1, n + 1),
        "age": age,
        "sex": sex,
        "stage": stage,
        "chemo_concurrent": chemo,
        "MHD_Gy": mhd_gy,
        "EDIC_total": edic_total,
        "Lung_V20": lung_v20,
        "grade3_lymphopenia": grade3_lymph,
        "OS_months": os_months,
        "event_OS": event_os,
    })

    return df


def main():
    """Run demo analysis."""
    print("=" * 60)
    print("RadOnc Statistics Toolkit - Demo Analysis")
    print("=" * 60)

    # Output directory
    output_dir = Path(__file__).parent.parent / "outputs"
    output_dir.mkdir(exist_ok=True)

    # Create sample data
    print("\n1. Creating sample dataset...")
    df = create_sample_data(150)
    print(f"   Dataset: {len(df)} patients")

    # Data validation
    print("\n2. Validating data...")
    df = load.validate_outcomes(df, outcomes=["OS_months", "event_OS"], verbose=False)
    df = load.validate_predictors(df, predictors=["EDIC_total", "MHD_Gy"], verbose=False)
    print("   Validation passed!")

    # Descriptive statistics
    print("\n3. Generating descriptive statistics...")
    desc_stats = descriptive.summary(df, columns=["age", "MHD_Gy", "EDIC_total", "Lung_V20"])
    print(desc_stats[["count", "mean", "std", "50%"]].round(2).to_string())

    # Table 1
    print("\n4. Creating Table 1...")
    t1 = table1.create(
        df,
        groupby="grade3_lymphopenia",
        continuous=["age", "MHD_Gy", "EDIC_total", "Lung_V20"],
        categorical=["sex", "stage", "chemo_concurrent"],
        show_pvalues=True,
    )
    print(t1.to_string(index=False))
    tables.to_csv(t1, output_dir / "table1.csv")
    print(f"   Saved to {output_dir / 'table1.csv'}")

    # Correlation analysis
    print("\n5. Correlation analysis...")
    corr_table = correlation.correlation_table(
        df,
        columns=["age", "MHD_Gy", "EDIC_total", "Lung_V20"],
    )
    print(corr_table.head().to_string(index=False))

    # Univariate analysis
    print("\n6. Univariate analysis for grade 3 lymphopenia...")
    uni_results = univariate.univariate_analysis(
        df,
        outcome="grade3_lymphopenia",
        predictors=["age", "MHD_Gy", "EDIC_total", "Lung_V20"],
        outcome_type="binary",
    )
    print(uni_results.to_string(index=False))

    # Multivariable logistic regression
    print("\n7. Multivariable logistic regression...")
    mv_result = multivariable.logistic_regression(
        df,
        outcome="grade3_lymphopenia",
        predictors=["age", "MHD_Gy", "EDIC_total"],
    )
    coef_table = multivariable.coefficients_table(mv_result)
    print(coef_table.to_string(index=False))
    print(f"   C-statistic: {mv_result.concordance:.3f}")

    # ROC analysis
    print("\n8. ROC analysis...")
    roc_comparison = roc.compare_models(
        df,
        outcome="grade3_lymphopenia",
        models={
            "EDIC": ["EDIC_total"],
            "MHD": ["MHD_Gy"],
            "Combined": ["EDIC_total", "MHD_Gy", "age"],
        },
    )
    roc_table = roc.roc_summary_table(roc_comparison)
    print(roc_table.to_string(index=False))

    # ROC plot
    figures.set_style("default")
    fig, ax = plt.subplots(figsize=(7, 7))
    roc.plot_comparison(roc_comparison, ax=ax)
    figures.save_figure(fig, output_dir / "roc_comparison", formats=["png"])
    plt.close(fig)
    print(f"   Saved ROC plot to {output_dir / 'roc_comparison.png'}")

    # Survival analysis
    print("\n9. Survival analysis...")

    # KM by lymphopenia status
    log_rank = survival.log_rank_test(
        df,
        time="OS_months",
        event="event_OS",
        groupby="grade3_lymphopenia",
    )
    print(f"   Log-rank test: chi2={log_rank.statistic:.2f}, p={log_rank.pvalue:.4f}")

    # KM plot
    km_results = survival.kaplan_meier_by_group(
        df, time="OS_months", event="event_OS", groupby="grade3_lymphopenia"
    )
    fig, ax = plt.subplots(figsize=(8, 6))
    survival.km_plot(
        km_results=km_results,
        ax=ax,
        pvalue=log_rank.pvalue,
        title="Overall Survival by Lymphopenia Status",
        xlabel="Time (months)",
    )
    figures.save_figure(fig, output_dir / "km_survival", formats=["png"])
    plt.close(fig)
    print(f"   Saved KM plot to {output_dir / 'km_survival.png'}")

    # Cox regression
    print("\n10. Cox proportional hazards regression...")
    cox_result = survival.cox_regression(
        df,
        time="OS_months",
        event="event_OS",
        predictors=["age", "EDIC_total", "grade3_lymphopenia"],
    )
    cox_table = multivariable.coefficients_table(cox_result)
    print(cox_table.to_string(index=False))
    print(f"   Concordance: {cox_result.concordance:.3f}")

    # Forest plot
    fig, ax = plt.subplots(figsize=(8, 5))
    survival.forest_plot(cox_result, ax=ax, title="Cox Regression: Hazard Ratios")
    figures.save_figure(fig, output_dir / "forest_plot", formats=["png"])
    plt.close(fig)
    print(f"   Saved forest plot to {output_dir / 'forest_plot.png'}")

    # Summary
    print("\n" + "=" * 60)
    print("Demo analysis complete!")
    print(f"Output files saved to: {output_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()
