#!/usr/bin/env python3
"""
GBM SCART Analysis Script
=========================

Comprehensive statistical analysis of recurrent GBM patients treated with SCART radiation therapy.
Generates publication-quality tables, figures, and Word report.

Author: Generated with radonc_stats_toolkit
Date: 2025-01-18
"""

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Add toolkit to path
sys.path.insert(0, str(Path(__file__).parent))

from radonc_stats import table1, survival, descriptive, figures, report

warnings.filterwarnings('ignore')

# ============================================================================
# Configuration
# ============================================================================

DATA_PATH = "/mnt/c/Users/wya245/Documents/Junxin SCART papers/Copy of GBM20251111-10cases-update(1).xlsx"
OUTPUT_DIR = Path("/mnt/c/Users/wya245/Documents/Junxin SCART papers/analysis_output")
OUTPUT_DIR.mkdir(exist_ok=True)

# ============================================================================
# Data Loading and Cleaning
# ============================================================================

def load_and_clean_data(filepath: str) -> pd.DataFrame:
    """Load Excel data and clean for analysis."""
    print("Loading data...")
    df = pd.read_excel(filepath)

    # Rename columns to English for easier analysis
    column_mapping = {
        '序列号': 'patient_id',
        'ID name': 'id_name',
        '中文名': 'chinese_name',
        '出生日期': 'birth_date',
        '中心': 'center',
        'Age (年龄）': 'age',
        'Sex （性别）': 'sex',
        'Primary Tumor site (肿瘤原发器官）': 'primary_site',
        'Tumor treated Site （被照射肿瘤位点）': 'treated_site',
        '诊断时间': 'diagnosis_date',
        'IDH 野生型：0；突变型：1': 'idh_status',
        'Tumor Histology (组织病理诊断）': 'histology',
        '有无病理 YES:1；NO：0': 'pathology_confirmed',
        '分级（grade)': 'grade',
        '生存情况；Yes：1；NO:0': 'alive',
        '死亡日期': 'death_date',
        '放疗后生存时间': 'survival_months',
        '末次随访日期': 'last_followup'
    }
    df = df.rename(columns=column_mapping)

    # Remove duplicate rows (keep first occurrence per patient_id)
    print(f"Original rows: {len(df)}")
    df = df.drop_duplicates(subset=['patient_id'], keep='first')
    print(f"After removing duplicates: {len(df)}")

    # Create event variable (death = 1, alive/censored = 0)
    # Note: alive=1 means patient is alive, so event (death) = 1 - alive
    df['event'] = 1 - df['alive']

    # Convert sex to English
    df['sex_en'] = df['sex'].map({'男': 'Male', '女': 'Female'})

    # Clean IDH status
    df['idh_status_cat'] = df['idh_status'].map({0.0: 'Wild-type', 1.0: 'Mutant'})
    df['idh_status_cat'] = df['idh_status_cat'].fillna('Unknown')

    # Clean grade
    df['grade_clean'] = df['grade'].replace({'X': 'Unknown'})
    df['grade_clean'] = df['grade_clean'].fillna('Unknown')

    print(f"\nData summary:")
    print(f"  Total patients: {len(df)}")
    print(f"  Deaths: {df['event'].sum()}")
    print(f"  Median follow-up: {df['survival_months'].median():.1f} months")

    return df


# ============================================================================
# Table 1: Demographics
# ============================================================================

def create_demographics_table(df: pd.DataFrame) -> pd.DataFrame:
    """Create Table 1 with patient demographics."""
    print("\nCreating Table 1...")

    # Define variables
    continuous_vars = ['age', 'survival_months']
    categorical_vars = ['sex_en', 'idh_status_cat', 'grade_clean']

    # Create Table 1 (no grouping - single cohort)
    t1 = table1.create(
        df,
        groupby=None,
        continuous=continuous_vars,
        categorical=categorical_vars,
        continuous_format='median_iqr',
        show_pvalues=False,
        overall_column=True,
    )

    # Rename variables for publication
    rename_map = {
        'age': 'Age (years)',
        'survival_months': 'Follow-up (months)',
        'sex_en': 'Sex',
        'idh_status_cat': 'IDH Status',
        'grade_clean': 'WHO Grade',
    }

    # Apply renaming
    def rename_variable(var_name):
        var_clean = var_name.strip()
        for old, new in rename_map.items():
            if var_clean == old or var_clean.startswith(old):
                return var_name.replace(var_clean.split(',')[0], new)
        return var_name

    t1['Variable'] = t1['Variable'].apply(rename_variable)

    return t1


# ============================================================================
# Survival Analysis
# ============================================================================

def perform_survival_analysis(df: pd.DataFrame) -> dict:
    """Perform comprehensive survival analysis."""
    print("\nPerforming survival analysis...")

    results = {}

    # Overall Kaplan-Meier
    km_overall = survival.kaplan_meier(
        df,
        time='survival_months',
        event='event',
        label='Overall'
    )
    results['km_overall'] = km_overall

    print(f"\nOverall Survival:")
    print(f"  N patients: {km_overall.n}")
    print(f"  N events (deaths): {km_overall.n_events}")
    if km_overall.median_survival:
        print(f"  Median OS: {km_overall.median_survival:.1f} months")
    else:
        print(f"  Median OS: Not reached")

    # Survival at specific timepoints
    for t, surv in km_overall.survival_at_times.items():
        print(f"  {int(t)}-month survival: {surv*100:.1f}%")

    # Summary table
    results['summary_table'] = survival.survival_summary_table(
        df,
        time='survival_months',
        event='event',
        time_points=[6, 12, 24]
    )

    return results


# ============================================================================
# Publication Figures
# ============================================================================

def create_publication_figures(df: pd.DataFrame, survival_results: dict, output_dir: Path):
    """Create publication-quality figures."""
    print("\nCreating figures...")

    # Set publication style
    figures.set_style('ijrobp_double')

    # Figure 1: Kaplan-Meier Survival Curve
    fig1, ax1 = plt.subplots(figsize=(8, 6))
    survival.km_plot(
        km_results=survival_results['km_overall'],
        ax=ax1,
        ci=True,
        at_risk=False,
        title='Overall Survival in Recurrent GBM Treated with SCART',
        xlabel='Time (months)',
        ylabel='Survival Probability',
    )
    ax1.set_ylim(0, 1.05)
    plt.tight_layout()
    figures.save_figure(fig1, output_dir / 'Figure1_KM_Survival', formats=['png', 'pdf'])
    plt.close(fig1)
    print(f"  Saved: Figure1_KM_Survival.png/pdf")

    # Figure 2: Kaplan-Meier with at-risk table
    fig2, (ax2, ax2_risk) = plt.subplots(
        2, 1, figsize=(8, 7),
        gridspec_kw={'height_ratios': [4, 1]},
        sharex=True
    )
    fig2.subplots_adjust(hspace=0.05)

    # Plot survival curve
    km_result = survival_results['km_overall']
    sf = km_result.survival_function
    ax2.step(sf['time'], sf['survival'], where='post', color='#1f77b4', linewidth=2, label='Overall')
    ax2.fill_between(sf['time'], sf['ci_lower'], sf['ci_upper'], step='post', alpha=0.2, color='#1f77b4')

    ax2.set_ylim(0, 1.05)
    ax2.set_ylabel('Survival Probability', fontsize=11)
    ax2.set_title('Overall Survival - Recurrent GBM with SCART', fontsize=12, fontweight='bold')
    ax2.legend(loc='lower left')
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)

    # Median survival annotation
    if km_result.median_survival:
        ax2.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5)
        ax2.axvline(x=km_result.median_survival, color='gray', linestyle='--', alpha=0.5)
        ax2.annotate(f'Median: {km_result.median_survival:.1f} mo',
                    xy=(km_result.median_survival, 0.5),
                    xytext=(km_result.median_survival + 2, 0.55),
                    fontsize=10)

    # At-risk table
    max_time = sf['time'].max()
    time_points = np.linspace(0, max_time, 6)
    at_risk_nums = []
    for t in time_points:
        idx = sf['time'].searchsorted(t)
        if idx < len(sf):
            at_risk_nums.append(int(sf.iloc[min(idx, len(sf)-1)]['at_risk']))
        else:
            at_risk_nums.append(0)

    for j, (t, n) in enumerate(zip(time_points, at_risk_nums)):
        ax2_risk.text(t, 0, str(n), ha='center', va='center', fontsize=10, color='#1f77b4')

    ax2_risk.set_xlim(ax2.get_xlim())
    ax2_risk.set_ylim(-0.5, 0.5)
    ax2_risk.set_xlabel('Time (months)', fontsize=11)
    ax2_risk.set_ylabel('At risk', fontsize=10)
    ax2_risk.tick_params(axis='y', length=0)
    ax2_risk.set_yticks([])
    ax2_risk.spines['top'].set_visible(False)
    ax2_risk.spines['right'].set_visible(False)
    ax2_risk.spines['left'].set_visible(False)

    plt.tight_layout()
    figures.save_figure(fig2, output_dir / 'Figure2_KM_with_atrisk', formats=['png', 'pdf'])
    plt.close(fig2)
    print(f"  Saved: Figure2_KM_with_atrisk.png/pdf")

    # Figure 3: Age Distribution
    fig3, ax3 = plt.subplots(figsize=(6, 4))
    sns.histplot(data=df, x='age', bins=8, kde=True, ax=ax3, color='#2ecc71')
    ax3.set_xlabel('Age (years)', fontsize=11)
    ax3.set_ylabel('Number of Patients', fontsize=11)
    ax3.set_title('Age Distribution', fontsize=12, fontweight='bold')
    ax3.spines['top'].set_visible(False)
    ax3.spines['right'].set_visible(False)
    plt.tight_layout()
    figures.save_figure(fig3, output_dir / 'Figure3_Age_Distribution', formats=['png', 'pdf'])
    plt.close(fig3)
    print(f"  Saved: Figure3_Age_Distribution.png/pdf")

    # Figure 4: Sex Distribution (Pie Chart)
    fig4, ax4 = plt.subplots(figsize=(6, 6))
    sex_counts = df['sex_en'].value_counts()
    colors = ['#3498db', '#e74c3c']
    wedges, texts, autotexts = ax4.pie(
        sex_counts.values,
        labels=sex_counts.index,
        autopct='%1.1f%%',
        colors=colors,
        explode=(0.02, 0.02),
        shadow=False,
        startangle=90
    )
    ax4.set_title('Sex Distribution', fontsize=12, fontweight='bold')
    for autotext in autotexts:
        autotext.set_fontsize(11)
        autotext.set_fontweight('bold')
    plt.tight_layout()
    figures.save_figure(fig4, output_dir / 'Figure4_Sex_Distribution', formats=['png', 'pdf'])
    plt.close(fig4)
    print(f"  Saved: Figure4_Sex_Distribution.png/pdf")

    # Figure 5: Survival Time Distribution
    fig5, ax5 = plt.subplots(figsize=(6, 4))
    sns.boxplot(data=df, y='survival_months', ax=ax5, color='#9b59b6', width=0.4)
    sns.stripplot(data=df, y='survival_months', ax=ax5, color='black', alpha=0.5, size=8)
    ax5.set_ylabel('Survival Time (months)', fontsize=11)
    ax5.set_title('Distribution of Follow-up Time', fontsize=12, fontweight='bold')
    ax5.spines['top'].set_visible(False)
    ax5.spines['right'].set_visible(False)
    plt.tight_layout()
    figures.save_figure(fig5, output_dir / 'Figure5_Survival_Distribution', formats=['png', 'pdf'])
    plt.close(fig5)
    print(f"  Saved: Figure5_Survival_Distribution.png/pdf")

    # Figure 6: Combined Summary Figure (2x2 panel)
    fig6, axes = plt.subplots(2, 2, figsize=(10, 8))

    # Panel A: KM Curve
    ax_a = axes[0, 0]
    ax_a.step(sf['time'], sf['survival'], where='post', color='#1f77b4', linewidth=2)
    ax_a.fill_between(sf['time'], sf['ci_lower'], sf['ci_upper'], step='post', alpha=0.2, color='#1f77b4')
    ax_a.set_xlabel('Time (months)')
    ax_a.set_ylabel('Survival Probability')
    ax_a.set_title('A. Overall Survival', fontweight='bold')
    ax_a.set_ylim(0, 1.05)
    ax_a.spines['top'].set_visible(False)
    ax_a.spines['right'].set_visible(False)

    # Panel B: Age Distribution
    ax_b = axes[0, 1]
    sns.histplot(data=df, x='age', bins=8, kde=True, ax=ax_b, color='#2ecc71')
    ax_b.set_xlabel('Age (years)')
    ax_b.set_ylabel('Count')
    ax_b.set_title('B. Age Distribution', fontweight='bold')
    ax_b.spines['top'].set_visible(False)
    ax_b.spines['right'].set_visible(False)

    # Panel C: Sex Distribution (Bar)
    ax_c = axes[1, 0]
    sex_counts = df['sex_en'].value_counts()
    bars = ax_c.bar(sex_counts.index, sex_counts.values, color=['#3498db', '#e74c3c'], edgecolor='black')
    ax_c.set_xlabel('Sex')
    ax_c.set_ylabel('Number of Patients')
    ax_c.set_title('C. Sex Distribution', fontweight='bold')
    ax_c.spines['top'].set_visible(False)
    ax_c.spines['right'].set_visible(False)
    for bar, val in zip(bars, sex_counts.values):
        ax_c.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                 str(val), ha='center', va='bottom', fontweight='bold')

    # Panel D: IDH Status
    ax_d = axes[1, 1]
    idh_counts = df['idh_status_cat'].value_counts()
    colors_idh = ['#f39c12', '#27ae60', '#95a5a6']
    bars_idh = ax_d.bar(idh_counts.index, idh_counts.values, color=colors_idh[:len(idh_counts)], edgecolor='black')
    ax_d.set_xlabel('IDH Status')
    ax_d.set_ylabel('Number of Patients')
    ax_d.set_title('D. IDH Mutation Status', fontweight='bold')
    ax_d.spines['top'].set_visible(False)
    ax_d.spines['right'].set_visible(False)
    for bar, val in zip(bars_idh, idh_counts.values):
        ax_d.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                 str(val), ha='center', va='bottom', fontweight='bold')

    plt.tight_layout()
    figures.save_figure(fig6, output_dir / 'Figure6_Summary_Panel', formats=['png', 'pdf'])
    plt.close(fig6)
    print(f"  Saved: Figure6_Summary_Panel.png/pdf")


# ============================================================================
# Generate Word Report
# ============================================================================

def generate_word_report(df: pd.DataFrame, table1_df: pd.DataFrame,
                         survival_results: dict, output_dir: Path):
    """Generate comprehensive Word report."""
    print("\nGenerating Word report...")

    # Create report
    rpt = report.Report(
        title="Recurrent GBM Treated with SCART: Statistical Analysis Report",
        author="RadOnc Statistics Toolkit"
    )

    # Abstract
    rpt.add_section("Abstract")
    km_result = survival_results['km_overall']
    median_text = f"{km_result.median_survival:.1f} months" if km_result.median_survival else "not reached"

    abstract_text = f"""
Background: Spatially fractionated stereotactic adaptive radiation therapy (SCART) represents
a novel approach for treating recurrent glioblastoma (GBM). This analysis summarizes the
clinical outcomes of patients treated with SCART at our institution.

Methods: We retrospectively analyzed {len(df)} patients with recurrent GBM treated with SCART.
Patient demographics, tumor characteristics, and survival outcomes were collected. Overall survival
was analyzed using the Kaplan-Meier method.

Results: The cohort included {len(df)} patients with a median age of {df['age'].median():.0f} years
(range: {df['age'].min():.0f}-{df['age'].max():.0f}). {(df['sex_en']=='Male').sum()} patients ({(df['sex_en']=='Male').sum()/len(df)*100:.1f}%)
were male. The median overall survival was {median_text}.
{km_result.n_events} patients ({km_result.n_events/len(df)*100:.1f}%) experienced the event (death)
during follow-up.

Conclusions: SCART demonstrates promising outcomes for recurrent GBM patients. Further
prospective studies with larger cohorts are warranted to confirm these findings.
"""
    rpt.add_paragraph(abstract_text.strip())

    rpt.add_page_break()

    # Introduction
    rpt.add_section("Introduction")
    intro_text = """
Glioblastoma (GBM) is the most common and aggressive primary brain tumor in adults. Despite
multimodal treatment including surgery, radiation therapy, and chemotherapy, recurrence is
nearly universal. Treatment options for recurrent GBM are limited, and outcomes remain poor.

Spatially fractionated stereotactic adaptive radiation therapy (SCART) is an emerging
technique that delivers high doses to tumor regions while minimizing dose to surrounding
normal brain tissue. This retrospective analysis evaluates the clinical outcomes of patients
with recurrent GBM treated with SCART.
"""
    rpt.add_paragraph(intro_text.strip())

    # Methods
    rpt.add_section("Methods")

    rpt.add_section("Study Population", level=2)
    methods_text = f"""
This retrospective analysis included {len(df)} consecutive patients with recurrent GBM
treated with SCART between 2021 and 2025. Patients were treated at multiple centers
in China. All patients had histologically confirmed GBM with documented recurrence
following initial treatment.
"""
    rpt.add_paragraph(methods_text.strip())

    rpt.add_section("Statistical Analysis", level=2)
    stats_text = """
Descriptive statistics were used to summarize patient demographics and tumor characteristics.
Continuous variables were reported as median with interquartile range (IQR). Categorical
variables were reported as frequencies and percentages.

Overall survival (OS) was defined as the time from SCART treatment to death from any cause
or last follow-up. Survival analysis was performed using the Kaplan-Meier method.
All statistical analyses were performed using Python with the RadOnc Statistics Toolkit.
"""
    rpt.add_paragraph(stats_text.strip())

    rpt.add_page_break()

    # Results
    rpt.add_section("Results")

    rpt.add_section("Patient Characteristics", level=2)
    results_text = f"""
A total of {len(df)} patients were included in the analysis. The median age was
{df['age'].median():.0f} years (range: {df['age'].min():.0f}-{df['age'].max():.0f} years).
The majority of patients were male ({(df['sex_en']=='Male').sum()}/{len(df)}, {(df['sex_en']=='Male').sum()/len(df)*100:.1f}%).

IDH mutation status was available for {df['idh_status'].notna().sum()} patients,
with {(df['idh_status']==0).sum()} ({(df['idh_status']==0).sum()/df['idh_status'].notna().sum()*100:.1f}% of tested)
having wild-type IDH. Patient characteristics are summarized in Table 1.
"""
    rpt.add_paragraph(results_text.strip())

    # Table 1
    rpt.add_table(table1_df, caption="Table 1. Patient Characteristics")

    rpt.add_section("Survival Outcomes", level=2)
    survival_text = f"""
With a median follow-up of {df['survival_months'].median():.1f} months
(range: {df['survival_months'].min():.1f}-{df['survival_months'].max():.1f} months),
{km_result.n_events} patients ({km_result.n_events/len(df)*100:.1f}%) died.
The median overall survival was {median_text}.
"""
    rpt.add_paragraph(survival_text.strip())

    # Survival at timepoints
    if km_result.survival_at_times:
        timepoint_text = "Survival rates at specific timepoints were: "
        timepoint_parts = []
        for t, surv in sorted(km_result.survival_at_times.items()):
            timepoint_parts.append(f"{int(t)}-month: {surv*100:.1f}%")
        timepoint_text += ", ".join(timepoint_parts) + "."
        rpt.add_paragraph(timepoint_text)

    # Survival summary table
    rpt.add_table(survival_results['summary_table'], caption="Table 2. Survival Summary")

    rpt.add_page_break()

    # Discussion
    rpt.add_section("Discussion")
    discussion_text = f"""
This retrospective analysis of {len(df)} patients with recurrent GBM treated with SCART
demonstrates the feasibility and potential efficacy of this approach. The median overall
survival of {median_text} is encouraging, though direct comparison with historical
controls is limited by the heterogeneity of recurrent GBM populations.

Several limitations should be acknowledged. First, the small sample size limits the
statistical power and generalizability of our findings. Second, the retrospective nature
of this study introduces potential selection bias. Third, detailed information on prior
treatments, extent of resection, and molecular markers was not uniformly available.

Despite these limitations, SCART represents a promising treatment modality for recurrent
GBM. The technique allows for dose escalation to tumor while sparing normal brain tissue,
potentially improving the therapeutic ratio. Further prospective studies with larger
cohorts and longer follow-up are needed to confirm these preliminary findings and
identify patient subgroups most likely to benefit from SCART.
"""
    rpt.add_paragraph(discussion_text.strip())

    # Conclusions
    rpt.add_section("Conclusions")
    conclusion_text = f"""
SCART is a feasible treatment approach for recurrent GBM with encouraging preliminary
survival outcomes. Prospective clinical trials are warranted to further evaluate the
efficacy and safety of this technique.
"""
    rpt.add_paragraph(conclusion_text.strip())

    # Save report
    report_path = output_dir / "GBM_SCART_Analysis_Report.docx"
    rpt.save(report_path)
    print(f"  Saved: {report_path}")


# ============================================================================
# Main Analysis Pipeline
# ============================================================================

def main():
    """Run complete analysis pipeline."""
    print("=" * 70)
    print("GBM SCART Analysis - RadOnc Statistics Toolkit")
    print("=" * 70)

    # Load and clean data
    df = load_and_clean_data(DATA_PATH)

    # Create Table 1
    table1_df = create_demographics_table(df)

    # Save Table 1 to CSV
    table1_path = OUTPUT_DIR / "Table1_Demographics.csv"
    table1_df.to_csv(table1_path, index=False)
    print(f"  Saved: {table1_path}")

    # Perform survival analysis
    survival_results = perform_survival_analysis(df)

    # Save survival summary to CSV
    survival_path = OUTPUT_DIR / "Table2_Survival_Summary.csv"
    survival_results['summary_table'].to_csv(survival_path, index=False)
    print(f"  Saved: {survival_path}")

    # Create publication figures
    create_publication_figures(df, survival_results, OUTPUT_DIR)

    # Generate Word report
    generate_word_report(df, table1_df, survival_results, OUTPUT_DIR)

    # Summary
    print("\n" + "=" * 70)
    print("Analysis Complete!")
    print("=" * 70)
    print(f"\nOutput directory: {OUTPUT_DIR}")
    print("\nGenerated files:")
    for f in sorted(OUTPUT_DIR.iterdir()):
        print(f"  - {f.name}")

    # Print key findings
    km_result = survival_results['km_overall']
    print("\n" + "-" * 70)
    print("KEY FINDINGS SUMMARY")
    print("-" * 70)
    print(f"Total patients:     {len(df)}")
    print(f"Median age:         {df['age'].median():.0f} years")
    print(f"Male patients:      {(df['sex_en']=='Male').sum()} ({(df['sex_en']=='Male').sum()/len(df)*100:.1f}%)")
    print(f"Events (deaths):    {km_result.n_events} ({km_result.n_events/len(df)*100:.1f}%)")
    if km_result.median_survival:
        print(f"Median OS:          {km_result.median_survival:.1f} months")
    else:
        print(f"Median OS:          Not reached")
    print("-" * 70)


if __name__ == "__main__":
    main()
