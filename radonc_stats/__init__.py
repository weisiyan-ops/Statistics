"""
RadOnc Statistics Toolkit
=========================

A comprehensive Python toolkit for Radiation Oncology research statistics.

Modules:
--------
- load: Data loading, validation, and preprocessing
- table1: Demographics and baseline characteristics tables
- descriptive: Summary statistics and distributions
- correlation: Correlation analysis and heatmaps
- univariate: Univariate regression and hypothesis tests
- multivariable: Multivariable linear, logistic, and Cox regression
- survival: Kaplan-Meier, Cox PH, competing risks
- roc: ROC/AUC analysis, model comparison, decision curves
- dose_response: NTCP/TCP modeling, dose-response curves
- plan_comparison: Paired plan analysis (e.g., IMRT vs VMAT)
- subgroup: Subgroup and interaction analyses
- figures: Publication-ready figures
- tables: Export tables to Word/LaTeX/CSV
- report: Automated analysis report generation

Typical Usage:
--------------
    from radonc_stats import load, table1, survival, roc

    # Load data
    df = load.read_csv("metrics_master.csv")
    df = load.validate_outcomes(df, outcomes=['ALC_nadir', 'PFS_months'])

    # Table 1
    t1 = table1.create(df,
                       groupby='grade_lymphopenia_binary',
                       continuous=['age', 'EDIC_total', 'MHD_Gy'],
                       categorical=['sex', 'stage', 'chemo_concurrent'])
    table1.to_word(t1, "Table1.docx")

    # Survival analysis
    cox_results = survival.cox_regression(df,
                                          time='OS_months',
                                          event='event_OS',
                                          predictors=['EDIC_total', 'stage', 'age'])
    survival.forest_plot(cox_results, "forest_OS.png")

    # ROC comparison
    roc_results = roc.compare_models(df,
                                     outcome='sRIL',
                                     models={'EDIC': ['EDIC_total'],
                                            'MHD': ['MHD_Gy'],
                                            'Combined': ['EDIC_total', 'MHD_Gy']})
    roc.plot_comparison(roc_results, "ROC_comparison.png")

Author: Built for Dr. Yan's RadOnc Research
Version: 1.0.0
Date: January 2026
"""

__version__ = "1.0.0"
__author__ = "RadOnc Research"

from . import load
from . import table1
from . import descriptive
from . import correlation
from . import univariate
from . import multivariable
from . import survival
from . import roc
from . import dose_response
from . import plan_comparison
from . import subgroup
from . import figures
from . import tables
from . import report

__all__ = [
    "load",
    "table1",
    "descriptive",
    "correlation",
    "univariate",
    "multivariable",
    "survival",
    "roc",
    "dose_response",
    "plan_comparison",
    "subgroup",
    "figures",
    "tables",
    "report",
]
