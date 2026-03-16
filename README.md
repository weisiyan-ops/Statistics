# RadOnc Statistics Toolkit

A comprehensive Python toolkit for Radiation Oncology research statistics.

## Features

- **Data Management**: Load, validate, and preprocess clinical data
- **Table 1**: Generate demographics and baseline characteristics tables
- **Descriptive Statistics**: Summary statistics, distributions, outlier detection
- **Correlation Analysis**: Pearson/Spearman correlations, partial correlations, heatmaps
- **Univariate Analysis**: t-tests, Mann-Whitney, chi-square, ANOVA, simple regression
- **Multivariable Regression**: Linear, logistic, and Cox regression with diagnostics
- **Survival Analysis**: Kaplan-Meier, log-rank tests, Cox PH, forest plots
- **ROC Analysis**: AUC with CI, model comparison, decision curves, calibration
- **Dose-Response Modeling**: NTCP/TCP models, Lyman-Kutcher-Burman
- **Plan Comparison**: Paired plan analysis, Bland-Altman, DVH comparison
- **Subgroup Analysis**: Subgroup effects, interaction testing, forest plots
- **Publication Figures**: Journal-ready plots (IJROBP, Red Journal styles)
- **Table Export**: Word, LaTeX, CSV, HTML formats
- **Automated Reports**: Generate Word reports with tables and figures

## Installation

```bash
# Clone the repository
git clone https://github.com/weisiyan-ops/Statistics.git
cd Statistics

# Install in development mode
pip install -e .

# Or install with development dependencies
pip install -e ".[dev]"
```

## Quick Start

```python
from radonc_stats import load, table1, survival, roc

# Load and validate data
df = load.read_csv("clinical_data.csv")
df = load.validate_outcomes(df, outcomes=['OS_months', 'event_OS'])

# Create Table 1
t1 = table1.create(
    df,
    groupby='treatment_arm',
    continuous=['age', 'dose_gy', 'MHD'],
    categorical=['sex', 'stage', 'histology']
)
table1.to_word(t1, "Table1.docx")

# Survival analysis
cox_results = survival.cox_regression(
    df,
    time='OS_months',
    event='event_OS',
    predictors=['age', 'stage', 'MHD']
)
survival.forest_plot(cox_results, "forest_OS.png")

# ROC analysis
roc_results = roc.compare_models(
    df,
    outcome='toxicity',
    models={
        'Model A': ['predictor1'],
        'Model B': ['predictor2'],
        'Combined': ['predictor1', 'predictor2']
    }
)
roc.plot_comparison(roc_results, "ROC_comparison.png")
```

## Modules

| Module | Description |
|--------|-------------|
| `load` | Data loading, validation, preprocessing |
| `table1` | Demographics tables (Table 1) |
| `descriptive` | Summary statistics, distributions |
| `correlation` | Correlation analysis, heatmaps |
| `univariate` | Univariate tests and regression |
| `multivariable` | Multivariable regression models |
| `survival` | Kaplan-Meier, Cox regression |
| `roc` | ROC/AUC analysis, model comparison |
| `dose_response` | NTCP/TCP modeling |
| `plan_comparison` | Treatment plan comparison |
| `subgroup` | Subgroup and interaction analyses |
| `figures` | Publication-ready figures |
| `tables` | Table export (Word, LaTeX, CSV, HTML) |
| `report` | Automated report generation |

## Running Tests

```bash
# Run all tests
pytest tests/ -v

# Run with coverage
pytest tests/ --cov=radonc_stats --cov-report=html
```

## Example

See `examples/demo_analysis.py` for a complete analysis workflow:

```bash
python examples/demo_analysis.py
```

## Dependencies

- numpy, pandas, scipy
- statsmodels, lifelines, scikit-learn
- matplotlib, seaborn
- python-docx, openpyxl

## License

MIT License

## Citation

If you use this toolkit in your research, please cite:

```
RadOnc Statistics Toolkit (2026). https://github.com/weisiyan-ops/Statistics
```

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.
