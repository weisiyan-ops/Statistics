"""
Report Generation Module
========================

Functions for automated analysis report generation in Word format.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
from datetime import datetime
import io

import pandas as pd
import matplotlib.pyplot as plt


class Report:
    """
    Automated analysis report generator.

    Parameters
    ----------
    title : str
        Report title.
    author : str, optional
        Report author.
    """

    def __init__(
        self,
        title: str = "Statistical Analysis Report",
        author: str | None = None,
    ):
        try:
            from docx import Document
            from docx.shared import Inches, Pt
            from docx.enum.text import WD_ALIGN_PARAGRAPH
        except ImportError:
            raise ImportError(
                "python-docx is required for report generation. "
                "Install with: pip install python-docx"
            )

        self.doc = Document()
        self.title = title
        self.author = author

        self._Inches = Inches
        self._Pt = Pt
        self._WD_ALIGN_PARAGRAPH = WD_ALIGN_PARAGRAPH

        self._add_title_page()

    def _add_title_page(self) -> None:
        """Add title page to document."""
        # Title
        title_para = self.doc.add_heading(self.title, level=0)
        title_para.alignment = self._WD_ALIGN_PARAGRAPH.CENTER

        # Author
        if self.author:
            author_para = self.doc.add_paragraph(f"Author: {self.author}")
            author_para.alignment = self._WD_ALIGN_PARAGRAPH.CENTER

        # Date
        date_para = self.doc.add_paragraph(
            f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}"
        )
        date_para.alignment = self._WD_ALIGN_PARAGRAPH.CENTER

        # Page break
        self.doc.add_page_break()

    def add_section(
        self,
        title: str,
        content: str | None = None,
        level: int = 1,
    ) -> None:
        """
        Add a section to the report.

        Parameters
        ----------
        title : str
            Section title.
        content : str, optional
            Section content text.
        level : int, default 1
            Heading level (1-4).
        """
        self.doc.add_heading(title, level=level)

        if content:
            self.doc.add_paragraph(content)

    def add_paragraph(self, text: str) -> None:
        """
        Add a paragraph of text.

        Parameters
        ----------
        text : str
            Paragraph text.
        """
        self.doc.add_paragraph(text)

    def add_table(
        self,
        df: pd.DataFrame,
        caption: str | None = None,
        style: str = "Table Grid",
    ) -> None:
        """
        Add a table from a DataFrame.

        Parameters
        ----------
        df : pd.DataFrame
            Table data.
        caption : str, optional
            Table caption.
        style : str, default 'Table Grid'
            Word table style.
        """
        # Add caption
        if caption:
            caption_para = self.doc.add_paragraph()
            run = caption_para.add_run(caption)
            run.bold = True

        # Create table
        table = self.doc.add_table(rows=1, cols=len(df.columns))
        table.style = style

        # Header row
        header_cells = table.rows[0].cells
        for i, col_name in enumerate(df.columns):
            header_cells[i].text = str(col_name)
            for paragraph in header_cells[i].paragraphs:
                for run in paragraph.runs:
                    run.bold = True

        # Data rows
        for _, row in df.iterrows():
            row_cells = table.add_row().cells
            for i, value in enumerate(row):
                row_cells[i].text = str(value) if pd.notna(value) else ""

        # Add spacing after table
        self.doc.add_paragraph()

    def add_figure(
        self,
        fig: plt.Figure | None = None,
        filepath: str | Path | None = None,
        caption: str | None = None,
        width: float = 6.0,
    ) -> None:
        """
        Add a figure to the report.

        Parameters
        ----------
        fig : matplotlib.figure.Figure, optional
            Figure object. If None, uses filepath.
        filepath : str or Path, optional
            Path to image file.
        caption : str, optional
            Figure caption.
        width : float, default 6.0
            Figure width in inches.
        """
        if fig is not None:
            # Save figure to bytes
            buf = io.BytesIO()
            fig.savefig(buf, format="png", dpi=300, bbox_inches="tight")
            buf.seek(0)
            self.doc.add_picture(buf, width=self._Inches(width))
            buf.close()
        elif filepath is not None:
            self.doc.add_picture(str(filepath), width=self._Inches(width))
        else:
            raise ValueError("Either fig or filepath must be provided")

        # Center the image
        last_paragraph = self.doc.paragraphs[-1]
        last_paragraph.alignment = self._WD_ALIGN_PARAGRAPH.CENTER

        # Add caption
        if caption:
            caption_para = self.doc.add_paragraph()
            run = caption_para.add_run(caption)
            run.italic = True
            caption_para.alignment = self._WD_ALIGN_PARAGRAPH.CENTER

    def add_results_summary(
        self,
        results: dict[str, Any],
        title: str = "Results Summary",
    ) -> None:
        """
        Add a formatted results summary.

        Parameters
        ----------
        results : dict
            Dictionary of result name to value pairs.
        title : str, default 'Results Summary'
            Section title.
        """
        self.add_section(title, level=2)

        for name, value in results.items():
            if isinstance(value, float):
                text = f"{name}: {value:.3f}"
            elif isinstance(value, tuple) and len(value) == 2:
                text = f"{name}: {value[0]:.3f} (95% CI: {value[1][0]:.3f}-{value[1][1]:.3f})"
            else:
                text = f"{name}: {value}"

            self.doc.add_paragraph(text, style="List Bullet")

    def add_statistical_test(
        self,
        test_name: str,
        statistic: float,
        pvalue: float,
        additional_info: dict | None = None,
    ) -> None:
        """
        Add formatted statistical test results.

        Parameters
        ----------
        test_name : str
            Name of the test.
        statistic : float
            Test statistic value.
        pvalue : float
            P-value.
        additional_info : dict, optional
            Additional test information.
        """
        p_formatted = "<0.001" if pvalue < 0.001 else f"{pvalue:.3f}"

        para = self.doc.add_paragraph()
        para.add_run(f"{test_name}: ").bold = True
        para.add_run(f"statistic = {statistic:.3f}, p = {p_formatted}")

        if additional_info:
            for key, value in additional_info.items():
                self.doc.add_paragraph(f"  - {key}: {value}", style="List Bullet")

    def add_page_break(self) -> None:
        """Add a page break."""
        self.doc.add_page_break()

    def save(self, filepath: str | Path) -> None:
        """
        Save the report to a Word document.

        Parameters
        ----------
        filepath : str or Path
            Output file path (.docx).
        """
        self.doc.save(str(filepath))


def generate_report(
    df: pd.DataFrame,
    outcome: str,
    predictors: list[str],
    output_path: str | Path,
    title: str = "Statistical Analysis Report",
    include_descriptive: bool = True,
    include_univariate: bool = True,
    include_multivariable: bool = True,
    outcome_type: str = "continuous",
) -> None:
    """
    Generate a comprehensive statistical analysis report.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    outcome : str
        Outcome variable.
    predictors : list of str
        Predictor variables.
    output_path : str or Path
        Output file path (.docx).
    title : str, default 'Statistical Analysis Report'
        Report title.
    include_descriptive : bool, default True
        Include descriptive statistics section.
    include_univariate : bool, default True
        Include univariate analysis section.
    include_multivariable : bool, default True
        Include multivariable analysis section.
    outcome_type : str, default 'continuous'
        Type of outcome variable.
    """
    from . import descriptive, univariate, multivariable

    report = Report(title=title)

    # Methods section
    report.add_section("Methods")
    report.add_paragraph(
        f"Statistical analyses were performed using Python. "
        f"The dataset included {len(df)} observations with {len(predictors)} predictor variables."
    )

    # Descriptive statistics
    if include_descriptive:
        report.add_section("Descriptive Statistics")

        # Identify continuous predictors
        continuous_preds = [
            p for p in predictors
            if pd.api.types.is_numeric_dtype(df[p]) and df[p].nunique() > 10
        ]

        if continuous_preds:
            desc_table = descriptive.summary(df, columns=continuous_preds + [outcome])
            desc_table = desc_table.reset_index()
            desc_table.columns = ["Variable"] + list(desc_table.columns[1:])

            # Select key columns
            key_cols = ["Variable", "count", "mean", "std", "50%", "missing"]
            key_cols = [c for c in key_cols if c in desc_table.columns]
            desc_table = desc_table[key_cols]

            report.add_table(desc_table, caption="Table: Summary Statistics")

    # Univariate analysis
    if include_univariate:
        report.add_section("Univariate Analysis")

        uni_results = univariate.univariate_analysis(
            df, outcome, predictors, outcome_type=outcome_type
        )
        report.add_table(uni_results, caption="Table: Univariate Analysis Results")

    # Multivariable analysis
    if include_multivariable:
        report.add_section("Multivariable Analysis")

        try:
            if outcome_type == "continuous":
                mv_result = multivariable.linear_regression(df, outcome, predictors)
            else:
                mv_result = multivariable.logistic_regression(df, outcome, predictors)

            coef_table = multivariable.coefficients_table(mv_result)
            report.add_table(coef_table, caption="Table: Multivariable Regression Results")

            # Model fit statistics
            report.add_paragraph(f"\nModel Statistics:")
            report.add_paragraph(f"  - Sample size: {mv_result.n}")

            if mv_result.r_squared:
                report.add_paragraph(f"  - R-squared: {mv_result.r_squared:.3f}")
            if mv_result.adj_r_squared:
                report.add_paragraph(f"  - Adjusted R-squared: {mv_result.adj_r_squared:.3f}")
            if mv_result.concordance:
                report.add_paragraph(f"  - C-statistic: {mv_result.concordance:.3f}")
            if mv_result.aic:
                report.add_paragraph(f"  - AIC: {mv_result.aic:.1f}")

        except Exception as e:
            report.add_paragraph(f"Multivariable analysis could not be completed: {str(e)}")

    # Save report
    report.save(output_path)


def create_survival_report(
    df: pd.DataFrame,
    time_var: str,
    event_var: str,
    predictors: list[str],
    output_path: str | Path,
    groupby: str | None = None,
    title: str = "Survival Analysis Report",
) -> None:
    """
    Generate a survival analysis report.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    time_var : str
        Time-to-event variable.
    event_var : str
        Event indicator variable.
    predictors : list of str
        Predictor variables for Cox regression.
    output_path : str or Path
        Output file path (.docx).
    groupby : str, optional
        Variable for stratified Kaplan-Meier analysis.
    title : str, default 'Survival Analysis Report'
        Report title.
    """
    from . import survival, multivariable

    report = Report(title=title)

    # Methods
    report.add_section("Methods")
    report.add_paragraph(
        f"Survival analysis was performed using Kaplan-Meier estimation and "
        f"Cox proportional hazards regression. "
        f"The dataset included {len(df)} patients."
    )

    # Kaplan-Meier analysis
    report.add_section("Kaplan-Meier Analysis")

    if groupby:
        km_results = survival.kaplan_meier_by_group(df, time_var, event_var, groupby)
        log_rank = survival.log_rank_test(df, time_var, event_var, groupby)

        # Summary table
        summary = survival.survival_summary_table(df, time_var, event_var, groupby)
        report.add_table(summary, caption="Table: Survival Summary by Group")

        report.add_paragraph(
            f"\nLog-rank test: χ² = {log_rank.statistic:.2f}, p = "
            f"{'<0.001' if log_rank.pvalue < 0.001 else f'{log_rank.pvalue:.3f}'}"
        )

        # KM plot
        fig, ax = plt.subplots(figsize=(8, 6))
        survival.km_plot(
            km_results=km_results,
            ax=ax,
            pvalue=log_rank.pvalue,
            title="Kaplan-Meier Survival Curves",
        )
        report.add_figure(fig, caption="Figure: Kaplan-Meier Survival Curves")
        plt.close(fig)
    else:
        km_result = survival.kaplan_meier(df, time_var, event_var)
        summary = survival.survival_summary_table(df, time_var, event_var)
        report.add_table(summary, caption="Table: Overall Survival Summary")

    # Cox regression
    report.add_section("Cox Proportional Hazards Regression")

    try:
        cox_result = survival.cox_regression(df, time_var, event_var, predictors)
        coef_table = multivariable.coefficients_table(cox_result)
        report.add_table(coef_table, caption="Table: Cox Regression Results")

        report.add_paragraph(f"\nModel Statistics:")
        report.add_paragraph(f"  - Sample size: {cox_result.n}")
        report.add_paragraph(f"  - Number of events: {cox_result.n_events}")
        report.add_paragraph(f"  - Concordance index: {cox_result.concordance:.3f}")

        # Forest plot
        fig, ax = plt.subplots(figsize=(8, 6))
        survival.forest_plot(cox_result, ax=ax, title="Forest Plot: Hazard Ratios")
        report.add_figure(fig, caption="Figure: Forest Plot of Hazard Ratios")
        plt.close(fig)

    except Exception as e:
        report.add_paragraph(f"Cox regression could not be completed: {str(e)}")

    report.save(output_path)


def create_roc_report(
    df: pd.DataFrame,
    outcome: str,
    models: dict[str, list[str]],
    output_path: str | Path,
    title: str = "ROC Analysis Report",
) -> None:
    """
    Generate a ROC/AUC analysis report.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    outcome : str
        Binary outcome variable.
    models : dict
        Dictionary mapping model names to predictor lists.
    output_path : str or Path
        Output file path (.docx).
    title : str, default 'ROC Analysis Report'
        Report title.
    """
    from . import roc

    report = Report(title=title)

    # Methods
    report.add_section("Methods")
    report.add_paragraph(
        f"Receiver Operating Characteristic (ROC) analysis was performed to evaluate "
        f"the discriminative ability of predictive models. Area Under the Curve (AUC) "
        f"was calculated with 95% confidence intervals using bootstrapping."
    )

    # Model comparison
    report.add_section("ROC Analysis Results")

    comparison = roc.compare_models(df, outcome, models)
    summary_table = roc.roc_summary_table(comparison)
    report.add_table(summary_table, caption="Table: ROC Analysis Summary")

    # ROC curves
    fig, ax = plt.subplots(figsize=(7, 7))
    roc.plot_comparison(comparison, ax=ax)
    report.add_figure(fig, caption="Figure: ROC Curve Comparison")
    plt.close(fig)

    # DeLong test results
    if comparison.delong_pvalues is not None:
        report.add_section("Model Comparison (DeLong Test)", level=2)
        pval_table = comparison.delong_pvalues.round(3)
        pval_table = pval_table.reset_index()
        pval_table.columns = ["Model"] + list(pval_table.columns[1:])
        report.add_table(pval_table, caption="Table: Pairwise AUC Comparison P-values")

    report.save(output_path)
