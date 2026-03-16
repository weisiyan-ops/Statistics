"""
Table Export Module
===================

Functions for exporting DataFrames to Word, LaTeX, CSV, and HTML formats
with proper formatting for publication.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd


def format_pvalue(p: float, threshold: float = 0.001) -> str:
    """
    Format p-value for publication.

    Parameters
    ----------
    p : float
        P-value to format.
    threshold : float, default 0.001
        Threshold below which to show '<threshold'.

    Returns
    -------
    str
        Formatted p-value string.
    """
    if pd.isna(p):
        return ""
    if p < threshold:
        return f"<{threshold}"
    if p < 0.01:
        return f"{p:.3f}"
    if p < 0.10:
        return f"{p:.3f}"
    return f"{p:.2f}"


def format_ci(
    estimate: float,
    lower: float,
    upper: float,
    decimals: int = 2,
) -> str:
    """
    Format estimate with confidence interval.

    Parameters
    ----------
    estimate : float
        Point estimate.
    lower : float
        Lower bound of CI.
    upper : float
        Upper bound of CI.
    decimals : int, default 2
        Number of decimal places.

    Returns
    -------
    str
        Formatted string like "1.23 (0.95-1.54)".
    """
    fmt = f"{{:.{decimals}f}}"
    return f"{fmt.format(estimate)} ({fmt.format(lower)}-{fmt.format(upper)})"


def format_mean_sd(
    mean: float,
    sd: float,
    decimals: int = 1,
) -> str:
    """
    Format mean with standard deviation.

    Parameters
    ----------
    mean : float
        Mean value.
    sd : float
        Standard deviation.
    decimals : int, default 1
        Number of decimal places.

    Returns
    -------
    str
        Formatted string like "12.3 (4.5)".
    """
    fmt = f"{{:.{decimals}f}}"
    return f"{fmt.format(mean)} ({fmt.format(sd)})"


def format_median_iqr(
    median: float,
    q1: float,
    q3: float,
    decimals: int = 1,
) -> str:
    """
    Format median with interquartile range.

    Parameters
    ----------
    median : float
        Median value.
    q1 : float
        First quartile (25th percentile).
    q3 : float
        Third quartile (75th percentile).
    decimals : int, default 1
        Number of decimal places.

    Returns
    -------
    str
        Formatted string like "10.5 [8.2-14.3]".
    """
    fmt = f"{{:.{decimals}f}}"
    return f"{fmt.format(median)} [{fmt.format(q1)}-{fmt.format(q3)}]"


def format_n_pct(n: int, total: int, decimals: int = 1) -> str:
    """
    Format count with percentage.

    Parameters
    ----------
    n : int
        Count.
    total : int
        Total count.
    decimals : int, default 1
        Number of decimal places for percentage.

    Returns
    -------
    str
        Formatted string like "45 (67.2%)".
    """
    pct = (n / total * 100) if total > 0 else 0
    fmt = f"{{:.{decimals}f}}"
    return f"{n} ({fmt.format(pct)}%)"


def to_word(
    df: pd.DataFrame,
    filepath: str | Path,
    title: str | None = None,
    style: str = "Table Grid",
    **kwargs: Any,
) -> None:
    """
    Export DataFrame to a Word document table.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame to export.
    filepath : str or Path
        Output file path (.docx).
    title : str, optional
        Table title to add above the table.
    style : str, default 'Table Grid'
        Word table style name.
    **kwargs
        Additional arguments (reserved for future use).
    """
    try:
        from docx import Document
        from docx.shared import Inches, Pt
        from docx.enum.text import WD_ALIGN_PARAGRAPH
    except ImportError:
        raise ImportError("python-docx is required for Word export. Install with: pip install python-docx")

    doc = Document()

    # Add title if provided
    if title:
        heading = doc.add_heading(title, level=1)
        heading.alignment = WD_ALIGN_PARAGRAPH.CENTER

    # Create table with header row
    table = doc.add_table(rows=1, cols=len(df.columns))
    table.style = style

    # Add header row
    header_cells = table.rows[0].cells
    for i, col_name in enumerate(df.columns):
        header_cells[i].text = str(col_name)
        # Bold header
        for paragraph in header_cells[i].paragraphs:
            for run in paragraph.runs:
                run.bold = True

    # Add data rows
    for _, row in df.iterrows():
        row_cells = table.add_row().cells
        for i, value in enumerate(row):
            row_cells[i].text = str(value) if pd.notna(value) else ""

    doc.save(filepath)


def to_latex(
    df: pd.DataFrame,
    filepath: str | Path | None = None,
    caption: str | None = None,
    label: str | None = None,
    booktabs: bool = True,
    escape: bool = True,
    column_format: str | None = None,
    **kwargs: Any,
) -> str:
    """
    Export DataFrame to LaTeX table format.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame to export.
    filepath : str or Path, optional
        Output file path (.tex). If None, returns string only.
    caption : str, optional
        Table caption.
    label : str, optional
        LaTeX label for referencing.
    booktabs : bool, default True
        Use booktabs package formatting.
    escape : bool, default True
        Escape special LaTeX characters.
    column_format : str, optional
        LaTeX column format string (e.g., 'lccc').
    **kwargs
        Additional arguments passed to df.to_latex.

    Returns
    -------
    str
        LaTeX table string.
    """
    if column_format is None:
        column_format = "l" + "c" * (len(df.columns) - 1)

    # Build LaTeX string
    latex_content = df.to_latex(
        index=False,
        escape=escape,
        column_format=column_format,
        **kwargs,
    )

    # Replace with booktabs commands if requested
    if booktabs:
        latex_content = latex_content.replace("\\hline", "")
        lines = latex_content.split("\n")
        new_lines = []
        for i, line in enumerate(lines):
            new_lines.append(line)
            if "\\begin{tabular}" in line:
                new_lines.append("\\toprule")
            elif i > 0 and lines[i - 1].strip().endswith("\\\\") and "\\end{tabular}" not in line:
                if len(new_lines) == 3:  # After header row
                    new_lines.insert(-1, "\\midrule")
        # Add bottomrule before end
        for i, line in enumerate(new_lines):
            if "\\end{tabular}" in line:
                new_lines.insert(i, "\\bottomrule")
                break
        latex_content = "\n".join(new_lines)

    # Wrap in table environment with caption/label
    if caption or label:
        wrapper = "\\begin{table}[htbp]\n\\centering\n"
        if caption:
            wrapper += f"\\caption{{{caption}}}\n"
        if label:
            wrapper += f"\\label{{{label}}}\n"
        wrapper += latex_content
        wrapper += "\n\\end{table}"
        latex_content = wrapper

    if filepath:
        Path(filepath).write_text(latex_content)

    return latex_content


def to_csv(
    df: pd.DataFrame,
    filepath: str | Path,
    index: bool = False,
    **kwargs: Any,
) -> None:
    """
    Export DataFrame to CSV file.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame to export.
    filepath : str or Path
        Output file path (.csv).
    index : bool, default False
        Whether to include row index.
    **kwargs
        Additional arguments passed to df.to_csv.
    """
    df.to_csv(filepath, index=index, **kwargs)


def to_html(
    df: pd.DataFrame,
    filepath: str | Path | None = None,
    title: str | None = None,
    classes: str = "table table-striped table-bordered",
    escape: bool = True,
    **kwargs: Any,
) -> str:
    """
    Export DataFrame to styled HTML table.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame to export.
    filepath : str or Path, optional
        Output file path (.html). If None, returns string only.
    title : str, optional
        Table title.
    classes : str, default 'table table-striped table-bordered'
        CSS classes for the table (Bootstrap compatible).
    escape : bool, default True
        Escape HTML characters.
    **kwargs
        Additional arguments passed to df.to_html.

    Returns
    -------
    str
        HTML table string.
    """
    html_table = df.to_html(
        index=False,
        classes=classes,
        escape=escape,
        **kwargs,
    )

    # Add title if provided
    if title:
        html_table = f"<h3>{title}</h3>\n{html_table}"

    # Wrap in basic HTML structure
    html_content = f"""<!DOCTYPE html>
<html>
<head>
    <meta charset="utf-8">
    <title>{title or 'Table'}</title>
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.1.3/dist/css/bootstrap.min.css" rel="stylesheet">
    <style>
        body {{ padding: 20px; }}
        table {{ margin-top: 20px; }}
    </style>
</head>
<body>
{html_table}
</body>
</html>"""

    if filepath:
        Path(filepath).write_text(html_content)

    return html_content


def to_excel(
    df: pd.DataFrame,
    filepath: str | Path,
    sheet_name: str = "Sheet1",
    index: bool = False,
    **kwargs: Any,
) -> None:
    """
    Export DataFrame to Excel file.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame to export.
    filepath : str or Path
        Output file path (.xlsx).
    sheet_name : str, default 'Sheet1'
        Name of the worksheet.
    index : bool, default False
        Whether to include row index.
    **kwargs
        Additional arguments passed to df.to_excel.
    """
    df.to_excel(filepath, sheet_name=sheet_name, index=index, **kwargs)


def style_dataframe(
    df: pd.DataFrame,
    highlight_pvalues: bool = True,
    pvalue_col: str | None = None,
    sig_threshold: float = 0.05,
) -> pd.io.formats.style.Styler:
    """
    Apply styling to DataFrame for display.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame to style.
    highlight_pvalues : bool, default True
        Highlight significant p-values.
    pvalue_col : str, optional
        Name of p-value column to highlight.
    sig_threshold : float, default 0.05
        Significance threshold for highlighting.

    Returns
    -------
    pd.io.formats.style.Styler
        Styled DataFrame.
    """
    styler = df.style

    if highlight_pvalues and pvalue_col and pvalue_col in df.columns:

        def highlight_sig(val: Any) -> str:
            try:
                if float(val) < sig_threshold:
                    return "font-weight: bold; color: red"
            except (ValueError, TypeError):
                pass
            return ""

        styler = styler.applymap(highlight_sig, subset=[pvalue_col])

    return styler


def combine_tables(
    tables: list[pd.DataFrame],
    titles: list[str] | None = None,
    separator: bool = True,
) -> pd.DataFrame:
    """
    Combine multiple tables vertically with optional titles.

    Parameters
    ----------
    tables : list of pd.DataFrame
        Tables to combine.
    titles : list of str, optional
        Titles for each table section.
    separator : bool, default True
        Add empty row between tables.

    Returns
    -------
    pd.DataFrame
        Combined table.
    """
    result_parts = []

    for i, table in enumerate(tables):
        if titles and i < len(titles):
            # Add title row
            title_row = pd.DataFrame(
                [[titles[i]] + [""] * (len(table.columns) - 1)],
                columns=table.columns,
            )
            result_parts.append(title_row)

        result_parts.append(table)

        if separator and i < len(tables) - 1:
            # Add separator row
            sep_row = pd.DataFrame(
                [[""] * len(table.columns)],
                columns=table.columns,
            )
            result_parts.append(sep_row)

    return pd.concat(result_parts, ignore_index=True)
