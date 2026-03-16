"""
Publication-Ready Figures Module
================================

Functions for creating and saving publication-quality figures
with standardized styling for radiation oncology journals.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import matplotlib.pyplot as plt
import matplotlib as mpl
import numpy as np
import pandas as pd
import seaborn as sns


# Journal-specific figure settings
JOURNAL_STYLES = {
    "ijrobp": {
        "figure.figsize": (3.5, 3.5),  # Single column
        "font.size": 8,
        "axes.titlesize": 9,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica"],
    },
    "ijrobp_double": {
        "figure.figsize": (7.0, 5.0),  # Double column
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica"],
    },
    "red_journal": {
        "figure.figsize": (3.3, 3.3),
        "font.size": 8,
        "axes.titlesize": 9,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica"],
    },
    "default": {
        "figure.figsize": (6, 4),
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
    },
}


def set_style(
    style: Literal["ijrobp", "ijrobp_double", "red_journal", "default"] = "default",
    custom_params: dict[str, Any] | None = None,
) -> None:
    """
    Set matplotlib style for publication figures.

    Parameters
    ----------
    style : str, default 'default'
        Preset style name. Options: 'ijrobp', 'ijrobp_double', 'red_journal', 'default'.
    custom_params : dict, optional
        Additional matplotlib rcParams to override.
    """
    # Reset to defaults first
    plt.rcdefaults()

    # Apply seaborn white style as base
    sns.set_style("white")

    # Get preset params
    params = JOURNAL_STYLES.get(style, JOURNAL_STYLES["default"]).copy()

    # Add common publication settings
    params.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.8,
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "legend.frameon": False,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.1,
        }
    )

    # Apply custom overrides
    if custom_params:
        params.update(custom_params)

    plt.rcParams.update(params)


def save_figure(
    fig: plt.Figure | None = None,
    filepath: str | Path | None = None,
    formats: list[str] | None = None,
    dpi: int = 300,
    transparent: bool = False,
    bbox_inches: str = "tight",
    **kwargs: Any,
) -> None:
    """
    Save figure in publication-quality format(s).

    Parameters
    ----------
    fig : matplotlib.figure.Figure, optional
        Figure to save. If None, uses current figure.
    filepath : str or Path, optional
        Base output path (extension will be added/replaced).
    formats : list of str, optional
        Output formats. Default: ['png', 'pdf'].
    dpi : int, default 300
        Resolution for raster formats.
    transparent : bool, default False
        Transparent background.
    bbox_inches : str, default 'tight'
        Bounding box setting.
    **kwargs
        Additional arguments passed to fig.savefig.
    """
    if fig is None:
        fig = plt.gcf()

    if filepath is None:
        filepath = "figure"

    filepath = Path(filepath)
    formats = formats or ["png", "pdf"]

    for fmt in formats:
        output_path = filepath.with_suffix(f".{fmt}")
        fig.savefig(
            output_path,
            format=fmt,
            dpi=dpi,
            transparent=transparent,
            bbox_inches=bbox_inches,
            **kwargs,
        )


def create_figure(
    nrows: int = 1,
    ncols: int = 1,
    figsize: tuple[float, float] | None = None,
    sharex: bool = False,
    sharey: bool = False,
    **kwargs: Any,
) -> tuple[plt.Figure, np.ndarray | plt.Axes]:
    """
    Create a figure with subplots.

    Parameters
    ----------
    nrows : int, default 1
        Number of rows.
    ncols : int, default 1
        Number of columns.
    figsize : tuple, optional
        Figure size (width, height) in inches.
    sharex : bool, default False
        Share x-axis among subplots.
    sharey : bool, default False
        Share y-axis among subplots.
    **kwargs
        Additional arguments passed to plt.subplots.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure object.
    axes : matplotlib.axes.Axes or ndarray of Axes
        Axes object(s).
    """
    fig, axes = plt.subplots(
        nrows=nrows,
        ncols=ncols,
        figsize=figsize,
        sharex=sharex,
        sharey=sharey,
        **kwargs,
    )
    return fig, axes


def multi_panel(
    plots: list[tuple[Any, dict[str, Any]]],
    nrows: int | None = None,
    ncols: int | None = None,
    figsize: tuple[float, float] | None = None,
    labels: list[str] | None = None,
    label_loc: tuple[float, float] = (-0.1, 1.05),
) -> tuple[plt.Figure, np.ndarray]:
    """
    Create a multi-panel figure from plot functions.

    Parameters
    ----------
    plots : list of (callable, dict)
        List of (plot_function, kwargs) tuples.
    nrows : int, optional
        Number of rows. Auto-calculated if not provided.
    ncols : int, optional
        Number of columns. Auto-calculated if not provided.
    figsize : tuple, optional
        Figure size.
    labels : list of str, optional
        Panel labels (e.g., ['A', 'B', 'C']).
    label_loc : tuple, default (-0.1, 1.05)
        Location of panel labels in axes coordinates.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure object.
    axes : ndarray of Axes
        Array of axes objects.
    """
    n_plots = len(plots)

    # Auto-calculate grid dimensions
    if nrows is None and ncols is None:
        ncols = min(3, n_plots)
        nrows = int(np.ceil(n_plots / ncols))
    elif nrows is None:
        nrows = int(np.ceil(n_plots / ncols))
    elif ncols is None:
        ncols = int(np.ceil(n_plots / nrows))

    # Default figsize
    if figsize is None:
        figsize = (3.5 * ncols, 3.0 * nrows)

    fig, axes = plt.subplots(nrows, ncols, figsize=figsize)
    axes = np.atleast_1d(axes).flatten()

    # Default labels
    if labels is None:
        labels = [chr(65 + i) for i in range(n_plots)]  # A, B, C, ...

    # Create each panel
    for i, (plot_func, plot_kwargs) in enumerate(plots):
        ax = axes[i]
        plot_kwargs["ax"] = ax
        plot_func(**plot_kwargs)

        # Add panel label
        if i < len(labels):
            ax.text(
                label_loc[0],
                label_loc[1],
                labels[i],
                transform=ax.transAxes,
                fontsize=12,
                fontweight="bold",
                va="top",
            )

    # Hide unused axes
    for i in range(n_plots, len(axes)):
        axes[i].set_visible(False)

    plt.tight_layout()
    return fig, axes


def add_significance_bar(
    ax: plt.Axes,
    x1: float,
    x2: float,
    y: float,
    p_value: float,
    height: float = 0.02,
    **kwargs: Any,
) -> None:
    """
    Add a significance bar between two points.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axes to draw on.
    x1 : float
        Left x position.
    x2 : float
        Right x position.
    y : float
        Y position (top of bar).
    p_value : float
        P-value to display.
    height : float, default 0.02
        Height of the bar ends (in data coordinates).
    **kwargs
        Additional arguments for plot styling.
    """
    # Get default styling
    color = kwargs.pop("color", "black")
    linewidth = kwargs.pop("linewidth", 1)

    # Draw bracket
    ax.plot([x1, x1, x2, x2], [y - height, y, y, y - height], color=color, linewidth=linewidth, **kwargs)

    # Format p-value text
    if p_value < 0.001:
        text = "***"
    elif p_value < 0.01:
        text = "**"
    elif p_value < 0.05:
        text = "*"
    else:
        text = "ns"

    ax.text((x1 + x2) / 2, y, text, ha="center", va="bottom", fontsize=9)


def add_sample_size(
    ax: plt.Axes,
    n: int | list[int],
    x: float | list[float] | None = None,
    y_offset: float = -0.1,
    **kwargs: Any,
) -> None:
    """
    Add sample size annotation below plot.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axes to annotate.
    n : int or list of int
        Sample size(s).
    x : float or list of float, optional
        X position(s). If None, uses current tick positions.
    y_offset : float, default -0.1
        Y offset from axis bottom (in axes coordinates).
    **kwargs
        Additional arguments for text styling.
    """
    if x is None:
        x = ax.get_xticks()

    if isinstance(n, int):
        n = [n]
    if isinstance(x, (int, float)):
        x = [x]

    for xi, ni in zip(x, n):
        ax.text(
            xi,
            y_offset,
            f"n={ni}",
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="top",
            fontsize=8,
            **kwargs,
        )


def despine(ax: plt.Axes | None = None, **kwargs: Any) -> None:
    """
    Remove spines from axes.

    Parameters
    ----------
    ax : matplotlib.axes.Axes, optional
        Axes to despine. If None, uses current axes.
    **kwargs
        Arguments passed to sns.despine.
    """
    sns.despine(ax=ax, **kwargs)


def color_palette(
    name: str = "colorblind",
    n_colors: int | None = None,
) -> list[tuple[float, ...]]:
    """
    Get a color palette suitable for publication.

    Parameters
    ----------
    name : str, default 'colorblind'
        Palette name. Options: 'colorblind', 'grayscale', 'paired', 'Set2'.
    n_colors : int, optional
        Number of colors needed.

    Returns
    -------
    list
        List of RGB tuples.
    """
    if name == "grayscale":
        # Generate grayscale palette
        n = n_colors or 5
        return [(i / (n - 1),) * 3 for i in range(n)]

    return sns.color_palette(name, n_colors=n_colors)


def annotate_correlation(
    ax: plt.Axes,
    r: float,
    p: float,
    loc: str = "upper left",
    **kwargs: Any,
) -> None:
    """
    Add correlation annotation to scatter plot.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axes to annotate.
    r : float
        Correlation coefficient.
    p : float
        P-value.
    loc : str, default 'upper left'
        Location of annotation.
    **kwargs
        Additional text properties.
    """
    # Format p-value
    if p < 0.001:
        p_text = "p < 0.001"
    else:
        p_text = f"p = {p:.3f}"

    text = f"r = {r:.3f}\n{p_text}"

    # Position mapping
    loc_map = {
        "upper left": (0.05, 0.95),
        "upper right": (0.95, 0.95),
        "lower left": (0.05, 0.05),
        "lower right": (0.95, 0.05),
    }

    x, y = loc_map.get(loc, (0.05, 0.95))
    ha = "left" if "left" in loc else "right"
    va = "top" if "upper" in loc else "bottom"

    ax.text(
        x,
        y,
        text,
        transform=ax.transAxes,
        ha=ha,
        va=va,
        fontsize=9,
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
        **kwargs,
    )


def format_axis(
    ax: plt.Axes,
    xlabel: str | None = None,
    ylabel: str | None = None,
    title: str | None = None,
    xlim: tuple[float, float] | None = None,
    ylim: tuple[float, float] | None = None,
    legend: bool = True,
    legend_loc: str = "best",
    grid: bool = False,
) -> None:
    """
    Apply common formatting to an axis.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axes to format.
    xlabel : str, optional
        X-axis label.
    ylabel : str, optional
        Y-axis label.
    title : str, optional
        Plot title.
    xlim : tuple, optional
        X-axis limits.
    ylim : tuple, optional
        Y-axis limits.
    legend : bool, default True
        Show legend if present.
    legend_loc : str, default 'best'
        Legend location.
    grid : bool, default False
        Show grid.
    """
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title)
    if xlim:
        ax.set_xlim(xlim)
    if ylim:
        ax.set_ylim(ylim)
    if legend and ax.get_legend_handles_labels()[0]:
        ax.legend(loc=legend_loc)
    if grid:
        ax.grid(True, alpha=0.3)


def close_all() -> None:
    """Close all open figures."""
    plt.close("all")
