from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker


MANUSCRIPT_FONT_SIZE = 14


def _format_longitude_with_decimal(value: float, _pos: float | None = None) -> str:
    hemisphere = "E" if value >= 0 else "W"
    return f"{abs(value):.1f}\N{DEGREE SIGN}{hemisphere}"


def apply_manuscript_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": MANUSCRIPT_FONT_SIZE,
            "axes.titlesize": MANUSCRIPT_FONT_SIZE,
            "axes.labelsize": MANUSCRIPT_FONT_SIZE,
            "xtick.labelsize": MANUSCRIPT_FONT_SIZE,
            "ytick.labelsize": MANUSCRIPT_FONT_SIZE,
            "legend.fontsize": MANUSCRIPT_FONT_SIZE,
            "figure.titlesize": MANUSCRIPT_FONT_SIZE,
            "axes.titleweight": "normal",
            "axes.labelweight": "normal",
            "text.color": "black",
            "axes.labelcolor": "black",
            "xtick.color": "black",
            "ytick.color": "black",
            "axes.edgecolor": "black",
            "axes.titlecolor": "black",
            "mathtext.default": "regular",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.bbox": "tight",
        }
    )


def add_outside_map_ticks(
    ax: plt.Axes,
    *,
    show_left: bool = True,
    show_bottom: bool = True,
    fontsize: float = MANUSCRIPT_FONT_SIZE,
    xpadding: float = 5,
    ypadding: float = 5,
):
    import cartopy.crs as ccrs
    from cartopy.mpl.gridliner import LATITUDE_FORMATTER

    gl = ax.gridlines(
        crs=ccrs.PlateCarree(),
        draw_labels=True,
        linewidth=0.0,
        color="none",
        alpha=0.0,
        linestyle="-",
        x_inline=False,
        y_inline=False,
    )
    gl.top_labels = False
    gl.right_labels = False
    gl.left_labels = show_left
    gl.bottom_labels = show_bottom
    gl.rotate_labels = False
    gl.xpadding = xpadding
    gl.ypadding = ypadding
    gl.xformatter = mticker.FuncFormatter(_format_longitude_with_decimal)
    gl.yformatter = LATITUDE_FORMATTER
    gl.xlabel_style = {
        "size": fontsize,
        "color": "black",
        "weight": "normal",
        "style": "normal",
        "rotation": 90,
    }
    gl.ylabel_style = {
        "size": fontsize,
        "color": "black",
        "weight": "normal",
        "style": "normal",
        "rotation": 0,
    }
    return gl


def normalize_figure_text(fig: plt.Figure, *, fontsize: float = MANUSCRIPT_FONT_SIZE) -> None:
    fig.canvas.draw()
    for text in fig.findobj(match=mpl.text.Text):
        text.set_fontfamily("sans-serif")


def save_figure(
    fig: plt.Figure,
    target: str | Path,
    *,
    dpi: int = 300,
    close: bool = True,
    transparent: bool = False,
    tight: bool = True,
) -> tuple[Path, Path]:
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)

    base = target.with_suffix("") if target.suffix else target
    png_path = base.with_suffix(".png")
    pdf_path = base.with_suffix(".pdf")

    normalize_figure_text(fig)
    if tight:
        fig.savefig(png_path, dpi=dpi, transparent=transparent, bbox_inches="tight")
        fig.savefig(pdf_path, dpi=dpi, transparent=transparent, bbox_inches="tight")
    else:
        with mpl.rc_context({"savefig.bbox": None}):
            fig.savefig(png_path, dpi=dpi, transparent=transparent, bbox_inches=None)
            fig.savefig(pdf_path, dpi=dpi, transparent=transparent, bbox_inches=None)

    if close:
        plt.close(fig)

    return png_path, pdf_path
