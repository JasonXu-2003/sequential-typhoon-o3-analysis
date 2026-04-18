from __future__ import annotations

from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from plotting import MANUSCRIPT_FONT_SIZE

MODEL_COLOR = "red"
REFERENCE_COLOR = "black"
MODEL_BAND_ALPHA = 0.16
SCATTER_COLOR = "tab:blue"
TITLE_PAD = 12
VALIDATION_AXIS_START = pd.Timestamp("2025-09-18 06:00:00")
VALIDATION_AXIS_END = pd.Timestamp("2025-09-27 18:00:00")
VALIDATION_TICK_START = pd.Timestamp("2025-09-19 00:00:00")
SCATTER_COLORS = {
    "Hourly": "#2C7FB8",
    "Rolling8h": "#7B3294",
    "MDA8": "#1A9850",
}


def _to_datetime_index(times) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(pd.to_datetime(np.asarray(times)))


def set_validation_date_axis(
    ax: plt.Axes,
    times,
    *,
    xlabel: str = "Time (UTC)",
    date_format: str = "%m-%d",
    axis_start: pd.Timestamp = VALIDATION_AXIS_START,
    axis_end: pd.Timestamp = VALIDATION_AXIS_END,
) -> None:
    dt_index = _to_datetime_index(times)
    if dt_index.empty:
        return

    start = axis_start
    end = axis_end
    ax.set_xlim(start, end)
    ax.margins(x=0)

    tick_start = VALIDATION_TICK_START
    tick_end = axis_end.normalize()
    ticks = pd.date_range(tick_start, tick_end, freq="1D")

    ax.set_xticks(ticks)
    ax.xaxis.set_major_formatter(mdates.DateFormatter(date_format))
    ax.set_xlabel(xlabel, fontsize=MANUSCRIPT_FONT_SIZE)
    ax.tick_params(axis="x", rotation=0, labelsize=MANUSCRIPT_FONT_SIZE)
    ax.tick_params(axis="y", labelsize=MANUSCRIPT_FONT_SIZE)


def finalize_validation_layout(
    fig: plt.Figure,
    *,
    kind: str,
) -> None:
    if kind == "timeseries":
        fig.subplots_adjust(left=0.13, right=0.985, bottom=0.18, top=0.86)
    elif kind == "scatter":
        fig.subplots_adjust(left=0.17, right=0.97, bottom=0.14, top=0.90)


def plot_validation_timeseries(
    ax: plt.Axes,
    times,
    model_values,
    reference_values,
    *,
    model_label: str,
    reference_label: str,
    ylabel: str,
    title: str,
    xlabel: str = "Time (UTC)",
    model_times=None,
    reference_times=None,
    model_lower=None,
    model_upper=None,
    ylim=None,
) -> None:
    model_times = times if model_times is None else model_times
    reference_times = times if reference_times is None else reference_times

    if model_lower is not None and model_upper is not None:
        model_lower = np.asarray(model_lower, dtype=float)
        model_upper = np.asarray(model_upper, dtype=float)
        valid_band = np.isfinite(model_lower) & np.isfinite(model_upper)
        if np.any(valid_band):
            ax.fill_between(
                model_times,
                model_lower,
                model_upper,
                color=MODEL_COLOR,
                alpha=MODEL_BAND_ALPHA,
                linewidth=0,
                zorder=1,
            )

    ax.plot(
        model_times,
        model_values,
        color=MODEL_COLOR,
        linewidth=1.8,
        linestyle="-",
        drawstyle="default",
        label=model_label,
        zorder=3,
    )
    ax.plot(
        reference_times,
        reference_values,
        color=REFERENCE_COLOR,
        linewidth=1.8,
        linestyle="-",
        drawstyle="default",
        label=reference_label,
        zorder=2,
    )
    ax.set_ylabel(ylabel, fontsize=MANUSCRIPT_FONT_SIZE)
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.set_title(title, fontsize=MANUSCRIPT_FONT_SIZE, fontweight="bold", pad=TITLE_PAD)
    ax.legend(frameon=False, fontsize=MANUSCRIPT_FONT_SIZE)
    ax.grid(True, linestyle="--", alpha=0.25)
    axis_times = _to_datetime_index(model_times).append(_to_datetime_index(reference_times))
    set_validation_date_axis(ax, axis_times, xlabel=xlabel)


def plot_validation_scatter(
    ax: plt.Axes,
    observed,
    modeled,
    *,
    xlabel: str,
    ylabel: str,
    title: str,
    point_color: str = SCATTER_COLOR,
    point_size: float = 10,
    point_alpha: float = 0.15,
    stats_text: str | None = None,
) -> None:
    observed = np.asarray(observed, dtype=float)
    modeled = np.asarray(modeled, dtype=float)
    mask = np.isfinite(observed) & np.isfinite(modeled)
    observed = observed[mask]
    modeled = modeled[mask]

    upper = max(np.max(observed, initial=0.0), np.max(modeled, initial=0.0))
    upper = max(upper * 1.03, 1.0)

    ax.scatter(observed, modeled, s=point_size, alpha=point_alpha, color=point_color, edgecolors="none")
    ax.plot([0.0, upper], [0.0, upper], color="0.35", linewidth=1.2, linestyle="--")
    ax.set_xlim(0.0, upper)
    ax.set_ylim(0.0, upper)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(xlabel, fontsize=MANUSCRIPT_FONT_SIZE)
    ax.set_ylabel(ylabel, fontsize=MANUSCRIPT_FONT_SIZE)
    ax.set_title(title, fontsize=MANUSCRIPT_FONT_SIZE, fontweight="bold", pad=TITLE_PAD)
    ax.tick_params(axis="both", labelsize=MANUSCRIPT_FONT_SIZE)
    ax.grid(True, linestyle="--", alpha=0.25)
    if stats_text:
        ax.text(
            0.05,
            0.95,
            stats_text,
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=MANUSCRIPT_FONT_SIZE,
            color="0.2",
        )


def add_right_colorbar(
    fig: plt.Figure,
    ax: plt.Axes,
    mappable,
    *,
    label: str,
    pad: float = 0.015,
    width: float = 0.025,
    fontsize: float = MANUSCRIPT_FONT_SIZE,
):
    fig.canvas.draw()
    pos = ax.get_position()
    cax = fig.add_axes([pos.x1 + pad, pos.y0, width, pos.height])
    cbar = fig.colorbar(mappable, cax=cax, orientation="vertical")
    cbar.set_label(label, fontsize=fontsize)
    cbar.ax.tick_params(labelsize=fontsize)
    return cbar


def grid_timeseries_title(variable_name: str) -> str:
    mapping = {
        "T2C": "Domain-mean 2-m temperature",
        "WS10": "Domain-mean 10-m wind speed",
        "SLP": "Domain-mean sea level pressure",
        "P_RATE": "Domain-mean hourly precipitation rate",
    }
    return mapping.get(variable_name, variable_name)


def grid_timeseries_ylim(variable_name: str):
    mapping = {
        "T2C": (26.0, 30.0),
    }
    return mapping.get(variable_name)


def grid_map_title(metric: str, variable_name: str, reference_label: str = "ERA5") -> str:
    mapping = {
        ("Bias", "T2"): f"Mean bias of 2-m temperature (WRF minus {reference_label})",
        ("RMSE", "T2"): "RMSE of 2-m temperature",
        ("Bias", "WS10"): f"Mean bias of 10-m wind speed (WRF minus {reference_label})",
        ("RMSE", "WS10"): "RMSE of 10-m wind speed",
        ("Bias", "SLP"): f"Mean bias of sea level pressure (WRF minus {reference_label})",
        ("RMSE", "SLP"): "RMSE of sea level pressure",
        ("Bias", "Pr"): f"Mean bias of hourly precipitation rate (WRF minus {reference_label})",
        ("RMSE", "Pr"): "RMSE of hourly precipitation rate",
    }
    return mapping[(metric, variable_name)]


def station_tag_label(tag: str) -> str:
    mapping = {
        "Hourly": "hourly surface O3",
        "Rolling8h": "8-h running mean surface O3",
        "Raw_Hourly": "hourly surface O3",
        "Rolling_8h": "8-h running mean surface O3",
        "MDA8": "daily MDA8 surface O3",
    }
    return mapping.get(tag, tag)


def station_series_title(station_id: str, tag: str) -> str:
    return f"Station {station_id}: {station_tag_label(tag)}"


def regional_series_title(tag: str) -> str:
    return f"Regional-mean {station_tag_label(tag)}"


def scatter_title(tag: str) -> str:
    return f"Station-based evaluation of {station_tag_label(tag)}"


def scatter_color(tag: str) -> str:
    return SCATTER_COLORS.get(tag, SCATTER_COLOR)


def station_timeseries_ylim(tag: str):
    return None


def calc_mda8_series(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    rolling = df.rolling("8h", min_periods=6).mean()
    return rolling.resample("1D").max().dropna(how="all")


def build_rmse_band(model_values, reference_values, *, lower_bound: float | None = None) -> tuple[np.ndarray, np.ndarray, float]:
    model = np.asarray(model_values, dtype=float)
    reference = np.asarray(reference_values, dtype=float)
    mask = np.isfinite(model) & np.isfinite(reference)
    if not np.any(mask):
        lower = np.full_like(model, np.nan, dtype=float)
        upper = np.full_like(model, np.nan, dtype=float)
        return lower, upper, float("nan")

    rmse = float(np.sqrt(np.nanmean((model[mask] - reference[mask]) ** 2)))
    lower = model - rmse
    upper = model + rmse
    if lower_bound is not None:
        lower = np.maximum(lower, lower_bound)
    return lower, upper, rmse
