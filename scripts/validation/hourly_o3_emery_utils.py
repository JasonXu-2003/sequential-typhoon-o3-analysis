from __future__ import annotations

import math

import numpy as np
from scipy import stats

DEFAULT_HOURLY_O3_CUTOFF_UGM3 = 80.0
EMERY_BENCHMARK_SOURCE = "Emery et al. (2017)"
EMERY_HOURLY_O3_METHOD = (
    "Hourly O3 NMB/NME use an 80 ug m-3 cutoff (~40 ppb) following Emery et al. (2017); "
    "R is calculated from all valid hourly pairs and reported with a Fisher-z 95% confidence interval."
)

EMERY_HOURLY_O3_COLUMNS = [
    "variable",
    "R",
    "R2",
    "IOA",
    "Bias",
    "RMSE",
    "NMB",
    "NME",
    "Hourly_O3_Method",
    "Benchmark_Source",
    "N_All",
    "N_For_NMB_NME",
    "NMB_NME_Cutoff_ugm3",
    "R_p_value",
    "R_CI_lower",
    "R_CI_upper",
    "Benchmark_NMB_Goal",
    "Benchmark_NMB_Criteria",
    "Benchmark_NME_Goal",
    "Benchmark_NME_Criteria",
    "Benchmark_R_Goal",
    "Benchmark_R_Criteria",
    "Meets_Emery_Goal",
    "Meets_Emery_Criteria",
]


def is_emery_hourly_o3_context(tag: str, target_var: str) -> bool:
    normalized_tag = str(tag).replace("_", "").lower()
    return str(target_var).lower() == "o3" and normalized_tag in {"hourly", "rawhourly"}


def _compute_pearson_with_ci(model: np.ndarray, observed: np.ndarray) -> tuple[float, float, float, float]:
    if model.size < 2:
        return np.nan, np.nan, np.nan, np.nan
    if float(np.nanstd(model)) <= 1.0e-12 or float(np.nanstd(observed)) <= 1.0e-12:
        return np.nan, np.nan, np.nan, np.nan

    r_value, p_value = stats.pearsonr(model, observed)
    if not np.isfinite(r_value) or model.size <= 3:
        return float(r_value), float(p_value), np.nan, np.nan

    clipped_r = float(np.clip(r_value, -0.999999, 0.999999))
    z_value = np.arctanh(clipped_r)
    z_se = 1.0 / math.sqrt(model.size - 3)
    z_crit = stats.norm.ppf(0.975)
    ci_lower = np.tanh(z_value - z_crit * z_se)
    ci_upper = np.tanh(z_value + z_crit * z_se)
    return float(r_value), float(p_value), float(ci_lower), float(ci_upper)


def calc_hourly_o3_emery_metrics(
    mod,
    obs,
    *,
    cutoff_ugm3: float = DEFAULT_HOURLY_O3_CUTOFF_UGM3,
) -> dict[str, float | str | bool]:
    model = np.asarray(mod, dtype=float).reshape(-1)
    observed = np.asarray(obs, dtype=float).reshape(-1)
    mask = np.isfinite(model) & np.isfinite(observed)
    model = model[mask]
    observed = observed[mask]

    metrics: dict[str, float | str | bool] = {
        "Bias": np.nan,
        "RMSE": np.nan,
        "NMB": np.nan,
        "NME": np.nan,
        "IOA": np.nan,
        "R": np.nan,
        "R2": np.nan,
        "Hourly_O3_Method": EMERY_HOURLY_O3_METHOD,
        "Benchmark_Source": EMERY_BENCHMARK_SOURCE,
        "N_All": int(model.size),
        "N_For_NMB_NME": 0,
        "NMB_NME_Cutoff_ugm3": float(cutoff_ugm3),
        "R_p_value": np.nan,
        "R_CI_lower": np.nan,
        "R_CI_upper": np.nan,
        "Benchmark_NMB_Goal": 5.0,
        "Benchmark_NMB_Criteria": 15.0,
        "Benchmark_NME_Goal": 15.0,
        "Benchmark_NME_Criteria": 25.0,
        "Benchmark_R_Goal": 0.75,
        "Benchmark_R_Criteria": 0.50,
        "Meets_Emery_Goal": False,
        "Meets_Emery_Criteria": False,
    }

    if model.size < 2:
        return metrics

    diff = model - observed
    mean_obs = float(np.mean(observed))
    metrics["Bias"] = float(np.mean(diff))
    metrics["RMSE"] = float(np.sqrt(np.mean(diff ** 2)))

    numerator = np.sum(diff ** 2)
    denominator = np.sum((np.abs(model - mean_obs) + np.abs(observed - mean_obs)) ** 2)
    if denominator > 1.0e-12:
        metrics["IOA"] = float(1.0 - numerator / denominator)

    r_value, p_value, ci_lower, ci_upper = _compute_pearson_with_ci(model, observed)
    metrics["R"] = r_value
    metrics["R2"] = r_value ** 2 if np.isfinite(r_value) else np.nan
    metrics["R_p_value"] = p_value
    metrics["R_CI_lower"] = ci_lower
    metrics["R_CI_upper"] = ci_upper

    cutoff_mask = observed >= float(cutoff_ugm3)
    nm_model = model[cutoff_mask]
    nm_observed = observed[cutoff_mask]
    metrics["N_For_NMB_NME"] = int(nm_model.size)
    if nm_model.size > 0:
        obs_total = float(np.sum(nm_observed))
        if abs(obs_total) > 1.0e-12:
            nm_diff = nm_model - nm_observed
            metrics["NMB"] = float(np.sum(nm_diff) / obs_total * 100.0)
            metrics["NME"] = float(np.sum(np.abs(nm_diff)) / obs_total * 100.0)

    if all(np.isfinite(metrics[key]) for key in ["NMB", "NME", "R"]):
        metrics["Meets_Emery_Goal"] = bool(
            abs(metrics["NMB"]) <= metrics["Benchmark_NMB_Goal"]
            and metrics["NME"] <= metrics["Benchmark_NME_Goal"]
            and metrics["R"] >= metrics["Benchmark_R_Goal"]
        )
        metrics["Meets_Emery_Criteria"] = bool(
            abs(metrics["NMB"]) <= metrics["Benchmark_NMB_Criteria"]
            and metrics["NME"] <= metrics["Benchmark_NME_Criteria"]
            and metrics["R"] >= metrics["Benchmark_R_Criteria"]
        )

    return metrics


def format_hourly_o3_stats_text(metrics: dict[str, float | str | bool]) -> str:
    if not np.isfinite(metrics.get("R", np.nan)):
        return "R = NA"

    lines = [f"R = {metrics['R']:.2f}"]
    if np.isfinite(metrics.get("R_CI_lower", np.nan)) and np.isfinite(metrics.get("R_CI_upper", np.nan)):
        lines.append(f"95% CI = [{metrics['R_CI_lower']:.2f}, {metrics['R_CI_upper']:.2f}]")
    if np.isfinite(metrics.get("NMB", np.nan)) and np.isfinite(metrics.get("NME", np.nan)):
        lines.append(f"NMB = {metrics['NMB']:.1f}%, NME = {metrics['NME']:.1f}%")
    if metrics.get("N_All", 0):
        lines.append(
            "N(all/cutoff) = "
            f"{int(metrics.get('N_All', 0))}/{int(metrics.get('N_For_NMB_NME', 0))}"
        )
    return "\n".join(lines)
