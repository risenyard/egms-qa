"""Compute S3 representation-monitoring consistency tasks.

S31 compares how rare a tile looks in encoder representation space against how
rare it looks under the A/B/C/D monitoring scalar system. Both sides are mapped
to the same train-percentile p0-p99 scale before subtraction.

S32 is the train z-score five-class relation derived from S31.
S33 is the monitoring-side most distinctive dimension.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from egms_qa.qa_construction.reference import load_reference
from egms_qa.paths import OUTPUTS_DIR, TASKS_DIR
from egms_qa.qa_construction.tables import align_family_to_base, read_family

SOURCES = [
    ("s2", ["S21_representation_isolation"]),
    ("a4", ["A41_median_mp_rmse_mm"]),
    ("b3", ["B33_90th_percentile_of_absolute_mp_velocity_mm_yr"]),
    ("b4", ["B41_90th_percentile_of_absolute_mp_acceleration_mm_yr2"]),
    ("b5", ["B51_90th_percentile_of_mp_seasonal_amplitude_mm"]),
    ("c1", ["C11_fraction_of_moving_mps"]),
    ("c2", ["C21_concentration_of_motion_across_cells"]),
    ("c3", ["C31_differential_velocity_between_adjacent_cells_mm_yr"]),
    ("c4", ["C41_fraction_of_high_velocity_cells"]),
    ("d1", ["D12_quadratic_trend_strength", "D13_breakpoint_strength"]),
    ("d2", ["D22_seasonal_phase_agreement"]),
    ("d3", ["D31_median_acceleration_along_motion_direction_mm_yr2"]),
]

AXES = {
    "quality": ["A41_median_mp_rmse_mm"],
    "motion": ["B33_90th_percentile_of_absolute_mp_velocity_mm_yr", "B41_90th_percentile_of_absolute_mp_acceleration_mm_yr2", "B51_90th_percentile_of_mp_seasonal_amplitude_mm"],
    "spatial": [
        "C11_fraction_of_moving_mps",
        "C21_concentration_of_motion_across_cells",
        "C31_differential_velocity_between_adjacent_cells_mm_yr",
        "C41_fraction_of_high_velocity_cells",
    ],
    "temporal": [
        "D12_quadratic_trend_strength",
        "D13_breakpoint_strength",
        "D22_seasonal_phase_agreement",
        "D31_median_acceleration_along_motion_direction_mm_yr2",
    ],
}

S31_COL = "S31_gap_between_representation_and_monitoring_rarity"
S32_COL = "S32_rarity_gap_class"
S33_COL = "S33_most_unusual_monitoring_group"

S32_CLASS_ORDER = [
    "strong_monitoring_excess",
    "moderate_monitoring_excess",
    "aligned",
    "moderate_encoder_excess",
    "strong_encoder_excess",
]

S33_CLASS_ORDER = ["quality", "motion", "spatial", "temporal"]


def merge_sources(tasks_root: Path, d1_table: Path | None = None, reference_tables=None) -> pd.DataFrame:
    base = None
    for family, cols in SOURCES:
        source = reference_tables[family] if reference_tables is not None else (
            pd.read_csv(d1_table)
            if family == "d1" and d1_table is not None
            else read_family(tasks_root, family, expected_rows=None)
        )
        df = source[["tile_id", "split", *cols]]
        if base is None:
            base = df
        else:
            index = pd.MultiIndex.from_frame(base[["tile_id", "split"]])
            aligned = align_family_to_base(df, index, family)
            base = pd.concat([base, aligned[cols]], axis=1)
    if base is None:
        raise RuntimeError("No source tables configured.")
    if np.isinf(base.drop(columns=["tile_id", "split"]).to_numpy(dtype=float)).any():
        raise ValueError("S3 input scores must not contain infinity")
    return base


def empirical_percentile(values: np.ndarray, train_values: np.ndarray) -> np.ndarray:
    train_values = np.sort(train_values[np.isfinite(train_values)])
    out = np.full(len(values), np.nan, dtype=np.float64)
    finite = np.isfinite(values)
    if len(train_values) == 0:
        return out
    left = np.searchsorted(train_values, values[finite], side="left")
    right = np.searchsorted(train_values, values[finite], side="right")
    out[finite] = ((left + right) / 2.0 + 0.5) / len(train_values)
    return np.clip(out, 0.0, 1.0)


def train_percentile_p99(values: np.ndarray, train_mask: np.ndarray) -> np.ndarray:
    return 99.0 * empirical_percentile(values, values[train_mask])


def _rank_axes(df: pd.DataFrame, reference: pd.DataFrame) -> pd.DataFrame:
    train = reference["split"].eq("train")
    work = df.copy()
    s21 = work["S21_representation_isolation"].to_numpy(dtype=float)
    work["embedding_rarity_p"] = 99.0 * empirical_percentile(
        s21, reference.loc[train, "S21_representation_isolation"].to_numpy(dtype=float))
    axis_cols = []
    for axis_name, cols in AXES.items():
        p_cols = []
        for col in cols:
            p_col = f"{col}__p"
            work[p_col] = 99.0 * empirical_percentile(
                work[col].to_numpy(dtype=float), reference.loc[train, col].to_numpy(dtype=float))
            p_cols.append(p_col)
        axis_col = f"{axis_name}_axis_max_p"
        work[axis_col] = np.nanmax(work[p_cols].to_numpy(dtype=float), axis=1)
        axis_cols.append(axis_col)
    work["monitoring_axis_mean_raw_p"] = np.nanmean(work[axis_cols].to_numpy(dtype=float), axis=1)
    return work


def compute_s31(df: pd.DataFrame, reference: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    fit = df if reference is None else reference
    work = _rank_axes(df, fit)
    fit_work = work if reference is None else _rank_axes(fit, fit)
    train = fit_work["split"].eq("train")
    ref_raw = fit_work.loc[train, "monitoring_axis_mean_raw_p"].to_numpy(dtype=float)
    work["monitoring_rarity_p"] = 99.0 * empirical_percentile(
        work["monitoring_axis_mean_raw_p"].to_numpy(dtype=float), ref_raw)
    work[S31_COL] = work["embedding_rarity_p"] - work["monitoring_rarity_p"]
    reference_gap = (fit_work.loc[train, "embedding_rarity_p"].to_numpy(dtype=float)
                     - 99.0 * empirical_percentile(ref_raw, ref_raw))
    final = work[["tile_id", "split", S31_COL]].copy()
    final, thresholds = add_s32(final, reference_gap)
    diagnostics = work[["tile_id", "split", "embedding_rarity_p", "monitoring_rarity_p",
                        "quality_axis_max_p", "motion_axis_max_p", "spatial_axis_max_p",
                        "temporal_axis_max_p", S31_COL]].copy()
    diagnostics.attrs["s32_thresholds"] = thresholds
    return add_s33(final, diagnostics), diagnostics


def add_s32(final: pd.DataFrame, reference_gap=None) -> tuple[pd.DataFrame, dict[str, float]]:
    train_gap = final.loc[final["split"].astype(str) == "train", S31_COL].to_numpy(dtype=np.float64) if reference_gap is None else np.asarray(reference_gap)
    train_mean = float(np.mean(train_gap))
    train_std = float(np.std(train_gap, ddof=1))
    thresholds = {
        "train_mean": train_mean,
        "train_std": train_std,
        "z_neg_1p96": train_mean - 1.96 * train_std,
        "z_neg_1": train_mean - train_std,
        "z_pos_1": train_mean + train_std,
        "z_pos_1p96": train_mean + 1.96 * train_std,
    }

    gap = final[S31_COL].to_numpy(dtype=np.float64)
    relation = np.full(len(final), "aligned", dtype=object)
    relation[(gap <= thresholds["z_neg_1"]) & (gap > thresholds["z_neg_1p96"])] = "moderate_monitoring_excess"
    relation[gap <= thresholds["z_neg_1p96"]] = "strong_monitoring_excess"
    relation[(gap >= thresholds["z_pos_1"]) & (gap < thresholds["z_pos_1p96"])] = "moderate_encoder_excess"
    relation[gap >= thresholds["z_pos_1p96"]] = "strong_encoder_excess"

    final = final.copy()
    final[S32_COL] = relation
    return final, thresholds


def add_s33(final: pd.DataFrame, diagnostics: pd.DataFrame) -> pd.DataFrame:
    axis_cols = [f"{axis}_axis_max_p" for axis in S33_CLASS_ORDER]
    axis_scores = diagnostics[axis_cols].to_numpy(dtype=np.float64)
    top_idx = np.nanargmax(axis_scores, axis=1)
    labels = np.asarray(S33_CLASS_ORDER, dtype=object)[top_idx]

    final = final.copy()
    final[S33_COL] = labels
    return final


def quantiles(values: pd.Series) -> dict[str, float]:
    finite = values.dropna().to_numpy(dtype=np.float64)
    qs = [0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99]
    return {f"p{int(q * 100):02d}": float(np.quantile(finite, q)) for q in qs}


def summarize(final: pd.DataFrame, diagnostics: pd.DataFrame) -> dict[str, object]:
    gap = final[S31_COL]
    embedding = diagnostics["embedding_rarity_p"]
    monitoring = diagnostics["monitoring_rarity_p"]
    s32_class_counts = final[S32_COL].value_counts().reindex(S32_CLASS_ORDER, fill_value=0)
    s32_split_class_counts = (
        final.groupby("split")[S32_COL]
        .value_counts()
        .unstack(fill_value=0)
        .reindex(columns=S32_CLASS_ORDER, fill_value=0)
    )
    s33_class_counts = final[S33_COL].value_counts().reindex(S33_CLASS_ORDER, fill_value=0)
    s33_split_class_counts = (
        final.groupby("split")[S33_COL]
        .value_counts()
        .unstack(fill_value=0)
        .reindex(columns=S33_CLASS_ORDER, fill_value=0)
    )
    summary = {
        "tasks": ["S31", "S32", "S33"],
        "output_columns": [S31_COL, S32_COL, S33_COL],
        "n_tiles": int(len(final)),
        "n_missing": final[[S31_COL, S32_COL, S33_COL]].isna().sum().astype(int).to_dict(),
        "scale": "train percentile p0-p99",
        "s31_formula": "embedding_rarity_p - monitoring_rarity_p",
        "monitoring_axes": AXES,
        "embedding_rarity_p": quantiles(embedding),
        "monitoring_rarity_p": quantiles(monitoring),
        "s31_gap_p": quantiles(gap),
        "s32_thresholds_train_zscore_s31_gap_p": diagnostics.attrs["s32_thresholds"],
        "s32_class_counts": s32_class_counts.astype(int).to_dict(),
        "s32_class_fractions": (s32_class_counts / len(final)).astype(float).to_dict(),
        "s32_class_counts_by_split": {
            str(idx): row.astype(int).to_dict() for idx, row in s32_split_class_counts.iterrows()
        },
        "s33_formula": "argmax(quality_axis_max_p, motion_axis_max_p, spatial_axis_max_p, temporal_axis_max_p)",
        "s33_class_counts": s33_class_counts.astype(int).to_dict(),
        "s33_class_fractions": (s33_class_counts / len(final)).astype(float).to_dict(),
        "s33_class_counts_by_split": {
            str(idx): row.astype(int).to_dict() for idx, row in s33_split_class_counts.iterrows()
        },
        "mean": float(gap.mean()),
        "std": float(gap.std(ddof=1)),
        "skew": float(((gap - gap.mean()) ** 3).mean() / (gap.std(ddof=0) ** 3)),
        "excess_kurtosis": float(((gap - gap.mean()) ** 4).mean() / (gap.std(ddof=0) ** 4) - 3.0),
        "diagnostic_counts_not_labels": {
            "embedding_more_rare_by_gt_20p": int((gap > 20.0).sum()),
            "near_aligned_abs_gap_le_20p": int((gap.abs() <= 20.0).sum()),
            "monitoring_more_rare_by_gt_20p": int((gap < -20.0).sum()),
        },
        "correlation_embedding_vs_monitoring": {
            "pearson": float(diagnostics[["embedding_rarity_p", "monitoring_rarity_p"]].corr(method="pearson").iloc[0, 1]),
            "spearman": float(diagnostics[["embedding_rarity_p", "monitoring_rarity_p"]].corr(method="spearman").iloc[0, 1]),
        },
    }
    return summary


def plot_distribution(final: pd.DataFrame, diagnostics: pd.DataFrame, out_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    gap = final[S31_COL].dropna()
    thresholds = diagnostics.attrs["s32_thresholds"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))

    axes[0].hist(gap, bins=80, color="#4c78a8", alpha=0.85)
    axes[0].axvline(0, color="black", linewidth=1)
    for key in ["z_neg_1p96", "z_neg_1", "z_pos_1", "z_pos_1p96"]:
        axes[0].axvline(thresholds[key], color="#e45756", linestyle="--", linewidth=1)
    axes[0].set_title("S31 representation-monitoring rarity gap")
    axes[0].set_xlabel("encoder p - monitoring p")
    axes[0].set_ylabel("tile count")

    axes[1].scatter(
        diagnostics["monitoring_rarity_p"],
        diagnostics["embedding_rarity_p"],
        s=6,
        alpha=0.25,
        color="#4c78a8",
    )
    axes[1].plot([0, 99], [0, 99], color="black", linewidth=1)
    axes[1].set_title("Encoder rarity vs monitoring-system rarity")
    axes[1].set_xlabel("A/B/C/D monitoring rarity p")
    axes[1].set_ylabel("encoder representation rarity p")

    s33_counts = final[S33_COL].value_counts().reindex(S33_CLASS_ORDER, fill_value=0)
    axes[2].bar(s33_counts.index, s33_counts.values, color="#f58518")
    axes[2].set_title("S33 monitoring distinctive dimension")
    axes[2].set_xlabel("dimension")
    axes[2].set_ylabel("tile count")
    axes[2].tick_params(axis="x", rotation=25)

    fig.tight_layout()
    fig.savefig(out_dir / "s3_distribution.png", dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks-root", type=Path, default=TASKS_DIR)
    parser.add_argument("--d1-table", type=Path, help="Defaults to <tasks-root>/d1/d1_final_table.csv")
    parser.add_argument("--out-dir", type=Path, default=OUTPUTS_DIR / "tasks-rebuilt/s3")
    parser.add_argument("--plot", action="store_true", help="Also write a distribution plot (requires tasks extra)")
    parser.add_argument("--reference-state", type=Path)
    args = parser.parse_args()
    reference = None if args.reference_state is None else merge_sources(args.tasks_root, reference_tables=load_reference(args.reference_state)["tables"])
    final, diagnostics = compute_s31(merge_sources(args.tasks_root, args.d1_table), reference)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    final.to_csv(args.out_dir / "s3_final_table.csv", index=False)
    summary = summarize(final, diagnostics)
    (args.out_dir / "s3_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.plot:
        plot_distribution(final, diagnostics, args.out_dir)
    print(f"wrote {len(final)} S3 rows to {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
