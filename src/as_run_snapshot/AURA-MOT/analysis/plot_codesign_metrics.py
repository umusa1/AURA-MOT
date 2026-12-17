#!/usr/bin/env python3
"""
plot_codesign_metrics.py

Reads co-design CSVs named like:
  codesign_val_0016_0020_3.0.csv
  codesign_val_0016_0020_5.991.csv
  ...
and produces:
  - codesign_stage1_match_ratio.png
  - codesign_stage2_load_ratio.png
  - codesign_gating_rate.png
Plus optional per-class versions if a class column is present.

Assumed columns in each CSV (case-insensitive match):
  - stage1_matched
  - stage1_leftover_tracks
  - gating_rate  (as a fraction, averaged across rows)

If your column names differ slightly, add them to the ALIASES dict below.
"""

import argparse
import glob
import os
import re
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ---- Adjust these if your CSV column names differ ----
ALIASES = {
    "stage1_matched": {"stage1_matched", "matched_stage1", "first_stage_matched"},
    "stage1_leftover_tracks": {
        "stage1_leftover_tracks",
        "leftover_stage1",
        "first_stage_leftover",
        "stage1_unmatched_tracks",
    },
    "gating_rate": {"gating_rate", "gate_rate"},
    # Potential class column names
    "class": {"class", "cls", "type", "obj_type", "category", "object_class", "Class"},
}


def find_col(df: pd.DataFrame, wanted_key: str) -> str:
    """Find a column in df matching any alias (case-insensitive)."""
    candidates = ALIASES.get(wanted_key, set())
    lower_map = {c.lower(): c for c in df.columns}
    for alias in candidates:
        if alias.lower() in lower_map:
            return lower_map[alias.lower()]
    # If not found, try exact wanted_key
    if wanted_key in df.columns:
        return wanted_key
    raise KeyError(f"Column for '{wanted_key}' not found. Available: {list(df.columns)}")


def parse_threshold_from_name(path: str) -> float:
    """
    Grabs the numeric chunk right before '.csv'.
    Example: ..._0016_0020_7.815.csv -> 7.815
    """
    base = os.path.basename(path)
    m = re.search(r"_([0-9]+(?:\.[0-9]+)?)\.csv$", base)
    if not m:
        # fallback: take last token after underscore, strip .csv
        token = base.split("_")[-1].replace(".csv", "")
        return float(token)
    return float(m.group(1))


def aggregate_overall(df: pd.DataFrame) -> Dict[str, float]:
    col_m = find_col(df, "stage1_matched")
    col_l = find_col(df, "stage1_leftover_tracks")
    total_matched = df[col_m].astype(float).sum()
    total_leftover = df[col_l].astype(float).sum()
    denom = total_matched + total_leftover
    match_ratio = (total_matched / denom) if denom > 0 else np.nan
    stage2_load_ratio = (total_leftover / denom) if denom > 0 else np.nan

    # gating_rate is already a rate per row; average it
    try:
        col_g = find_col(df, "gating_rate")
        gating_rate = df[col_g].astype(float).mean()
    except KeyError:
        gating_rate = np.nan

    return {
        "match_ratio": match_ratio,
        "stage2_load_ratio": stage2_load_ratio,
        "gating_rate": gating_rate,
    }


def aggregate_by_class(df: pd.DataFrame) -> pd.DataFrame:
    """Return per-class metrics if a class column exists; otherwise empty DataFrame."""
    try:
        class_col = find_col(df, "class")
    except KeyError:
        return pd.DataFrame()

    col_m = find_col(df, "stage1_matched")
    col_l = find_col(df, "stage1_leftover_tracks")
    # sum over rows per class
    grp = df.groupby(class_col, dropna=True).agg(
        total_matched=(col_m, "sum"),
        total_leftover=(col_l, "sum"),
        gating_rate=("gating_rate" if "gating_rate" in df.columns else col_m, "mean"),
    )
    # if we used col_m for gating_rate (missing), replace with NaN
    if "gating_rate" not in df.columns:
        grp["gating_rate"] = np.nan

    denom = grp["total_matched"] + grp["total_leftover"]
    grp["match_ratio"] = grp["total_matched"] / denom.replace({0: np.nan})
    grp["stage2_load_ratio"] = grp["total_leftover"] / denom.replace({0: np.nan})
    return grp[["match_ratio", "stage2_load_ratio", "gating_rate"]]


def load_all(input_dir: str, pattern: str) -> List[Tuple[float, pd.DataFrame]]:
    files = sorted(glob.glob(os.path.join(input_dir, pattern)))
    if not files:
        raise FileNotFoundError(f"No files matched: {os.path.join(input_dir, pattern)}")
    out = []
    for f in files:
        th = parse_threshold_from_name(f)
        df = pd.read_csv(f)
        out.append((th, df))
    # sort by threshold increasing
    out.sort(key=lambda x: x[0])
    return out


def make_line_plot(x, y, title, xlabel, ylabel, outpath, vline=7.815, legend=None):
    plt.figure(figsize=(10, 5.5))
    plt.plot(x, y, marker="o", linewidth=2)
    if vline is not None:
        plt.axvline(vline, linestyle="--", alpha=0.5, label=f"Reference ({vline})")
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.grid(True, alpha=0.3)
    if legend is not None:
        plt.legend()
    plt.tight_layout()
    plt.savefig(outpath, dpi=300)
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", required=True, help="Folder containing CSVs")
    parser.add_argument("--pattern", default="codesign_val_0016_0020_*.csv",
                        help="Glob pattern to match CSVs")
    parser.add_argument("--outdir", default="./plots", help="Output directory")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    bundles = load_all(args.input_dir, args.pattern)

    # ---- Overall aggregation ----
    rows = []
    per_class_records = []
    for th, df in bundles:
        overall = aggregate_overall(df)
        rows.append({"threshold": th, **overall})

        byc = aggregate_by_class(df)
        if not byc.empty:
            for cls, r in byc.iterrows():
                per_class_records.append({
                    "threshold": th,
                    "class": str(cls),
                    "match_ratio": r["match_ratio"],
                    "stage2_load_ratio": r["stage2_load_ratio"],
                    "gating_rate": r["gating_rate"],
                })

    overall_df = pd.DataFrame(rows).sort_values("threshold")
    overall_csv = os.path.join(args.outdir, "codesign_summary_overall.csv")
    overall_df.to_csv(overall_csv, index=False)

    per_class_df = pd.DataFrame(per_class_records)
    if not per_class_df.empty:
        per_class_csv = os.path.join(args.outdir, "codesign_summary_by_class.csv")
        per_class_df.to_csv(per_class_csv, index=False)

    # ---- Overall plots ----
    x = overall_df["threshold"].values
    make_line_plot(
        x, overall_df["match_ratio"].values,
        title="First-Stage Match Ratio vs. Threshold",
        xlabel="Mahalanobis Threshold (χ²)",
        ylabel="Match Ratio",
        outpath=os.path.join(args.outdir, "codesign_stage1_match_ratio.png"),
    )
    make_line_plot(
        x, overall_df["stage2_load_ratio"].values,
        title="Stage-2 Load Ratio vs. Threshold",
        xlabel="Mahalanobis Threshold (χ²)",
        ylabel="Stage-2 Load Ratio",
        outpath=os.path.join(args.outdir, "codesign_stage2_load_ratio.png"),
    )
    make_line_plot(
        x, overall_df["gating_rate"].values,
        title="Gating Rate vs. Threshold",
        xlabel="Mahalanobis Threshold (χ²)",
        ylabel="Mean Gating Rate",
        outpath=os.path.join(args.outdir, "codesign_gating_rate.png"),
    )

    # ---- Optional per-class plots ----
    if not per_class_df.empty:
        for metric in ["match_ratio", "stage2_load_ratio", "gating_rate"]:
            plt.figure(figsize=(10, 5.5))
            for cls, g in per_class_df.groupby("class"):
                g = g.sort_values("threshold")
                plt.plot(g["threshold"], g[metric], marker="o", linewidth=2, label=str(cls))
            plt.axvline(7.815, linestyle="--", alpha=0.5, label="Reference (7.815)")
            plt.title(f"{metric.replace('_', ' ').title()} vs. Threshold (by class)")
            plt.xlabel("Mahalanobis Threshold (χ²)")
            plt.ylabel(metric.replace("_", " ").title())
            plt.grid(True, alpha=0.3)
            plt.legend()
            plt.tight_layout()
            plt.savefig(os.path.join(args.outdir, f"codesign_{metric}_by_class.png"), dpi=300)
            plt.close()

    print(f"Done. CSV summaries and figures saved in: {args.outdir}")


if __name__ == "__main__":
    main()
