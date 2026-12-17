import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import os

# ===================== CONFIGURATION ===================== #
GT_DIR = "/home/umusa/JMODT/data/tracking/training/label_02"

RESULTS_BASE = "/home/umusa/JMODT/EagerMOT/workspace/training/centerpoint_yolo12_yolo12_val"

THRESHOLDS = ["0.352", "0.584", "1.213", "2.366", "4.108", "6.251", "7.815", "11.345"]

SEQ_CONFIGS = {
    "0018": {
        "TARGET_GT_IDS": [0, 1, 2, 3, 4],
        "CLASS_FILTER":  "Car",
        "MATCH_DIST":    2.0,
        "MIN_OVERLAP":   5,
        "FIG_SIZE":      (32, 14),
    },
    "0019": {
        "TARGET_GT_IDS": [1, 4, 5, 6, 7],
        "CLASS_FILTER":  "Pedestrian",
        "MATCH_DIST":    2.0,
        "MIN_OVERLAP":   5,
        "FIG_SIZE":      (32, 14),
    },
}

COLORS = plt.cm.tab10.colors
OUTPUT_DIR = "/home/umusa/JMODT/EagerMOT/Trajectories/new_figures"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ===================== PATH FINDER ===================== #

AB3D_BASE = "/home/umusa/JMODT/EagerMOT/AB3DMOT/results/KITTI"

def find_result_file(tau_str, seq_id):
    # Primary: centerpoint_yolo12 workspace results (correct detector)
    tau_float = float(tau_str)
    for fmt in [tau_str, f"{tau_float:.4f}", f"{tau_float:.3f}"]:
        folder = os.path.join(
            RESULTS_BASE,
            "tracking_det_0.0_0.0_seg_0.0_0.0_bbox_0.3_0.2_kf_maha_hybrid_"
            "0.1_0.3_a5_12_h2_3_2d_age_5_12_chi2_" + fmt +
            "_bt_ON_mlpc_[0.6_0.75]_cleaning_0_3d"
        )
        p = os.path.join(folder, seq_id + ".txt")
        if os.path.exists(p) and os.path.getsize(p) > 0:
            return p
    # Fallback: AB3DMOT results
    for folder_name in [f"chi2_{tau_str}", f"MOTrack_3D_chi2-{tau_str}"]:
        p = os.path.join(AB3D_BASE, folder_name, "data_0", seq_id + ".txt")
        if os.path.exists(p) and os.path.getsize(p) > 0:
            return p
    return None

# ===================== DATA LOADING ===================== #

def load_kitti(path, class_filter=None):
    if not os.path.exists(path):
        return pd.DataFrame()
    cols = ["frame", "track_id", "type", "truncated", "occluded", "alpha",
            "l", "t", "r", "b", "h", "w", "l3d", "x", "y", "z", "ry", "score"]
    try:
        df = pd.read_csv(path, sep=r'\s+', header=None, engine='python')
        if len(df.columns) == 17:
            df.columns = cols[:-1]
        elif len(df.columns) >= 18:
            df.columns = cols[:len(df.columns)]
        else:
            df.columns = cols[:len(df.columns)]
        if class_filter is not None:
            df = df[df['type'].str.strip().str.lower() == class_filter.lower()]
        return df
    except Exception as e:
        print(f"  [warn] Could not load {path}: {e}")
        return pd.DataFrame()

# ===================== STATS ===================== #

def get_global_stats(pred_df, gt_targets, match_dist, min_overlap):
    if pred_df.empty:
        return {"n_tracks": 0, "avg_len": 0, "common": 0}
    n_tracks = pred_df['track_id'].nunique()
    avg_len = pred_df.groupby('track_id').size().mean() if n_tracks > 0 else 0
    common_count = 0
    for gt_id, gt_data in gt_targets.items():
        common_frames = pred_df[pred_df['frame'].isin(gt_data['frame'])]
        if common_frames.empty:
            continue
        for pid in common_frames['track_id'].unique():
            ptrack = pred_df[pred_df['track_id'] == pid]
            merged = pd.merge(
                gt_data[['frame', 'x', 'z']],
                ptrack[['frame', 'x', 'z']], on='frame'
            )
            if len(merged) >= min_overlap:
                dist = np.sqrt(
                    (merged['x_x'] - merged['x_y'])**2 +
                    (merged['z_x'] - merged['z_y'])**2
                ).mean()
                if dist < match_dist:
                    common_count += 1
                    break
    return {"n_tracks": n_tracks, "avg_len": avg_len, "common": common_count}

# ===================== MATCHING ===================== #

def get_plot_matches(gt_targets, pred_df, match_dist, min_overlap):
    matches_map = {}
    for gt_id, gt_data in gt_targets.items():
        matches_map[gt_id] = []
        if pred_df.empty:
            continue
        common_frames = pred_df[pred_df['frame'].isin(gt_data['frame'])]
        for pid in common_frames['track_id'].unique():
            ptrack = pred_df[pred_df['track_id'] == pid]
            merged = pd.merge(
                gt_data[['frame', 'x', 'z']],
                ptrack[['frame', 'x', 'z']], on='frame'
            )
            if len(merged) < min_overlap:
                continue
            dist = np.sqrt(
                (merged['x_x'] - merged['x_y'])**2 +
                (merged['z_x'] - merged['z_y'])**2
            ).mean()
            if dist < match_dist:
                matches_map[gt_id].append(ptrack)
    return matches_map

# ===================== PLOTTING ===================== #

def plot_sequence(seq_id):
    cfg = SEQ_CONFIGS[seq_id]
    TARGET_GT_IDS = cfg["TARGET_GT_IDS"]
    CLASS_FILTER  = cfg["CLASS_FILTER"]
    MATCH_DIST    = cfg["MATCH_DIST"]
    MIN_OVERLAP   = cfg["MIN_OVERLAP"]
    FIG_SIZE      = cfg["FIG_SIZE"]

    print(f"\n{'='*60}")
    print(f"Processing Seq {seq_id}  (class: {CLASS_FILTER})")
    print(f"{'='*60}")

    gt_path = os.path.join(GT_DIR, seq_id + ".txt")
    gt_all = load_kitti(gt_path, class_filter=CLASS_FILTER)
    if gt_all.empty:
        print(f"[error] GT file empty: {gt_path}")
        return

    gt_targets = {
        tid: gt_all[gt_all['track_id'] == tid]
        for tid in TARGET_GT_IDS
    }
    gt_targets = {k: v for k, v in gt_targets.items() if not v.empty}
    print(f"  GT targets found: {list(gt_targets.keys())}")

    gt_color_map = {
        tid: COLORS[i % len(COLORS)]
        for i, tid in enumerate(gt_targets.keys())
    }

    all_x, all_z = [], []
    for gt_data in gt_targets.values():
        all_x.extend(gt_data['x'].tolist())
        all_z.extend(gt_data['z'].tolist())

    min_x, max_x = min(all_x), max(all_x)
    min_z, max_z = min(all_z), max(all_z)
    range_x, range_z = max_x - min_x, max_z - min_z

    if range_x < range_z * 0.8:
        cx = (max_x + min_x) / 2
        hw = (range_z * 0.8) / 2
        xlim = (cx - hw, cx + hw)
        ylim = (min_z - range_z * 0.05, max_z + range_z * 0.05)
    else:
        xlim = (min_x - range_x * 0.1, max_x + range_x * 0.1)
        ylim = (min_z - range_z * 0.05, max_z + range_z * 0.05)

    fig, axes = plt.subplots(2, 4, figsize=FIG_SIZE, constrained_layout=True)
    axes = axes.flatten()

    for idx, th in enumerate(THRESHOLDS):
        ax = axes[idx]

        pred_path = find_result_file(th, seq_id)

        if pred_path is None:
            print(f"  [missing] chi2={th}")
            ax.set_title(
                f"$\\chi^2$ = {th}\nNo Data",
                fontsize=15, fontweight='bold'
            )
            ax.set_xlim(xlim); ax.set_ylim(ylim)
            ax.grid(True, linestyle=':', alpha=0.5)
            continue

        print(f"  chi2={th}: found at {os.path.basename(os.path.dirname(pred_path))}")
        pred_df = load_kitti(pred_path, class_filter=CLASS_FILTER)

        stats = get_global_stats(pred_df, gt_targets, MATCH_DIST, MIN_OVERLAP)
        matches_map = get_plot_matches(gt_targets, pred_df, MATCH_DIST, MIN_OVERLAP)

        for gt_id, gt_data in gt_targets.items():
            color = gt_color_map[gt_id]
            ax.plot(gt_data['x'], gt_data['z'],
                    color=color, linewidth=10, alpha=0.3, zorder=1)
            ax.plot(gt_data.iloc[0]['x'], gt_data.iloc[0]['z'],
                    'o', color=color, markersize=8, alpha=0.4)
            if gt_id in matches_map:
                for frag in matches_map[gt_id]:
                    ax.plot(frag['x'], frag['z'],
                            color=color, linewidth=2.5,
                            linestyle='-', alpha=1.0, zorder=2)
                    ax.scatter(frag.iloc[-1]['x'], frag.iloc[-1]['z'],
                               s=60, color=color, marker='x',
                               linewidths=2, zorder=3)

        title_str = (
            f"$\\chi^2$ = {th}\n"
            f"{stats['n_tracks']} tracks | Avg: {stats['avg_len']:.0f} frames\n"
            f"{stats['common']}/{len(gt_targets)} common objects"
        )
        ax.set_title(title_str, fontsize=15, fontweight='bold', pad=8)

        if idx >= 4:
            ax.set_xlabel("Lateral (x) [m]", fontsize=13)
        if idx % 4 == 0:
            ax.set_ylabel("Forward (z) [m]", fontsize=13)

        ax.tick_params(axis='both', which='major', labelsize=12)
        ax.grid(True, linestyle=':', alpha=0.6)
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)

    legend_elements = [
        Line2D([0], [0], color='gray', lw=10, alpha=0.3,
               label='Ground Truth (Ref)'),
        Line2D([0], [0], color='gray', lw=2.5, linestyle='-',
               label='Prediction (Frag)'),
        Line2D([0], [0], color='black', marker='x', linestyle='None',
               markersize=8, linewidth=2, label='Fragment Break'),
        Line2D([0], [0], color=COLORS[0], lw=5, label='Object 1'),
        Line2D([0], [0], color=COLORS[1], lw=5, label='Object 2'),
        Line2D([0], [0], color=COLORS[2], lw=5, label='Object 3'),
        Line2D([0], [0], color=COLORS[3], lw=5, label='Object 4'),
        Line2D([0], [0], color=COLORS[4], lw=5, label='Object 5'),
    ]
    fig.legend(
        handles=legend_elements,
        loc='lower center', ncol=8,
        fontsize=13, bbox_to_anchor=(0.5, -0.04)
    )

    out_path = os.path.join(OUTPUT_DIR, f"seq_{seq_id}_trajectory_comparison.png")
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    print(f"  [saved] {out_path}")
    plt.close()


if __name__ == "__main__":
    for seq in ["0018", "0019"]:
        plot_sequence(seq)
    print("\nAll done.")