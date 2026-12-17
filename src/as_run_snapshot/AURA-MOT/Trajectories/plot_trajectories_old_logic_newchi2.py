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
    "0018": {"TARGET_GT_IDS": [0, 1, 2, 3, 4]},
    "0019": {"TARGET_GT_IDS": [1, 4, 5, 6, 7]},
}

FIG_SIZE = (32, 14)
COLORS = plt.cm.tab10.colors

MATCH_DIST = 2.0
MIN_OVERLAP = 5

OUTPUT_DIR = "/home/umusa/JMODT/EagerMOT/Trajectories/new_figures"
os.makedirs(OUTPUT_DIR, exist_ok=True)
# ========================================================= #


def find_result_file(tau_str, seq_id):
    tau_float = float(tau_str)
    for fmt in [tau_str, f"{tau_float:.4f}", f"{tau_float:.3f}", str(tau_float)]:
        folder = os.path.join(
            RESULTS_BASE,
            "tracking_det_0.0_0.0_seg_0.0_0.0_bbox_0.3_0.2_kf_maha_hybrid_"
            "0.1_0.3_a5_12_h2_3_2d_age_5_12_chi2_" + fmt +
            "_bt_ON_mlpc_[0.6_0.75]_cleaning_0_3d"
        )
        if os.path.isdir(folder):
            path = os.path.join(folder, seq_id + ".txt")
            if os.path.exists(path):
                return path
    return None


def load_kitti(path):
    # NOTE: no class filter -- mirrors the original script exactly
    if not os.path.exists(path):
        return pd.DataFrame()
    cols = ["frame", "track_id", "type", "truncated", "occluded", "alpha",
            "l", "t", "r", "b", "h", "w", "l3d", "x", "y", "z", "ry", "score"]
    try:
        df = pd.read_csv(path, sep=r'\s+', header=None, engine='python')
        if len(df.columns) == 17:
            df.columns = cols[:-1]
        else:
            df.columns = cols[:len(df.columns)]
        return df
    except Exception as e:
        print(f"  [warn] Could not load {path}: {e}")
        return pd.DataFrame()


def get_global_stats(pred_df, gt_targets):
    if pred_df.empty:
        return {"n_tracks": 0, "avg_len": 0, "common": 0}
    unique_ids = pred_df['track_id'].unique()
    total_tracks = len(unique_ids)
    track_lengths = pred_df.groupby('track_id').size()
    avg_len = track_lengths.mean() if total_tracks > 0 else 0

    common_count = 0
    for gt_id, gt_data in gt_targets.items():
        common_frames = pred_df[pred_df['frame'].isin(gt_data['frame'])]
        if common_frames.empty:
            continue
        for pid in common_frames['track_id'].unique():
            ptrack = pred_df[pred_df['track_id'] == pid]
            merged = pd.merge(gt_data[['frame', 'x', 'z']], ptrack[['frame', 'x', 'z']], on='frame')
            if len(merged) >= MIN_OVERLAP:
                dist = np.sqrt((merged['x_x'] - merged['x_y'])**2 + (merged['z_x'] - merged['z_y'])**2).mean()
                if dist < MATCH_DIST:
                    common_count += 1
                    break
    return {"n_tracks": total_tracks, "avg_len": avg_len, "common": common_count}


def get_plot_matches(gt_targets, pred_df):
    matches_map = {}
    for gt_id, gt_data in gt_targets.items():
        matches_map[gt_id] = []
        if pred_df.empty:
            continue
        common_frames = pred_df[pred_df['frame'].isin(gt_data['frame'])]
        for pid in common_frames['track_id'].unique():
            ptrack = pred_df[pred_df['track_id'] == pid]
            merged = pd.merge(gt_data[['frame', 'x', 'z']], ptrack[['frame', 'x', 'z']], on='frame')
            if len(merged) < MIN_OVERLAP:
                continue
            dist = np.sqrt((merged['x_x'] - merged['x_y'])**2 + (merged['z_x'] - merged['z_y'])**2).mean()
            if dist < MATCH_DIST:
                matches_map[gt_id].append(ptrack)
    return matches_map


def plot_sequence(seq_id):
    cfg = SEQ_CONFIGS[seq_id]
    TARGET_GT_IDS = cfg["TARGET_GT_IDS"]

    print(f"--- Processing Seq {seq_id} (old logic, new chi2 values) ---")

    gt_path = os.path.join(GT_DIR, f"{seq_id}.txt")
    gt_all = load_kitti(gt_path)
    if gt_all.empty:
        print(f"[error] GT file empty: {gt_path}")
        return

    gt_targets = {tid: gt_all[gt_all['track_id'] == tid] for tid in TARGET_GT_IDS}
    gt_targets = {k: v for k, v in gt_targets.items() if not v.empty}
    gt_color_map = {tid: COLORS[i % len(COLORS)] for i, tid in enumerate(gt_targets.keys())}

    all_x, all_z = [], []
    for gt_data in gt_targets.values():
        all_x.extend(gt_data['x'].tolist())
        all_z.extend(gt_data['z'].tolist())

    min_x, max_x = min(all_x), max(all_x)
    min_z, max_z = min(all_z), max(all_z)
    range_x = max_x - min_x
    range_z = max_z - min_z

    target_aspect = 1.0
    if range_x < range_z * target_aspect:
        center_x = (max_x + min_x) / 2
        half_width = (range_z * target_aspect) / 2
        xlim = (center_x - half_width, center_x + half_width)
        ylim = (min_z - (range_z * 0.05), max_z + (range_z * 0.05))
    else:
        margin_x = range_x * 0.1
        margin_z = range_z * 0.1
        xlim = (min_x - margin_x, max_x + margin_x)
        ylim = (min_z - margin_z, max_z + margin_z)

    fig, axes = plt.subplots(2, 4, figsize=FIG_SIZE, constrained_layout=True)
    axes = axes.flatten()

    for idx, th in enumerate(THRESHOLDS):
        ax = axes[idx]
        if idx >= len(axes):
            break

        pred_path = find_result_file(th, seq_id)

        if pred_path is None:
            ax.set_title(f"$\\chi^2$={th}\nNo Data", fontsize=20)
            ax.set_xlim(xlim); ax.set_ylim(ylim)
            ax.grid(True, linestyle=':', alpha=0.6)
            continue

        print(f"Processing {th}...")
        pred_all = load_kitti(pred_path)

        if pred_all.empty:
            ax.set_title(f"$\\chi^2$={th}\nNo Data", fontsize=20)
            ax.set_xlim(xlim); ax.set_ylim(ylim)
            ax.grid(True, linestyle=':', alpha=0.6)
            continue

        stats = get_global_stats(pred_all, gt_targets)
        matches_map = get_plot_matches(gt_targets, pred_all)

        for gt_id, gt_data in gt_targets.items():
            color = gt_color_map[gt_id]
            ax.plot(gt_data['x'], gt_data['z'], color=color, linewidth=10, alpha=0.3, zorder=1)
            ax.plot(gt_data.iloc[0]['x'], gt_data.iloc[0]['z'], 'o', color=color, markersize=10, alpha=0.4)

            if gt_id in matches_map:
                for frag in matches_map[gt_id]:
                    ax.plot(frag['x'], frag['z'], color=color, linewidth=3, linestyle='-', alpha=1.0, zorder=2)
                    ax.scatter(frag.iloc[-1]['x'], frag.iloc[-1]['z'], s=50, color=color, marker='x', zorder=3)

        title_str = (f"$\\chi^2$ = {th}\n"
                     f"{stats['n_tracks']} tracks | Avg: {stats['avg_len']:.0f} frames\n"
                     f"{stats['common']}/{len(gt_targets)} common objects")

        ax.set_title(title_str, fontsize=18, fontweight='bold', pad=10)

        if idx >= 4:
            ax.set_xlabel("Lateral (x) [m]", fontsize=16)
        if idx % 4 == 0:
            ax.set_ylabel("Forward (z) [m]", fontsize=16)

        ax.tick_params(axis='both', which='major', labelsize=14)
        ax.grid(True, linestyle=':', alpha=0.6)
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)

    legend_elements = [
        Line2D([0], [0], color='gray', lw=10, alpha=0.4, label='Ground Truth (Ref)'),
        Line2D([0], [0], color='gray', lw=3, linestyle='-', label='Prediction (Frag)'),
        Line2D([0], [0], color='black', marker='x', linestyle='None', label='Fragment Break'),
    ]
    for i, gt_id in enumerate(TARGET_GT_IDS):
        if gt_id in gt_color_map:
            color = gt_color_map[gt_id]
            legend_elements.append(Line2D([0], [0], color=color, lw=5, label=f'Object {i+1}'))

    fig.legend(handles=legend_elements, loc='upper center', ncol=4, fontsize=16, bbox_to_anchor=(0.5, 0.0))

    out_path = os.path.join(OUTPUT_DIR, f"seq_{seq_id}_trajectory_comparison_OLDLOGIC.png")
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {out_path}")
    plt.close()


if __name__ == "__main__":
    for seq in ["0018", "0019"]:
        plot_sequence(seq)
