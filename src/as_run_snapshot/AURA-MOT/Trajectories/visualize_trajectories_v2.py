import os
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

ROOT = "/home/umusa/JMODT/EagerMOT/workspace/training/centerpoint_yolo12_yolo12_val/training/centerpoint_yolo12_yolo12_val"

# ---------- IO ----------
def load_trajectories_for_threshold(threshold_str, sequence='0019'):
    """
    Load tracking results for a specific threshold.
    threshold_str: e.g., '3.0', '5.991', '12.0'
    Returns: dict track_id -> {'type': str, 'frames': [..], 'positions': [(x,z), ...]}
    """
    run_dir = (
        f"{ROOT}/tracking_det_0_0_seg_0.0_0.0_bbox_0.3_0.2_kf_maha_hybrid_0.0_0.3_a5_12_h2_3_2d_age_5_12_"
        f"chi2_{threshold_str}_cleaning_0_3d"
    )
    file_path = f"{run_dir}/{sequence}.txt"

    trajectories = {}
    try:
        with open(file_path, "r") as f:
            for line in f:
                parts = line.strip().replace(",", " ").split()
                if len(parts) < 16:
                    continue
                try:
                    frame    = int(parts[0])
                    track_id = int(parts[1])
                    obj_type = parts[2]
                    # KITTI format tail: ... h w l x y z ry score
                    x = float(parts[13])
                    z = float(parts[15])
                except (ValueError, IndexError):
                    continue

                if track_id not in trajectories:
                    trajectories[track_id] = {'type': obj_type, 'frames': [], 'positions': []}
                trajectories[track_id]['frames'].append(frame)
                trajectories[track_id]['positions'].append((x, z))
    except FileNotFoundError:
        print(f"[WARN] File not found for threshold {threshold_str}: {file_path}")

    return trajectories

# ---------- helpers ----------
def get_match_ratio(threshold_val):
    ratios = {3.0: 0.678, 5.991: 0.686, 7.815: 0.689, 9.348: 0.686, 12.0: 0.691, 15.0: 0.697}
    return ratios.get(threshold_val, 0.0)

def pick_track_ids(trajectories, k=5):
    """
    Pick the k 'longest' tracks by #positions; tie-break by earliest starting frame.
    """
    if not trajectories:
        return []
    items = []
    for tid, data in trajectories.items():
        length = len(data['positions'])
        startf = min(data['frames']) if data['frames'] else 1e9
        items.append((tid, length, startf))
    items.sort(key=lambda t: (-t[1], t[2]))   # longest first, then earliest start
    return [tid for tid, _, _ in items[:k]]

# ---------- plotting ----------
def plot_trajectory_comparison(max_tracks=5, use_seed_ids=False, seed_threshold='7.815'):
    """
    If use_seed_ids=True, we pick top-5 track IDs from seed_threshold and try to plot those
    same track IDs in every panel (when present). Otherwise, we pick the top-5 per panel.
    """
    thresholds_str = ['3.0', '5.991', '7.815', '9.348', '12.0', '15.0']
    sequence = '0019'

    # If locking IDs, compute once from the seed threshold
    seed_ids = []
    if use_seed_ids:
        seed_traj = load_trajectories_for_threshold(seed_threshold, sequence)
        seed_ids = pick_track_ids(seed_traj, k=max_tracks)
        if not seed_ids:
            print("[WARN] No seed track IDs found; falling back to per-panel selections.")
            use_seed_ids = False

    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.flatten()

    # stable palette for up to 5 tracks
    color_map = plt.cm.Set3(np.linspace(0, 1, max_tracks))

    for idx, th_s in enumerate(thresholds_str):
        th_v = float(th_s)
        ax = axes[idx]
        trajectories = load_trajectories_for_threshold(th_s, sequence)

        if use_seed_ids:
            selected_ids = [tid for tid in seed_ids if tid in trajectories][:max_tracks]
        else:
            selected_ids = pick_track_ids(trajectories, k=max_tracks)

        for color_idx, tid in enumerate(selected_ids):
            data = trajectories[tid]
            positions = np.array(data['positions'])
            if positions.shape[0] == 0:
                continue
            x, z = positions[:, 0], positions[:, 1]

            # scatter-only (dots) to trace the path
            ax.scatter(x, z, s=10, alpha=0.9, marker='o', color=color_map[color_idx])

            # mark start/end for readability
            ax.scatter(x[0], z[0], s=40, marker='o', edgecolors='k', facecolors='none')
            ax.scatter(x[-1], z[-1], s=50, marker='X', edgecolors='k', facecolors=color_map[color_idx])
            ax.text(x[-1], z[-1], f' ID {tid}', fontsize=9, va='bottom', ha='left')

        mode_note = "seeded IDs" if use_seed_ids else "top-5 per panel"
        ax.set_title(
            f'$\chi^2$ = {th_s} | Match Ratio: {get_match_ratio(th_v):.3f} | {mode_note}',
            fontsize=12, fontweight='bold'
        )
        ax.set_xlabel('X Position (m)')
        ax.set_ylabel('Z Position (m)')
        ax.grid(True, alpha=0.3)
        ax.set_aspect('equal')

    plt.tight_layout()
    plt.savefig('trajectory_comparison_5_tracks_dots.png', dpi=300, bbox_inches='tight')
    plt.show()

def plot_performance_trends():
    thresholds = [3.0, 5.991, 7.815, 9.348, 12.0, 15.0]
    car_mota = [88.06, 88.03, 87.90, 87.82, 87.93, 87.99]
    ped_mota = [79.09, 78.90, 79.10, 78.97, 78.89, 79.21]
    match_ratios = [0.678, 0.686, 0.689, 0.686, 0.691, 0.697]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

    ax1.plot(thresholds, car_mota, 'o-', linewidth=2, markersize=8, label='Car MOTA')
    ax1.plot(thresholds, ped_mota, 's-', linewidth=2, markersize=8, label='Pedestrian MOTA')
    ax1.set_xlabel('Mahalanobis Threshold ($\chi^2$)')
    ax1.set_ylabel('MOTA (%)')
    ax1.set_title('3D Tracking Performance vs. Threshold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.axvline(x=7.815, linestyle='--', alpha=0.7, label='Reference (7.815)')

    ax2.plot(thresholds, match_ratios, 'o-', linewidth=2, markersize=8, label='Match Ratio')
    ax2.set_xlabel('Mahalanobis Threshold ($\chi^2$)')
    ax2.set_ylabel('First-Stage Match Ratio')
    ax2.set_title('Pipeline Behavior vs. Threshold')
    ax2.grid(True, alpha=0.3)
    ax2.axvline(x=7.815, linestyle='--', alpha=0.7, label='Reference (7.815)')
    ax2.legend()

    plt.tight_layout()
    plt.savefig('performance_trends_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()

def main():
    print("Generating 5-track (dots-only) trajectory visualizations...")
    # Option A: 5 longest per panel
    plot_trajectory_comparison(max_tracks=5, use_seed_ids=False)

    # Option B (optional): lock the same 5 IDs chosen from 7.815 across all panels
    # plot_trajectory_comparison(max_tracks=5, use_seed_ids=True, seed_threshold='7.815')

    plot_performance_trends()
    print("\nDone.\nGenerated files:")
    print("  - trajectory_comparison_5_tracks_dots.png")
    print("  - performance_trends_analysis.png")

if __name__ == "__main__":
    main()
