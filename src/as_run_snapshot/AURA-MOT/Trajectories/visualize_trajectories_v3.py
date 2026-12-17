import os
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

ROOT = "/home/umusa/JMODT/EagerMOT/workspace/training/centerpoint_yolo12_yolo12_val/training/centerpoint_yolo12_yolo12_val"

# ---------- I/O (unchanged parsing; just wrapped) ----------
def load_trajectories_for_threshold(threshold_str, sequence='0019'):
    """
    Load tracking results for a specific threshold from your original runs.
    Assumes: .../chi2_{threshold_str}_cleaning_0_3d/{sequence}.txt
    Returns dict: {track_id: {'type': str, 'frames': [..], 'positions': [(x,z),...]}}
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
                frame = int(parts[0])
                track_id = int(parts[1])
                obj_type = parts[2]
                # KITTI-like: ... h w l x y z ry score (x=13, z=15 in your earlier file)
                try:
                    x = float(parts[13]); z = float(parts[15])
                except (ValueError, IndexError):
                    continue

                D = trajectories.setdefault(track_id, {'type': obj_type, 'frames': [], 'positions': []})
                D['frames'].append(frame)
                D['positions'].append((x, z))
    except FileNotFoundError:
        print(f"[warn] File not found for threshold {threshold_str}: {file_path}")

    return trajectories

def get_match_ratio(threshold_val):
    ratios = {3.0:0.678, 5.991:0.686, 7.815:0.689, 9.348:0.686, 12.0:0.691, 15.0:0.697}
    return ratios.get(threshold_val, np.nan)

# ---------- selection & plotting helpers ----------
def select_anchor_ids(tracks, top_k=5, min_len=10):
    """Pick a stable set of IDs from the anchor χ² only (longest, then earliest)."""
    scored = []
    for tid, d in tracks.items():
        L = len(d['positions'])
        if L >= min_len:
            earliest = min(d['frames']) if d['frames'] else 10**9
            scored.append((tid, L, earliest))
    scored.sort(key=lambda t: (-t[1], t[2]))
    return [tid for tid,_,_ in scored[:top_k]]

def compute_shared_limits(all_trajs_by_th, anchor_ids):
    xs, zs = [], []
    for th, T in all_trajs_by_th.items():
        for tid in anchor_ids:
            if tid in T and T[tid]['positions']:
                p = np.array(T[tid]['positions'])
                xs.extend(p[:,0]); zs.extend(p[:,1])
    if not xs:
        return None, None
    xmin, xmax = min(xs), max(xs)
    zmin, zmax = min(zs), max(zs)
    padx = max(0.5, 0.03*(xmax - xmin))
    padz = max(0.5, 0.03*(zmax - zmin))
    return (xmin - padx, xmax + padx), (zmin - padz, zmax + padz)

def plot_trajectory_comparison_anchored(
    sequence='0019',
    thresholds_str=('3.0','5.991','7.815','9.348','12.0','15.0'),
    anchor_threshold_str='12.0',
    top_k=5,
    min_len=10,
    save_path='trajectory_comparison_all_thresholds_anchored.png'
):
    # 1) load original results for every χ²
    trajs = {th: load_trajectories_for_threshold(th, sequence) for th in thresholds_str}

    # 2) choose anchors from anchor χ² ONLY
    anchor_ids = select_anchor_ids(trajs[anchor_threshold_str], top_k=top_k, min_len=min_len)

    # 3) stable colors per ID across all panels
    colors = plt.cm.Set2(np.linspace(0, 1, max(1, len(anchor_ids))))
    id2color = {tid: colors[i] for i, tid in enumerate(anchor_ids)}

    # 4) shared axis limits for fairness
    xlim, ylim = compute_shared_limits(trajs, anchor_ids)

    # 5) make a tight 3x2 grid with small gaps
    fig, axes = plt.subplots(2, 3, figsize=(16, 9), constrained_layout=False)
    axes = axes.flatten()
    fig.subplots_adjust(left=0.04, right=0.995, top=0.93, bottom=0.08, wspace=0.06, hspace=0.08)

    for ax, th_s in zip(axes, thresholds_str):
        th_v = float(th_s)
        T = trajs[th_s]

        shown = 0
        for tid in anchor_ids:
            if tid not in T or not T[tid]['positions']:
                continue  # don't enforce if the track doesn't exist here
            shown += 1
            pos = np.array(T[tid]['positions'])
            x, z = pos[:,0], pos[:,1]
            c = id2color[tid]

            # trajectory as small dots + end/start markers + label
            ax.scatter(x, z, s=10, alpha=0.9, color=c)
            ax.scatter(x[0],  z[0],  s=30, facecolors='none', edgecolors='k')
            ax.scatter(x[-1], z[-1], s=40, marker='X', edgecolors='k', facecolors=c, linewidths=0.7)
            ax.text(x[-1], z[-1], f" {tid}", fontsize=8, va='bottom', ha='left')

        ax.set_title(
            rf'$\chi^2$ = {th_s} | Match Ratio: {get_match_ratio(th_v):.3f} | shown {shown}/{len(anchor_ids)}',
            fontsize=11, fontweight='bold'
        )
        ax.set_xlabel('X Position (m)'); ax.set_ylabel('Z Position (m)')
        ax.grid(True, alpha=0.25); ax.set_aspect('equal')
        if xlim and ylim:
            ax.set_xlim(*xlim); ax.set_ylim(*ylim)

    # if fewer than 6 thresholds were plotted, hide unused axes
    for ax in axes[len(thresholds_str):]:
        ax.axis('off')

    fig.suptitle(f"Sequence {sequence} — anchored on χ²={anchor_threshold_str} (top-{top_k}, min_len={min_len})",
                 fontsize=13, fontweight='bold')
    fig.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()

# Optional: create six separate images (one per χ²) using the same anchors/colors
def plot_per_threshold_individual(
    sequence='0019',
    thresholds_str=('3.0','5.991','7.815','9.348','12.0','15.0'),
    anchor_threshold_str='12.0',
    top_k=5,
    min_len=10,
    outdir='./traj_figs'
):
    trajs = {th: load_trajectories_for_threshold(th, sequence) for th in thresholds_str}
    anchor_ids = select_anchor_ids(trajs[anchor_threshold_str], top_k=top_k, min_len=min_len)
    colors = plt.cm.Set2(np.linspace(0, 1, max(1, len(anchor_ids))))
    id2color = {tid: colors[i] for i, tid in enumerate(anchor_ids)}
    xlim, ylim = compute_shared_limits(trajs, anchor_ids)

    os.makedirs(outdir, exist_ok=True)
    for th_s in thresholds_str:
        th_v = float(th_s)
        T = trajs[th_s]
        fig, ax = plt.subplots(figsize=(5.3, 6.0))
        shown = 0
        for tid in anchor_ids:
            if tid not in T or not T[tid]['positions']:
                continue
            shown += 1
            pos = np.array(T[tid]['positions'])
            x, z = pos[:,0], pos[:,1]
            c = id2color[tid]
            ax.scatter(x, z, s=10, alpha=0.9, color=c)
            ax.scatter(x[0],  z[0],  s=30, facecolors='none', edgecolors='k')
            ax.scatter(x[-1], z[-1], s=40, marker='X', edgecolors='k', facecolors=c, linewidths=0.7)
            ax.text(x[-1], z[-1], f" {tid}", fontsize=8, va='bottom', ha='left')

        ax.set_title(rf'$\chi^2$ = {th_s} | Match Ratio: {get_match_ratio(th_v):.3f} | shown {shown}/{len(anchor_ids)}',
                     fontsize=11, fontweight='bold')
        ax.set_xlabel('X Position (m)'); ax.set_ylabel('Z Position (m)')
        ax.grid(True, alpha=0.25); ax.set_aspect('equal')
        if xlim and ylim:
            ax.set_xlim(*xlim); ax.set_ylim(*ylim)
        fig.tight_layout()
        fig.savefig(os.path.join(outdir, f"seq{sequence}_anchor{anchor_threshold_str}_th{th_s}.png"),
                    dpi=300, bbox_inches='tight')
        plt.close(fig)

if __name__ == "__main__":
    # 3×2 grid (reduced spacing)
    plot_trajectory_comparison_anchored(
        sequence='0019',
        thresholds_str=('3.0','5.991','7.815','9.348','12.0','15.0'),
        anchor_threshold_str='12.0',
        top_k=5,
        min_len=10,
        save_path='trajectory_comparison_all_thresholds_anchored.png'
    )

    # Or: six separate images with the same anchors/colors
    # plot_per_threshold_individual(sequence='0019')
