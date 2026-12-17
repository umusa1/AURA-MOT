import os
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict

# ===================== CONFIG ===================== #
ROOT = "/home/umusa/JMODT/EagerMOT/workspace/training/centerpoint_yolo12_yolo12_val/training/centerpoint_yolo12_yolo12_val"
OUTPUT_DIR = "/home/umusa/JMODT/EagerMOT/Trajectories/figure_v5"

SEQUENCE = "0019"
THRESHOLDS = ("3.0","5.991","7.815","9.348","12.0","15.0")

TOP_K_OBJECTS = 5            # try to visualize these many canonical objects
MAX_FRAMES = 2000            # compare only the first N frames
MIN_LEN_CONSIDER = 30        # only consider tracks with at least this many points within the window
MATCH_DIST_THRESH = 1.5      # meters; median distance threshold to consider two tracks the "same object"
MIN_OVERLAP_FRAMES = 25      # require at least this many overlapping frames within the window
# ================================================== #

os.makedirs(OUTPUT_DIR, exist_ok=True)

def load_trajectories_for_threshold(threshold_str, sequence=SEQUENCE):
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
                    frame = int(parts[0])
                    track_id = int(parts[1])
                    obj_type = parts[2]
                    x = float(parts[13])  # KITTI-like x
                    z = float(parts[15])  # KITTI-like z
                except Exception:
                    continue

                D = trajectories.setdefault(track_id, {'type': obj_type, 'frames': [], 'positions': []})
                D['frames'].append(frame)
                D['positions'].append((x, z))
    except FileNotFoundError:
        print(f"[warn] Missing file for threshold {threshold_str}: {file_path}")
    # sort by frame to keep order consistent
    for tid, d in trajectories.items():
        if d['frames']:
            order = np.argsort(d['frames'])
            d['frames'] = list(np.array(d['frames'])[order])
            d['positions'] = [d['positions'][i] for i in order]
    return trajectories

def truncate_track(d, max_frame=MAX_FRAMES):
    """Return a truncated copy of one track dict within frame <= max_frame."""
    frames = np.array(d['frames'])
    mask = frames <= max_frame
    if not np.any(mask):
        return None
    frames_tr = list(frames[mask])
    pos_np = np.array(d['positions'])
    pos_tr = [tuple(p) for p in pos_np[mask]]
    return {'type': d['type'], 'frames': frames_tr, 'positions': pos_tr}

def track_frame_map(d):
    """Map frame -> (x,z) for a track."""
    return {fr: tuple(xz) for fr, xz in zip(d['frames'], d['positions'])}

def track_similarity(a, b, dist_thresh=MATCH_DIST_THRESH, min_overlap=MIN_OVERLAP_FRAMES):
    """
    Return True if tracks a and b represent the same object within the window:
    - overlap on at least min_overlap frames
    - median distance on overlapping frames <= dist_thresh
    """
    if a is None or b is None:
        return False
    A = track_frame_map(a)
    B = track_frame_map(b)
    common_frames = sorted(set(A.keys()) & set(B.keys()))
    if len(common_frames) < min_overlap:
        return False
    dists = []
    for fr in common_frames:
        xa, za = A[fr]
        xb, zb = B[fr]
        d = np.hypot(xa - xb, za - zb)
        dists.append(d)
    if not dists:
        return False
    med = float(np.median(dists))
    return med <= dist_thresh

def build_canonical_objects(trajs_by_th):
    """
    Build cross-threshold 'canonical objects' by spatially matching tracks across thresholds
    within the first MAX_FRAMES frames.
    Returns: list of canonical objects:
      [{'members': {thresh: track_id, ...}, 'support': int, 'total_len': int}, ...]
    """
    # Precompute truncated tracks and per-threshold sorted track lists
    trunc_by_th = {}
    sorted_ids_by_th = {}
    for th, T in trajs_by_th.items():
        trunc_by_th[th] = {}
        for tid, d in T.items():
            td = truncate_track(d, MAX_FRAMES)
            if td is not None:
                trunc_by_th[th][tid] = td
        # rank by length in window
        ranks = sorted(trunc_by_th[th].items(), key=lambda kv: -len(kv[1]['frames']))
        sorted_ids_by_th[th] = [tid for tid, _ in ranks]

    # Greedy clustering: iterate thresholds, add tracks to existing canonical objects if they match,
    # otherwise start new canonical objects. Prefer longer tracks first (already sorted above).
    canonical = []  # each: {'members': {th: tid}, 'support': int, 'total_len': int}
    for th in THRESHOLDS:
        Ttr = trunc_by_th.get(th, {})
        for tid in sorted_ids_by_th.get(th, []):
            t_cur = Ttr[tid]
            if len(t_cur['frames']) < MIN_LEN_CONSIDER:
                continue
            # try match to existing canonical objects
            matched_idx = None
            for idx, co in enumerate(canonical):
                # check similarity with any existing member in this canonical object
                is_same = False
                for th2, tid2 in co['members'].items():
                    t2 = trunc_by_th.get(th2, {}).get(tid2, None)
                    if track_similarity(t_cur, t2):
                        is_same = True
                        break
                if is_same:
                    matched_idx = idx
                    break
            if matched_idx is None:
                # new canonical object
                canonical.append({
                    'members': {th: tid},
                    'support': 1,
                    'total_len': len(t_cur['frames'])
                })
            else:
                co = canonical[matched_idx]
                if th not in co['members']:  # add only if not already present
                    co['members'][th] = tid
                    co['support'] = len(co['members'])
                    co['total_len'] += len(t_cur['frames'])
    # Rank canonical objects: highest support, then total_len
    canonical.sort(key=lambda co: (-co['support'], -co['total_len']))
    return canonical, trunc_by_th

def select_top_canonical(canonical, top_k=TOP_K_OBJECTS):
    """Pick top-K canonical objects (by support then length)."""
    return canonical[:top_k]

def get_match_ratio(threshold_val):
    ratios = {3.0:0.678, 5.991:0.686, 7.815:0.689, 9.348:0.686, 12.0:0.691, 15.0:0.697}
    return ratios.get(threshold_val, np.nan)

def plot_per_threshold_images(trajs_by_th, trunc_by_th, top_canon):
    """
    For each threshold, render a figure with the selected canonical objects present at that threshold.
    Draw lines (not dots), plus start/end markers and ID labels.
    """
    # Stable color across thresholds by canonical index
    cmap = plt.cm.Set2(np.linspace(0, 1, max(1, len(top_canon))))

    for th_idx, th_s in enumerate(THRESHOLDS):
        th_val = float(th_s)
        T = trajs_by_th.get(th_s, {})
        Ttr = trunc_by_th.get(th_s, {})

        fig, ax = plt.subplots(figsize=(7.5, 6.5))
        present_count = 0
        for i, co in enumerate(top_canon):
            if th_s not in co['members']:
                continue  # this object not present at this threshold
            tid = co['members'][th_s]
            if tid not in Ttr:
                continue
            d = Ttr[tid]
            if not d['frames']:
                continue
            present_count += 1

            # line + start/end markers
            pos = np.array(d['positions'])
            x, z = pos[:,0], pos[:,1]
            ax.plot(x, z, linewidth=2, alpha=0.95, color=cmap[i])
            ax.scatter(x[0],  z[0],  s=36, marker='o', edgecolors='k', facecolors='none', linewidths=0.8)
            ax.scatter(x[-1], z[-1], s=48, marker='X', edgecolors='k', facecolors=cmap[i], linewidths=0.8)
            ax.text(x[-1], z[-1], f"  ID {tid}", fontsize=9, va='bottom', ha='left')

        ax.set_title(
            rf"Seq {SEQUENCE} | $\chi^2$ = {th_s} | First {MAX_FRAMES} frames | "
            f"Objects shown: {present_count}/{len(top_canon)} | Match: {get_match_ratio(th_val):.3f}",
            fontsize=11, fontweight='bold'
        )
        ax.set_xlabel("X (m)")
        ax.set_ylabel("Z (m)")
        ax.grid(True, alpha=0.25)
        ax.set_aspect('equal', adjustable='box')

        out_path = os.path.join(OUTPUT_DIR, f"seq_{SEQUENCE}_chi2_{th_s}_first_{MAX_FRAMES}_frames.png")
        plt.tight_layout()
        fig.savefig(out_path, dpi=300, bbox_inches='tight')
        plt.close(fig)
        print(f"[ok] Saved: {out_path}")

def main():
    # 1) Load all thresholds (original run files)
    trajs_by_th = {th: load_trajectories_for_threshold(th, SEQUENCE) for th in THRESHOLDS}

    # 2) Build canonical objects (match across thresholds within first MAX_FRAMES frames)
    canonical, trunc_by_th = build_canonical_objects(trajs_by_th)

    if not canonical:
        print("[warn] No canonical objects found with current settings. Try lowering MIN_LEN_CONSIDER or MIN_OVERLAP_FRAMES.")
        return

    # 3) Choose top-K canonical objects for visualization
    top_canon = select_top_canonical(canonical, top_k=TOP_K_OBJECTS)

    # 4) Plot per-threshold images (one PNG per chi-square)
    plot_per_threshold_images(trajs_by_th, trunc_by_th, top_canon)

if __name__ == "__main__":
    main()
