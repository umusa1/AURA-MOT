# # import pandas as pd
# # import numpy as np
# # import os

# # # ===================== CONFIGURATION ===================== #
# # GT_DIR = "/home/umusa/JMODT/data/tracking/training/label_02"
# # RESULTS_BASE = "/home/umusa/JMODT/EagerMOT/workspace/training/centerpoint_yolo12_yolo12_val"

# # THRESHOLDS = ["0.352", "0.584", "1.213", "2.366", "4.108", "6.251", "7.815", "11.345"]

# # SEQ_ID = "0019"
# # TARGET_GT_IDS = [1, 4, 5, 6, 7]

# # MATCH_DIST = 2.0
# # MIN_OVERLAP = 5
# # # ========================================================= #


# # def find_result_file(tau_str, seq_id):
# #     tau_float = float(tau_str)
# #     for fmt in [tau_str, f"{tau_float:.4f}", f"{tau_float:.3f}", str(tau_float)]:
# #         folder = os.path.join(
# #             RESULTS_BASE,
# #             "tracking_det_0.0_0.0_seg_0.0_0.0_bbox_0.3_0.2_kf_maha_hybrid_"
# #             "0.1_0.3_a5_12_h2_3_2d_age_5_12_chi2_" + fmt +
# #             "_bt_ON_mlpc_[0.6_0.75]_cleaning_0_3d"
# #         )
# #         if os.path.isdir(folder):
# #             path = os.path.join(folder, seq_id + ".txt")
# #             if os.path.exists(path):
# #                 return path
# #     return None


# # def load_kitti(path):
# #     if not os.path.exists(path):
# #         return pd.DataFrame()
# #     cols = ["frame", "track_id", "type", "truncated", "occluded", "alpha",
# #             "l", "t", "r", "b", "h", "w", "l3d", "x", "y", "z", "ry", "score"]
# #     try:
# #         df = pd.read_csv(path, sep=r'\s+', header=None, engine='python')
# #         if len(df.columns) == 17:
# #             df.columns = cols[:-1]
# #         else:
# #             df.columns = cols[:len(df.columns)]
# #         return df
# #     except Exception as e:
# #         print(f"  [warn] Could not load {path}: {e}")
# #         return pd.DataFrame()


# # def compute_table3_stats(pred_df, gt_targets):
# #     """
# #     Restricted to the target GT objects ONLY (not the whole scene).
# #     For each GT object, find every predicted track ID that matches it
# #     (avg distance < MATCH_DIST over >= MIN_OVERLAP overlapping frames).
# #     Each such match is one "fragment" of that object's trajectory.

# #     total_fragments  = sum over GT objects of (# matched predicted track IDs)
# #     avg_frag_len     = mean length (in overlapping frames) of all matched fragments
# #     common           = # of the GT objects that have >=1 matched fragment
# #     """
# #     total_fragments = 0
# #     frag_lengths = []
# #     common_count = 0

# #     for gt_id, gt_data in gt_targets.items():
# #         common_frames = pred_df[pred_df['frame'].isin(gt_data['frame'])]
# #         if common_frames.empty:
# #             continue
# #         obj_has_match = False
# #         for pid in common_frames['track_id'].unique():
# #             ptrack = pred_df[pred_df['track_id'] == pid]
# #             merged = pd.merge(gt_data[['frame', 'x', 'z']], ptrack[['frame', 'x', 'z']], on='frame')
# #             if len(merged) < MIN_OVERLAP:
# #                 continue
# #             dist = np.sqrt((merged['x_x'] - merged['x_y'])**2 + (merged['z_x'] - merged['z_y'])**2).mean()
# #             if dist < MATCH_DIST:
# #                 total_fragments += 1
# #                 frag_lengths.append(len(merged))
# #                 obj_has_match = True
# #         if obj_has_match:
# #             common_count += 1

# #     avg_frag_len = float(np.mean(frag_lengths)) if frag_lengths else 0.0
# #     return total_fragments, avg_frag_len, common_count, len(gt_targets)


# # if __name__ == "__main__":
# #     gt_path = os.path.join(GT_DIR, f"{SEQ_ID}.txt")
# #     gt_all = load_kitti(gt_path)
# #     if gt_all.empty:
# #         print(f"[error] GT file empty: {gt_path}")
# #         raise SystemExit(1)

# #     gt_targets = {tid: gt_all[gt_all['track_id'] == tid] for tid in TARGET_GT_IDS}
# #     gt_targets = {k: v for k, v in gt_targets.items() if not v.empty}

# #     print(f"{'chi2':>8} | {'Total Frag':>10} | {'Avg Len':>8} | {'Frag idx':>9} | {'Common':>8}")
# #     print("-" * 56)

# #     for th in THRESHOLDS:
# #         pred_path = find_result_file(th, SEQ_ID)
# #         if pred_path is None:
# #             print(f"{th:>8} | No data found")
# #             continue
# #         pred_all = load_kitti(pred_path)
# #         if pred_all.empty:
# #             print(f"{th:>8} | Empty prediction file")
# #             continue

# #         tf, al, common, total_gt = compute_table3_stats(pred_all, gt_targets)
# #         frag_idx = (tf / al) if al > 0 else 0.0
# #         print(f"{th:>8} | {tf:>10} | {al:>8.1f} | {frag_idx:>9.3f} | {common}/{total_gt}")


# import pandas as pd
# import numpy as np
# import os

# # ===================== CONFIGURATION ===================== #
# GT_DIR = "/home/umusa/JMODT/data/tracking/training/label_02"
# RESULTS_BASE = "/home/umusa/JMODT/EagerMOT/workspace/training/centerpoint_yolo12_yolo12_val"

# THRESHOLDS = ["0.352", "0.584", "1.213", "2.366", "4.108", "6.251", "7.815", "11.345"]

# SEQ_ID = "0019"
# TARGET_GT_IDS = [1, 4, 5, 6, 7]

# MATCH_DIST = 2.0
# MIN_OVERLAP = 5
# # ========================================================= #


# def find_result_file(tau_str, seq_id):
#     tau_float = float(tau_str)
#     for fmt in [tau_str, f"{tau_float:.4f}", f"{tau_float:.3f}", str(tau_float)]:
#         folder = os.path.join(
#             RESULTS_BASE,
#             "tracking_det_0.0_0.0_seg_0.0_0.0_bbox_0.3_0.2_kf_maha_hybrid_"
#             "0.0_0.3_a5_12_h2_3_2d_age_5_12_chi2_" + fmt +
#             "_bt_OFF_cleaning_0_3d"
#         )
#         if os.path.isdir(folder):
#             path = os.path.join(folder, seq_id + ".txt")
#             if os.path.exists(path):
#                 return path
#     return None


# def load_kitti(path):
#     if not os.path.exists(path):
#         return pd.DataFrame()
#     cols = ["frame", "track_id", "type", "truncated", "occluded", "alpha",
#             "l", "t", "r", "b", "h", "w", "l3d", "x", "y", "z", "ry", "score"]
#     try:
#         df = pd.read_csv(path, sep=r'\s+', header=None, engine='python')
#         if len(df.columns) == 17:
#             df.columns = cols[:-1]
#         else:
#             df.columns = cols[:len(df.columns)]
#         return df
#     except Exception as e:
#         print(f"  [warn] Could not load {path}: {e}")
#         return pd.DataFrame()


# def compute_table3_stats(pred_df, gt_targets):
#     """
#     Restricted to the target GT objects ONLY (not the whole scene).
#     For each GT object, find every predicted track ID that matches it
#     (avg distance < MATCH_DIST over >= MIN_OVERLAP overlapping frames).
#     Each such match is one "fragment" of that object's trajectory.

#     total_fragments  = sum over GT objects of (# matched predicted track IDs)
#     avg_frag_len     = mean length (in overlapping frames) of all matched fragments
#     common           = # of the GT objects that have >=1 matched fragment
#     """
#     total_fragments = 0
#     frag_lengths = []
#     common_count = 0

#     for gt_id, gt_data in gt_targets.items():
#         common_frames = pred_df[pred_df['frame'].isin(gt_data['frame'])]
#         if common_frames.empty:
#             continue
#         obj_has_match = False
#         for pid in common_frames['track_id'].unique():
#             ptrack = pred_df[pred_df['track_id'] == pid]
#             merged = pd.merge(gt_data[['frame', 'x', 'z']], ptrack[['frame', 'x', 'z']], on='frame')
#             if len(merged) < MIN_OVERLAP:
#                 continue
#             dist = np.sqrt((merged['x_x'] - merged['x_y'])**2 + (merged['z_x'] - merged['z_y'])**2).mean()
#             if dist < MATCH_DIST:
#                 total_fragments += 1
#                 frag_lengths.append(len(merged))
#                 obj_has_match = True
#         if obj_has_match:
#             common_count += 1

#     avg_frag_len = float(np.mean(frag_lengths)) if frag_lengths else 0.0
#     return total_fragments, avg_frag_len, common_count, len(gt_targets)


# if __name__ == "__main__":
#     gt_path = os.path.join(GT_DIR, f"{SEQ_ID}.txt")
#     gt_all = load_kitti(gt_path)
#     if gt_all.empty:
#         print(f"[error] GT file empty: {gt_path}")
#         raise SystemExit(1)

#     gt_targets = {tid: gt_all[gt_all['track_id'] == tid] for tid in TARGET_GT_IDS}
#     gt_targets = {k: v for k, v in gt_targets.items() if not v.empty}

#     print(f"{'chi2':>8} | {'Total Frag':>10} | {'Avg Len':>8} | {'Frag idx':>9} | {'Common':>8}")
#     print("-" * 56)

#     for th in THRESHOLDS:
#         pred_path = find_result_file(th, SEQ_ID)
#         if pred_path is None:
#             print(f"{th:>8} | No data found")
#             continue
#         pred_all = load_kitti(pred_path)
#         if pred_all.empty:
#             print(f"{th:>8} | Empty prediction file")
#             continue

#         tf, al, common, total_gt = compute_table3_stats(pred_all, gt_targets)
#         frag_idx = (tf / al) if al > 0 else 0.0
#         print(f"{th:>8} | {tf:>10} | {al:>8.1f} | {frag_idx:>9.3f} | {common}/{total_gt}")


import pandas as pd
import numpy as np
import os

# ===================== CONFIGURATION ===================== #
GT_DIR = "/home/umusa/JMODT/data/tracking/training/label_02"
RESULTS_BASE = "/home/umusa/JMODT/EagerMOT/workspace/training/centerpoint_yolo12_yolo12_val"

THRESHOLDS = ["0.352", "0.584", "1.213", "2.366", "4.108", "6.251", "7.815", "11.345"]

SEQ_ID = "0019"
TARGET_GT_IDS = [1, 4, 5, 6, 7]

MATCH_DIST = 2.0
MIN_OVERLAP = 5

# Minimum length (in frames) a predicted track must have, scene-wide, to be
# counted toward "Total Fragments" / "Avg Track Len". Without this filter,
# ByteTrack's rescue stage spawns many brief, noisy track IDs scene-wide
# that get pruned almost immediately; counting those inflates the fragment
# count well beyond what represents a meaningful tracked trajectory.
# 20 frames matches the precedent used in the SEQ 0018 script
# (create_corrected_trajectory_comparison). ADJUSTABLE -- see sensitivity
# scan printed below before trusting the final numbers.
MIN_TRACK_LENGTH = 20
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


def compute_table3_stats(pred_df, gt_targets, min_track_length=MIN_TRACK_LENGTH):
    """
    Total Fragments / Avg Track Len: WHOLE-FILE definition (every unique
    track ID in the prediction file -- this matches the original
    methodology, confirmed against the old script's own docstring:
    "Total Fragments (Unique IDs in the whole file)"), restricted to
    tracks with length >= min_track_length frames to drop short-lived
    spurious ByteTrack-rescue births before counting.

    Common: still computed against the 5 target GT objects specifically
    (avg distance < MATCH_DIST over >= MIN_OVERLAP overlapping frames) --
    unaffected by min_track_length, since it's a separate, GT-anchored
    computation.

    IDSW: for each of the 5 target GT objects, (number of distinct
    predicted track IDs matched to it) - 1, summed across all 5 objects.
    A GT object tracked under one consistent ID contributes 0; each
    additional distinct matched ID after the first is one identity switch.
    """
    if pred_df.empty:
        return {"n_tracks": 0, "avg_len": 0.0, "common": 0, "idsw": 0}

    track_lengths_all = pred_df.groupby('track_id').size()
    valid_ids = track_lengths_all[track_lengths_all >= min_track_length].index
    total_tracks = len(valid_ids)
    avg_len = float(track_lengths_all.loc[valid_ids].mean()) if total_tracks > 0 else 0.0

    common_count = 0
    idsw_total = 0
    for gt_id, gt_data in gt_targets.items():
        common_frames = pred_df[pred_df['frame'].isin(gt_data['frame'])]
        if common_frames.empty:
            continue
        matched_pids = []
        for pid in common_frames['track_id'].unique():
            ptrack = pred_df[pred_df['track_id'] == pid]
            merged = pd.merge(gt_data[['frame', 'x', 'z']], ptrack[['frame', 'x', 'z']], on='frame')
            if len(merged) < MIN_OVERLAP:
                continue
            dist = np.sqrt((merged['x_x'] - merged['x_y'])**2 + (merged['z_x'] - merged['z_y'])**2).mean()
            if dist < MATCH_DIST:
                matched_pids.append(pid)
        if matched_pids:
            common_count += 1
            idsw_total += max(0, len(matched_pids) - 1)

    return {"n_tracks": total_tracks, "avg_len": avg_len, "common": common_count, "idsw": idsw_total}


if __name__ == "__main__":
    gt_path = os.path.join(GT_DIR, f"{SEQ_ID}.txt")
    gt_all = load_kitti(gt_path)
    if gt_all.empty:
        print(f"[error] GT file empty: {gt_path}")
        raise SystemExit(1)

    gt_targets = {tid: gt_all[gt_all['track_id'] == tid] for tid in TARGET_GT_IDS}
    gt_targets = {k: v for k, v in gt_targets.items() if not v.empty}

    # ---- Sensitivity scan: how does Total Fragments change with the
    # MIN_TRACK_LENGTH cutoff? Reference chi2 = 7.815 (the fixed operating
    # point). Use this to sanity-check the chosen cutoff before trusting
    # the final table below. ----
    print("=== MIN_TRACK_LENGTH sensitivity scan (chi2=7.815) ===")
    ref_path = find_result_file("7.815", SEQ_ID)
    if ref_path is not None:
        ref_pred = load_kitti(ref_path)
        print(f"{'min_len':>8} | {'Total Frag':>10} | {'Avg Len':>8}")
        print("-" * 34)
        for cand in [1, 5, 10, 15, 20, 25, 30, 40]:
            s = compute_table3_stats(ref_pred, gt_targets, min_track_length=cand)
            print(f"{cand:>8} | {s['n_tracks']:>10} | {s['avg_len']:>8.1f}")
    else:
        print("[warn] Could not find chi2=7.815 result file for sensitivity scan.")
    print()

    # ---- Final Table III, at MIN_TRACK_LENGTH = 20 ----
    print(f"=== Table III (MIN_TRACK_LENGTH = {MIN_TRACK_LENGTH}) ===")
    print(f"{'chi2':>8} | {'Total Frag':>10} | {'Avg Len':>8} | {'Frag idx':>9} | {'IDSW':>5} | {'Common':>8}")
    print("-" * 64)

    for th in THRESHOLDS:
        pred_path = find_result_file(th, SEQ_ID)
        if pred_path is None:
            print(f"{th:>8} | No data found")
            continue
        pred_all = load_kitti(pred_path)
        if pred_all.empty:
            print(f"{th:>8} | Empty prediction file")
            continue

        stats = compute_table3_stats(pred_all, gt_targets)
        frag_idx = (stats['n_tracks'] / stats['avg_len']) if stats['avg_len'] > 0 else 0.0
        print(f"{th:>8} | {stats['n_tracks']:>10} | {stats['avg_len']:>8.1f} | {frag_idx:>9.3f} | "
              f"{stats['idsw']:>5} | {stats['common']}/{len(gt_targets)}")