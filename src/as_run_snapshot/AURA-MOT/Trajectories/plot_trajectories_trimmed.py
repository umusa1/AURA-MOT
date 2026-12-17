# # import pandas as pd
# # import numpy as np
# # import matplotlib.pyplot as plt
# # from matplotlib.lines import Line2D
# # import os

# # # ===================== CONFIGURATION ===================== #
# # GT_DIR = "/home/umusa/JMODT/data/tracking/training/label_02"
# # RESULTS_BASE = "/home/umusa/JMODT/EagerMOT/workspace/training/centerpoint_yolo12_yolo12_val"

# # THRESHOLDS = ["0.352", "0.584", "1.213", "2.366", "4.108", "6.251", "7.815", "11.345"]

# # SEQ_CONFIGS = {
# #     "0018": {"TARGET_GT_IDS": [0, 1, 2, 3, 4]},
# #     "0019": {"TARGET_GT_IDS": [1, 4, 5, 6, 7]},
# # }

# # FIG_SIZE = (32, 14)
# # COLORS = plt.cm.tab10.colors

# # MATCH_DIST = 2.0
# # MIN_OVERLAP = 5

# # OUTPUT_DIR = "/home/umusa/JMODT/EagerMOT/Trajectories/new_figures"
# # os.makedirs(OUTPUT_DIR, exist_ok=True)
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
# #     # NOTE: no class filter -- mirrors the original script exactly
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


# # def get_global_stats(pred_df, gt_targets):
# #     if pred_df.empty:
# #         return {"n_tracks": 0, "avg_len": 0, "common": 0}
# #     unique_ids = pred_df['track_id'].unique()
# #     total_tracks = len(unique_ids)
# #     track_lengths = pred_df.groupby('track_id').size()
# #     avg_len = track_lengths.mean() if total_tracks > 0 else 0

# #     common_count = 0
# #     for gt_id, gt_data in gt_targets.items():
# #         common_frames = pred_df[pred_df['frame'].isin(gt_data['frame'])]
# #         if common_frames.empty:
# #             continue
# #         for pid in common_frames['track_id'].unique():
# #             ptrack = pred_df[pred_df['track_id'] == pid]
# #             merged = pd.merge(gt_data[['frame', 'x', 'z']], ptrack[['frame', 'x', 'z']], on='frame')
# #             if len(merged) >= MIN_OVERLAP:
# #                 dist = np.sqrt((merged['x_x'] - merged['x_y'])**2 + (merged['z_x'] - merged['z_y'])**2).mean()
# #                 if dist < MATCH_DIST:
# #                     common_count += 1
# #                     break
# #     return {"n_tracks": total_tracks, "avg_len": avg_len, "common": common_count}


# # PLOT_DIST = 3.0  # per-frame distance tolerance for plotting (slightly looser than MATCH_DIST)


# # def get_plot_matches(gt_targets, pred_df):
# #     # NOTE: a track only needs to average < MATCH_DIST over >= MIN_OVERLAP
# #     # frames to count as a "match" for stats purposes, but that average can
# #     # hide long excursions (e.g. after an ID switch) that happen while the
# #     # GT object is still alive. For plotting, we additionally restrict each
# #     # matched fragment to only the individual frames where it is actually
# #     # close to GT (< PLOT_DIST) at that specific frame, so wandering
# #     # excursions get dropped rather than drawn across the whole map.
# #     matches_map = {}
# #     for gt_id, gt_data in gt_targets.items():
# #         matches_map[gt_id] = []
# #         if pred_df.empty:
# #             continue
# #         common_frames = pred_df[pred_df['frame'].isin(gt_data['frame'])]
# #         for pid in common_frames['track_id'].unique():
# #             ptrack = pred_df[pred_df['track_id'] == pid]
# #             merged = pd.merge(gt_data[['frame', 'x', 'z']], ptrack[['frame', 'x', 'z']], on='frame')
# #             if len(merged) < MIN_OVERLAP:
# #                 continue
# #             per_frame_dist = np.sqrt((merged['x_x'] - merged['x_y'])**2 + (merged['z_x'] - merged['z_y'])**2)
# #             avg_dist = per_frame_dist.mean()
# #             if avg_dist < MATCH_DIST:
# #                 close = merged[per_frame_dist < PLOT_DIST].sort_values('frame')
# #                 trimmed = close[['frame', 'x_y', 'z_y']].rename(columns={'x_y': 'x', 'z_y': 'z'})
# #                 if len(trimmed) >= 2:
# #                     matches_map[gt_id].append(trimmed)
# #     return matches_map


# # def plot_sequence(seq_id):
# #     cfg = SEQ_CONFIGS[seq_id]
# #     TARGET_GT_IDS = cfg["TARGET_GT_IDS"]

# #     print(f"--- Processing Seq {seq_id} (old logic, new chi2 values) ---")

# #     gt_path = os.path.join(GT_DIR, f"{seq_id}.txt")
# #     gt_all = load_kitti(gt_path)
# #     if gt_all.empty:
# #         print(f"[error] GT file empty: {gt_path}")
# #         return

# #     gt_targets = {tid: gt_all[gt_all['track_id'] == tid] for tid in TARGET_GT_IDS}
# #     gt_targets = {k: v for k, v in gt_targets.items() if not v.empty}
# #     gt_color_map = {tid: COLORS[i % len(COLORS)] for i, tid in enumerate(gt_targets.keys())}

# #     all_x, all_z = [], []
# #     for gt_data in gt_targets.values():
# #         all_x.extend(gt_data['x'].tolist())
# #         all_z.extend(gt_data['z'].tolist())

# #     min_x, max_x = min(all_x), max(all_x)
# #     min_z, max_z = min(all_z), max(all_z)
# #     range_x = max_x - min_x
# #     range_z = max_z - min_z

# #     target_aspect = 1.0
# #     if range_x < range_z * target_aspect:
# #         center_x = (max_x + min_x) / 2
# #         half_width = (range_z * target_aspect) / 2
# #         xlim = (center_x - half_width, center_x + half_width)
# #         ylim = (min_z - (range_z * 0.05), max_z + (range_z * 0.05))
# #     else:
# #         margin_x = range_x * 0.1
# #         margin_z = range_z * 0.1
# #         xlim = (min_x - margin_x, max_x + margin_x)
# #         ylim = (min_z - margin_z, max_z + margin_z)

# #     fig, axes = plt.subplots(2, 4, figsize=FIG_SIZE, constrained_layout=True)
# #     axes = axes.flatten()

# #     for idx, th in enumerate(THRESHOLDS):
# #         ax = axes[idx]
# #         if idx >= len(axes):
# #             break

# #         pred_path = find_result_file(th, seq_id)

# #         if pred_path is None:
# #             ax.set_title(f"$\\chi^2$={th}\nNo Data", fontsize=20)
# #             ax.set_xlim(xlim); ax.set_ylim(ylim)
# #             ax.grid(True, linestyle=':', alpha=0.6)
# #             continue

# #         print(f"Processing {th}...")
# #         pred_all = load_kitti(pred_path)

# #         if pred_all.empty:
# #             ax.set_title(f"$\\chi^2$={th}\nNo Data", fontsize=20)
# #             ax.set_xlim(xlim); ax.set_ylim(ylim)
# #             ax.grid(True, linestyle=':', alpha=0.6)
# #             continue

# #         stats = get_global_stats(pred_all, gt_targets)
# #         matches_map = get_plot_matches(gt_targets, pred_all)

# #         for gt_id, gt_data in gt_targets.items():
# #             color = gt_color_map[gt_id]
# #             ax.plot(gt_data['x'], gt_data['z'], color=color, linewidth=10, alpha=0.3, zorder=1)
# #             ax.plot(gt_data.iloc[0]['x'], gt_data.iloc[0]['z'], 'o', color=color, markersize=10, alpha=0.4)

# #             if gt_id in matches_map:
# #                 for frag in matches_map[gt_id]:
# #                     ax.plot(frag['x'], frag['z'], color=color, linewidth=3, linestyle='-', alpha=1.0, zorder=2)
# #                     ax.scatter(frag.iloc[-1]['x'], frag.iloc[-1]['z'], s=50, color=color, marker='x', zorder=3)

# #         title_str = (f"$\\chi^2$ = {th}\n"
# #                      f"{stats['n_tracks']} tracks | Avg: {stats['avg_len']:.0f} frames\n"
# #                      f"{stats['common']}/{len(gt_targets)} common objects")

# #         ax.set_title(title_str, fontsize=18, fontweight='bold', pad=10)

# #         if idx >= 4:
# #             ax.set_xlabel("Lateral (x) [m]", fontsize=16)
# #         if idx % 4 == 0:
# #             ax.set_ylabel("Forward (z) [m]", fontsize=16)

# #         ax.tick_params(axis='both', which='major', labelsize=14)
# #         ax.grid(True, linestyle=':', alpha=0.6)
# #         ax.set_xlim(xlim)
# #         ax.set_ylim(ylim)

# #     legend_elements = [
# #         Line2D([0], [0], color='gray', lw=10, alpha=0.4, label='Ground Truth (Ref)'),
# #         Line2D([0], [0], color='gray', lw=3, linestyle='-', label='Prediction (Frag)'),
# #         Line2D([0], [0], color='black', marker='x', linestyle='None', label='Fragment Break'),
# #     ]
# #     for i, gt_id in enumerate(TARGET_GT_IDS):
# #         if gt_id in gt_color_map:
# #             color = gt_color_map[gt_id]
# #             legend_elements.append(Line2D([0], [0], color=color, lw=5, label=f'Object {i+1}'))

# #     fig.legend(handles=legend_elements, loc='upper center', ncol=4, fontsize=16, bbox_to_anchor=(0.5, 0.0))

# #     out_path = os.path.join(OUTPUT_DIR, f"seq_{seq_id}_trajectory_comparison_TRIMMED.png")
# #     plt.savefig(out_path, dpi=300, bbox_inches='tight')
# #     print(f"Saved: {out_path}")
# #     plt.close()


# # if __name__ == "__main__":
# #     for seq in ["0018", "0019"]:
# #         plot_sequence(seq)



# import pandas as pd
# import numpy as np
# import matplotlib.pyplot as plt
# from matplotlib.lines import Line2D
# import os

# # ===================== CONFIGURATION ===================== #
# GT_DIR = "/home/umusa/JMODT/data/tracking/training/label_02"
# RESULTS_BASE = "/home/umusa/JMODT/EagerMOT/workspace/training/centerpoint_yolo12_yolo12_val"

# THRESHOLDS = ["0.352", "0.584", "1.213", "2.366", "4.108", "6.251", "7.815", "11.345"]

# SEQ_CONFIGS = {
#     "0018": {"TARGET_GT_IDS": [0, 1, 2, 3, 4]},
#     "0019": {"TARGET_GT_IDS": [1, 4, 5, 6, 7]},
# }

# FIG_SIZE = (32, 14)
# COLORS = plt.cm.tab10.colors

# MATCH_DIST = 2.0
# MIN_OVERLAP = 5

# OUTPUT_DIR = "/home/umusa/JMODT/EagerMOT/Trajectories/new_figures"
# os.makedirs(OUTPUT_DIR, exist_ok=True)
# # ========================================================= #


# def find_result_file(tau_str, seq_id):
#     tau_float = float(tau_str)
#     for fmt in [tau_str, f"{tau_float:.4f}", f"{tau_float:.3f}", str(tau_float)]:
#         folder = os.path.join(
#             RESULTS_BASE,
#             "tracking_det_0.0_0.0_seg_0.0_0.0_bbox_0.3_0.2_kf_maha_hybrid_"
#             "0.1_0.3_a5_12_h2_3_2d_age_5_12_chi2_" + fmt +
#             "_bt_ON_mlpc_[0.6_0.75]_cleaning_0_3d"
#         )
#         if os.path.isdir(folder):
#             path = os.path.join(folder, seq_id + ".txt")
#             if os.path.exists(path):
#                 return path
#     return None


# def load_kitti(path):
#     # NOTE: no class filter -- mirrors the original script exactly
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


# def get_global_stats(pred_df, gt_targets):
#     """
#     Restricted to the target GT objects only (NOT the whole scene's track
#     population). total_fragments = sum across the GT objects of how many
#     distinct predicted track IDs matched each one (avg dist < MATCH_DIST
#     over >= MIN_OVERLAP overlapping frames). avg_len = mean length (in
#     overlapping frames) across all of those matched fragments. This
#     mirrors the Table III statistic exactly, rather than averaging over
#     every track ID in the whole scene (the earlier bug: n_tracks was
#     counting all ~300-400 distractor tracks in the scene, not just the
#     fragments belonging to the 5 target objects).
#     """
#     if pred_df.empty:
#         return {"n_tracks": 0, "avg_len": 0, "common": 0}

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

#     avg_len = float(np.mean(frag_lengths)) if frag_lengths else 0.0
#     return {"n_tracks": total_fragments, "avg_len": avg_len, "common": common_count}


# PLOT_DIST = 3.0  # per-frame distance tolerance for plotting (slightly looser than MATCH_DIST)


# def get_plot_matches(gt_targets, pred_df):
#     # NOTE: a track only needs to average < MATCH_DIST over >= MIN_OVERLAP
#     # frames to count as a "match" for stats purposes, but that average can
#     # hide long excursions (e.g. after an ID switch) that happen while the
#     # GT object is still alive. For plotting, we additionally restrict each
#     # matched fragment to only the individual frames where it is actually
#     # close to GT (< PLOT_DIST) at that specific frame, so wandering
#     # excursions get dropped rather than drawn across the whole map.
#     matches_map = {}
#     for gt_id, gt_data in gt_targets.items():
#         matches_map[gt_id] = []
#         if pred_df.empty:
#             continue
#         common_frames = pred_df[pred_df['frame'].isin(gt_data['frame'])]
#         for pid in common_frames['track_id'].unique():
#             ptrack = pred_df[pred_df['track_id'] == pid]
#             merged = pd.merge(gt_data[['frame', 'x', 'z']], ptrack[['frame', 'x', 'z']], on='frame')
#             if len(merged) < MIN_OVERLAP:
#                 continue
#             per_frame_dist = np.sqrt((merged['x_x'] - merged['x_y'])**2 + (merged['z_x'] - merged['z_y'])**2)
#             avg_dist = per_frame_dist.mean()
#             if avg_dist < MATCH_DIST:
#                 close = merged[per_frame_dist < PLOT_DIST].sort_values('frame')
#                 trimmed = close[['frame', 'x_y', 'z_y']].rename(columns={'x_y': 'x', 'z_y': 'z'})
#                 if len(trimmed) >= 2:
#                     matches_map[gt_id].append(trimmed)
#     return matches_map


# def plot_sequence(seq_id):
#     cfg = SEQ_CONFIGS[seq_id]
#     TARGET_GT_IDS = cfg["TARGET_GT_IDS"]

#     print(f"--- Processing Seq {seq_id} (old logic, new chi2 values) ---")

#     gt_path = os.path.join(GT_DIR, f"{seq_id}.txt")
#     gt_all = load_kitti(gt_path)
#     if gt_all.empty:
#         print(f"[error] GT file empty: {gt_path}")
#         return

#     gt_targets = {tid: gt_all[gt_all['track_id'] == tid] for tid in TARGET_GT_IDS}
#     gt_targets = {k: v for k, v in gt_targets.items() if not v.empty}
#     gt_color_map = {tid: COLORS[i % len(COLORS)] for i, tid in enumerate(gt_targets.keys())}

#     all_x, all_z = [], []
#     for gt_data in gt_targets.values():
#         all_x.extend(gt_data['x'].tolist())
#         all_z.extend(gt_data['z'].tolist())

#     min_x, max_x = min(all_x), max(all_x)
#     min_z, max_z = min(all_z), max(all_z)
#     range_x = max_x - min_x
#     range_z = max_z - min_z

#     target_aspect = 1.0
#     if range_x < range_z * target_aspect:
#         center_x = (max_x + min_x) / 2
#         half_width = (range_z * target_aspect) / 2
#         xlim = (center_x - half_width, center_x + half_width)
#         ylim = (min_z - (range_z * 0.05), max_z + (range_z * 0.05))
#     else:
#         margin_x = range_x * 0.1
#         margin_z = range_z * 0.1
#         xlim = (min_x - margin_x, max_x + margin_x)
#         ylim = (min_z - margin_z, max_z + margin_z)

#     fig, axes = plt.subplots(2, 4, figsize=FIG_SIZE, constrained_layout=True)
#     axes = axes.flatten()

#     for idx, th in enumerate(THRESHOLDS):
#         ax = axes[idx]
#         if idx >= len(axes):
#             break

#         pred_path = find_result_file(th, seq_id)

#         if pred_path is None:
#             ax.set_title(f"$\\chi^2$={th}\nNo Data", fontsize=20)
#             ax.set_xlim(xlim); ax.set_ylim(ylim)
#             ax.grid(True, linestyle=':', alpha=0.6)
#             continue

#         print(f"Processing {th}...")
#         pred_all = load_kitti(pred_path)

#         if pred_all.empty:
#             ax.set_title(f"$\\chi^2$={th}\nNo Data", fontsize=20)
#             ax.set_xlim(xlim); ax.set_ylim(ylim)
#             ax.grid(True, linestyle=':', alpha=0.6)
#             continue

#         stats = get_global_stats(pred_all, gt_targets)
#         matches_map = get_plot_matches(gt_targets, pred_all)

#         for gt_id, gt_data in gt_targets.items():
#             color = gt_color_map[gt_id]
#             ax.plot(gt_data['x'], gt_data['z'], color=color, linewidth=10, alpha=0.3, zorder=1)
#             ax.plot(gt_data.iloc[0]['x'], gt_data.iloc[0]['z'], 'o', color=color, markersize=10, alpha=0.4)

#             if gt_id in matches_map:
#                 for frag in matches_map[gt_id]:
#                     ax.plot(frag['x'], frag['z'], color=color, linewidth=3, linestyle='-', alpha=1.0, zorder=2)
#                     ax.scatter(frag.iloc[-1]['x'], frag.iloc[-1]['z'], s=50, color=color, marker='x', zorder=3)

#         title_str = (f"$\\chi^2$ = {th}\n"
#                      f"{stats['n_tracks']} tracks | Avg: {stats['avg_len']:.0f} frames\n"
#                      f"{stats['common']}/{len(gt_targets)} common objects")

#         ax.set_title(title_str, fontsize=18, fontweight='bold', pad=10)

#         if idx >= 4:
#             ax.set_xlabel("Lateral (x) [m]", fontsize=16)
#         if idx % 4 == 0:
#             ax.set_ylabel("Forward (z) [m]", fontsize=16)

#         ax.tick_params(axis='both', which='major', labelsize=14)
#         ax.grid(True, linestyle=':', alpha=0.6)
#         ax.set_xlim(xlim)
#         ax.set_ylim(ylim)

#     legend_elements = [
#         Line2D([0], [0], color='gray', lw=10, alpha=0.4, label='Ground Truth (Ref)'),
#         Line2D([0], [0], color='gray', lw=3, linestyle='-', label='Prediction (Frag)'),
#         Line2D([0], [0], color='black', marker='x', linestyle='None', label='Fragment Break'),
#     ]
#     for i, gt_id in enumerate(TARGET_GT_IDS):
#         if gt_id in gt_color_map:
#             color = gt_color_map[gt_id]
#             legend_elements.append(Line2D([0], [0], color=color, lw=5, label=f'Object {i+1}'))

#     fig.legend(handles=legend_elements, loc='upper center', ncol=4, fontsize=16, bbox_to_anchor=(0.5, 0.0))

#     out_path = os.path.join(OUTPUT_DIR, f"seq_{seq_id}_trajectory_comparison_TRIMMED.png")
#     plt.savefig(out_path, dpi=300, bbox_inches='tight')
#     print(f"Saved: {out_path}")
#     plt.close()


# if __name__ == "__main__":
#     for seq in ["0018", "0019"]:
#         plot_sequence(seq)


# import pandas as pd
# import numpy as np
# import matplotlib.pyplot as plt
# from matplotlib.lines import Line2D
# import os

# # ===================== CONFIGURATION ===================== #
# GT_DIR = "/home/umusa/JMODT/data/tracking/training/label_02"
# RESULTS_BASE = "/home/umusa/JMODT/EagerMOT/workspace/training/centerpoint_yolo12_yolo12_val"

# THRESHOLDS = ["0.352", "0.584", "1.213", "2.366", "4.108", "6.251", "7.815", "11.345"]

# SEQ_CONFIGS = {
#     "0018": {"TARGET_GT_IDS": [0, 1, 2, 3, 4]},
#     "0019": {"TARGET_GT_IDS": [1, 4, 5, 6, 7]},
# }

# FIG_SIZE = (32, 14)
# COLORS = plt.cm.tab10.colors

# MATCH_DIST = 2.0
# MIN_OVERLAP = 5

# OUTPUT_DIR = "/home/umusa/JMODT/EagerMOT/Trajectories/new_figures"
# os.makedirs(OUTPUT_DIR, exist_ok=True)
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
#     # NOTE: no class filter -- mirrors the original script exactly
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


# def get_global_stats(pred_df, gt_targets):
#     """
#     Calculates statistics to MATCH TABLE III (Global Counts), per the
#     original methodology: Total Fragments = every unique track ID in the
#     whole prediction file (not restricted to the 5 target GT objects).
#     Avg Track Len = mean length across all of those track IDs. Common
#     is still computed against the 5 target objects specifically.
#     """
#     if pred_df.empty:
#         return {"n_tracks": 0, "avg_len": 0, "common": 0}
#     unique_ids = pred_df['track_id'].unique()
#     total_tracks = len(unique_ids)
#     track_lengths = pred_df.groupby('track_id').size()
#     avg_len = track_lengths.mean() if total_tracks > 0 else 0

#     common_count = 0
#     for gt_id, gt_data in gt_targets.items():
#         common_frames = pred_df[pred_df['frame'].isin(gt_data['frame'])]
#         if common_frames.empty:
#             continue
#         for pid in common_frames['track_id'].unique():
#             ptrack = pred_df[pred_df['track_id'] == pid]
#             merged = pd.merge(gt_data[['frame', 'x', 'z']], ptrack[['frame', 'x', 'z']], on='frame')
#             if len(merged) >= MIN_OVERLAP:
#                 dist = np.sqrt((merged['x_x'] - merged['x_y'])**2 + (merged['z_x'] - merged['z_y'])**2).mean()
#                 if dist < MATCH_DIST:
#                     common_count += 1
#                     break
#     return {"n_tracks": total_tracks, "avg_len": avg_len, "common": common_count}


# PLOT_DIST = 3.0  # per-frame distance tolerance for plotting (slightly looser than MATCH_DIST)


# def get_plot_matches(gt_targets, pred_df):
#     # NOTE: a track only needs to average < MATCH_DIST over >= MIN_OVERLAP
#     # frames to count as a "match" for stats purposes, but that average can
#     # hide long excursions (e.g. after an ID switch) that happen while the
#     # GT object is still alive. For plotting, we additionally restrict each
#     # matched fragment to only the individual frames where it is actually
#     # close to GT (< PLOT_DIST) at that specific frame, so wandering
#     # excursions get dropped rather than drawn across the whole map.
#     matches_map = {}
#     for gt_id, gt_data in gt_targets.items():
#         matches_map[gt_id] = []
#         if pred_df.empty:
#             continue
#         common_frames = pred_df[pred_df['frame'].isin(gt_data['frame'])]
#         for pid in common_frames['track_id'].unique():
#             ptrack = pred_df[pred_df['track_id'] == pid]
#             merged = pd.merge(gt_data[['frame', 'x', 'z']], ptrack[['frame', 'x', 'z']], on='frame')
#             if len(merged) < MIN_OVERLAP:
#                 continue
#             per_frame_dist = np.sqrt((merged['x_x'] - merged['x_y'])**2 + (merged['z_x'] - merged['z_y'])**2)
#             avg_dist = per_frame_dist.mean()
#             if avg_dist < MATCH_DIST:
#                 close = merged[per_frame_dist < PLOT_DIST].sort_values('frame')
#                 trimmed = close[['frame', 'x_y', 'z_y']].rename(columns={'x_y': 'x', 'z_y': 'z'})
#                 if len(trimmed) >= 2:
#                     matches_map[gt_id].append(trimmed)
#     return matches_map


# def plot_sequence(seq_id):
#     cfg = SEQ_CONFIGS[seq_id]
#     TARGET_GT_IDS = cfg["TARGET_GT_IDS"]

#     print(f"--- Processing Seq {seq_id} (old logic, new chi2 values) ---")

#     gt_path = os.path.join(GT_DIR, f"{seq_id}.txt")
#     gt_all = load_kitti(gt_path)
#     if gt_all.empty:
#         print(f"[error] GT file empty: {gt_path}")
#         return

#     gt_targets = {tid: gt_all[gt_all['track_id'] == tid] for tid in TARGET_GT_IDS}
#     gt_targets = {k: v for k, v in gt_targets.items() if not v.empty}
#     gt_color_map = {tid: COLORS[i % len(COLORS)] for i, tid in enumerate(gt_targets.keys())}

#     all_x, all_z = [], []
#     for gt_data in gt_targets.values():
#         all_x.extend(gt_data['x'].tolist())
#         all_z.extend(gt_data['z'].tolist())

#     min_x, max_x = min(all_x), max(all_x)
#     min_z, max_z = min(all_z), max(all_z)
#     range_x = max_x - min_x
#     range_z = max_z - min_z

#     target_aspect = 1.0
#     if range_x < range_z * target_aspect:
#         center_x = (max_x + min_x) / 2
#         half_width = (range_z * target_aspect) / 2
#         xlim = (center_x - half_width, center_x + half_width)
#         ylim = (min_z - (range_z * 0.05), max_z + (range_z * 0.05))
#     else:
#         margin_x = range_x * 0.1
#         margin_z = range_z * 0.1
#         xlim = (min_x - margin_x, max_x + margin_x)
#         ylim = (min_z - margin_z, max_z + margin_z)

#     fig, axes = plt.subplots(2, 4, figsize=FIG_SIZE, constrained_layout=True)
#     axes = axes.flatten()

#     for idx, th in enumerate(THRESHOLDS):
#         ax = axes[idx]
#         if idx >= len(axes):
#             break

#         pred_path = find_result_file(th, seq_id)

#         if pred_path is None:
#             ax.set_title(f"$\\chi^2$={th}\nNo Data", fontsize=20)
#             ax.set_xlim(xlim); ax.set_ylim(ylim)
#             ax.grid(True, linestyle=':', alpha=0.6)
#             continue

#         print(f"Processing {th}...")
#         pred_all = load_kitti(pred_path)

#         if pred_all.empty:
#             ax.set_title(f"$\\chi^2$={th}\nNo Data", fontsize=20)
#             ax.set_xlim(xlim); ax.set_ylim(ylim)
#             ax.grid(True, linestyle=':', alpha=0.6)
#             continue

#         stats = get_global_stats(pred_all, gt_targets)
#         matches_map = get_plot_matches(gt_targets, pred_all)

#         for gt_id, gt_data in gt_targets.items():
#             color = gt_color_map[gt_id]
#             ax.plot(gt_data['x'], gt_data['z'], color=color, linewidth=10, alpha=0.3, zorder=1)
#             ax.plot(gt_data.iloc[0]['x'], gt_data.iloc[0]['z'], 'o', color=color, markersize=10, alpha=0.4)

#             if gt_id in matches_map:
#                 for frag in matches_map[gt_id]:
#                     ax.plot(frag['x'], frag['z'], color=color, linewidth=3, linestyle='-', alpha=1.0, zorder=2)
#                     ax.scatter(frag.iloc[-1]['x'], frag.iloc[-1]['z'], s=50, color=color, marker='x', zorder=3)

#         title_str = (f"$\\chi^2$ = {th}\n"
#                      f"{stats['n_tracks']} tracks | Avg: {stats['avg_len']:.0f} frames\n"
#                      f"{stats['common']}/{len(gt_targets)} common objects")

#         ax.set_title(title_str, fontsize=18, fontweight='bold', pad=10)

#         if idx >= 4:
#             ax.set_xlabel("Lateral (x) [m]", fontsize=16)
#         if idx % 4 == 0:
#             ax.set_ylabel("Forward (z) [m]", fontsize=16)

#         ax.tick_params(axis='both', which='major', labelsize=14)
#         ax.grid(True, linestyle=':', alpha=0.6)
#         ax.set_xlim(xlim)
#         ax.set_ylim(ylim)

#     legend_elements = [
#         Line2D([0], [0], color='gray', lw=10, alpha=0.4, label='Ground Truth (Ref)'),
#         Line2D([0], [0], color='gray', lw=3, linestyle='-', label='Prediction (Frag)'),
#         Line2D([0], [0], color='black', marker='x', linestyle='None', label='Fragment Break'),
#     ]
#     for i, gt_id in enumerate(TARGET_GT_IDS):
#         if gt_id in gt_color_map:
#             color = gt_color_map[gt_id]
#             legend_elements.append(Line2D([0], [0], color=color, lw=5, label=f'Object {i+1}'))

#     fig.legend(handles=legend_elements, loc='upper center', ncol=4, fontsize=16, bbox_to_anchor=(0.5, 0.0))

#     out_path = os.path.join(OUTPUT_DIR, f"seq_{seq_id}_trajectory_comparison_TRIMMED.png")
#     plt.savefig(out_path, dpi=300, bbox_inches='tight')
#     print(f"Saved: {out_path}")
#     plt.close()


# if __name__ == "__main__":
#     for seq in ["0018", "0019"]:
#         plot_sequence(seq)



# import pandas as pd
# import numpy as np
# import matplotlib.pyplot as plt
# from matplotlib.lines import Line2D
# import os

# # ===================== CONFIGURATION ===================== #
# GT_DIR = "/home/umusa/JMODT/data/tracking/training/label_02"
# RESULTS_BASE = "/home/umusa/JMODT/EagerMOT/workspace/training/centerpoint_yolo12_yolo12_val"

# THRESHOLDS = ["0.352", "0.584", "1.213", "2.366", "4.108", "6.251", "7.815", "11.345"]

# SEQ_CONFIGS = {
#     "0018": {"TARGET_GT_IDS": [0, 1, 2, 3, 4]},
#     "0019": {"TARGET_GT_IDS": [1, 4, 5, 6, 7]},
# }

# FIG_SIZE = (32, 14)
# COLORS = plt.cm.tab10.colors

# MATCH_DIST = 2.0
# MIN_OVERLAP = 5

# # Must match compute_table3_stats.py exactly, so figure titles agree with
# # Table III. See that script for the rationale (drops short-lived,
# # spurious ByteTrack-rescue track IDs before counting).
# MIN_TRACK_LENGTH = 20

# OUTPUT_DIR = "/home/umusa/JMODT/EagerMOT/Trajectories/new_figures"
# os.makedirs(OUTPUT_DIR, exist_ok=True)
# # ========================================================= #


# def find_result_file(tau_str, seq_id):
#     tau_float = float(tau_str)
#     for fmt in [tau_str, f"{tau_float:.4f}", f"{tau_float:.3f}", str(tau_float)]:
#         folder = os.path.join(
#             RESULTS_BASE,
#             "tracking_det_0.0_0.0_seg_0.0_0.0_bbox_0.3_0.2_kf_maha_hybrid_"
#             "0.1_0.3_a5_12_h2_3_2d_age_5_12_chi2_" + fmt +
#             "_bt_ON_mlpc_[0.6_0.75]_cleaning_0_3d"
#         )
#         if os.path.isdir(folder):
#             path = os.path.join(folder, seq_id + ".txt")
#             if os.path.exists(path):
#                 return path
#     return None


# def load_kitti(path):
#     # NOTE: no class filter -- mirrors the original script exactly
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


# def get_global_stats(pred_df, gt_targets, min_track_length=MIN_TRACK_LENGTH):
#     """
#     Calculates statistics to MATCH TABLE III (Global Counts), per the
#     original methodology: Total Fragments = every unique track ID in the
#     whole prediction file (not restricted to the 5 target GT objects),
#     restricted to tracks with length >= min_track_length frames to drop
#     short-lived spurious ByteTrack-rescue births before counting -- same
#     filter as compute_table3_stats.py. Avg Track Len = mean length across
#     those filtered track IDs. Common is still computed against the 5
#     target objects specifically.
#     """
#     if pred_df.empty:
#         return {"n_tracks": 0, "avg_len": 0, "common": 0}
#     track_lengths_all = pred_df.groupby('track_id').size()
#     valid_ids = track_lengths_all[track_lengths_all >= min_track_length].index
#     total_tracks = len(valid_ids)
#     avg_len = track_lengths_all.loc[valid_ids].mean() if total_tracks > 0 else 0

#     common_count = 0
#     for gt_id, gt_data in gt_targets.items():
#         common_frames = pred_df[pred_df['frame'].isin(gt_data['frame'])]
#         if common_frames.empty:
#             continue
#         for pid in common_frames['track_id'].unique():
#             ptrack = pred_df[pred_df['track_id'] == pid]
#             merged = pd.merge(gt_data[['frame', 'x', 'z']], ptrack[['frame', 'x', 'z']], on='frame')
#             if len(merged) >= MIN_OVERLAP:
#                 dist = np.sqrt((merged['x_x'] - merged['x_y'])**2 + (merged['z_x'] - merged['z_y'])**2).mean()
#                 if dist < MATCH_DIST:
#                     common_count += 1
#                     break
#     return {"n_tracks": total_tracks, "avg_len": avg_len, "common": common_count}


# PLOT_DIST = 3.0  # per-frame distance tolerance for plotting (slightly looser than MATCH_DIST)


# def get_plot_matches(gt_targets, pred_df):
#     # NOTE: a track only needs to average < MATCH_DIST over >= MIN_OVERLAP
#     # frames to count as a "match" for stats purposes, but that average can
#     # hide long excursions (e.g. after an ID switch) that happen while the
#     # GT object is still alive. For plotting, we additionally restrict each
#     # matched fragment to only the individual frames where it is actually
#     # close to GT (< PLOT_DIST) at that specific frame, so wandering
#     # excursions get dropped rather than drawn across the whole map.
#     matches_map = {}
#     for gt_id, gt_data in gt_targets.items():
#         matches_map[gt_id] = []
#         if pred_df.empty:
#             continue
#         common_frames = pred_df[pred_df['frame'].isin(gt_data['frame'])]
#         for pid in common_frames['track_id'].unique():
#             ptrack = pred_df[pred_df['track_id'] == pid]
#             merged = pd.merge(gt_data[['frame', 'x', 'z']], ptrack[['frame', 'x', 'z']], on='frame')
#             if len(merged) < MIN_OVERLAP:
#                 continue
#             per_frame_dist = np.sqrt((merged['x_x'] - merged['x_y'])**2 + (merged['z_x'] - merged['z_y'])**2)
#             avg_dist = per_frame_dist.mean()
#             if avg_dist < MATCH_DIST:
#                 close = merged[per_frame_dist < PLOT_DIST].sort_values('frame')
#                 trimmed = close[['frame', 'x_y', 'z_y']].rename(columns={'x_y': 'x', 'z_y': 'z'})
#                 if len(trimmed) >= 2:
#                     matches_map[gt_id].append(trimmed)
#     return matches_map


# def plot_sequence(seq_id):
#     cfg = SEQ_CONFIGS[seq_id]
#     TARGET_GT_IDS = cfg["TARGET_GT_IDS"]

#     print(f"--- Processing Seq {seq_id} (old logic, new chi2 values) ---")

#     gt_path = os.path.join(GT_DIR, f"{seq_id}.txt")
#     gt_all = load_kitti(gt_path)
#     if gt_all.empty:
#         print(f"[error] GT file empty: {gt_path}")
#         return

#     gt_targets = {tid: gt_all[gt_all['track_id'] == tid] for tid in TARGET_GT_IDS}
#     gt_targets = {k: v for k, v in gt_targets.items() if not v.empty}
#     gt_color_map = {tid: COLORS[i % len(COLORS)] for i, tid in enumerate(gt_targets.keys())}

#     all_x, all_z = [], []
#     for gt_data in gt_targets.values():
#         all_x.extend(gt_data['x'].tolist())
#         all_z.extend(gt_data['z'].tolist())

#     min_x, max_x = min(all_x), max(all_x)
#     min_z, max_z = min(all_z), max(all_z)
#     range_x = max_x - min_x
#     range_z = max_z - min_z

#     target_aspect = 1.0
#     if range_x < range_z * target_aspect:
#         center_x = (max_x + min_x) / 2
#         half_width = (range_z * target_aspect) / 2
#         xlim = (center_x - half_width, center_x + half_width)
#         ylim = (min_z - (range_z * 0.05), max_z + (range_z * 0.05))
#     else:
#         margin_x = range_x * 0.1
#         margin_z = range_z * 0.1
#         xlim = (min_x - margin_x, max_x + margin_x)
#         ylim = (min_z - margin_z, max_z + margin_z)

#     fig, axes = plt.subplots(2, 4, figsize=FIG_SIZE, constrained_layout=True)
#     axes = axes.flatten()

#     for idx, th in enumerate(THRESHOLDS):
#         ax = axes[idx]
#         if idx >= len(axes):
#             break

#         pred_path = find_result_file(th, seq_id)

#         if pred_path is None:
#             ax.set_title(f"$\\chi^2$={th}\nNo Data", fontsize=20)
#             ax.set_xlim(xlim); ax.set_ylim(ylim)
#             ax.grid(True, linestyle=':', alpha=0.6)
#             continue

#         print(f"Processing {th}...")
#         pred_all = load_kitti(pred_path)

#         if pred_all.empty:
#             ax.set_title(f"$\\chi^2$={th}\nNo Data", fontsize=20)
#             ax.set_xlim(xlim); ax.set_ylim(ylim)
#             ax.grid(True, linestyle=':', alpha=0.6)
#             continue

#         stats = get_global_stats(pred_all, gt_targets)
#         matches_map = get_plot_matches(gt_targets, pred_all)

#         for gt_id, gt_data in gt_targets.items():
#             color = gt_color_map[gt_id]
#             ax.plot(gt_data['x'], gt_data['z'], color=color, linewidth=10, alpha=0.3, zorder=1)
#             ax.plot(gt_data.iloc[0]['x'], gt_data.iloc[0]['z'], 'o', color=color, markersize=10, alpha=0.4)

#             if gt_id in matches_map:
#                 for frag in matches_map[gt_id]:
#                     ax.plot(frag['x'], frag['z'], color=color, linewidth=3, linestyle='-', alpha=1.0, zorder=2)
#                     ax.scatter(frag.iloc[-1]['x'], frag.iloc[-1]['z'], s=50, color=color, marker='x', zorder=3)

#         title_str = (f"$\\chi^2$ = {th}\n"
#                      f"{stats['n_tracks']} tracks | Avg: {stats['avg_len']:.0f} frames\n"
#                      f"{stats['common']}/{len(gt_targets)} common objects")

#         ax.set_title(title_str, fontsize=18, fontweight='bold', pad=10)

#         if idx >= 4:
#             ax.set_xlabel("Lateral (x) [m]", fontsize=16)
#         if idx % 4 == 0:
#             ax.set_ylabel("Forward (z) [m]", fontsize=16)

#         ax.tick_params(axis='both', which='major', labelsize=14)
#         ax.grid(True, linestyle=':', alpha=0.6)
#         ax.set_xlim(xlim)
#         ax.set_ylim(ylim)

#     legend_elements = [
#         Line2D([0], [0], color='gray', lw=10, alpha=0.4, label='Ground Truth (Ref)'),
#         Line2D([0], [0], color='gray', lw=3, linestyle='-', label='Prediction (Frag)'),
#         Line2D([0], [0], color='black', marker='x', linestyle='None', label='Fragment Break'),
#     ]
#     for i, gt_id in enumerate(TARGET_GT_IDS):
#         if gt_id in gt_color_map:
#             color = gt_color_map[gt_id]
#             legend_elements.append(Line2D([0], [0], color=color, lw=5, label=f'Object {i+1}'))

#     fig.legend(handles=legend_elements, loc='upper center', ncol=4, fontsize=16, bbox_to_anchor=(0.5, 0.0))

#     out_path = os.path.join(OUTPUT_DIR, f"seq_{seq_id}_trajectory_comparison_TRIMMED.png")
#     plt.savefig(out_path, dpi=300, bbox_inches='tight')
#     print(f"Saved: {out_path}")
#     plt.close()


# if __name__ == "__main__":
#     for seq in ["0018", "0019"]:
#         plot_sequence(seq)



# import pandas as pd
# import numpy as np
# import matplotlib.pyplot as plt
# from matplotlib.lines import Line2D
# import os

# # ===================== CONFIGURATION ===================== #
# GT_DIR = "/home/umusa/JMODT/data/tracking/training/label_02"
# RESULTS_BASE = "/home/umusa/JMODT/EagerMOT/workspace/training/centerpoint_yolo12_yolo12_val"

# THRESHOLDS = ["0.352", "0.584", "1.213", "2.366", "4.108", "6.251", "7.815", "11.345"]

# SEQ_CONFIGS = {
#     "0018": {"TARGET_GT_IDS": [0, 1, 2, 3, 4]},
#     "0019": {"TARGET_GT_IDS": [1, 4, 5, 6, 7]},
# }

# FIG_SIZE = (32, 14)
# COLORS = plt.cm.tab10.colors

# MATCH_DIST = 2.0
# MIN_OVERLAP = 5

# # Must match compute_table3_stats.py exactly, so figure titles agree with
# # Table III. See that script for the rationale (drops short-lived,
# # spurious ByteTrack-rescue track IDs before counting).
# MIN_TRACK_LENGTH = 20

# OUTPUT_DIR = "/home/umusa/JMODT/EagerMOT/Trajectories/new_figures"
# os.makedirs(OUTPUT_DIR, exist_ok=True)
# # ========================================================= #


# def find_result_file(tau_str, seq_id):
#     tau_float = float(tau_str)
#     for fmt in [tau_str, f"{tau_float:.4f}", f"{tau_float:.3f}", str(tau_float)]:
#         folder = os.path.join(
#             RESULTS_BASE,
#             "tracking_det_0.0_0.0_seg_0.0_0.0_bbox_0.3_0.2_kf_maha_hybrid_"
#             "0.1_0.3_a5_12_h2_3_2d_age_5_12_chi2_" + fmt +
#             "_bt_ON_mlpc_[0.6_0.75]_cleaning_0_3d"
#         )
#         if os.path.isdir(folder):
#             path = os.path.join(folder, seq_id + ".txt")
#             if os.path.exists(path):
#                 return path
#     return None


# def load_kitti(path):
#     # NOTE: no class filter -- mirrors the original script exactly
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


# def get_global_stats(pred_df, gt_targets, min_track_length=MIN_TRACK_LENGTH):
#     """
#     Calculates statistics to MATCH TABLE III (Global Counts), per the
#     original methodology: Total Fragments = every unique track ID in the
#     whole prediction file (not restricted to the 5 target GT objects),
#     restricted to tracks with length >= min_track_length frames to drop
#     short-lived spurious ByteTrack-rescue births before counting -- same
#     filter as compute_table3_stats.py. Avg Track Len = mean length across
#     those filtered track IDs. Common is still computed against the 5
#     target objects specifically.
#     """
#     if pred_df.empty:
#         return {"n_tracks": 0, "avg_len": 0, "common": 0}
#     track_lengths_all = pred_df.groupby('track_id').size()
#     valid_ids = track_lengths_all[track_lengths_all >= min_track_length].index
#     total_tracks = len(valid_ids)
#     avg_len = track_lengths_all.loc[valid_ids].mean() if total_tracks > 0 else 0

#     common_count = 0
#     for gt_id, gt_data in gt_targets.items():
#         common_frames = pred_df[pred_df['frame'].isin(gt_data['frame'])]
#         if common_frames.empty:
#             continue
#         for pid in common_frames['track_id'].unique():
#             ptrack = pred_df[pred_df['track_id'] == pid]
#             merged = pd.merge(gt_data[['frame', 'x', 'z']], ptrack[['frame', 'x', 'z']], on='frame')
#             if len(merged) >= MIN_OVERLAP:
#                 dist = np.sqrt((merged['x_x'] - merged['x_y'])**2 + (merged['z_x'] - merged['z_y'])**2).mean()
#                 if dist < MATCH_DIST:
#                     common_count += 1
#                     break
#     return {"n_tracks": total_tracks, "avg_len": avg_len, "common": common_count}


# PLOT_DIST = 3.0  # per-frame distance tolerance for plotting (slightly looser than MATCH_DIST)


# def get_plot_matches(gt_targets, pred_df):
#     # NOTE: a track only needs to average < MATCH_DIST over >= MIN_OVERLAP
#     # frames to count as a "match" for stats purposes, but that average can
#     # hide long excursions (e.g. after an ID switch) that happen while the
#     # GT object is still alive. For plotting, we additionally restrict each
#     # matched fragment to only the individual frames where it is actually
#     # close to GT (< PLOT_DIST) at that specific frame, so wandering
#     # excursions get dropped rather than drawn across the whole map.
#     #
#     # IMPORTANT: after that per-frame filter, the surviving frames can still
#     # have temporal gaps (a stretch of frames that wandered too far got
#     # dropped, but frames on either side of that stretch both survived).
#     # Drawing one continuous line through all surviving frames regardless
#     # of gaps produces a straight-line artifact connecting two genuinely
#     # separate excursions. We split on any gap (frame difference > 1) so
#     # each contiguous run is plotted as its own segment, with its own
#     # "Fragment Break" marker at its end.
#     matches_map = {}
#     for gt_id, gt_data in gt_targets.items():
#         matches_map[gt_id] = []
#         if pred_df.empty:
#             continue
#         common_frames = pred_df[pred_df['frame'].isin(gt_data['frame'])]
#         for pid in common_frames['track_id'].unique():
#             ptrack = pred_df[pred_df['track_id'] == pid]
#             merged = pd.merge(gt_data[['frame', 'x', 'z']], ptrack[['frame', 'x', 'z']], on='frame')
#             if len(merged) < MIN_OVERLAP:
#                 continue
#             per_frame_dist = np.sqrt((merged['x_x'] - merged['x_y'])**2 + (merged['z_x'] - merged['z_y'])**2)
#             avg_dist = per_frame_dist.mean()
#             if avg_dist < MATCH_DIST:
#                 close = merged[per_frame_dist < PLOT_DIST].sort_values('frame')
#                 trimmed = close[['frame', 'x_y', 'z_y']].rename(columns={'x_y': 'x', 'z_y': 'z'})
#                 if len(trimmed) < 2:
#                     continue
#                 # split into contiguous runs wherever frame number jumps by >1
#                 frame_diff = trimmed['frame'].diff()
#                 run_id = (frame_diff > 1).cumsum()
#                 for _, run_df in trimmed.groupby(run_id):
#                     if len(run_df) >= 2:
#                         matches_map[gt_id].append(run_df)
#     return matches_map


# def plot_sequence(seq_id):
#     cfg = SEQ_CONFIGS[seq_id]
#     TARGET_GT_IDS = cfg["TARGET_GT_IDS"]

#     print(f"--- Processing Seq {seq_id} (old logic, new chi2 values) ---")

#     gt_path = os.path.join(GT_DIR, f"{seq_id}.txt")
#     gt_all = load_kitti(gt_path)
#     if gt_all.empty:
#         print(f"[error] GT file empty: {gt_path}")
#         return

#     gt_targets = {tid: gt_all[gt_all['track_id'] == tid] for tid in TARGET_GT_IDS}
#     gt_targets = {k: v for k, v in gt_targets.items() if not v.empty}
#     gt_color_map = {tid: COLORS[i % len(COLORS)] for i, tid in enumerate(gt_targets.keys())}

#     all_x, all_z = [], []
#     for gt_data in gt_targets.values():
#         all_x.extend(gt_data['x'].tolist())
#         all_z.extend(gt_data['z'].tolist())

#     min_x, max_x = min(all_x), max(all_x)
#     min_z, max_z = min(all_z), max(all_z)
#     range_x = max_x - min_x
#     range_z = max_z - min_z

#     target_aspect = 1.0
#     if range_x < range_z * target_aspect:
#         center_x = (max_x + min_x) / 2
#         half_width = (range_z * target_aspect) / 2
#         xlim = (center_x - half_width, center_x + half_width)
#         ylim = (min_z - (range_z * 0.05), max_z + (range_z * 0.05))
#     else:
#         margin_x = range_x * 0.1
#         margin_z = range_z * 0.1
#         xlim = (min_x - margin_x, max_x + margin_x)
#         ylim = (min_z - margin_z, max_z + margin_z)

#     fig, axes = plt.subplots(2, 4, figsize=FIG_SIZE, constrained_layout=True)
#     axes = axes.flatten()

#     for idx, th in enumerate(THRESHOLDS):
#         ax = axes[idx]
#         if idx >= len(axes):
#             break

#         pred_path = find_result_file(th, seq_id)

#         if pred_path is None:
#             ax.set_title(f"$\\chi^2$={th}\nNo Data", fontsize=20)
#             ax.set_xlim(xlim); ax.set_ylim(ylim)
#             ax.grid(True, linestyle=':', alpha=0.6)
#             continue

#         print(f"Processing {th}...")
#         pred_all = load_kitti(pred_path)

#         if pred_all.empty:
#             ax.set_title(f"$\\chi^2$={th}\nNo Data", fontsize=20)
#             ax.set_xlim(xlim); ax.set_ylim(ylim)
#             ax.grid(True, linestyle=':', alpha=0.6)
#             continue

#         stats = get_global_stats(pred_all, gt_targets)
#         matches_map = get_plot_matches(gt_targets, pred_all)

#         for gt_id, gt_data in gt_targets.items():
#             color = gt_color_map[gt_id]
#             ax.plot(gt_data['x'], gt_data['z'], color=color, linewidth=10, alpha=0.3, zorder=1)
#             ax.plot(gt_data.iloc[0]['x'], gt_data.iloc[0]['z'], 'o', color=color, markersize=10, alpha=0.4)

#             if gt_id in matches_map:
#                 for frag in matches_map[gt_id]:
#                     ax.plot(frag['x'], frag['z'], color=color, linewidth=3, linestyle='-', alpha=1.0, zorder=2)
#                     ax.scatter(frag.iloc[-1]['x'], frag.iloc[-1]['z'], s=50, color=color, marker='x', zorder=3)

#         title_str = (f"$\\chi^2$ = {th}\n"
#                      f"{stats['n_tracks']} tracks | Avg: {stats['avg_len']:.0f} frames\n"
#                      f"{stats['common']}/{len(gt_targets)} common objects")

#         ax.set_title(title_str, fontsize=18, fontweight='bold', pad=10)

#         if idx >= 4:
#             ax.set_xlabel("Lateral (x) [m]", fontsize=16)
#         if idx % 4 == 0:
#             ax.set_ylabel("Forward (z) [m]", fontsize=16)

#         ax.tick_params(axis='both', which='major', labelsize=14)
#         ax.grid(True, linestyle=':', alpha=0.6)
#         ax.set_xlim(xlim)
#         ax.set_ylim(ylim)

#     legend_elements = [
#         Line2D([0], [0], color='gray', lw=10, alpha=0.4, label='Ground Truth (Ref)'),
#         Line2D([0], [0], color='gray', lw=3, linestyle='-', label='Prediction (Frag)'),
#         Line2D([0], [0], color='black', marker='x', linestyle='None', label='Fragment Break'),
#     ]
#     for i, gt_id in enumerate(TARGET_GT_IDS):
#         if gt_id in gt_color_map:
#             color = gt_color_map[gt_id]
#             legend_elements.append(Line2D([0], [0], color=color, lw=5, label=f'Object {i+1}'))

#     fig.legend(handles=legend_elements, loc='upper center', ncol=4, fontsize=16, bbox_to_anchor=(0.5, 0.0))

#     out_path = os.path.join(OUTPUT_DIR, f"seq_{seq_id}_trajectory_comparison_TRIMMED.png")
#     plt.savefig(out_path, dpi=300, bbox_inches='tight')
#     print(f"Saved: {out_path}")
#     plt.close()


# if __name__ == "__main__":
#     for seq in ["0018", "0019"]:
#         plot_sequence(seq)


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

# Must match compute_table3_stats.py exactly, so figure titles agree with
# Table III. See that script for the rationale (drops short-lived,
# spurious ByteTrack-rescue track IDs before counting).
MIN_TRACK_LENGTH = 20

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


def get_global_stats(pred_df, gt_targets, min_track_length=MIN_TRACK_LENGTH):
    """
    Calculates statistics to MATCH TABLE III (Global Counts), per the
    original methodology: Total Fragments = every unique track ID in the
    whole prediction file (not restricted to the 5 target GT objects),
    restricted to tracks with length >= min_track_length frames to drop
    short-lived spurious ByteTrack-rescue births before counting -- same
    filter as compute_table3_stats.py. Avg Track Len = mean length across
    those filtered track IDs. Common is still computed against the 5
    target objects specifically.
    """
    if pred_df.empty:
        return {"n_tracks": 0, "avg_len": 0, "common": 0}
    track_lengths_all = pred_df.groupby('track_id').size()
    valid_ids = track_lengths_all[track_lengths_all >= min_track_length].index
    total_tracks = len(valid_ids)
    avg_len = track_lengths_all.loc[valid_ids].mean() if total_tracks > 0 else 0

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


PLOT_DIST = 3.0  # per-frame distance tolerance for plotting (slightly looser than MATCH_DIST)


MAX_FRAME_JUMP = 2.0  # max plausible predicted-point displacement (m) between
                       # two temporally-consecutive frames. Catches a brief
                       # one-frame "snap" to a nearby detection that still
                       # individually passes the < PLOT_DIST check against
                       # GT (so it isn't caught by the frame-gap split
                       # below) but is far from the surrounding points --
                       # this produces an isolated straight-chord artifact
                       # if not split out separately. ADJUSTABLE.


def get_plot_matches(gt_targets, pred_df):
    # NOTE: a track only needs to average < MATCH_DIST over >= MIN_OVERLAP
    # frames to count as a "match" for stats purposes, but that average can
    # hide long excursions (e.g. after an ID switch) that happen while the
    # GT object is still alive. For plotting, we additionally restrict each
    # matched fragment to only the individual frames where it is actually
    # close to GT (< PLOT_DIST) at that specific frame, so wandering
    # excursions get dropped rather than drawn across the whole map.
    #
    # IMPORTANT: after that per-frame filter, the surviving frames can still
    # have temporal gaps (a stretch of frames that wandered too far got
    # dropped, but frames on either side of that stretch both survived), OR
    # two temporally-adjacent surviving frames can still be spatially far
    # from EACH OTHER (each individually close enough to GT, but GT itself
    # may have moved, or the track briefly snapped to a different nearby
    # detection). Drawing one continuous line through all surviving frames
    # regardless of either case produces a straight-line artifact connecting
    # two genuinely separate excursions. We split on (a) any frame-number
    # gap (> 1) and (b) any frame-to-frame spatial jump exceeding
    # MAX_FRAME_JUMP, so each contiguous, spatially-plausible run is plotted
    # as its own segment, with its own "Fragment Break" marker at its end.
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
            per_frame_dist = np.sqrt((merged['x_x'] - merged['x_y'])**2 + (merged['z_x'] - merged['z_y'])**2)
            avg_dist = per_frame_dist.mean()
            if avg_dist < MATCH_DIST:
                close = merged[per_frame_dist < PLOT_DIST].sort_values('frame')
                trimmed = close[['frame', 'x_y', 'z_y']].rename(columns={'x_y': 'x', 'z_y': 'z'})
                if len(trimmed) < 2:
                    continue
                # split into contiguous runs wherever frame number jumps by
                # >1, OR the predicted point jumps further than
                # MAX_FRAME_JUMP from the previous (temporally-adjacent)
                # predicted point
                frame_diff = trimmed['frame'].diff()
                point_jump = np.sqrt(trimmed['x'].diff()**2 + trimmed['z'].diff()**2)
                is_break = (frame_diff > 1) | (point_jump > MAX_FRAME_JUMP)
                run_id = is_break.cumsum()
                for _, run_df in trimmed.groupby(run_id):
                    if len(run_df) >= 2:
                        matches_map[gt_id].append(run_df)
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

    out_path = os.path.join(OUTPUT_DIR, f"seq_{seq_id}_trajectory_comparison_TRIMMED.png")
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {out_path}")
    plt.close()


if __name__ == "__main__":
    for seq in ["0018", "0019"]:
        plot_sequence(seq)