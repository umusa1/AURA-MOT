# import pandas as pd
# import numpy as np
# import matplotlib.pyplot as plt
# from matplotlib.lines import Line2D
# import os

# # ===================== CONFIGURATION ===================== #
# GT_DIR = "/home/umusa/JMODT/data/tracking/training/label_02"
# RESULTS_TEMPLATE = "/home/umusa/JMODT/EagerMOT/workspace/training/centerpoint_yolo12_yolo12_val/training/centerpoint_yolo12_yolo12_val/Tracking_results/tracking_det_0_0_seg_0.0_0.0_bbox_0.3_0.2_kf_maha_hybrid_0.0_0.3_a5_12_h2_3_2d_age_5_12_chi2_{TH}_cleaning_0_3d"

# SEQ_ID = "0018"
# THRESHOLDS = ["3.0", "5.991", "7.815", "9.348", "12.0", "15.0"]
# TARGET_GT_IDS = [1, 2, 3, 4, 5] 

# # Visual Settings
# FIG_SIZE = (24, 14)  # Large size to fill the page
# COLORS = plt.cm.tab10.colors 

# MATCH_DIST = 2.0
# MIN_OVERLAP = 5
# # ========================================================= #

# def load_kitti(path):
#     if not os.path.exists(path): return pd.DataFrame()
#     cols = ["frame", "track_id", "type", "truncated", "occluded", "alpha", 
#             "l", "t", "r", "b", "h", "w", "l3d", "x", "y", "z", "ry", "score"]
#     try:
#         df = pd.read_csv(path, sep=' ', header=None)
#         if len(df.columns) == 17: df.columns = cols[:-1]
#         else: df.columns = cols
#         return df
#     except: return pd.DataFrame()

# def get_global_stats(pred_df, gt_targets):
#     """
#     Calculates statistics to MATCH TABLE II (Global Counts).
#     """
#     # 1. Total Fragments (Unique IDs in the whole file)
#     # This matches your Table II values (e.g., 86, 79...)
#     unique_ids = pred_df['track_id'].unique()
#     total_tracks = len(unique_ids)
    
#     # 2. Avg Length (Global)
#     if total_tracks > 0:
#         track_lengths = pred_df.groupby('track_id').size()
#         avg_len = track_lengths.mean()
#     else: avg_len = 0
        
#     # 3. Common Objects (Target Specific)
#     common_count = 0
#     for gt_id, gt_data in gt_targets.items():
#         common_frames = pred_df[pred_df['frame'].isin(gt_data['frame'])]
#         if not common_frames.empty:
#             for pid in common_frames['track_id'].unique():
#                 ptrack = pred_df[pred_df['track_id'] == pid]
#                 merged = pd.merge(gt_data[['frame', 'x', 'z']], ptrack[['frame', 'x', 'z']], on='frame')
#                 if len(merged) >= MIN_OVERLAP:
#                     dist = np.sqrt((merged['x_x'] - merged['x_y'])**2 + (merged['z_x'] - merged['z_y'])**2).mean()
#                     if dist < MATCH_DIST:
#                         common_count += 1
#                         break
#     return {"n_tracks": total_tracks, "avg_len": avg_len, "common": common_count}

# def get_plot_matches(gt_targets, pred_df):
#     """Finds fragments ONLY for the 5 target objects to keep the plot clean."""
#     matches_map = {}
#     for gt_id, gt_data in gt_targets.items():
#         matches_map[gt_id] = []
#         common_frames = pred_df[pred_df['frame'].isin(gt_data['frame'])]
#         for pid in common_frames['track_id'].unique():
#             ptrack = pred_df[pred_df['track_id'] == pid]
#             merged = pd.merge(gt_data[['frame', 'x', 'z']], ptrack[['frame', 'x', 'z']], on='frame')
#             if len(merged) < MIN_OVERLAP: continue
#             dist = np.sqrt((merged['x_x'] - merged['x_y'])**2 + (merged['z_x'] - merged['z_y'])**2).mean()
#             if dist < MATCH_DIST: matches_map[gt_id].append(ptrack)
#     return matches_map

# def main():
#     print(f"--- Processing Seq {SEQ_ID} (Table II Consistent) ---")
    
#     gt_path = os.path.join(GT_DIR, f"{SEQ_ID}.txt")
#     gt_all = load_kitti(gt_path)
#     if gt_all.empty: return

#     gt_targets = {tid: gt_all[gt_all['track_id'] == tid] for tid in TARGET_GT_IDS}
#     gt_targets = {k: v for k, v in gt_targets.items() if not v.empty}
#     gt_color_map = {tid: COLORS[i % len(COLORS)] for i, tid in enumerate(gt_targets.keys())}

#     # Setup Plot
#     fig, axes = plt.subplots(2, 3, figsize=FIG_SIZE, constrained_layout=True)
#     axes = axes.flatten()

#     for idx, th in enumerate(THRESHOLDS):
#         ax = axes[idx]
#         if idx >= len(axes): break
        
#         base_folder = RESULTS_TEMPLATE.replace("{TH}", th)
#         if os.path.exists(os.path.join(base_folder, "data", f"{SEQ_ID}.txt")):
#             pred_path = os.path.join(base_folder, "data", f"{SEQ_ID}.txt")
#         else: pred_path = os.path.join(base_folder, f"{SEQ_ID}.txt")
            
#         print(f"Processing {th}...")
#         pred_all = load_kitti(pred_path)
        
#         if pred_all.empty:
#             ax.set_title(f"$\chi^2$={th}\nNo Data", fontsize=20)
#             continue

#         # Get Stats (Matches Table II)
#         stats = get_global_stats(pred_all, gt_targets)
#         # Get Visualization Matches (Only 5 targets)
#         matches_map = get_plot_matches(gt_targets, pred_all)

#         # Plotting
#         for gt_id, gt_data in gt_targets.items():
#             color = gt_color_map[gt_id]
#             # Ground Truth
#             ax.plot(gt_data['x'], gt_data['z'], color=color, linewidth=10, alpha=0.3, zorder=1)
#             ax.plot(gt_data.iloc[0]['x'], gt_data.iloc[0]['z'], 'o', color=color, markersize=10, alpha=0.4)

#             # Predictions
#             if gt_id in matches_map:
#                 for frag in matches_map[gt_id]:
#                     ax.plot(frag['x'], frag['z'], color=color, linewidth=3, linestyle='-', alpha=1.0, zorder=2)
#                     ax.scatter(frag.iloc[-1]['x'], frag.iloc[-1]['z'], s=60, color=color, marker='s', zorder=3)

#         # Subtitles (Matches Table II numbers)
#         title_str = (f"$\chi^2$ = {th}\n"
#                      f"{stats['n_tracks']} tracks | Avg: {stats['avg_len']:.0f} frames\n"
#                      f"{stats['common']}/{len(gt_targets)} common objects")
        
#         ax.set_title(title_str, fontsize=18, fontweight='bold', pad=10)
        
#         if idx >= 3: 
#             ax.set_xlabel("Lateral (x) [m]", fontsize=16)
#         if idx % 3 == 0: 
#             ax.set_ylabel("Forward (z) [m]", fontsize=16)
            
#         ax.tick_params(axis='both', which='major', labelsize=14)
#         ax.grid(True, linestyle=':', alpha=0.6)
        
#         # Scaling
#         if idx == 0:
#             xlim = ax.get_xlim()
#             ylim = ax.get_ylim()
#         else:
#             ax.set_xlim(xlim)
#             ax.set_ylim(ylim)
#         ax.set_aspect('equal')

#     # Specific Legend Requested
#     legend_elements = [
#         Line2D([0], [0], color='gray', lw=10, alpha=0.3, label='Ground Truth'),
#         Line2D([0], [0], color='gray', lw=3, linestyle='-', label='Predicted Fragments'),
#         Line2D([0], [0], color='gray', marker='o', linestyle='None', markersize=10, label='Track Start'),
#         Line2D([0], [0], color='gray', marker='s', linestyle='None', markersize=10, label='Track End')
#     ]
    
#     fig.legend(handles=legend_elements, loc='upper center', ncol=4, fontsize=18, bbox_to_anchor=(0.5, 1.03))
    
#     out_path = os.path.join(os.getcwd(), "figs", f"trajectory_paper_final_consistent_{SEQ_ID}.png")
#     os.makedirs(os.path.dirname(out_path), exist_ok=True)
#     plt.savefig(out_path, dpi=300, bbox_inches='tight')
#     print(f"Saved: {out_path}")

# if __name__ == "__main__":
#     main()



# import os
# import numpy as np
# import matplotlib.pyplot as plt
# from collections import defaultdict
# from matplotlib.lines import Line2D

# # ===================== CONFIG ===================== #
# # PATHS
# ROOT = "/home/umusa/JMODT/EagerMOT/workspace/training/centerpoint_yolo12_yolo12_val/training/centerpoint_yolo12_yolo12_val/Tracking_results"
# GT_DIR = "/home/umusa/JMODT/data/tracking/training/label_02"
# OUTPUT_DIR = "/home/umusa/JMODT/EagerMOT/Trajectories/final_paper_figures"

# SEQUENCE = "0018"
# THRESHOLDS = ["3.0", "5.991", "7.815", "9.348", "12.0", "15.0"]

# # SETTINGS
# NUM_OBJECTS_TO_VISUALIZE = 5
# MAX_FRAMES = 2500
# MIN_TRACK_LENGTH = 20
# MATCH_DIST_THRESH = 2.0  
# MIN_OVERLAP_FRAMES = 15

# # COLORS (Consistent across all plots)
# OBJ_COLORS = plt.cm.tab10.colors # Up to 10 distinct colors for objects

# os.makedirs(OUTPUT_DIR, exist_ok=True)

# # ===================== DATA LOADING ===================== #

# def load_trajectories_from_file(file_path):
#     trajectories = defaultdict(lambda: {'type': '', 'frames': [], 'positions': []})
#     if not os.path.exists(file_path): return {}
    
#     try:
#         with open(file_path, "r") as f:
#             for line in f:
#                 parts = line.strip().replace(",", " ").split()
#                 if len(parts) < 16: continue
#                 try:
#                     frame, track_id = int(parts[0]), int(parts[1])
#                     if frame > MAX_FRAMES: continue
#                     x, z = float(parts[13]), float(parts[15]) # KITTI coords
                    
#                     trajectories[track_id]['frames'].append(frame)
#                     trajectories[track_id]['positions'].append((x, z))
#                 except: continue
#     except: return {}
    
#     # Filter short tracks
#     valid = {}
#     for tid, data in trajectories.items():
#         if len(data['frames']) >= MIN_TRACK_LENGTH:
#             # Sort by frame
#             order = np.argsort(data['frames'])
#             data['frames'] = list(np.array(data['frames'])[order])
#             data['positions'] = [data['positions'][i] for i in order]
#             valid[tid] = data
#     return valid

# def load_predictions_for_threshold(th, seq=SEQUENCE):
#     path = f"{ROOT}/tracking_det_0_0_seg_0.0_0.0_bbox_0.3_0.2_kf_maha_hybrid_0.0_0.3_a5_12_h2_3_2d_age_5_12_chi2_{th}_cleaning_0_3d/{seq}.txt"
#     print(f"[load] Preds {th}: {path}")
#     return load_trajectories_from_file(path)

# def load_ground_truth(seq=SEQUENCE):
#     path = f"{GT_DIR}/{seq}.txt"
#     print(f"[load] GT: {path}")
#     return load_trajectories_from_file(path)

# # ===================== LOGIC (FROM YOUR SCRIPT) ===================== #

# def find_stable_tracks(trajectories_by_threshold):
#     """Identifies the '5 Common Objects' that exist across thresholds."""
#     stable_tracks = []
    
#     # Reference: 7.815 (Middle ground) or 15.0 (Longest)
#     ref_th = "7.815" if "7.815" in trajectories_by_threshold else list(trajectories_by_threshold.keys())[0]
#     ref_tracks = trajectories_by_threshold[ref_th]
    
#     for ref_id, ref_data in list(ref_tracks.items())[:50]:
#         ref_pos = np.array(ref_data['positions'])
#         ref_center = np.median(ref_pos, axis=0)
        
#         matches = {ref_th: ref_id}
        
#         for th in THRESHOLDS:
#             if th == ref_th or th not in trajectories_by_threshold: continue
            
#             best_id, best_dist = None, float('inf')
#             for tid, tdata in trajectories_by_threshold[th].items():
#                 pos = np.array(tdata['positions'])
#                 dist = np.linalg.norm(np.median(pos, axis=0) - ref_center)
#                 if dist < MATCH_DIST_THRESH:
#                     if dist < best_dist:
#                         best_dist = dist
#                         best_id = tid
            
#             if best_id is not None: matches[th] = best_id
            
#         if len(matches) >= 3: # Present in at least 3 configs
#             stable_tracks.append(matches)
#             if len(stable_tracks) >= NUM_OBJECTS_TO_VISUALIZE: break
            
#     return stable_tracks

# def match_to_gt(stable_tracks, trajectories_by_threshold, gt_tracks):
#     """Matches each Stable Track to a Ground Truth ID."""
#     gt_matches = {}
    
#     for idx, track_dict in enumerate(stable_tracks):
#         # Pick a representative track (e.g. from 7.815)
#         rep_th = next(iter(track_dict))
#         rep_id = track_dict[rep_th]
#         rep_data = trajectories_by_threshold[rep_th][rep_id]
#         rep_pos = np.array(rep_data['positions'])
        
#         best_gt, best_err = -1, float('inf')
        
#         for gt_id, gt_data in gt_tracks.items():
#             gt_pos = np.array(gt_data['positions'])
#             # Quick check: median distance
#             dist = np.linalg.norm(np.median(rep_pos, axis=0) - np.median(gt_pos, axis=0))
            
#             if dist < MATCH_DIST_THRESH and dist < best_err:
#                 best_err = dist
#                 best_gt = gt_id
                
#         if best_gt != -1:
#             gt_matches[idx] = best_gt
            
#     return gt_matches

# def get_stats(pred_tracks):
#     """Calculates Global Stats for Subtitle (Matches Table II)."""
#     # Total Fragments = Total Unique IDs in file
#     n_tracks = len(pred_tracks)
#     # Avg Length
#     lens = [len(d['frames']) for d in pred_tracks.values()]
#     avg_len = np.mean(lens) if lens else 0
#     return n_tracks, avg_len

# # ===================== PLOTTING (MAXIMIZED AREA) ===================== #

# def create_plot(trajectories_by_threshold, stable_tracks, gt_tracks, gt_matches):
    
#     # 1. Determine Global Bounds (to zoom tight on the 5 objects)
#     all_x, all_z = [], []
#     for idx in gt_matches:
#         gt_id = gt_matches[idx]
#         pos = np.array(gt_tracks[gt_id]['positions'])
#         all_x.extend(pos[:, 0])
#         all_z.extend(pos[:, 1])
        
#     if not all_x: return # No matches
    
#     # Calculate tight margins (10%)
#     min_x, max_x = min(all_x), max(all_x)
#     min_z, max_z = min(all_z), max(all_z)
#     margin_x = (max_x - min_x) * 0.1
#     margin_z = (max_z - min_z) * 0.1
#     xlim = [min_x - margin_x, max_x + margin_x]
#     ylim = [min_z - margin_z, max_z + margin_z]
    
#     # Calculate Aspect Ratio to minimize dead space
#     data_w = xlim[1] - xlim[0]
#     data_h = ylim[1] - ylim[0]
#     aspect = data_h / data_w
    
#     # Create Figure (Dynamic Size based on data aspect)
#     # Base width 20 inches. Height adapts.
#     fig_h = max(10, min(20, 20 * aspect * 0.7)) # Cap height reasonable
#     fig, axes = plt.subplots(2, 3, figsize=(20, fig_h), constrained_layout=True)
#     axes = axes.flatten()
    
#     print(f"[plot] Canvas Size: 20x{fig_h:.1f} (Optimized for Aspect Ratio {aspect:.2f})")

#     # Plot Each Threshold
#     for idx, th in enumerate(THRESHOLDS):
#         if idx >= len(axes): break
#         ax = axes[idx]
        
#         # Data for this threshold
#         pred_tracks = trajectories_by_threshold.get(th, {})
        
#         # --- PLOT GROUND TRUTH (Ghost Path) ---
#         for obj_idx in range(len(stable_tracks)):
#             if obj_idx in gt_matches:
#                 gt_id = gt_matches[obj_idx]
#                 gt_pos = np.array(gt_tracks[gt_id]['positions'])
                
#                 # Assign specific color to this object index
#                 c = OBJ_COLORS[obj_idx % len(OBJ_COLORS)]
                
#                 # Thick Transparent Line (The "Road")
#                 ax.plot(gt_pos[:, 0], gt_pos[:, 1], color=c, 
#                         linewidth=8, alpha=0.25, zorder=1)
                
#                 # Start Marker
#                 ax.plot(gt_pos[0, 0], gt_pos[0, 1], 'o', 
#                         color=c, markersize=8, alpha=0.4)

#         # --- PLOT PREDICTIONS (Fragments) ---
#         common_count = 0
#         for obj_idx, match_dict in enumerate(stable_tracks):
#             if th in match_dict and match_dict[th] in pred_tracks:
#                 common_count += 1
#                 tid = match_dict[th]
#                 pdata = pred_tracks[tid]
#                 ppos = np.array(pdata['positions'])
                
#                 # Matching Color
#                 c = OBJ_COLORS[obj_idx % len(OBJ_COLORS)]
                
#                 # Thin Solid Line (The "Car")
#                 ax.plot(ppos[:, 0], ppos[:, 1], color=c, 
#                         linewidth=2.5, linestyle='-', alpha=1.0, zorder=2)
                
#                 # End Marker (Square)
#                 ax.scatter(ppos[-1, 0], ppos[-1, 1], s=50, 
#                            color=c, marker='s', edgecolors='black', linewidth=1, zorder=3)

#         # --- SUBTITLE (Global Stats) ---
#         n_tracks, avg_len = get_stats(pred_tracks)
#         title = (f"$\chi^2$ = {th}\n"
#                  f"{n_tracks} tracks | Avg: {avg_len:.0f} frames\n"
#                  f"{common_count}/{len(stable_tracks)} common objects")
        
#         ax.set_title(title, fontsize=16, fontweight='bold')
        
#         # Axis Settings
#         ax.set_xlim(xlim)
#         ax.set_ylim(ylim)
#         ax.set_aspect('equal')
#         ax.grid(True, linestyle=':', alpha=0.5)
        
#         # Labels only on edges to save space
#         if idx >= 3: ax.set_xlabel("Lateral (x) [m]", fontsize=14)
#         if idx % 3 == 0: ax.set_ylabel("Forward (z) [m]", fontsize=14)

#     # --- LEGEND ---
#     legend_elements = [
#         Line2D([0], [0], color='gray', lw=8, alpha=0.3, label='Ground Truth (Ref)'),
#         Line2D([0], [0], color='gray', lw=2.5, linestyle='-', label='Prediction'),
#         Line2D([0], [0], marker='o', color='gray', linestyle='None', label='Start'),
#         Line2D([0], [0], marker='s', color='gray', linestyle='None', label='End')
#     ]
#     fig.legend(handles=legend_elements, loc='upper center', ncol=4, fontsize=16, bbox_to_anchor=(0.5, 1.04))
    
#     # Save with tight bounding box
#     out_path = f"{OUTPUT_DIR}/seq_{SEQUENCE}_final_combined.png"
#     plt.savefig(out_path, dpi=300, bbox_inches='tight')
#     print(f"[success] Saved: {out_path}")

# # ===================== MAIN ===================== #

# if __name__ == "__main__":
#     print(f"--- Generating Final Paper Figure (Seq {SEQUENCE}) ---")
    
#     # Load Data
#     gt_tracks = load_ground_truth()
#     preds = {}
#     for th in THRESHOLDS:
#         p = load_predictions_for_threshold(th)
#         if p: preds[th] = p
        
#     if not gt_tracks or not preds:
#         print("[error] Data missing.")
#         exit()
        
#     # Analyze
#     print("[1/3] Finding stable tracks...")
#     stable = find_stable_tracks(preds)
#     print(f"   -> Found {len(stable)} stable objects")
    
#     print("[2/3] Matching to Ground Truth...")
#     matches = match_to_gt(stable, preds, gt_tracks)
#     print(f"   -> Matched {len(matches)} objects to GT")
    
#     print("[3/3] Plotting...")
#     create_plot(preds, stable, gt_tracks, matches)

# import pandas as pd
# import numpy as np
# import matplotlib.pyplot as plt
# from matplotlib.lines import Line2D
# import os

# # ===================== CONFIGURATION ===================== #
# GT_DIR = "/home/umusa/JMODT/data/tracking/training/label_02"
# RESULTS_TEMPLATE = "/home/umusa/JMODT/EagerMOT/workspace/training/centerpoint_yolo12_yolo12_val/training/centerpoint_yolo12_yolo12_val/Tracking_results/tracking_det_0_0_seg_0.0_0.0_bbox_0.3_0.2_kf_maha_hybrid_0.0_0.3_a5_12_h2_3_2d_age_5_12_chi2_{TH}_cleaning_0_3d"

# SEQ_ID = "0019"
# THRESHOLDS = ["3.0", "5.991", "7.815", "9.348", "12.0", "15.0"]
# TARGET_GT_IDS = [1, 2, 3, 4, 5] 

# # Visual Settings
# # Standard 4:3 or 16:9 ratio per subplot is usually best for papers
# # Total Fig Size: Width 20, Height 12 (Good standard rectangle)
# FIG_SIZE = (20, 12)  
# COLORS = plt.cm.tab10.colors 

# MATCH_DIST = 2.0
# MIN_OVERLAP = 5
# # ========================================================= #

# def load_kitti(path):
#     if not os.path.exists(path): return pd.DataFrame()
#     cols = ["frame", "track_id", "type", "truncated", "occluded", "alpha", 
#             "l", "t", "r", "b", "h", "w", "l3d", "x", "y", "z", "ry", "score"]
#     try:
#         df = pd.read_csv(path, sep=' ', header=None)
#         if len(df.columns) == 17: df.columns = cols[:-1]
#         else: df.columns = cols
#         return df
#     except: return pd.DataFrame()

# def get_global_stats(pred_df, gt_targets):
#     unique_ids = pred_df['track_id'].unique()
#     total_tracks = len(unique_ids)
#     if total_tracks > 0:
#         track_lengths = pred_df.groupby('track_id').size()
#         avg_len = track_lengths.mean()
#     else: avg_len = 0
        
#     common_count = 0
#     for gt_id, gt_data in gt_targets.items():
#         common_frames = pred_df[pred_df['frame'].isin(gt_data['frame'])]
#         if not common_frames.empty:
#             for pid in common_frames['track_id'].unique():
#                 ptrack = pred_df[pred_df['track_id'] == pid]
#                 merged = pd.merge(gt_data[['frame', 'x', 'z']], ptrack[['frame', 'x', 'z']], on='frame')
#                 if len(merged) >= MIN_OVERLAP:
#                     dist = np.sqrt((merged['x_x'] - merged['x_y'])**2 + (merged['z_x'] - merged['z_y'])**2).mean()
#                     if dist < MATCH_DIST:
#                         common_count += 1
#                         break
#     return {"n_tracks": total_tracks, "avg_len": avg_len, "common": common_count}

# def get_plot_matches(gt_targets, pred_df):
#     matches_map = {}
#     for gt_id, gt_data in gt_targets.items():
#         matches_map[gt_id] = []
#         common_frames = pred_df[pred_df['frame'].isin(gt_data['frame'])]
#         for pid in common_frames['track_id'].unique():
#             ptrack = pred_df[pred_df['track_id'] == pid]
#             merged = pd.merge(gt_data[['frame', 'x', 'z']], ptrack[['frame', 'x', 'z']], on='frame')
#             if len(merged) < MIN_OVERLAP: continue
#             dist = np.sqrt((merged['x_x'] - merged['x_y'])**2 + (merged['z_x'] - merged['z_y'])**2).mean()
#             if dist < MATCH_DIST: matches_map[gt_id].append(ptrack)
#     return matches_map

# def main():
#     print(f"--- Processing Seq {SEQ_ID} (Fixed Layout) ---")
    
#     gt_path = os.path.join(GT_DIR, f"{SEQ_ID}.txt")
#     gt_all = load_kitti(gt_path)
#     if gt_all.empty: return

#     gt_targets = {tid: gt_all[gt_all['track_id'] == tid] for tid in TARGET_GT_IDS}
#     gt_targets = {k: v for k, v in gt_targets.items() if not v.empty}
#     gt_color_map = {tid: COLORS[i % len(COLORS)] for i, tid in enumerate(gt_targets.keys())}

#     # 1. Calculate Data Bounds
#     all_x = []
#     all_z = []
#     for gt_data in gt_targets.values():
#         all_x.extend(gt_data['x'].tolist())
#         all_z.extend(gt_data['z'].tolist())
    
#     min_x, max_x = min(all_x), max(all_x)
#     min_z, max_z = min(all_z), max(all_z)
    
#     # Force a Minimum Width to prevent "Skinny" plots
#     # If the car moves 60m forward but only 2m sideways, we force the X-axis to show at least 20m width
#     # This keeps the plot square-ish.
#     range_x = max_x - min_x
#     range_z = max_z - min_z
    
#     target_aspect = 1.0 # Width/Height ratio we roughly want
    
#     if range_x < range_z * target_aspect:
#         # Too skinny: Widen the X limits
#         center_x = (max_x + min_x) / 2
#         half_width = (range_z * target_aspect) / 2
#         xlim = (center_x - half_width, center_x + half_width)
#         ylim = (min_z - (range_z * 0.05), max_z + (range_z * 0.05))
#     else:
#         # Normal or wide: Just add padding
#         margin_x = range_x * 0.1
#         margin_z = range_z * 0.1
#         xlim = (min_x - margin_x, max_x + margin_x)
#         ylim = (min_z - margin_z, max_z + margin_z)

#     # 2. Setup Plot
#     fig, axes = plt.subplots(2, 3, figsize=FIG_SIZE, constrained_layout=True)
#     axes = axes.flatten()

#     for idx, th in enumerate(THRESHOLDS):
#         ax = axes[idx]
#         if idx >= len(axes): break
        
#         base_folder = RESULTS_TEMPLATE.replace("{TH}", th)
#         if os.path.exists(os.path.join(base_folder, "data", f"{SEQ_ID}.txt")):
#             pred_path = os.path.join(base_folder, "data", f"{SEQ_ID}.txt")
#         else: pred_path = os.path.join(base_folder, f"{SEQ_ID}.txt")
            
#         print(f"Processing {th}...")
#         pred_all = load_kitti(pred_path)
        
#         if pred_all.empty:
#             ax.set_title(f"$\chi^2$={th}\nNo Data", fontsize=20)
#             continue

#         stats = get_global_stats(pred_all, gt_targets)
#         matches_map = get_plot_matches(gt_targets, pred_all)

#         # Plotting
#         for gt_id, gt_data in gt_targets.items():
#             color = gt_color_map[gt_id]
#             # Ground Truth
#             ax.plot(gt_data['x'], gt_data['z'], color=color, linewidth=10, alpha=0.3, zorder=1)
#             ax.plot(gt_data.iloc[0]['x'], gt_data.iloc[0]['z'], 'o', color=color, markersize=10, alpha=0.4)

#             # Predictions
#             if gt_id in matches_map:
#                 for frag in matches_map[gt_id]:
#                     ax.plot(frag['x'], frag['z'], color=color, linewidth=3, linestyle='-', alpha=1.0, zorder=2)
#                     ax.scatter(frag.iloc[-1]['x'], frag.iloc[-1]['z'], s=50, color=color, marker='x', zorder=3)

#         # Subtitles
#         title_str = (f"$\chi^2$ = {th}\n"
#                      f"{stats['n_tracks']} tracks | Avg: {stats['avg_len']:.0f} frames\n"
#                      f"{stats['common']}/{len(gt_targets)} common objects")
        
#         ax.set_title(title_str, fontsize=18, fontweight='bold', pad=10)
        
#         if idx >= 3: 
#             ax.set_xlabel("Lateral (x) [m]", fontsize=16)
#         if idx % 3 == 0: 
#             ax.set_ylabel("Forward (z) [m]", fontsize=16)
            
#         ax.tick_params(axis='both', which='major', labelsize=14)
#         ax.grid(True, linestyle=':', alpha=0.6)
        
#         # APPLY CALCULATED LIMITS
#         ax.set_xlim(xlim)
#         ax.set_ylim(ylim)
#         # ax.set_aspect('equal') # DISABLED to allow filling the rectangular subplot

#     # Legend
#     legend_elements = [
#         Line2D([0], [0], color='gray', lw=10, alpha=0.3, label='Ground Truth (Ref)'),
#         Line2D([0], [0], color='gray', lw=3, linestyle='-', label='Prediction (Frag)'),
#         Line2D([0], [0], color='black', marker='x', linestyle='None', label='Fragment Break'),
#         Line2D([0], [0], color=COLORS[0], lw=5, label='Object 1'),
#         Line2D([0], [0], color=COLORS[1], lw=5, label='Object 2'),
#     ]
    
#     fig.legend(handles=legend_elements, loc='upper center', ncol=5, fontsize=18, bbox_to_anchor=(0.5, 1.02))
    
#     out_path = os.path.join(os.getcwd(), "figs", f"trajectory_paper_fixed_{SEQ_ID}.png")
#     os.makedirs(os.path.dirname(out_path), exist_ok=True)
#     plt.savefig(out_path, dpi=300, bbox_inches='tight')
#     print(f"Saved: {out_path}")

# if __name__ == "__main__":
#     main()


# import pandas as pd
# import numpy as np
# import matplotlib.pyplot as plt
# from matplotlib.lines import Line2D
# import os

# # ===================== CONFIGURATION ===================== #
# GT_DIR = "/home/umusa/JMODT/data/tracking/training/label_02"
# RESULTS_TEMPLATE = "/home/umusa/JMODT/EagerMOT/workspace/training/centerpoint_yolo12_yolo12_val/training/centerpoint_yolo12_yolo12_val/Tracking_results/tracking_det_0_0_seg_0.0_0.0_bbox_0.3_0.2_kf_maha_hybrid_0.0_0.3_a5_12_h2_3_2d_age_5_12_chi2_{TH}_cleaning_0_3d"

# SEQ_ID = "0020"
# THRESHOLDS = ["3.0", "5.991", "7.815", "9.348", "12.0", "15.0"]
# TARGET_GT_IDS = [1, 2, 3, 4, 5] 

# # Visual Settings
# FIG_SIZE = (20, 14)  # Slightly taller to accommodate bottom legend
# COLORS = plt.cm.tab10.colors 

# MATCH_DIST = 2.0
# MIN_OVERLAP = 5
# # ========================================================= #

# def load_kitti(path):
#     if not os.path.exists(path): return pd.DataFrame()
#     cols = ["frame", "track_id", "type", "truncated", "occluded", "alpha", 
#             "l", "t", "r", "b", "h", "w", "l3d", "x", "y", "z", "ry", "score"]
#     try:
#         df = pd.read_csv(path, sep=' ', header=None)
#         if len(df.columns) == 17: df.columns = cols[:-1]
#         else: df.columns = cols
#         return df
#     except: return pd.DataFrame()

# def get_global_stats(pred_df, gt_targets):
#     unique_ids = pred_df['track_id'].unique()
#     total_tracks = len(unique_ids)
#     if total_tracks > 0:
#         track_lengths = pred_df.groupby('track_id').size()
#         avg_len = track_lengths.mean()
#     else: avg_len = 0
        
#     common_count = 0
#     for gt_id, gt_data in gt_targets.items():
#         common_frames = pred_df[pred_df['frame'].isin(gt_data['frame'])]
#         if not common_frames.empty:
#             for pid in common_frames['track_id'].unique():
#                 ptrack = pred_df[pred_df['track_id'] == pid]
#                 merged = pd.merge(gt_data[['frame', 'x', 'z']], ptrack[['frame', 'x', 'z']], on='frame')
#                 if len(merged) >= MIN_OVERLAP:
#                     dist = np.sqrt((merged['x_x'] - merged['x_y'])**2 + (merged['z_x'] - merged['z_y'])**2).mean()
#                     if dist < MATCH_DIST:
#                         common_count += 1
#                         break
#     return {"n_tracks": total_tracks, "avg_len": avg_len, "common": common_count}

# def get_plot_matches(gt_targets, pred_df):
#     matches_map = {}
#     for gt_id, gt_data in gt_targets.items():
#         matches_map[gt_id] = []
#         common_frames = pred_df[pred_df['frame'].isin(gt_data['frame'])]
#         for pid in common_frames['track_id'].unique():
#             ptrack = pred_df[pred_df['track_id'] == pid]
#             merged = pd.merge(gt_data[['frame', 'x', 'z']], ptrack[['frame', 'x', 'z']], on='frame')
#             if len(merged) < MIN_OVERLAP: continue
#             dist = np.sqrt((merged['x_x'] - merged['x_y'])**2 + (merged['z_x'] - merged['z_y'])**2).mean()
#             if dist < MATCH_DIST: matches_map[gt_id].append(ptrack)
#     return matches_map

# def main():
#     print(f"--- Processing Seq {SEQ_ID} (Bottom Legend) ---")
    
#     gt_path = os.path.join(GT_DIR, f"{SEQ_ID}.txt")
#     gt_all = load_kitti(gt_path)
#     if gt_all.empty: return

#     gt_targets = {tid: gt_all[gt_all['track_id'] == tid] for tid in TARGET_GT_IDS}
#     gt_targets = {k: v for k, v in gt_targets.items() if not v.empty}
#     gt_color_map = {tid: COLORS[i % len(COLORS)] for i, tid in enumerate(gt_targets.keys())}

#     # 1. Calculate Data Bounds
#     all_x = []
#     all_z = []
#     for gt_data in gt_targets.values():
#         all_x.extend(gt_data['x'].tolist())
#         all_z.extend(gt_data['z'].tolist())
    
#     min_x, max_x = min(all_x), max(all_x)
#     min_z, max_z = min(all_z), max(all_z)
    
#     range_x = max_x - min_x
#     range_z = max_z - min_z
    
#     # Logic to prevent skinny plots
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

#     # 2. Setup Plot
#     fig, axes = plt.subplots(2, 3, figsize=FIG_SIZE, constrained_layout=True)
#     axes = axes.flatten()

#     for idx, th in enumerate(THRESHOLDS):
#         ax = axes[idx]
#         if idx >= len(axes): break
        
#         base_folder = RESULTS_TEMPLATE.replace("{TH}", th)
#         if os.path.exists(os.path.join(base_folder, "data", f"{SEQ_ID}.txt")):
#             pred_path = os.path.join(base_folder, "data", f"{SEQ_ID}.txt")
#         else: pred_path = os.path.join(base_folder, f"{SEQ_ID}.txt")
            
#         print(f"Processing {th}...")
#         pred_all = load_kitti(pred_path)
        
#         if pred_all.empty:
#             ax.set_title(f"$\chi^2$={th}\nNo Data", fontsize=20)
#             continue

#         stats = get_global_stats(pred_all, gt_targets)
#         matches_map = get_plot_matches(gt_targets, pred_all)

#         # Plotting
#         for gt_id, gt_data in gt_targets.items():
#             color = gt_color_map[gt_id]
#             # Ground Truth
#             ax.plot(gt_data['x'], gt_data['z'], color=color, linewidth=10, alpha=0.3, zorder=1)
#             ax.plot(gt_data.iloc[0]['x'], gt_data.iloc[0]['z'], 'o', color=color, markersize=10, alpha=0.4)

#             # Predictions
#             if gt_id in matches_map:
#                 for frag in matches_map[gt_id]:
#                     ax.plot(frag['x'], frag['z'], color=color, linewidth=3, linestyle='-', alpha=1.0, zorder=2)
#                     ax.scatter(frag.iloc[-1]['x'], frag.iloc[-1]['z'], s=50, color=color, marker='x', zorder=3)

#         # Subtitles
#         title_str = (f"$\chi^2$ = {th}\n"
#                      f"{stats['n_tracks']} tracks | Avg: {stats['avg_len']:.0f} frames\n"
#                      f"{stats['common']}/{len(gt_targets)} common objects")
        
#         ax.set_title(title_str, fontsize=18, fontweight='bold', pad=10)
        
#         if idx >= 3: 
#             ax.set_xlabel("Lateral (x) [m]", fontsize=16)
#         if idx % 3 == 0: 
#             ax.set_ylabel("Forward (z) [m]", fontsize=16)
            
#         ax.tick_params(axis='both', which='major', labelsize=14)
#         ax.grid(True, linestyle=':', alpha=0.6)
        
#         # APPLY LIMITS
#         ax.set_xlim(xlim)
#         ax.set_ylim(ylim)

#     # --- LEGEND AT BOTTOM ---
#     legend_elements = [
#         Line2D([0], [0], color='gray', lw=10, alpha=0.4, label='Ground Truth (Thick)'),
#         Line2D([0], [0], color='gray', lw=3, linestyle='-', label='Prediction (Thin)'),
#         Line2D([0], [0], color='black', marker='x', linestyle='None', label='Fragment Break'),
#         Line2D([0], [0], color=COLORS[0], lw=5, label='Object 1'),
#         Line2D([0], [0], color=COLORS[1], lw=5, label='Object 2'),
#     ]
    
#     # bbox_to_anchor=(0.5, -0.05) places it below the bottom axis
#     # loc='upper center' aligns the top of the legend box to that anchor
#     fig.legend(handles=legend_elements, loc='upper center', ncol=5, fontsize=18, bbox_to_anchor=(0.5, 0.0))
    
#     out_path = os.path.join(os.getcwd(), "figs", f"trajectory_paper_final_bottom_legend_{SEQ_ID}.png")
#     os.makedirs(os.path.dirname(out_path), exist_ok=True)
    
#     # We use bbox_extra_artists to ensure the external legend isn't clipped
#     plt.savefig(out_path, dpi=300, bbox_inches='tight')
#     print(f"Saved: {out_path}")

# if __name__ == "__main__":
#     main()

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import os

# ===================== CONFIGURATION ===================== #
GT_DIR = "/home/umusa/JMODT/data/tracking/training/label_02"
RESULTS_TEMPLATE = "/home/umusa/JMODT/EagerMOT/workspace/training/centerpoint_yolo12_yolo12_val/training/centerpoint_yolo12_yolo12_val/Tracking_results/tracking_det_0_0_seg_0.0_0.0_bbox_0.3_0.2_kf_maha_hybrid_0.0_0.3_a5_12_h2_3_2d_age_5_12_chi2_{TH}_cleaning_0_3d"

SEQ_ID = "0020"
THRESHOLDS = ["3.0", "5.991", "7.815", "9.348", "12.0", "15.0"]
TARGET_GT_IDS = [1, 2, 3, 4, 5] 

# Visual Settings
FIG_SIZE = (20, 14)  
COLORS = plt.cm.tab10.colors 

MATCH_DIST = 2.0
MIN_OVERLAP = 5
# ========================================================= #

def load_kitti(path):
    if not os.path.exists(path): return pd.DataFrame()
    cols = ["frame", "track_id", "type", "truncated", "occluded", "alpha", 
            "l", "t", "r", "b", "h", "w", "l3d", "x", "y", "z", "ry", "score"]
    try:
        df = pd.read_csv(path, sep=' ', header=None)
        if len(df.columns) == 17: df.columns = cols[:-1]
        else: df.columns = cols
        return df
    except: return pd.DataFrame()

def get_global_stats(pred_df, gt_targets):
    unique_ids = pred_df['track_id'].unique()
    total_tracks = len(unique_ids)
    if total_tracks > 0:
        track_lengths = pred_df.groupby('track_id').size()
        avg_len = track_lengths.mean()
    else: avg_len = 0
        
    common_count = 0
    for gt_id, gt_data in gt_targets.items():
        common_frames = pred_df[pred_df['frame'].isin(gt_data['frame'])]
        if not common_frames.empty:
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
        common_frames = pred_df[pred_df['frame'].isin(gt_data['frame'])]
        for pid in common_frames['track_id'].unique():
            ptrack = pred_df[pred_df['track_id'] == pid]
            merged = pd.merge(gt_data[['frame', 'x', 'z']], ptrack[['frame', 'x', 'z']], on='frame')
            if len(merged) < MIN_OVERLAP: continue
            dist = np.sqrt((merged['x_x'] - merged['x_y'])**2 + (merged['z_x'] - merged['z_y'])**2).mean()
            if dist < MATCH_DIST: matches_map[gt_id].append(ptrack)
    return matches_map

def main():
    print(f"--- Processing Seq {SEQ_ID} (All Objects Legend) ---")
    
    gt_path = os.path.join(GT_DIR, f"{SEQ_ID}.txt")
    gt_all = load_kitti(gt_path)
    if gt_all.empty: return

    gt_targets = {tid: gt_all[gt_all['track_id'] == tid] for tid in TARGET_GT_IDS}
    gt_targets = {k: v for k, v in gt_targets.items() if not v.empty}
    gt_color_map = {tid: COLORS[i % len(COLORS)] for i, tid in enumerate(gt_targets.keys())}

    # 1. Calculate Data Bounds
    all_x = []
    all_z = []
    for gt_data in gt_targets.values():
        all_x.extend(gt_data['x'].tolist())
        all_z.extend(gt_data['z'].tolist())
    
    min_x, max_x = min(all_x), max(all_x)
    min_z, max_z = min(all_z), max(all_z)
    
    range_x = max_x - min_x
    range_z = max_z - min_z
    
    # Prevent skinny plots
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

    # 2. Setup Plot
    fig, axes = plt.subplots(2, 3, figsize=FIG_SIZE, constrained_layout=True)
    axes = axes.flatten()

    for idx, th in enumerate(THRESHOLDS):
        ax = axes[idx]
        if idx >= len(axes): break
        
        base_folder = RESULTS_TEMPLATE.replace("{TH}", th)
        if os.path.exists(os.path.join(base_folder, "data", f"{SEQ_ID}.txt")):
            pred_path = os.path.join(base_folder, "data", f"{SEQ_ID}.txt")
        else: pred_path = os.path.join(base_folder, f"{SEQ_ID}.txt")
            
        print(f"Processing {th}...")
        pred_all = load_kitti(pred_path)
        
        if pred_all.empty:
            ax.set_title(f"$\chi^2$={th}\nNo Data", fontsize=20)
            continue

        stats = get_global_stats(pred_all, gt_targets)
        matches_map = get_plot_matches(gt_targets, pred_all)

        # Plotting
        for gt_id, gt_data in gt_targets.items():
            color = gt_color_map[gt_id]
            # Ground Truth
            ax.plot(gt_data['x'], gt_data['z'], color=color, linewidth=10, alpha=0.3, zorder=1)
            ax.plot(gt_data.iloc[0]['x'], gt_data.iloc[0]['z'], 'o', color=color, markersize=10, alpha=0.4)

            # Predictions
            if gt_id in matches_map:
                for frag in matches_map[gt_id]:
                    ax.plot(frag['x'], frag['z'], color=color, linewidth=3, linestyle='-', alpha=1.0, zorder=2)
                    ax.scatter(frag.iloc[-1]['x'], frag.iloc[-1]['z'], s=50, color=color, marker='x', zorder=3)

        # Subtitles
        title_str = (f"$\chi^2$ = {th}\n"
                     f"{stats['n_tracks']} tracks | Avg: {stats['avg_len']:.0f} frames\n"
                     f"{stats['common']}/{len(gt_targets)} common objects")
        
        ax.set_title(title_str, fontsize=18, fontweight='bold', pad=10)
        
        if idx >= 3: 
            ax.set_xlabel("Lateral (x) [m]", fontsize=16)
        if idx % 3 == 0: 
            ax.set_ylabel("Forward (z) [m]", fontsize=16)
            
        ax.tick_params(axis='both', which='major', labelsize=14)
        ax.grid(True, linestyle=':', alpha=0.6)
        
        # Apply Limits
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)

    # --- DYNAMIC LEGEND ---
    # 1. Base Items
    legend_elements = [
        Line2D([0], [0], color='gray', lw=10, alpha=0.4, label='Ground Truth (Ref)'),
        Line2D([0], [0], color='gray', lw=3, linestyle='-', label='Prediction (Frag)'),
        Line2D([0], [0], color='black', marker='x', linestyle='None', label='Fragment Break'),
    ]
    
    # 2. Add entry for EACH target object found in the file
    for i, gt_id in enumerate(TARGET_GT_IDS):
        # Ensure we don't crash if an ID isn't in the color map (e.g. if we filtered it out earlier)
        if gt_id in gt_color_map:
            color = gt_color_map[gt_id]
            legend_elements.append(
                Line2D([0], [0], color=color, lw=5, label=f'Object {i+1}')
            )

    # 3. Create Legend
    # Increase columns to fit all items (3 base + 5 objects = 8 items)
    # Using 4 columns creates 2 neat rows
    fig.legend(handles=legend_elements, loc='upper center', ncol=4, fontsize=16, bbox_to_anchor=(0.5, 0.0))
    
    out_path = os.path.join(os.getcwd(), "figs", f"trajectory_paper_all_objects_legend_{SEQ_ID}.png")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    
    # Increase bottom padding to fit the larger legend
    # bbox_extra_artists helps ensure the legend isn't cropped
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {out_path}")

if __name__ == "__main__":
    main()


