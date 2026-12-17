# import os
# import numpy as np
# import matplotlib.pyplot as plt
# from collections import defaultdict
# import pandas as pd

# # ===================== CONFIG ===================== #
# # Prediction Results Directory
# ROOT = "/home/umusa/JMODT/EagerMOT/workspace/training/centerpoint_yolo12_yolo12_val/training/centerpoint_yolo12_yolo12_val/Tracking_results"
# # Ground Truth Directory
# GT_DIR = "/home/umusa/JMODT/data/tracking/training/label_02"
# # Output Directory
# OUTPUT_DIR = "/home/umusa/JMODT/EagerMOT/Trajectories/final_with_gt"

# SEQUENCE = "0019"
# THRESHOLDS = ("3.0", "5.991", "7.815", "9.348", "12.0", "15.0")

# NUM_OBJECTS_TO_VISUALIZE = 5
# MAX_FRAMES = 2500
# MIN_TRACK_LENGTH = 20
# MATCH_DIST_THRESH = 2.0
# MIN_OVERLAP_FRAMES = 15

# # Professional color scheme
# THRESHOLD_COLORS = {
#     "3.0": "#d62728",    # Red
#     "5.991": "#ff7f0e",   # Orange
#     "7.815": "#2ca02c",   # Green
#     "9.348": "#1f77b4",   # Blue
#     "12.0": "#9467bd",    # Purple
#     "15.0": "#e377c2"     # Pink
# }
# # ================================================== #

# os.makedirs(OUTPUT_DIR, exist_ok=True)

# def load_trajectories_from_file(file_path):
#     """Generic loader for KITTI format tracking files (GT or Preds)"""
#     trajectories = defaultdict(lambda: {'type': '', 'frames': [], 'positions': []})
    
#     try:
#         with open(file_path, "r") as f:
#             for line in f:
#                 parts = line.strip().replace(",", " ").split()
#                 if len(parts) < 16:
#                     continue
#                 try:
#                     frame = int(parts[0])
#                     if frame > MAX_FRAMES:
#                         continue
#                     track_id = int(parts[1])
#                     obj_type = parts[2]
#                     # KITTI Format: x is index 13, z is index 15
#                     x = float(parts[13])
#                     z = float(parts[15])
#                 except Exception:
#                     continue

#                 trajectories[track_id]['type'] = obj_type
#                 trajectories[track_id]['frames'].append(frame)
#                 trajectories[track_id]['positions'].append((x, z))
                
#     except FileNotFoundError:
#         print(f"[warn] Missing file: {file_path}")
#         return {}
    
#     # Sort and filter
#     valid_trajectories = {}
#     for track_id, data in trajectories.items():
#         if len(data['frames']) >= MIN_TRACK_LENGTH:
#             order = np.argsort(data['frames'])
#             data['frames'] = list(np.array(data['frames'])[order])
#             data['positions'] = [data['positions'][i] for i in order]
#             valid_trajectories[track_id] = data
            
#     return valid_trajectories

# def load_trajectories_for_threshold(threshold_str, sequence=SEQUENCE):
#     """Load tracking results for a specific chi-square threshold"""
#     run_dir = (
#         f"{ROOT}/tracking_det_0_0_seg_0.0_0.0_bbox_0.3_0.2_kf_maha_hybrid_0.0_0.3_a5_12_h2_3_2d_age_5_12_"
#         f"chi2_{threshold_str}_cleaning_0_3d"
#     )
#     file_path = f"{run_dir}/{sequence}.txt"
#     print(f"[info] Loading Preds: {file_path}")
#     return load_trajectories_from_file(file_path)

# def load_ground_truth(sequence=SEQUENCE):
#     """Load Ground Truth labels"""
#     file_path = f"{GT_DIR}/{sequence}.txt"
#     print(f"[info] Loading GT: {file_path}")
#     return load_trajectories_from_file(file_path)

# def match_predictions_to_gt(common_objects, trajectories_by_threshold, gt_tracks):
#     """
#     Finds the best matching Ground Truth ID for each Common Object.
#     Uses the trajectory from the 'best' threshold (7.815 or similar) to match against GT.
#     """
#     gt_matches = {} # {common_obj_index: gt_track_id}
    
#     # Use a middle threshold as the reference for matching
#     ref_thresh = "7.815" if "7.815" in trajectories_by_threshold else list(trajectories_by_threshold.keys())[0]
    
#     for obj_idx, obj_dict in enumerate(common_objects):
#         if ref_thresh not in obj_dict:
#             continue
            
#         pred_id = obj_dict[ref_thresh]
#         pred_data = trajectories_by_threshold[ref_thresh][pred_id]
        
#         best_gt_id = -1
#         min_dist = float('inf')
        
#         pred_frames = np.array(pred_data['frames'])
#         pred_pos = np.array(pred_data['positions'])
        
#         for gt_id, gt_data in gt_tracks.items():
#             gt_frames = np.array(gt_data['frames'])
#             gt_pos = np.array(gt_data['positions'])
            
#             # Find common frames
#             common_frames = np.intersect1d(pred_frames, gt_frames)
            
#             if len(common_frames) < MIN_OVERLAP_FRAMES:
#                 continue
                
#             # Get indices for common frames
#             pred_indices = [np.where(pred_frames == f)[0][0] for f in common_frames]
#             gt_indices = [np.where(gt_frames == f)[0][0] for f in common_frames]
            
#             # Calculate distance
#             p_p = pred_pos[pred_indices]
#             g_p = gt_pos[gt_indices]
#             dist = np.mean(np.linalg.norm(p_p - g_p, axis=1))
            
#             if dist < min_dist and dist < MATCH_DIST_THRESH:
#                 min_dist = dist
#                 best_gt_id = gt_id
        
#         if best_gt_id != -1:
#             gt_matches[obj_idx] = best_gt_id
            
#     return gt_matches

# def find_common_objects_across_thresholds(trajectories_by_threshold):
#     """Find objects that appear consistently across multiple thresholds"""
    
#     def extract_track_features(track_data):
#         positions = np.array(track_data['positions'])
#         frames = np.array(track_data['frames'])
#         if len(positions) > 0:
#             median_pos = np.median(positions, axis=0)
#             start_frame = frames[0]
#             duration = frames[-1] - frames[0]
#             return median_pos, start_frame, duration
#         return None, None, None
    
#     # Use loose threshold as reference (likely to have longest tracks)
#     ref_thresh = "15.0" if "15.0" in trajectories_by_threshold else list(trajectories_by_threshold.keys())[0]
#     reference_tracks = trajectories_by_threshold[ref_thresh]
#     common_objects = []
    
#     for ref_id, ref_data in list(reference_tracks.items())[:40]: # Limit search space
#         ref_feat = extract_track_features(ref_data)
#         if ref_feat[0] is None: continue
        
#         matches = {ref_thresh: ref_id}
        
#         for threshold in THRESHOLDS:
#             if threshold == ref_thresh or threshold not in trajectories_by_threshold:
#                 continue
            
#             best_id = None
#             best_qual = 0
            
#             for tid, tdata in trajectories_by_threshold[threshold].items():
#                 feat = extract_track_features(tdata)
#                 if feat[0] is None: continue
                
#                 # Check overlap
#                 overlap = min(ref_feat[1]+ref_feat[2], feat[1]+feat[2]) - max(ref_feat[1], feat[1])
#                 if overlap < MIN_OVERLAP_FRAMES: continue
                
#                 dist = np.linalg.norm(feat[0] - ref_feat[0])
#                 if dist < MATCH_DIST_THRESH:
#                     qual = 1.0 - (dist / MATCH_DIST_THRESH)
#                     if qual > best_qual:
#                         best_qual = qual
#                         best_id = tid
            
#             if best_id is not None:
#                 matches[threshold] = best_id
        
#         if len(matches) >= 3: # Keep if matched in at least 3 configs
#             common_objects.append(matches)
            
#         if len(common_objects) >= NUM_OBJECTS_TO_VISUALIZE:
#             break
            
#     return common_objects

# def create_corrected_trajectory_comparison(trajectories_by_threshold, common_objects, gt_tracks, gt_matches):
#     """Create visualization with GT + Predictions"""
    
#     fig, axes = plt.subplots(2, 3, figsize=(18, 12))
#     axes = axes.flatten()
    
#     # Determine bounds based on GT of common objects
#     all_x, all_z = [], []
#     for obj_idx in gt_matches:
#         gt_id = gt_matches[obj_idx]
#         pos = np.array(gt_tracks[gt_id]['positions'])
#         all_x.extend(pos[:, 0])
#         all_z.extend(pos[:, 1])
        
#     x_margin = (max(all_x) - min(all_x)) * 0.15
#     z_margin = (max(all_z) - min(all_z)) * 0.15
#     x_lim = [min(all_x) - x_margin, max(all_x) + x_margin]
#     z_lim = [min(all_z) - z_margin, max(all_z) + z_margin]
    
#     # Plot Legend Helper
#     from matplotlib.lines import Line2D
#     legend_elements = [
#         Line2D([0], [0], color='black', lw=4, alpha=0.3, label='Ground Truth'),
#         Line2D([0], [0], color='tab:blue', lw=2, linestyle='--', label='MOTrack Prediction'),
#         Line2D([0], [0], marker='o', color='w', markerfacecolor='tab:blue', markersize=8, label='Start'),
#         Line2D([0], [0], marker='s', color='w', markerfacecolor='tab:blue', markersize=8, label='End')
#     ]

#     for idx, threshold in enumerate(THRESHOLDS):
#         if idx >= len(axes) or threshold not in trajectories_by_threshold:
#             continue
            
#         ax = axes[idx]
#         tracks = trajectories_by_threshold[threshold]
        
#         plotted_count = 0
        
#         for obj_idx, matches in enumerate(common_objects):
#             # 1. Plot Ground Truth (Always plot if we matched it)
#             if obj_idx in gt_matches:
#                 gt_id = gt_matches[obj_idx]
#                 gt_pos = np.array(gt_tracks[gt_id]['positions'])
                
#                 # Plot GT as thick transparent line
#                 ax.plot(gt_pos[:, 0], gt_pos[:, 1], color='black', 
#                         linewidth=5, alpha=0.25, zorder=1)
            
#             # 2. Plot Prediction (If exists for this threshold)
#             if threshold in matches:
#                 track_id = matches[threshold]
#                 if track_id in tracks:
#                     data = tracks[track_id]
#                     pos = np.array(data['positions'])
                    
#                     if len(pos) > 1:
#                         plotted_count += 1
#                         color = plt.cm.tab10(obj_idx % 10)
                        
#                         # Dashed line for prediction to see GT underneath
#                         ax.plot(pos[:, 0], pos[:, 1], color=color, 
#                                linestyle='--', linewidth=2.5, alpha=1.0, zorder=2)
                        
#                         # Markers
#                         ax.scatter(pos[0, 0], pos[0, 1], color=color, marker='o', s=50, zorder=3, edgecolors='white')
#                         ax.scatter(pos[-1, 0], pos[-1, 1], color=color, marker='s', s=70, zorder=3, edgecolors='white')

#         # Subplot Styling
#         ax.set_title(f"$\chi^2$ = {threshold}", fontsize=14, fontweight='bold')
#         ax.set_xlim(x_lim)
#         ax.set_ylim(z_lim)
#         ax.set_xlabel("Lateral (x) [m]")
#         ax.set_ylabel("Forward (z) [m]")
#         ax.grid(True, linestyle=':', alpha=0.6)
#         ax.set_aspect('equal')

#     # Add global legend
#     fig.legend(handles=legend_elements, loc='upper center', ncol=4, fontsize=12)
#     plt.tight_layout()
#     plt.subplots_adjust(top=0.90) # Make room for legend
    
#     out_path = os.path.join(OUTPUT_DIR, f"seq_{SEQUENCE}_gt_validation.png")
#     plt.savefig(out_path, dpi=300, bbox_inches='tight')
#     print(f"[success] Saved GT validation plot: {out_path}")

# def main():
#     print("=== Loading Ground Truth ===")
#     gt_tracks = load_ground_truth(SEQUENCE)
#     if not gt_tracks:
#         print("[error] Could not load GT. Check path.")
#         return

#     print("\n=== Loading Predictions ===")
#     trajectories_by_threshold = {}
#     for th in THRESHOLDS:
#         res = load_trajectories_for_threshold(th, SEQUENCE)
#         if res: trajectories_by_threshold[th] = res
    
#     if not trajectories_by_threshold:
#         print("[error] No predictions loaded.")
#         return

#     print("\n=== Processing ===")
#     # 1. Find common objects (Predictions only)
#     common_objs = find_common_objects_across_thresholds(trajectories_by_threshold)
#     print(f"[info] Identified {len(common_objs)} common objects for visualization.")
    
#     # 2. Match these common objects to Ground Truth
#     gt_matches = match_predictions_to_gt(common_objs, trajectories_by_threshold, gt_tracks)
#     print(f"[info] Matched {len(gt_matches)} objects to Ground Truth IDs.")
    
#     # 3. Plot
#     create_corrected_trajectory_comparison(trajectories_by_threshold, common_objs, gt_tracks, gt_matches)

# if __name__ == "__main__":
#     main()



# import pandas as pd
# import numpy as np
# import matplotlib.pyplot as plt
# from matplotlib.lines import Line2D
# import os

# # ===================== CONFIGURATION ===================== #
# # 1. Directories
# GT_DIR = "/home/umusa/JMODT/data/tracking/training/label_02"
# # Note: Use {TH} as placeholder for the threshold value
# RESULTS_TEMPLATE = "/home/umusa/JMODT/EagerMOT/workspace/training/centerpoint_yolo12_yolo12_val/training/centerpoint_yolo12_yolo12_val/Tracking_results/tracking_det_0_0_seg_0.0_0.0_bbox_0.3_0.2_kf_maha_hybrid_0.0_0.3_a5_12_h2_3_2d_age_5_12_chi2_{TH}_cleaning_0_3d"

# # 2. Sequence & Parameters
# SEQ_ID = "0019"  # Ensure this matches the sequence you are analyzing
# THRESHOLDS = ["3.0", "5.991", "7.815", "9.348", "12.0", "15.0"]

# # 3. Target Objects (The "5 Common Objects")
# # Replace these IDs with the actual GT IDs of the cars you want to highlight
# # You can find these by looking at the GT file or plotting all once.
# TARGET_GT_IDS = [1, 2, 3, 4, 5] 

# # 4. Visual Settings
# FIG_SIZE = (18, 12)  # Large size for clarity
# LINE_WIDTH_GT = 6    # Thick "Road" line
# LINE_WIDTH_PRED = 2.5 # Thin "Car" line
# ALPHA_GT = 0.3       # Transparency of GT
# MATCH_DIST = 2.0     # Meters to consider a match

# # ========================================================= #

# def load_kitti(path):
#     """Robustly loads KITTI format txt file."""
#     if not os.path.exists(path): return pd.DataFrame()
#     cols = ["frame", "track_id", "type", "truncated", "occluded", "alpha", 
#             "l", "t", "r", "b", "h", "w", "l3d", "x", "y", "z", "ry", "score"]
#     try:
#         df = pd.read_csv(path, sep=' ', header=None)
#         if len(df.columns) == 17: df.columns = cols[:-1]
#         else: df.columns = cols
#         return df
#     except: return pd.DataFrame()

# def get_stats_and_matches(gt_targets, pred_df):
#     """
#     Calculates the subtitles stats and finds matching tracks.
#     Returns: stats_dict, matched_tracks_dict
#     """
#     # 1. Basic Stats (Fragmentation metrics)
#     # Filter predictions to only those that are spatially relevant to our targets
#     # (To avoid counting background noise tracks in the 'Avg Frames' stat)
#     relevant_preds = []
    
#     matches_map = {} # GT_ID -> List of [Pred_Track_DF]
    
#     # 2. Matching Logic
#     for gt_id, gt_data in gt_targets.items():
#         matches_map[gt_id] = []
        
#         # Find time-overlapping predictions
#         common_frames = pred_df[pred_df['frame'].isin(gt_data['frame'])]
        
#         for pid in common_frames['track_id'].unique():
#             ptrack = pred_df[pred_df['track_id'] == pid]
            
#             # Check spatial distance
#             merged = pd.merge(gt_data[['frame', 'x', 'z']], ptrack[['frame', 'x', 'z']], on='frame')
#             if len(merged) < 5: continue
            
#             dist = np.sqrt((merged['x_x'] - merged['x_y'])**2 + (merged['z_x'] - merged['z_y'])**2).mean()
            
#             if dist < MATCH_DIST:
#                 matches_map[gt_id].append(ptrack)
#                 relevant_preds.append(pid)

#     # 3. Compute Metrics based on RELEVANT tracks (the ones interacting with our targets)
#     relevant_preds = list(set(relevant_preds))
    
#     if len(relevant_preds) == 0:
#         return {"n_tracks": 0, "avg_len": 0, "common": 0}, matches_map

#     # Calculate Avg Length of the relevant tracks
#     track_lengths = [len(pred_df[pred_df['track_id'] == pid]) for pid in relevant_preds]
#     avg_len = np.mean(track_lengths)
    
#     # Count how many GT objects were successfully tracked (at least 1 match)
#     common_count = sum(1 for k, v in matches_map.items() if len(v) > 0)
    
#     return {
#         "n_tracks": len(relevant_preds),
#         "avg_len": avg_len,
#         "common": common_count
#     }, matches_map

# def main():
#     print(f"--- Generating Trajectory Comparison for Seq {SEQ_ID} ---")
    
#     # 1. Load Ground Truth
#     gt_path = os.path.join(GT_DIR, f"{SEQ_ID}.txt")
#     gt_all = load_kitti(gt_path)
#     if gt_all.empty:
#         print(f"Error: Could not load GT at {gt_path}")
#         return

#     # Filter for specific targets
#     gt_targets = {tid: gt_all[gt_all['track_id'] == tid] for tid in TARGET_GT_IDS}
#     gt_targets = {k: v for k, v in gt_targets.items() if not v.empty} # Remove empty
    
#     # 2. Setup Plot Grid
#     fig, axes = plt.subplots(2, 3, figsize=FIG_SIZE)
#     axes = axes.flatten()
    
#     # Assign specific colors to specific GT IDs for consistency
#     # Tab10 has 10 colors. We map the first GT ID to Blue, second to Orange, etc.
#     colors = plt.cm.tab10.colors
#     gt_color_map = {tid: colors[i % len(colors)] for i, tid in enumerate(gt_targets.keys())}

#     # 3. Process Thresholds
#     for idx, th in enumerate(THRESHOLDS):
#         if idx >= len(axes): break
#         ax = axes[idx]
        
#         # Load Predictions
#         base_folder = RESULTS_TEMPLATE.replace("{TH}", th)
#         # Handle the /data subdirectory structure
#         if os.path.exists(os.path.join(base_folder, "data", f"{SEQ_ID}.txt")):
#             pred_path = os.path.join(base_folder, "data", f"{SEQ_ID}.txt")
#         else:
#             pred_path = os.path.join(base_folder, f"{SEQ_ID}.txt")
            
#         print(f"Processing Threshold {th}...")
#         pred_all = load_kitti(pred_path)
        
#         # Get Stats & Matches
#         if not pred_all.empty:
#             stats, matches_map = get_stats_and_matches(gt_targets, pred_all)
#         else:
#             stats = {"n_tracks": 0, "avg_len": 0, "common": 0}
#             matches_map = {}

#         # --- PLOTTING ---
        
#         # A. Plot Ground Truth (The "Ghost Path")
#         # We plot ALL targets in Gray/Black first to set the "Road"
#         for gt_id, gt_data in gt_targets.items():
#             # Use 'black' or dark gray for high contrast 'shadow'
#             ax.plot(gt_data['x'], gt_data['z'], color='black', 
#                     linewidth=LINE_WIDTH_GT, alpha=ALPHA_GT, 
#                     label='Ground Truth' if idx==0 and gt_id==list(gt_targets.keys())[0] else "")
            
#             # Start Marker (GT)
#             ax.plot(gt_data.iloc[0]['x'], gt_data.iloc[0]['z'], 'o', 
#                     color='black', markersize=6, alpha=0.3)

#         # B. Plot Predictions (The "Active Track")
#         for gt_id, preds_list in matches_map.items():
#             # Use the color assigned to this GT object
#             c = gt_color_map[gt_id]
            
#             for ptrack in preds_list:
#                 # Plot solid colored line ON TOP of the gray shadow
#                 ax.plot(ptrack['x'], ptrack['z'], color=c, 
#                         linewidth=LINE_WIDTH_PRED, linestyle='-', alpha=0.9)
                
#                 # End Marker (Prediction) - Helps see where track died
#                 ax.plot(ptrack.iloc[-1]['x'], ptrack.iloc[-1]['z'], 's', 
#                         color=c, markersize=7, markeredgecolor='white', markeredgewidth=1)

#         # --- FORMATTING ---
#         # Title with Stats
#         title_str = (f"$\chi^2$ = {th}\n"
#                      f"{stats['n_tracks']} tracks | Avg: {stats['avg_len']:.0f} frames\n"
#                      f"{stats['common']}/{len(gt_targets)} common objects")
        
#         ax.set_title(title_str, fontsize=14, fontweight='bold')
#         ax.set_xlabel("Lateral (x) [m]")
#         ax.set_ylabel("Forward (z) [m]")
#         ax.grid(True, linestyle=':', alpha=0.6)
#         ax.axis('equal')
        
#         # Standardize Limits (Optional: calculates based on first plot to keep scale consistent)
#         if idx == 0:
#             xlim = ax.get_xlim()
#             ylim = ax.get_ylim()
#         else:
#             ax.set_xlim(xlim)
#             ax.set_ylim(ylim)

#     # Global Legend
#     custom_lines = [
#         Line2D([0], [0], color='black', lw=6, alpha=0.3, label='Ground Truth Path'),
#         Line2D([0], [0], color=colors[0], lw=2.5, label='Predicted Track (Obj A)'),
#         Line2D([0], [0], color=colors[1], lw=2.5, label='Predicted Track (Obj B)'),
#         Line2D([0], [0], marker='s', color='gray', linestyle='None', label='Track End Point')
#     ]
#     fig.legend(handles=custom_lines, loc='upper center', ncol=4, fontsize=14, bbox_to_anchor=(0.5, 0.98))
    
#     plt.tight_layout()
#     plt.subplots_adjust(top=0.88, hspace=0.3)
    
#     out_path = os.path.join(os.getcwd(), "figs", f"paper_trajectory_final_{SEQ_ID}.png")
#     os.makedirs(os.path.dirname(out_path), exist_ok=True)
#     plt.savefig(out_path, dpi=300)
#     print(f"SUCCESS: Figure saved to {out_path}")

# if __name__ == "__main__":
#     main()



import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import os

# ===================== CONFIGURATION ===================== #
GT_DIR = "/home/umusa/JMODT/data/tracking/training/label_02"
# Use {TH} as placeholder for the threshold value
RESULTS_TEMPLATE = "/home/umusa/JMODT/EagerMOT/workspace/training/centerpoint_yolo12_yolo12_val/training/centerpoint_yolo12_yolo12_val/Tracking_results/tracking_det_0_0_seg_0.0_0.0_bbox_0.3_0.2_kf_maha_hybrid_0.0_0.3_a5_12_h2_3_2d_age_5_12_chi2_{TH}_cleaning_0_3d"

SEQ_ID = "0019"
THRESHOLDS = ["3.0", "5.991", "7.815", "9.348", "12.0", "15.0"]

# Target GT IDs (The 5 objects you are analyzing)
TARGET_GT_IDS = [1, 2, 3, 4, 5] 

# Matching Settings
MATCH_DIST = 2.0     # Meters
MIN_OVERLAP = 5      # Frames

# Visual Settings
FIG_SIZE = (18, 12)
COLORS = plt.cm.tab10.colors # 10 distinct colors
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

def get_fragmentation_stats(gt_targets, pred_df):
    """
    Calculates stats based on Fragments.
    1. For each GT object, find ALL matching prediction fragments.
    2. Total Tracks = Sum of fragments across all 5 objects.
    3. Avg Frames = Average length of these fragments.
    """
    matches_map = {} # GT_ID -> List of prediction DataFrames
    
    total_fragments_count = 0
    total_frames_sum = 0
    objects_tracked_count = 0
    
    for gt_id, gt_data in gt_targets.items():
        matches_map[gt_id] = []
        
        # Find all prediction IDs that overlap this GT object
        common_frames = pred_df[pred_df['frame'].isin(gt_data['frame'])]
        
        # Check each candidate prediction ID
        fragments_for_this_obj = []
        for pid in common_frames['track_id'].unique():
            ptrack = pred_df[pred_df['track_id'] == pid]
            
            # Check spatial distance during overlap
            merged = pd.merge(gt_data[['frame', 'x', 'z']], 
                              ptrack[['frame', 'x', 'z']], 
                              on='frame')
            
            if len(merged) < MIN_OVERLAP: continue
            
            dist = np.sqrt((merged['x_x'] - merged['x_y'])**2 + 
                           (merged['z_x'] - merged['z_y'])**2).mean()
            
            if dist < MATCH_DIST:
                fragments_for_this_obj.append(ptrack)
        
        # Update Stats
        if len(fragments_for_this_obj) > 0:
            objects_tracked_count += 1
            matches_map[gt_id] = fragments_for_this_obj
            
            total_fragments_count += len(fragments_for_this_obj)
            for frag in fragments_for_this_obj:
                total_frames_sum += len(frag)

    # Calculate Average
    avg_len = 0
    if total_fragments_count > 0:
        avg_len = total_frames_sum / total_fragments_count
        
    return {
        "fragments": total_fragments_count,
        "avg_len": avg_len,
        "common": objects_tracked_count
    }, matches_map

def main():
    print(f"--- Processing Seq {SEQ_ID} ---")
    
    # 1. Load GT
    gt_path = os.path.join(GT_DIR, f"{SEQ_ID}.txt")
    gt_all = load_kitti(gt_path)
    if gt_all.empty:
        print("Error: GT not found.")
        return

    gt_targets = {tid: gt_all[gt_all['track_id'] == tid] for tid in TARGET_GT_IDS}
    gt_targets = {k: v for k, v in gt_targets.items() if not v.empty}
    
    # Map colors to GT IDs
    gt_color_map = {tid: COLORS[i % len(COLORS)] for i, tid in enumerate(gt_targets.keys())}

    # 2. Setup Plot
    fig, axes = plt.subplots(2, 3, figsize=FIG_SIZE)
    axes = axes.flatten()

    for idx, th in enumerate(THRESHOLDS):
        ax = axes[idx]
        if idx >= len(axes): break
        
        # Load Preds
        base_folder = RESULTS_TEMPLATE.replace("{TH}", th)
        if os.path.exists(os.path.join(base_folder, "data", f"{SEQ_ID}.txt")):
            pred_path = os.path.join(base_folder, "data", f"{SEQ_ID}.txt")
        else:
            pred_path = os.path.join(base_folder, f"{SEQ_ID}.txt")
            
        print(f"Processing {th}...")
        pred_all = load_kitti(pred_path)
        
        if pred_all.empty:
            ax.set_title(f"$\chi^2$={th}\nNo Data")
            continue

        # --- CALC STATS ---
        stats, matches_map = get_fragmentation_stats(gt_targets, pred_all)

        # --- PLOTTING ---
        
        # A. Ghost Path (Ground Truth)
        for gt_id, gt_data in gt_targets.items():
            # Thick, semi-transparent gray line
            ax.plot(gt_data['x'], gt_data['z'], color='black', 
                    linewidth=6, alpha=0.2, zorder=1)
            
            # Start marker
            ax.plot(gt_data.iloc[0]['x'], gt_data.iloc[0]['z'], 'o', 
                    color='black', markersize=5, alpha=0.3)

        # B. Fragments (Predictions)
        for gt_id, fragments in matches_map.items():
            c = gt_color_map[gt_id]
            
            for frag in fragments:
                # Solid colored line on top of the ghost path
                ax.plot(frag['x'], frag['z'], color=c, 
                        linewidth=2.5, linestyle='-', alpha=0.9, zorder=2)
                
                # End marker (Square) - shows where a fragment died
                ax.plot(frag.iloc[-1]['x'], frag.iloc[-1]['z'], 's', 
                        color=c, markersize=6, markeredgecolor='white', markeredgewidth=1, zorder=3)

        # --- SUBTITLE ---
        # "75 tracks" -> "75 Fragments" (to be precise based on your definition)
        title_str = (f"$\chi^2$ = {th}\n"
                     f"{stats['fragments']} tracks | Avg: {stats['avg_len']:.0f} frames\n"
                     f"{stats['common']}/{len(gt_targets)} common objects")
        
        ax.set_title(title_str, fontsize=14, fontweight='bold')
        ax.set_xlabel("Lateral (x) [m]")
        ax.set_ylabel("Forward (z) [m]")
        ax.grid(True, linestyle=':', alpha=0.6)
        
        # Fix scale based on first plot to keep comparison fair
        if idx == 0:
            xlim = ax.get_xlim()
            ylim = ax.get_ylim()
        else:
            ax.set_xlim(xlim)
            ax.set_ylim(ylim)
        ax.set_aspect('equal')

    # Legend
    legend_elements = [
        Line2D([0], [0], color='black', lw=6, alpha=0.2, label='Ground Truth (Ghost)'),
        Line2D([0], [0], color=COLORS[0], lw=2.5, label='Predicted Fragment'),
        Line2D([0], [0], marker='s', color='gray', linestyle='None', label='Fragment End (Break)')
    ]
    fig.legend(handles=legend_elements, loc='upper center', ncol=3, fontsize=14, bbox_to_anchor=(0.5, 0.98))
    
    plt.tight_layout()
    plt.subplots_adjust(top=0.88, hspace=0.35)
    
    out_path = os.path.join(os.getcwd(), "figs", f"trajectory_paper_final_{SEQ_ID}.png")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, dpi=300)
    print(f"Saved: {out_path}")

if __name__ == "__main__":
    main()