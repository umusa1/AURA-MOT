# import pandas as pd
# import numpy as np
# import matplotlib.pyplot as plt
# import os
# import glob
# from scipy.spatial.distance import cdist

# # --- CONFIGURATION ---
# # 1. Ground Truth Directory
# GT_DIR = "/home/umusa/JMODT/data/tracking/training/label_02"

# # 2. Results Base Path (Use {TH} as placeholder for the threshold value)
# # This matches your specific folder structure
# RESULTS_TEMPLATE = "/home/umusa/JMODT/EagerMOT/workspace/training/centerpoint_yolo12_yolo12_val/training/centerpoint_yolo12_yolo12_val/Tracking_results/tracking_det_0_0_seg_0.0_0.0_bbox_0.3_0.2_kf_maha_hybrid_0.0_0.3_a5_12_h2_3_2d_age_5_12_chi2_{TH}_cleaning_0_3d/data"

# # 3. Sequence and Thresholds
# SEQ_ID = "0019"  # Sequence to plot
# THRESHOLDS = ["3.0", "5.991", "7.815", "9.348", "12.0", "15.0"]

# # 4. Which GT Object IDs to track? (The "5 Common Objects")
# # Check your GT file to pick interesting IDs (e.g., cars that turn or move far)
# # Example IDs: Replace these with the actual GT IDs you want to highlight
# TARGET_GT_IDS = [1, 3, 5, 10, 15] 

# # --- HELPERS ---
# def load_kitti(path):
#     """Loads KITTI format txt file."""
#     if not os.path.exists(path):
#         print(f"Warning: File not found {path}")
#         return pd.DataFrame()
        
#     # KITTI Tracking Format
#     cols = ["frame", "track_id", "type", "truncated", "occluded", "alpha", 
#             "l", "t", "r", "b", "h", "w", "l3d", "x", "y", "z", "ry", "score"]
    
#     try:
#         df = pd.read_csv(path, sep=' ', header=None)
#         # Handle 17 vs 18 columns (GT often lacks score)
#         if len(df.columns) == 17:
#             df.columns = cols[:-1]
#         else:
#             df.columns = cols
#         return df
#     except Exception as e:
#         print(f"Error reading {path}: {e}")
#         return pd.DataFrame()

# def get_best_matching_track(gt_track, pred_df):
#     """
#     Finds the predicted track_id that best matches the given GT track 
#     by checking Euclidean distance overlap.
#     """
#     # Filter preds to same frame range as GT
#     common_frames = pred_df[pred_df['frame'].isin(gt_track['frame'])]
#     if common_frames.empty:
#         return None
    
#     # Calculate distances between GT position and all Pred positions in those frames
#     # We essentially vote for the ID that is closest most often
    
#     best_id = -1
#     min_dist_sum = float('inf')
    
#     unique_pred_ids = common_frames['track_id'].unique()
    
#     for pid in unique_pred_ids:
#         ptrack = common_frames[common_frames['track_id'] == pid]
        
#         # Inner join on frame to align timestamps
#         merged = pd.merge(gt_track[['frame', 'x', 'z']], 
#                           ptrack[['frame', 'x', 'z']], 
#                           on='frame', suffixes=('_gt', '_pr'))
        
#         if len(merged) < 5: # Ignore very short overlaps
#             continue
            
#         # Euclidean distance sum
#         dists = np.sqrt((merged['x_gt'] - merged['x_pr'])**2 + 
#                         (merged['z_gt'] - merged['z_pr'])**2)
#         dist_sum = dists.mean() # Mean distance error
        
#         if dist_sum < min_dist_sum:
#             min_dist_sum = dist_sum
#             best_id = pid
            
#     return best_id

# # --- MAIN PLOTTING ---
# def main():
#     # 1. Load Ground Truth
#     gt_path = os.path.join(GT_DIR, f"{SEQ_ID}.txt")
#     print(f"Loading GT from: {gt_path}")
#     gt_all = load_kitti(gt_path)
    
#     if gt_all.empty:
#         print("GT load failed.")
#         return

#     # Filter for target objects
#     gt_targets = {tid: gt_all[gt_all['track_id'] == tid] for tid in TARGET_GT_IDS}
    
#     # Setup Figure (Grid: 2 rows, 3 cols for 6 thresholds)
#     fig, axes = plt.subplots(2, 3, figsize=(18, 10))
#     axes = axes.flatten()
    
#     for idx, th in enumerate(THRESHOLDS):
#         ax = axes[idx]
        
#         # 2. Load Predictions for this Threshold
#         pred_path = os.path.join(RESULTS_TEMPLATE.replace("{TH}", th), f"{SEQ_ID}.txt")
#         print(f"Processing Threshold {th}...")
#         pred_all = load_kitti(pred_path)
        
#         # 3. Plot Each Target Object
#         colors = plt.cm.tab10(np.linspace(0, 1, len(TARGET_GT_IDS)))
        
#         legend_labels = []
        
#         for i, (gt_id, gt_data) in enumerate(gt_targets.items()):
#             color = colors[i]
            
#             # A. Plot GT (Solid Line)
#             # Use Z for Forward (Y-axis on plot), X for Lateral (X-axis on plot)
#             ax.plot(gt_data['x'], gt_data['z'], color=color, linewidth=3, alpha=0.4, 
#                     label=f'GT {gt_id}' if idx==0 else "")
            
#             # Start Point Marker (GT)
#             if not gt_data.empty:
#                 ax.plot(gt_data.iloc[0]['x'], gt_data.iloc[0]['z'], 'o', color=color, markersize=4, alpha=0.4)

#             # B. Find and Plot Matching Prediction
#             if not pred_all.empty:
#                 match_id = get_best_matching_track(gt_data, pred_all)
                
#                 if match_id is not None:
#                     pred_track = pred_all[pred_all['track_id'] == match_id]
                    
#                     # Plot Prediction (Dashed Line)
#                     ax.plot(pred_track['x'], pred_track['z'], color=color, linestyle='--', linewidth=2)
                    
#                     # Calculate Fragmentation (Just for title/info)
#                     # Simple check: did we need multiple IDs to cover this GT? (Advanced logic omitted for visual simplicity)
#                 else:
#                     # If lost track entirely
#                     pass

#         # Formatting
#         ax.set_title(f"$\chi^2$ = {th}", fontsize=14, fontweight='bold')
#         ax.set_xlabel("Lateral (x) [m]")
#         ax.set_ylabel("Forward (z) [m]")
#         ax.grid(True, linestyle=':', alpha=0.6)
#         ax.axis('equal')
        
#         # Optional: Add fragmentation stats text like in your original paper figure
#         # "XX tracks | Avg: YY frames"
    
#     # Create a custom legend for the whole figure
#     from matplotlib.lines import Line2D
#     custom_lines = [Line2D([0], [0], color='gray', lw=3, alpha=0.4),
#                     Line2D([0], [0], color='gray', lw=2, linestyle='--')]
#     fig.legend(custom_lines, ['Ground Truth', 'MOTrack Prediction'], loc='upper center', ncol=2, fontsize=14)
    
#     plt.tight_layout()
#     plt.subplots_adjust(top=0.92) # Make room for legend
    
#     out_file = "figs/trajectory_comparison_with_gt.png"
#     plt.savefig(out_file, dpi=300)
#     print(f"Saved comparison grid to {out_file}")

# if __name__ == "__main__":
#     main()


# import pandas as pd
# import numpy as np
# import matplotlib.pyplot as plt
# import os
# import glob
# from scipy.spatial.distance import cdist

# # --- CONFIGURATION ---
# # 1. Ground Truth Directory (Absolute Path)
# GT_DIR = "/home/umusa/JMODT/data/tracking/training/label_02"

# # 2. Results Base Path 
# # Use {TH} as placeholder for the threshold value
# # Double-check this path. I kept the double "training/centerpoint..." structure you mentioned.
# RESULTS_TEMPLATE = "/home/umusa/JMODT/EagerMOT/workspace/training/centerpoint_yolo12_yolo12_val/training/centerpoint_yolo12_yolo12_val/Tracking_results/tracking_det_0_0_seg_0.0_0.0_bbox_0.3_0.2_kf_maha_hybrid_0.0_0.3_a5_12_h2_3_2d_age_5_12_chi2_{TH}_cleaning_0_3d"

# # 3. Sequence and Thresholds
# SEQ_ID = "0016" 
# THRESHOLDS = ["3.0", "5.991", "7.815", "9.348", "12.0", "15.0"]

# # 4. Target GT IDs 
# TARGET_GT_IDS = [1, 2, 3, 4, 5] 

# # --- HELPERS ---
# def load_kitti(path):
#     if not os.path.exists(path):
#         return pd.DataFrame()
        
#     cols = ["frame", "track_id", "type", "truncated", "occluded", "alpha", 
#             "l", "t", "r", "b", "h", "w", "l3d", "x", "y", "z", "ry", "score"]
#     try:
#         df = pd.read_csv(path, sep=' ', header=None)
#         if len(df.columns) == 17: df.columns = cols[:-1]
#         else: df.columns = cols
#         return df
#     except Exception as e:
#         print(f"Error reading {path}: {e}")
#         return pd.DataFrame()

# def get_best_matching_track(gt_track, pred_df):
#     common_frames = pred_df[pred_df['frame'].isin(gt_track['frame'])]
#     if common_frames.empty: return None
    
#     best_id = -1
#     min_dist_sum = float('inf')
    
#     for pid in common_frames['track_id'].unique():
#         ptrack = common_frames[common_frames['track_id'] == pid]
#         merged = pd.merge(gt_track[['frame', 'x', 'z']], ptrack[['frame', 'x', 'z']], on='frame')
#         if len(merged) < 5: continue
            
#         dist = np.sqrt((merged['x_x'] - merged['x_y'])**2 + (merged['z_x'] - merged['z_y'])**2).mean()
#         if dist < min_dist_sum:
#             min_dist_sum = dist
#             best_id = pid
#     return best_id

# def main():
#     print(f"Current Working Directory: {os.getcwd()}")
    
#     # 1. Load Ground Truth
#     gt_path = os.path.join(GT_DIR, f"{SEQ_ID}.txt")
#     print(f"Loading GT from: {gt_path}")
#     gt_all = load_kitti(gt_path)
    
#     if gt_all.empty:
#         print(f"CRITICAL ERROR: Could not load GT file.")
#         print(f"Check if this file exists: {gt_path}")
#         return

#     gt_targets = {tid: gt_all[gt_all['track_id'] == tid] for tid in TARGET_GT_IDS}
#     gt_targets = {k: v for k, v in gt_targets.items() if not v.empty}

#     if not gt_targets:
#         print(f"No GT targets found for IDs {TARGET_GT_IDS}.")
#         print(f"Available GT IDs in {SEQ_ID}: {sorted(gt_all['track_id'].unique())[:10]}...")
#         return

#     # Setup Figure
#     fig, axes = plt.subplots(2, 3, figsize=(18, 10))
#     axes = axes.flatten()
    
#     for idx, th in enumerate(THRESHOLDS):
#         if idx >= len(axes): break
#         ax = axes[idx]
        
#         # 2. Path Logic
#         base_folder = RESULTS_TEMPLATE.replace("{TH}", th)
        
#         # Check if the folder itself exists
#         if not os.path.isdir(base_folder):
#             print(f"\n[Error] Threshold Folder NOT found: {base_folder}")
#             # Try to help debug the path
#             parent_dir = os.path.dirname(os.path.dirname(base_folder)) # Go up two levels
#             if os.path.exists(parent_dir):
#                 print(f"  -> Found parent dir: {parent_dir}")
#                 print(f"  -> Folders inside: {os.listdir(parent_dir)[:3]}...")
#             else:
#                 print(f"  -> Even parent dir not found: {parent_dir}")
#             pred_all = pd.DataFrame()
#         else:
#             # Check for /data subdirectory vs direct file
#             if os.path.exists(os.path.join(base_folder, "data", f"{SEQ_ID}.txt")):
#                 pred_path = os.path.join(base_folder, "data", f"{SEQ_ID}.txt")
#             else:
#                 pred_path = os.path.join(base_folder, f"{SEQ_ID}.txt")
            
#             print(f"Processing {th}: {pred_path}")
#             pred_all = load_kitti(pred_path)
        
#         # 3. Plotting
#         colors = plt.cm.tab10(np.linspace(0, 1, len(gt_targets)))
        
#         for i, (gt_id, gt_data) in enumerate(gt_targets.items()):
#             color = colors[i]
#             # Plot GT
#             ax.plot(gt_data['x'], gt_data['z'], color=color, linewidth=3, alpha=0.4)
#             if not gt_data.empty:
#                 ax.plot(gt_data.iloc[0]['x'], gt_data.iloc[0]['z'], 'o', color=color, markersize=4, alpha=0.4)

#             # Plot Pred
#             if not pred_all.empty:
#                 match_id = get_best_matching_track(gt_data, pred_all)
#                 if match_id is not None:
#                     pred_track = pred_all[pred_all['track_id'] == match_id]
#                     ax.plot(pred_track['x'], pred_track['z'], color=color, linestyle='--', linewidth=2)

#         ax.set_title(f"$\chi^2$ = {th}", fontsize=14, fontweight='bold')
#         ax.set_xlabel("Lateral (x) [m]")
#         ax.set_ylabel("Forward (z) [m]")
#         ax.grid(True, linestyle=':', alpha=0.6)
#         ax.axis('equal')
    
#     # Legend & Save
#     from matplotlib.lines import Line2D
#     custom_lines = [Line2D([0], [0], color='gray', lw=3, alpha=0.4),
#                     Line2D([0], [0], color='gray', lw=2, linestyle='--')]
#     fig.legend(custom_lines, ['Ground Truth', 'MOTrack Prediction'], loc='upper center', ncol=2, fontsize=14)
    
#     plt.tight_layout()
#     plt.subplots_adjust(top=0.92)
    
#     # Ensure output directory exists (Handles your FileNotFoundError)
#     out_dir = os.path.join(os.getcwd(), "figs")
#     os.makedirs(out_dir, exist_ok=True)
#     out_path = os.path.join(out_dir, "trajectory_comparison_with_gt.png")
    
#     plt.savefig(out_path, dpi=300)
#     print(f"\nSUCCESS: Saved comparison grid to {out_path}")

# if __name__ == "__main__":
#     main()


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import glob

# --- CONFIGURATION ---
GT_DIR = "/home/umusa/JMODT/data/tracking/training/label_02"
# Note: Ensure this template matches your folder structure exactly
RESULTS_TEMPLATE = "/home/umusa/JMODT/EagerMOT/workspace/training/centerpoint_yolo12_yolo12_val/training/centerpoint_yolo12_yolo12_val/Tracking_results/tracking_det_0_0_seg_0.0_0.0_bbox_0.3_0.2_kf_maha_hybrid_0.0_0.3_a5_12_h2_3_2d_age_5_12_chi2_{TH}_cleaning_0_3d"

SEQ_ID = "0016"
THRESHOLDS = ["3.0", "5.991", "7.815", "9.348", "12.0", "15.0"]

# The specific GT IDs you want to analyze (from Sequence 0019)
# Based on your previous PDF, these seemed to be the targets. 
# Update if you want specific cars.
TARGET_GT_IDS = [1, 2, 3, 4, 5] 

# Matching Criteria
MAX_DIST_THRESHOLD = 2.0  # Meters. Predictions further than this are ignored (removes noise).
MIN_OVERLAP_FRAMES = 5    # Minimum frames to consider a match.

# --- HELPERS ---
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

def find_matching_fragments(gt_track, pred_df):
    """
    Finds ALL prediction track_ids that match a single GT track.
    Returns a list of (track_id, dataframe) tuples.
    """
    matches = []
    
    # Filter preds to time range of GT
    common_frames = pred_df[pred_df['frame'].isin(gt_track['frame'])]
    if common_frames.empty: return []
    
    unique_pred_ids = common_frames['track_id'].unique()
    
    for pid in unique_pred_ids:
        ptrack = common_frames[common_frames['track_id'] == pid]
        
        # Merge on frame
        merged = pd.merge(gt_track[['frame', 'x', 'z']], 
                          ptrack[['frame', 'x', 'z', 'track_id']], 
                          on='frame', suffixes=('_gt', '_pr'))
        
        if len(merged) < MIN_OVERLAP_FRAMES:
            continue
            
        # Calculate Mean Euclidean Distance
        dist = np.sqrt((merged['x_gt'] - merged['x_pr'])**2 + 
                       (merged['z_gt'] - merged['z_pr'])**2).mean()
        
        # STRICT MATCHING: Only accept if close enough
        if dist < MAX_DIST_THRESHOLD:
            # Get the full track data for this ID
            full_ptrack = pred_df[pred_df['track_id'] == pid]
            matches.append(full_ptrack)
            
    return matches

def calculate_stats(gt_targets, pred_all):
    """
    Computes the metrics for the subtitle.
    """
    total_fragments = 0
    total_frames_tracked = 0
    matched_gt_count = 0
    all_matched_tracks = [] # List of DFs
    
    for gt_id, gt_data in gt_targets.items():
        fragments = find_matching_fragments(gt_data, pred_all)
        
        if len(fragments) > 0:
            matched_gt_count += 1
            total_fragments += len(fragments)
            for frag in fragments:
                total_frames_tracked += len(frag)
                all_matched_tracks.append(frag)
    
    avg_len = 0
    if total_fragments > 0:
        avg_len = total_frames_tracked / total_fragments
        
    return {
        "tracked": matched_gt_count,
        "fragments": total_fragments,
        "avg_len": avg_len,
        "plot_data": all_matched_tracks # Return data so we don't calculate twice
    }

# --- MAIN ---
def main():
    # 1. Load GT
    gt_path = os.path.join(GT_DIR, f"{SEQ_ID}.txt")
    print(f"Loading GT: {gt_path}")
    gt_all = load_kitti(gt_path)
    
    # Filter GT Targets
    gt_targets = {tid: gt_all[gt_all['track_id'] == tid] for tid in TARGET_GT_IDS}
    gt_targets = {k: v for k, v in gt_targets.items() if not v.empty}
    
    # 2. Setup Plot
    fig, axes = plt.subplots(2, 3, figsize=(18, 11)) # Slightly taller for subtitles
    axes = axes.flatten()
    
    # Colors for GT objects (Fixed color per object ID)
    color_map = plt.cm.tab10(np.linspace(0, 1, len(TARGET_GT_IDS)))
    gt_colors = {tid: color_map[i] for i, tid in enumerate(TARGET_GT_IDS)}

    for idx, th in enumerate(THRESHOLDS):
        if idx >= len(axes): break
        ax = axes[idx]
        
        # Load Preds
        base_folder = RESULTS_TEMPLATE.replace("{TH}", th)
        # Handle path variations
        if os.path.exists(os.path.join(base_folder, "data", f"{SEQ_ID}.txt")):
            pred_path = os.path.join(base_folder, "data", f"{SEQ_ID}.txt")
        else:
            pred_path = os.path.join(base_folder, f"{SEQ_ID}.txt")
            
        print(f"[{th}] Analyzing...")
        pred_all = load_kitti(pred_path)
        
        if pred_all.empty:
            ax.set_title(f"$\chi^2$={th}\nData Not Found")
            continue

        # --- CALCULATE STATISTICS & MATCHING ---
        stats = calculate_stats(gt_targets, pred_all)
        
        # --- PLOTTING ---
        # A. Plot Ground Truth (Solid)
        for gt_id, gt_data in gt_targets.items():
            c = gt_colors.get(gt_id, 'gray')
            ax.plot(gt_data['x'], gt_data['z'], color=c, linewidth=3, alpha=0.4, 
                    label='Ground Truth' if idx==0 and gt_id==TARGET_GT_IDS[0] else "")
            # Start marker
            ax.plot(gt_data.iloc[0]['x'], gt_data.iloc[0]['z'], 'o', color=c, alpha=0.4)

        # B. Plot Matched Fragments (Dashed)
        for ptrack in stats['plot_data']:
            # We color prediction same as the GT it matched closest to? 
            # Or just dashed gray to show "Attempt"?
            # Let's use dashed lines corresponding to the GT color to show successful association
            # (Note: Since we have the fragments list, we iterate. 
            # To get color, we'd need to know WHICH gt it matched. 
            # Re-running simple match for coloring)
            
            # Simple fallback color logic:
            ax.plot(ptrack['x'], ptrack['z'], color='black', linestyle='--', linewidth=1.5, alpha=0.7)

        # --- SUBTITLE WITH STATS ---
        # Format: Chi2 | X tracks | Avg: Y frames | Z/5 common objects
        title_str = (f"$\chi^2$ = {th}\n"
                     f"{stats['fragments']} tracks | Avg: {stats['avg_len']:.0f} frames\n"
                     f"{stats['tracked']}/{len(TARGET_GT_IDS)} common objects")
        
        ax.set_title(title_str, fontsize=12, fontweight='bold')
        ax.set_xlabel("Lateral (x) [m]")
        ax.set_ylabel("Forward (z) [m]")
        ax.grid(True, linestyle=':', alpha=0.6)
        ax.axis('equal')

    # Legend
    from matplotlib.lines import Line2D
    custom_lines = [Line2D([0], [0], color='gray', lw=3, alpha=0.4),
                    Line2D([0], [0], color='black', lw=1.5, linestyle='--')]
    fig.legend(custom_lines, ['Ground Truth', 'MOTrack Prediction'], loc='upper center', ncol=2, fontsize=14)
    
    plt.tight_layout()
    plt.subplots_adjust(top=0.88, hspace=0.35) # Increase spacing for multi-line titles
    
    out_path = "figs/trajectory_comparison_stats.png"
    os.makedirs("figs", exist_ok=True)
    plt.savefig(out_path, dpi=300)
    print(f"Saved: {out_path}")

if __name__ == "__main__":
    main()