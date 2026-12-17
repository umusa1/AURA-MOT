# #!/usr/bin/env python3
# """
# create_gt_trajectory_comparison_6thresholds.py

# Creates a 2×3 grid visualization with ground truth trajectories for 6 thresholds.
# """

# import os
# import numpy as np
# import matplotlib.pyplot as plt
# from collections import defaultdict
# import pandas as pd
# from matplotlib.lines import Line2D

# # ===================== CONFIG ===================== #
# # Update these paths according to your setup
# ROOT = "/home/umusa/JMODT/EagerMOT/workspace/training/centerpoint_yolo12_yolo12_val/training/centerpoint_yolo12_yolo12_val/Tracking_results"
# GT_DIR = "/home/umusa/JMODT/data/tracking/training/label_02"
# OUTPUT_DIR = "/home/umusa/JMODT/EagerMOT/Trajectories/gt_comparison_6thresholds"

# SEQUENCE = "0019"  # Change to your sequence
# THRESHOLDS = ["3.0", "5.991", "7.815", "9.348", "12.0", "15.0"]

# NUM_OBJECTS_TO_VISUALIZE = 5
# MAX_FRAMES = 2500
# MIN_TRACK_LENGTH = 20
# MATCH_DIST_THRESH = 2.0  # meters
# MIN_OVERLAP_FRAMES = 15

# # Color scheme for predictions (matching your original plot style)
# PREDICTION_COLORS = {
#     "3.0": "#d62728",    # Red
#     "5.991": "#ff7f0e",   # Orange
#     "7.815": "#2ca02c",   # Green
#     "9.348": "#1f77b4",   # Blue
#     "12.0": "#9467bd",    # Purple
#     "15.0": "#e377c2"     # Pink
# }

# # Ground truth styling
# GT_COLOR = "#000000"      # Black
# GT_ALPHA = 0.7
# GT_LINEWIDTH = 3
# GT_ZORDER = 1             # Draw behind predictions
# # ================================================== #

# os.makedirs(OUTPUT_DIR, exist_ok=True)

# def load_trajectories_from_file(file_path):
#     """Load KITTI format tracking files (GT or Preds)."""
#     trajectories = defaultdict(lambda: {'type': '', 'frames': [], 'positions': []})
    
#     if not os.path.exists(file_path):
#         print(f"[warn] File not found: {file_path}")
#         return {}
    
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
#                 except Exception as e:
#                     print(f"[warn] Parsing error in line: {line[:50]}...")
#                     continue

#                 trajectories[track_id]['type'] = obj_type
#                 trajectories[track_id]['frames'].append(frame)
#                 trajectories[track_id]['positions'].append((x, z))
                
#     except Exception as e:
#         print(f"[error] Failed to load {file_path}: {e}")
#         return {}
    
#     # Sort and filter by track length
#     valid_trajectories = {}
#     for track_id, data in trajectories.items():
#         if len(data['frames']) >= MIN_TRACK_LENGTH:
#             order = np.argsort(data['frames'])
#             data['frames'] = list(np.array(data['frames'])[order])
#             data['positions'] = [data['positions'][i] for i in order]
#             valid_trajectories[track_id] = data
            
#     return valid_trajectories

# def load_predictions_for_threshold(threshold_str, sequence=SEQUENCE):
#     """Load tracking results for a specific chi-square threshold."""
#     run_dir = (
#         f"{ROOT}/tracking_det_0_0_seg_0.0_0.0_bbox_0.3_0.2_kf_maha_hybrid_0.0_0.3_a5_12_h2_3_2d_age_5_12_"
#         f"chi2_{threshold_str}_cleaning_0_3d"
#     )
#     file_path = f"{run_dir}/{sequence}.txt"
#     print(f"[info] Loading predictions for χ²={threshold_str}")
#     return load_trajectories_from_file(file_path)

# def load_ground_truth(sequence=SEQUENCE):
#     """Load Ground Truth labels."""
#     file_path = f"{GT_DIR}/{sequence}.txt"
#     print(f"[info] Loading ground truth")
#     return load_trajectories_from_file(file_path)

# def compute_track_statistics(tracks):
#     """Compute average track length."""
#     if not tracks:
#         return 0, 0
#     lengths = [len(data['frames']) for data in tracks.values()]
#     return len(tracks), np.mean(lengths) if lengths else 0

# def find_stable_tracks_across_thresholds(trajectories_by_threshold):
#     """
#     Find tracks that appear consistently across multiple thresholds.
#     Returns a list where each element is a dict: {threshold: track_id}
#     """
#     stable_tracks = []
    
#     # Use the most permissive threshold (15.0) as reference to find long tracks
#     reference_threshold = "15.0"
#     if reference_threshold not in trajectories_by_threshold:
#         # Fallback to the first available threshold
#         reference_threshold = list(trajectories_by_threshold.keys())[0]
    
#     ref_tracks = trajectories_by_threshold[reference_threshold]
    
#     print(f"Using {reference_threshold} as reference threshold for finding stable tracks")
    
#     for ref_id, ref_data in list(ref_tracks.items())[:50]:  # Check first 50 tracks
#         # Extract reference track features
#         ref_positions = np.array(ref_data['positions'])
#         if len(ref_positions) < MIN_TRACK_LENGTH:
#             continue
        
#         ref_centroid = np.median(ref_positions, axis=0)
#         ref_start = ref_data['frames'][0]
#         ref_end = ref_data['frames'][-1]
        
#         matches = {reference_threshold: ref_id}
        
#         # Check other thresholds for matching tracks
#         for threshold in THRESHOLDS:
#             if threshold == reference_threshold or threshold not in trajectories_by_threshold:
#                 continue
            
#             best_match_id = None
#             best_distance = float('inf')
            
#             for track_id, track_data in trajectories_by_threshold[threshold].items():
#                 track_positions = np.array(track_data['positions'])
#                 if len(track_positions) < MIN_TRACK_LENGTH / 2:
#                     continue
                
#                 track_centroid = np.median(track_positions, axis=0)
#                 distance = np.linalg.norm(track_centroid - ref_centroid)
                
#                 # Check temporal overlap
#                 track_start = track_data['frames'][0]
#                 track_end = track_data['frames'][-1]
#                 overlap = min(ref_end, track_end) - max(ref_start, track_start)
                
#                 if distance < MATCH_DIST_THRESH and overlap > MIN_OVERLAP_FRAMES:
#                     if distance < best_distance:
#                         best_distance = distance
#                         best_match_id = track_id
            
#             if best_match_id is not None:
#                 matches[threshold] = best_match_id
        
#         # Keep if present in at least 4 thresholds (including reference)
#         if len(matches) >= 4:
#             stable_tracks.append(matches)
#             print(f"  Found stable track: present in {len(matches)} thresholds")
            
#             if len(stable_tracks) >= NUM_OBJECTS_TO_VISUALIZE:
#                 break
    
#     print(f"Total stable tracks found: {len(stable_tracks)}")
#     return stable_tracks

# def match_tracks_to_ground_truth(stable_tracks, trajectories_by_threshold, gt_tracks):
#     """
#     Match stable tracks to ground truth trajectories.
#     Returns dict: {track_index: (gt_id, best_threshold)}
#     """
#     matches = {}
    
#     for idx, track_dict in enumerate(stable_tracks):
#         best_gt_id = -1
#         best_threshold = None
#         best_error = float('inf')
        
#         # Try each threshold's version of this track
#         for threshold, track_id in track_dict.items():
#             if threshold not in trajectories_by_threshold:
#                 continue
#             if track_id not in trajectories_by_threshold[threshold]:
#                 continue
            
#             pred_data = trajectories_by_threshold[threshold][track_id]
#             pred_frames = np.array(pred_data['frames'])
#             pred_positions = np.array(pred_data['positions'])
            
#             for gt_id, gt_data in gt_tracks.items():
#                 gt_frames = np.array(gt_data['frames'])
#                 gt_positions = np.array(gt_data['positions'])
                
#                 # Find overlapping frames
#                 common_frames = np.intersect1d(pred_frames, gt_frames)
#                 if len(common_frames) < MIN_OVERLAP_FRAMES:
#                     continue
                
#                 # Get positions for common frames
#                 pred_indices = [np.where(pred_frames == f)[0][0] for f in common_frames]
#                 gt_indices = [np.where(gt_frames == f)[0][0] for f in common_frames]
                
#                 pred_common = pred_positions[pred_indices]
#                 gt_common = gt_positions[gt_indices]
                
#                 # Calculate average position error
#                 errors = np.linalg.norm(pred_common - gt_common, axis=1)
#                 mean_error = np.mean(errors)
                
#                 if mean_error < best_error and mean_error < MATCH_DIST_THRESH:
#                     best_error = mean_error
#                     best_gt_id = gt_id
#                     best_threshold = threshold
        
#         if best_gt_id != -1:
#             matches[idx] = (best_gt_id, best_threshold)
#             print(f"  Track {idx+1} matched to GT ID {best_gt_id} with χ²={best_threshold} (error: {best_error:.2f}m)")
    
#     return matches

# def create_2x3_gt_comparison_plot(trajectories_by_threshold, stable_tracks, gt_tracks, gt_matches):
#     """
#     Create a 2×3 grid plot showing ground truth and predictions for 6 thresholds.
#     """
#     fig, axes = plt.subplots(2, 3, figsize=(18, 12))
#     axes = axes.flatten()
    
#     # Colors for different objects
#     object_colors = plt.cm.tab10(np.linspace(0, 1, len(stable_tracks)))
    
#     # Collect all positions for consistent axis limits
#     all_x, all_z = [], []
    
#     for track_idx, track_dict in enumerate(stable_tracks):
#         # Add ground truth positions if matched
#         if track_idx in gt_matches:
#             gt_id, _ = gt_matches[track_idx]
#             gt_pos = np.array(gt_tracks[gt_id]['positions'])
#             all_x.extend(gt_pos[:, 0])
#             all_z.extend(gt_pos[:, 1])
        
#         # Add prediction positions
#         for threshold, track_id in track_dict.items():
#             if threshold in trajectories_by_threshold and track_id in trajectories_by_threshold[threshold]:
#                 pred_pos = np.array(trajectories_by_threshold[threshold][track_id]['positions'])
#                 all_x.extend(pred_pos[:, 0])
#                 all_z.extend(pred_pos[:, 1])
    
#     # Set axis limits with margin
#     if all_x and all_z:
#         x_margin = (max(all_x) - min(all_x)) * 0.15
#         z_margin = (max(all_z) - min(all_z)) * 0.15
#         x_lim = [min(all_x) - x_margin, max(all_x) + x_margin]
#         z_lim = [min(all_z) - z_margin, max(all_z) + z_margin]
#     else:
#         x_lim = [-10, 10]
#         z_lim = [-10, 10]
    
#     # Plot each threshold
#     for idx, threshold in enumerate(THRESHOLDS):
#         if idx >= len(axes):
#             break
            
#         ax = axes[idx]
        
#         # Plot ground truth first (background)
#         for track_idx, track_dict in enumerate(stable_tracks):
#             if track_idx in gt_matches:
#                 gt_id, _ = gt_matches[track_idx]
#                 gt_data = gt_tracks[gt_id]
#                 gt_pos = np.array(gt_data['positions'])
                
#                 # Plot ground truth (same in all subplots)
#                 ax.plot(gt_pos[:, 0], gt_pos[:, 1], 
#                        color=GT_COLOR, 
#                        linewidth=GT_LINEWIDTH, 
#                        alpha=GT_ALPHA,
#                        zorder=GT_ZORDER,
#                        label='Ground Truth' if track_idx == 0 and idx == 0 else "")
        
#         # Plot predictions for this threshold
#         for track_idx, track_dict in enumerate(stable_tracks):
#             if threshold in track_dict:
#                 track_id = track_dict[threshold]
#                 if threshold in trajectories_by_threshold and track_id in trajectories_by_threshold[threshold]:
#                     pred_data = trajectories_by_threshold[threshold][track_id]
#                     pred_pos = np.array(pred_data['positions'])
                    
#                     if len(pred_pos) > 1:
#                         color = object_colors[track_idx]
                        
#                         # Line style: solid for 7.815, dashed for others
#                         linestyle = '-' if threshold == "7.815" else '--'
#                         linewidth = 2.5 if threshold == "7.815" else 2.0
                        
#                         ax.plot(pred_pos[:, 0], pred_pos[:, 1], 
#                                color=color,
#                                linestyle=linestyle,
#                                linewidth=linewidth,
#                                alpha=0.9,
#                                zorder=2,
#                                label=f'Object {track_idx+1}' if threshold == "7.815" else "")
                        
#                         # Mark start and end points
#                         ax.scatter(pred_pos[0, 0], pred_pos[0, 1], 
#                                   color=color, marker='o', s=60,
#                                   zorder=3, edgecolors='white', linewidth=1)
#                         ax.scatter(pred_pos[-1, 0], pred_pos[-1, 1], 
#                                   color=color, marker='s', s=80,
#                                   zorder=3, edgecolors='white', linewidth=1)
        
#         # Add statistics box (matching your original plot style)
#         if threshold in trajectories_by_threshold:
#             num_tracks, avg_frames = compute_track_statistics(trajectories_by_threshold[threshold])
#             common_objects = len([td for td in stable_tracks if threshold in td])
            
#             stats_text = f'χ² = {threshold}\n{num_tracks} tracks | Avg: {avg_frames:.0f} frames\n{common_objects}/{len(stable_tracks)} objects'
            
#             ax.text(0.02, 0.98, stats_text, transform=ax.transAxes,
#                    verticalalignment='top', horizontalalignment='left',
#                    bbox=dict(boxstyle='round', facecolor='white', alpha=0.8),
#                    fontsize=10)
        
#         # Axis labels and grid
#         ax.set_xlabel('x (m)', fontsize=11)
#         ax.set_ylabel('z (m)', fontsize=11)
#         ax.set_xlim(x_lim)
#         ax.set_ylim(z_lim)
#         ax.grid(True, linestyle=':', alpha=0.5)
#         ax.set_aspect('equal', adjustable='box')
        
#         # Only show legend on first subplot
#         if idx == 0:
#             ax.legend(loc='upper left', fontsize=9)
    
#     # Add main title
#     plt.suptitle(f'Trajectory Comparison with Ground Truth - Sequence {SEQUENCE}', 
#                 fontsize=16, fontweight='bold', y=0.98)
    
#     plt.tight_layout()
    
#     # Save the figure
#     out_path = os.path.join(OUTPUT_DIR, f"seq_{SEQUENCE}_gt_6thresholds.png")
#     plt.savefig(out_path, dpi=300, bbox_inches='tight')
#     plt.close()
    
#     print(f"[success] Saved 2×3 comparison plot: {out_path}")
#     return out_path

# def create_individual_object_comparisons(trajectories_by_threshold, stable_tracks, gt_tracks, gt_matches):
#     """Create individual plots for each object showing all 6 thresholds."""
    
#     line_styles = {
#         "3.0": "--",
#         "5.991": "-.",
#         "7.815": "-",
#         "9.348": ":",
#         "12.0": (0, (3, 1, 1, 1)),
#         "15.0": (0, (5, 1))
#     }
    
#     for track_idx, track_dict in enumerate(stable_tracks):
#         fig, ax = plt.subplots(figsize=(12, 8))
        
#         # Plot ground truth if matched
#         if track_idx in gt_matches:
#             gt_id, best_threshold = gt_matches[track_idx]
#             gt_data = gt_tracks[gt_id]
#             gt_pos = np.array(gt_data['positions'])
            
#             ax.plot(gt_pos[:, 0], gt_pos[:, 1], 
#                    color=GT_COLOR, 
#                    linewidth=GT_LINEWIDTH, 
#                    alpha=GT_ALPHA,
#                    label=f'Ground Truth (ID: {gt_id})',
#                    zorder=1)
        
#         # Plot predictions for all 6 thresholds
#         plotted_thresholds = []
#         for threshold in THRESHOLDS:
#             if threshold in track_dict:
#                 track_id = track_dict[threshold]
#                 if threshold in trajectories_by_threshold and track_id in trajectories_by_threshold[threshold]:
#                     pred_data = trajectories_by_threshold[threshold][track_id]
#                     pred_pos = np.array(pred_data['positions'])
                    
#                     if len(pred_pos) > 1:
#                         linestyle = line_styles.get(threshold, "--")
#                         color = PREDICTION_COLORS.get(threshold, "#333333")
                        
#                         # Highlight if this was the best match for GT
#                         highlight = (track_idx in gt_matches and gt_matches[track_idx][1] == threshold)
#                         linewidth = 3 if highlight else 2
                        
#                         ax.plot(pred_pos[:, 0], pred_pos[:, 1], 
#                                color=color,
#                                linestyle=linestyle,
#                                linewidth=linewidth,
#                                alpha=0.9,
#                                label=f'χ²={threshold} (ID: {track_id})' + (' ✓' if highlight else ''),
#                                zorder=2)
                        
#                         # Mark start and end
#                         ax.scatter(pred_pos[0, 0], pred_pos[0, 1], 
#                                   color=color, marker='o', s=80, zorder=3)
#                         ax.scatter(pred_pos[-1, 0], pred_pos[-1, 1], 
#                                   color=color, marker='s', s=100, zorder=3)
                        
#                         plotted_thresholds.append(threshold)
        
#         # Customize plot
#         ax.set_xlabel('x (m)', fontsize=12)
#         ax.set_ylabel('z (m)', fontsize=12)
#         ax.set_title(f'Object {track_idx+1} - All 6 Thresholds vs Ground Truth', 
#                     fontsize=14, fontweight='bold')
#         ax.grid(True, linestyle=':', alpha=0.5)
#         ax.legend(loc='best', fontsize=9)
#         ax.set_aspect('equal', adjustable='box')
        
#         # Add summary text
#         if track_idx in gt_matches:
#             gt_id, best_thresh = gt_matches[track_idx]
#             summary_text = f"Matched to GT ID: {gt_id}\nBest threshold: χ²={best_thresh}"
#             ax.text(0.02, 0.02, summary_text, transform=ax.transAxes,
#                    bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
#         plt.tight_layout()
#         out_path = os.path.join(OUTPUT_DIR, f"seq_{SEQUENCE}_object_{track_idx+1}_6thresholds.png")
#         plt.savefig(out_path, dpi=300, bbox_inches='tight')
#         plt.close()
        
#         print(f"  Saved individual plot for Object {track_idx+1}")

# def generate_comprehensive_report(trajectories_by_threshold, gt_tracks, stable_tracks, gt_matches):
#     """Generate a comprehensive report with statistics."""
    
#     # Statistics for each threshold
#     threshold_stats = []
#     for threshold in THRESHOLDS:
#         if threshold in trajectories_by_threshold:
#             num_tracks, avg_frames = compute_track_statistics(trajectories_by_threshold[threshold])
#             common_objects = len([td for td in stable_tracks if threshold in td])
#             threshold_stats.append({
#                 'threshold': threshold,
#                 'num_tracks': num_tracks,
#                 'avg_frames': avg_frames,
#                 'common_objects': common_objects
#             })
    
#     # Create DataFrame
#     stats_df = pd.DataFrame(threshold_stats)
    
#     # Save to CSV
#     csv_path = os.path.join(OUTPUT_DIR, f"seq_{SEQUENCE}_stats.csv")
#     stats_df.to_csv(csv_path, index=False)
    
#     # Create markdown report
#     md_path = os.path.join(OUTPUT_DIR, f"seq_{SEQUENCE}_report.md")
#     with open(md_path, 'w') as f:
#         f.write(f"# Trajectory Analysis Report - Sequence {SEQUENCE}\n\n")
#         f.write(f"Generated with {len(THRESHOLDS)} thresholds\n\n")
        
#         f.write("## Summary Statistics\n\n")
#         f.write("| Threshold (χ²) | Tracks | Avg Length | Common Objects |\n")
#         f.write("|----------------|--------|------------|----------------|\n")
#         for _, row in stats_df.iterrows():
#             f.write(f"| {row['threshold']} | {row['num_tracks']} | {row['avg_frames']:.0f} | {row['common_objects']} |\n")
        
#         f.write(f"\n## Ground Truth Matching\n\n")
#         f.write(f"- Total stable tracks analyzed: {len(stable_tracks)}\n")
#         f.write(f"- Tracks matched to ground truth: {len(gt_matches)}\n")
#         if stable_tracks:
#             f.write(f"- Match rate: {len(gt_matches)/len(stable_tracks)*100:.1f}%\n")
        
#         f.write("\n## Best Performing Thresholds by Object\n\n")
#         for track_idx in range(len(stable_tracks)):
#             if track_idx in gt_matches:
#                 gt_id, best_thresh = gt_matches[track_idx]
#                 f.write(f"- Object {track_idx+1}: χ²={best_thresh} (GT ID: {gt_id})\n")
        
#         f.write("\n## Analysis Notes\n\n")
#         f.write("1. Ground truth trajectories are shown in black (thick line)\n")
#         f.write("2. Each object has a distinct color across all thresholds\n")
#         f.write("3. Reference threshold (χ²=7.815) uses solid lines, others use dashed\n")
#         f.write("4. Start points: circles, End points: squares\n")
#         f.write("5. The plot shows how tracking consistency varies with χ² gating threshold\n")
    
#     print(f"Report saved to: {md_path}")
    
#     # Print summary to console
#     print("\n" + "="*60)
#     print("ANALYSIS SUMMARY")
#     print("="*60)
#     print(f"Sequence: {SEQUENCE}")
#     print(f"Number of thresholds analyzed: {len(THRESHOLDS)}")
#     print(f"Stable tracks found: {len(stable_tracks)}")
#     print(f"Ground truth matches: {len(gt_matches)}")
#     if stable_tracks:
#         print(f"Match rate: {len(gt_matches)/len(stable_tracks)*100:.1f}%")
    
#     # Find threshold with most common objects
#     if not stats_df.empty:
#         best_thresh_idx = stats_df['common_objects'].idxmax()
#         best_row = stats_df.iloc[best_thresh_idx]
#         print(f"\nThreshold with most consistent tracking: χ²={best_row['threshold']}")
#         print(f"  Tracks: {best_row['num_tracks']}, Avg length: {best_row['avg_frames']:.0f} frames")
#         print(f"  Common objects: {best_row['common_objects']}/{len(stable_tracks)}")

# def main():
#     print("="*60)
#     print(f"GROUND TRUTH COMPARISON - 6 THRESHOLDS")
#     print(f"Sequence: {SEQUENCE}")
#     print("="*60)
    
#     # 1. Load ground truth
#     print("\n[1/5] Loading ground truth...")
#     gt_tracks = load_ground_truth(SEQUENCE)
#     if not gt_tracks:
#         print("[error] Failed to load ground truth")
#         return
#     print(f"   Loaded {len(gt_tracks)} ground truth tracks")
    
#     # 2. Load predictions for all 6 thresholds
#     print(f"\n[2/5] Loading predictions for {len(THRESHOLDS)} thresholds...")
#     trajectories_by_threshold = {}
#     for threshold in THRESHOLDS:
#         pred_tracks = load_predictions_for_threshold(threshold, SEQUENCE)
#         if pred_tracks:
#             trajectories_by_threshold[threshold] = pred_tracks
#             num_tracks, avg_frames = compute_track_statistics(pred_tracks)
#             print(f"   χ²={threshold}: {num_tracks} tracks, avg {avg_frames:.0f} frames")
#         else:
#             print(f"   [warn] No predictions for χ²={threshold}")
    
#     if len(trajectories_by_threshold) < 3:
#         print("[error] Need at least 3 thresholds for meaningful comparison")
#         return
    
#     # 3. Find stable tracks across thresholds
#     print(f"\n[3/5] Finding stable tracks across thresholds...")
#     stable_tracks = find_stable_tracks_across_thresholds(trajectories_by_threshold)
#     if not stable_tracks:
#         print("[error] No stable tracks found")
#         return
#     print(f"   Found {len(stable_tracks)} stable tracks")
    
#     # 4. Match to ground truth
#     print(f"\n[4/5] Matching tracks to ground truth...")
#     gt_matches = match_tracks_to_ground_truth(stable_tracks, trajectories_by_threshold, gt_tracks)
#     print(f"   Matched {len(gt_matches)}/{len(stable_tracks)} tracks to ground truth")
    
#     # 5. Create visualizations
#     print(f"\n[5/5] Creating visualizations...")
#     main_plot = create_2x3_gt_comparison_plot(trajectories_by_threshold, stable_tracks, gt_tracks, gt_matches)
#     create_individual_object_comparisons(trajectories_by_threshold, stable_tracks, gt_tracks, gt_matches)
#     generate_comprehensive_report(trajectories_by_threshold, gt_tracks, stable_tracks, gt_matches)
    
#     print("\n" + "="*60)
#     print("ANALYSIS COMPLETE")
#     print("="*60)
#     print(f"Main plot: {main_plot}")
#     print(f"Individual object plots and report in: {OUTPUT_DIR}")
#     print("="*60)

# if __name__ == "__main__":
#     main()



# #!/usr/bin/env python3
# """
# enhanced_gt_comparison.py

# Enhanced trajectory visualization with better aesthetics and focus on specific objects.
# """

# import os
# import numpy as np
# import matplotlib.pyplot as plt
# from collections import defaultdict
# import pandas as pd
# from matplotlib.lines import Line2D
# from matplotlib.patches import FancyBboxPatch
# import seaborn as sns

# # ===================== CONFIG ===================== #
# # Update these paths according to your setup
# ROOT = "/home/umusa/JMODT/EagerMOT/workspace/training/centerpoint_yolo12_yolo12_val/training/centerpoint_yolo12_yolo12_val/Tracking_results"
# GT_DIR = "/home/umusa/JMODT/data/tracking/training/label_02"
# OUTPUT_DIR = "/home/umusa/JMODT/EagerMOT/Trajectories/enhanced_gt_comparison"

# SEQUENCE = "0016"
# THRESHOLDS = ["3.0", "5.991", "7.815", "9.348", "12.0", "15.0"]

# # Select specific objects to visualize (0-based indexing)
# SELECTED_OBJECTS = [1, 2]  # Objects 2 and 3 (since indexing starts at 0)

# MAX_FRAMES = 2500
# MIN_TRACK_LENGTH = 20
# MATCH_DIST_THRESH = 2.0
# MIN_OVERLAP_FRAMES = 15

# # Enhanced color scheme for better aesthetics
# PREDICTION_COLORS = {
#     "3.0": "#FF6B6B",    # Coral Red
#     "5.991": "#FFA726",   # Orange
#     "7.815": "#4ECDC4",   # Turquoise
#     "9.348": "#42A5F5",   # Blue
#     "12.0": "#AB47BC",    # Purple
#     "15.0": "#FF77A9"     # Pink
# }

# # Ground truth styling
# GT_COLOR = "#2C3E50"      # Dark blue-gray
# GT_ALPHA = 0.8
# GT_LINEWIDTH = 4
# GT_ZORDER = 1

# # Object colors (for consistent coloring across thresholds)
# OBJECT_COLORS = {
#     0: "#E74C3C",  # Red for Object 1
#     1: "#3498DB",  # Blue for Object 2 (will be visualized)
#     2: "#2ECC71",  # Green for Object 3 (will be visualized)
#     3: "#F39C12",  # Orange for Object 4
#     4: "#9B59B6"   # Purple for Object 5
# }
# # ================================================== #

# os.makedirs(OUTPUT_DIR, exist_ok=True)

# def load_trajectories_from_file(file_path):
#     """Load KITTI format tracking files with error handling."""
#     trajectories = defaultdict(lambda: {'type': '', 'frames': [], 'positions': []})
    
#     if not os.path.exists(file_path):
#         print(f"⚠️  File not found: {file_path}")
#         return {}
    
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
#                     x = float(parts[13])
#                     z = float(parts[15])
#                 except Exception as e:
#                     continue

#                 trajectories[track_id]['type'] = obj_type
#                 trajectories[track_id]['frames'].append(frame)
#                 trajectories[track_id]['positions'].append((x, z))
                
#     except Exception as e:
#         print(f"❌ Failed to load {file_path}: {e}")
#         return {}
    
#     # Sort and filter by track length
#     valid_trajectories = {}
#     for track_id, data in trajectories.items():
#         if len(data['frames']) >= MIN_TRACK_LENGTH:
#             order = np.argsort(data['frames'])
#             data['frames'] = list(np.array(data['frames'])[order])
#             data['positions'] = [data['positions'][i] for i in order]
#             valid_trajectories[track_id] = data
            
#     return valid_trajectories

# def compute_track_statistics(tracks):
#     """Compute track statistics."""
#     if not tracks:
#         return 0, 0
#     lengths = [len(data['frames']) for data in tracks.values()]
#     return len(tracks), np.mean(lengths) if lengths else 0

# def find_stable_tracks_with_details(trajectories_by_threshold):
#     """Find stable tracks with detailed information."""
#     stable_tracks = []
    
#     # Use most permissive threshold as reference
#     ref_threshold = "15.0" if "15.0" in trajectories_by_threshold else list(trajectories_by_threshold.keys())[0]
#     ref_tracks = trajectories_by_threshold[ref_threshold]
    
#     print(f"🔍 Using {ref_threshold} as reference threshold")
    
#     for ref_id, ref_data in list(ref_tracks.items())[:30]:  # Check first 30 tracks
#         if len(ref_data['frames']) < MIN_TRACK_LENGTH:
#             continue
        
#         ref_positions = np.array(ref_data['positions'])
#         ref_centroid = np.mean(ref_positions, axis=0)
        
#         matches = {ref_threshold: ref_id}
        
#         # Check other thresholds
#         for threshold in THRESHOLDS:
#             if threshold == ref_threshold or threshold not in trajectories_by_threshold:
#                 continue
            
#             best_match_id = None
#             best_distance = float('inf')
            
#             for track_id, track_data in trajectories_by_threshold[threshold].items():
#                 if len(track_data['frames']) < MIN_TRACK_LENGTH / 2:
#                     continue
                
#                 track_positions = np.array(track_data['positions'])
#                 track_centroid = np.mean(track_positions, axis=0)
#                 distance = np.linalg.norm(track_centroid - ref_centroid)
                
#                 if distance < MATCH_DIST_THRESH:
#                     if distance < best_distance:
#                         best_distance = distance
#                         best_match_id = track_id
            
#             if best_match_id is not None:
#                 matches[threshold] = best_match_id
        
#         # Keep if present in at least 4 thresholds
#         if len(matches) >= 4:
#             stable_tracks.append(matches)
            
#             if len(stable_tracks) >= 5:  # We only need up to 5 for visualization
#                 break
    
#     print(f"📊 Found {len(stable_tracks)} stable tracks")
#     return stable_tracks

# def match_to_ground_truth(stable_tracks, trajectories_by_threshold, gt_tracks):
#     """Match stable tracks to ground truth."""
#     matches = {}
    
#     for idx, track_dict in enumerate(stable_tracks):
#         best_gt_id = -1
#         best_threshold = None
#         best_error = float('inf')
        
#         for threshold, track_id in track_dict.items():
#             if threshold not in trajectories_by_threshold:
#                 continue
#             if track_id not in trajectories_by_threshold[threshold]:
#                 continue
            
#             pred_data = trajectories_by_threshold[threshold][track_id]
#             pred_frames = np.array(pred_data['frames'])
#             pred_positions = np.array(pred_data['positions'])
            
#             for gt_id, gt_data in gt_tracks.items():
#                 gt_frames = np.array(gt_data['frames'])
#                 gt_positions = np.array(gt_data['positions'])
                
#                 common_frames = np.intersect1d(pred_frames, gt_frames)
#                 if len(common_frames) < MIN_OVERLAP_FRAMES:
#                     continue
                
#                 pred_indices = [np.where(pred_frames == f)[0][0] for f in common_frames]
#                 gt_indices = [np.where(gt_frames == f)[0][0] for f in common_frames]
                
#                 pred_common = pred_positions[pred_indices]
#                 gt_common = gt_positions[gt_indices]
                
#                 errors = np.linalg.norm(pred_common - gt_common, axis=1)
#                 mean_error = np.mean(errors)
                
#                 if mean_error < best_error and mean_error < MATCH_DIST_THRESH:
#                     best_error = mean_error
#                     best_gt_id = gt_id
#                     best_threshold = threshold
        
#         if best_gt_id != -1:
#             matches[idx] = (best_gt_id, best_threshold, best_error)
    
#     return matches

# def create_enhanced_comparison_plot(trajectories_by_threshold, stable_tracks, gt_tracks, gt_matches):
#     """
#     Create an enhanced 2×3 visualization with better aesthetics.
#     Focuses only on selected objects.
#     """
#     # Filter to only include selected objects
#     if SELECTED_OBJECTS:
#         stable_tracks = [stable_tracks[i] for i in SELECTED_OBJECTS if i < len(stable_tracks)]
#         filtered_matches = {new_idx: gt_matches[old_idx] for new_idx, old_idx in enumerate(SELECTED_OBJECTS) 
#                           if old_idx in gt_matches}
#         gt_matches = filtered_matches
    
#     if not stable_tracks:
#         print("⚠️  No selected objects found in stable tracks")
#         return None
    
#     # Set up the figure with custom style
#     plt.style.use('seaborn-v0_8-darkgrid')
#     fig, axes = plt.subplots(2, 3, figsize=(20, 13), constrained_layout=True)
#     axes = axes.flatten()
    
#     # Create a beautiful color palette
#     object_palette = sns.color_palette("husl", len(stable_tracks))
    
#     # Line styles for different thresholds
#     line_styles = {
#         "3.0": (0, (5, 10)),      # Long dash
#         "5.991": (0, (10, 5)),    # Dash-dot
#         "7.815": "solid",         # Solid for reference
#         "9.348": (0, (3, 5, 1, 5)),  # Dash-dot-dot
#         "12.0": "dotted",         # Dotted
#         "15.0": "dashed"          # Dashed
#     }
    
#     # Line widths for different thresholds
#     line_widths = {
#         "3.0": 2.0,
#         "5.991": 2.2,
#         "7.815": 3.0,  # Thicker for reference
#         "9.348": 2.0,
#         "12.0": 2.0,
#         "15.0": 2.0
#     }
    
#     # Marker styles for start/end points
#     marker_styles = {
#         'start': {'marker': 'o', 's': 120, 'edgecolors': 'white', 'linewidth': 1.5},
#         'end': {'marker': 's', 's': 150, 'edgecolors': 'white', 'linewidth': 1.5}
#     }
    
#     # Collect all positions for consistent axis limits
#     all_x, all_z = [], []
    
#     for track_idx, track_dict in enumerate(stable_tracks):
#         if track_idx in gt_matches:
#             gt_id, _, _ = gt_matches[track_idx]
#             gt_pos = np.array(gt_tracks[gt_id]['positions'])
#             all_x.extend(gt_pos[:, 0])
#             all_z.extend(gt_pos[:, 1])
        
#         for threshold, track_id in track_dict.items():
#             if threshold in trajectories_by_threshold and track_id in trajectories_by_threshold[threshold]:
#                 pred_pos = np.array(trajectories_by_threshold[threshold][track_id]['positions'])
#                 all_x.extend(pred_pos[:, 0])
#                 all_z.extend(pred_pos[:, 1])
    
#     # Set axis limits with generous margins
#     if all_x and all_z:
#         x_range = max(all_x) - min(all_x)
#         z_range = max(all_z) - min(all_z)
#         x_margin = x_range * 0.2
#         z_margin = z_range * 0.2
#         x_lim = [min(all_x) - x_margin, max(all_x) + x_margin]
#         z_lim = [min(all_z) - z_margin, max(all_z) + z_margin]
#     else:
#         x_lim = [-15, 15]
#         z_lim = [-15, 15]
    
#     # Plot each threshold
#     for idx, threshold in enumerate(THRESHOLDS):
#         if idx >= len(axes):
#             break
            
#         ax = axes[idx]
        
#         # Set background color
#         ax.set_facecolor('#f8f9fa')
        
#         # Plot ground truth first
#         for track_idx, track_dict in enumerate(stable_tracks):
#             if track_idx in gt_matches:
#                 gt_id, _, _ = gt_matches[track_idx]
#                 gt_data = gt_tracks[gt_id]
#                 gt_pos = np.array(gt_data['positions'])
                
#                 # Enhanced ground truth line with shadow effect
#                 ax.plot(gt_pos[:, 0], gt_pos[:, 1], 
#                        color=GT_COLOR, 
#                        linewidth=GT_LINEWIDTH + 2,
#                        alpha=0.3,
#                        zorder=GT_ZORDER)
                
#                 ax.plot(gt_pos[:, 0], gt_pos[:, 1], 
#                        color=GT_COLOR, 
#                        linewidth=GT_LINEWIDTH,
#                        alpha=GT_ALPHA,
#                        zorder=GT_ZORDER + 1,
#                        label='Ground Truth' if track_idx == 0 else "")
        
#         # Plot predictions for this threshold
#         for track_idx, track_dict in enumerate(stable_tracks):
#             if threshold in track_dict:
#                 track_id = track_dict[threshold]
#                 if threshold in trajectories_by_threshold and track_id in trajectories_by_threshold[threshold]:
#                     pred_data = trajectories_by_threshold[threshold][track_id]
#                     pred_pos = np.array(pred_data['positions'])
                    
#                     if len(pred_pos) > 1:
#                         color = object_palette[track_idx]
#                         linestyle = line_styles.get(threshold, "--")
#                         linewidth = line_widths.get(threshold, 2.0)
                        
#                         # Check if this was the best match for GT
#                         is_best_match = (track_idx in gt_matches and 
#                                         gt_matches[track_idx][1] == threshold)
                        
#                         if is_best_match:
#                             linewidth += 1.0
#                             alpha = 1.0
#                         else:
#                             alpha = 0.85
                        
#                         # Plot trajectory with enhanced styling
#                         ax.plot(pred_pos[:, 0], pred_pos[:, 1], 
#                                color=color,
#                                linestyle=linestyle,
#                                linewidth=linewidth,
#                                alpha=alpha,
#                                zorder=10 + track_idx,
#                                label=f'Object {SELECTED_OBJECTS[track_idx] + 1}' if is_best_match else "")
                        
#                         # Enhanced markers with glow effect
#                         ax.scatter(pred_pos[0, 0], pred_pos[0, 1], 
#                                   color=color, 
#                                   **marker_styles['start'],
#                                   zorder=20 + track_idx)
#                         ax.scatter(pred_pos[-1, 0], pred_pos[-1, 1], 
#                                   color=color, 
#                                   **marker_styles['end'],
#                                   zorder=20 + track_idx)
        
#         # Add elegant statistics box
#         if threshold in trajectories_by_threshold:
#             num_tracks, avg_frames = compute_track_statistics(trajectories_by_threshold[threshold])
#             common_objects = len([td for td in stable_tracks if threshold in td])
            
#             stats_text = f'χ² = {threshold}\nTracks: {num_tracks}\nAvg: {avg_frames:.0f} frames\nObjects: {common_objects}/{len(stable_tracks)}'
            
#             # Create a fancy text box
#             props = dict(boxstyle='round,pad=0.5', facecolor='white', 
#                         edgecolor='gray', alpha=0.95, linewidth=1.5)
            
#             ax.text(0.03, 0.97, stats_text, transform=ax.transAxes,
#                    verticalalignment='top', horizontalalignment='left',
#                    bbox=props, fontsize=10, fontweight='bold',
#                    fontfamily='monospace')
        
#         # Enhanced axis styling
#         ax.set_xlabel('Lateral Distance (m)', fontsize=12, fontweight='bold', labelpad=10)
#         ax.set_ylabel('Longitudinal Distance (m)', fontsize=12, fontweight='bold', labelpad=10)
#         ax.set_xlim(x_lim)
#         ax.set_ylim(z_lim)
        
#         # Add grid with custom styling
#         ax.grid(True, linestyle='--', alpha=0.3, linewidth=0.5)
        
#         # Set aspect ratio to equal
#         ax.set_aspect('equal', adjustable='box')
        
#         # Add border to subplot
#         for spine in ax.spines.values():
#             spine.set_edgecolor('#cccccc')
#             spine.set_linewidth(1.5)
        
#         # Only show legend on first subplot
#         if idx == 0:
#             ax.legend(loc='upper left', fontsize=10, framealpha=0.95, 
#                      edgecolor='gray', fancybox=True)
    
#     # Create custom legend for line styles
#     legend_elements = [
#         Line2D([0], [0], color='gray', lw=3, linestyle='solid', label='Reference (χ²=7.815)'),
#         Line2D([0], [0], color='gray', lw=2, linestyle='dashed', label='Other Thresholds'),
#         Line2D([0], [0], color=GT_COLOR, lw=GT_LINEWIDTH, alpha=GT_ALPHA, label='Ground Truth'),
#         Line2D([0], [0], marker='o', color='w', markerfacecolor='gray', 
#                markersize=10, label='Start Point'),
#         Line2D([0], [0], marker='s', color='w', markerfacecolor='gray', 
#                markersize=10, label='End Point')
#     ]
    
#     # Add global legend
#     fig.legend(handles=legend_elements, loc='upper center', 
#               bbox_to_anchor=(0.5, 0.99), ncol=5, 
#               fontsize=11, framealpha=0.95)
    
#     # Main title with styling
#     title_text = f'Trajectory Analysis: Sequence {SEQUENCE}'
#     if SELECTED_OBJECTS:
#         obj_numbers = [str(i+1) for i in SELECTED_OBJECTS]
#         title_text += f' | Objects {", ".join(obj_numbers)}'
    
#     plt.suptitle(title_text, fontsize=18, fontweight='bold', y=0.95)
    
#     # Add footer with analysis info
#     fig.text(0.5, 0.02, 
#             f'Ground Truth: Black | Prediction Colors: Object-specific | Best Match: Thicker Line',
#             ha='center', fontsize=10, style='italic', color='#666666')
    
#     # Save the figure
#     out_path = os.path.join(OUTPUT_DIR, f"seq_{SEQUENCE}_enhanced")
#     if SELECTED_OBJECTS:
#         obj_str = '_'.join([str(i+1) for i in SELECTED_OBJECTS])
#         out_path += f"_objects_{obj_str}"
#     out_path += ".png"
    
#     plt.savefig(out_path, dpi=300, bbox_inches='tight', facecolor='white')
#     plt.close()
    
#     print(f"✅ Saved enhanced plot: {out_path}")
#     return out_path

# def create_focused_object_plot(trajectories_by_threshold, stable_tracks, gt_tracks, gt_matches, object_idx):
#     """Create a detailed plot for a single object."""
#     if object_idx >= len(stable_tracks):
#         print(f"⚠️  Object {object_idx} not found in stable tracks")
#         return
    
#     track_dict = stable_tracks[object_idx]
#     object_number = SELECTED_OBJECTS[object_idx] + 1 if SELECTED_OBJECTS else object_idx + 1
    
#     plt.style.use('seaborn-v0_8-darkgrid')
#     fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 8), gridspec_kw={'width_ratios': [2, 1]})
    
#     # Left plot: Trajectories
#     # Plot ground truth if matched
#     if object_idx in gt_matches:
#         gt_id, best_thresh, best_error = gt_matches[object_idx]
#         gt_data = gt_tracks[gt_id]
#         gt_pos = np.array(gt_data['positions'])
        
#         ax1.plot(gt_pos[:, 0], gt_pos[:, 1], 
#                 color=GT_COLOR, 
#                 linewidth=GT_LINEWIDTH + 3,
#                 alpha=0.2,
#                 zorder=1)
        
#         ax1.plot(gt_pos[:, 0], gt_pos[:, 1], 
#                 color=GT_COLOR, 
#                 linewidth=GT_LINEWIDTH,
#                 alpha=GT_ALPHA,
#                 zorder=2,
#                 label=f'Ground Truth (ID: {gt_id})')
    
#     # Plot predictions for all thresholds
#     for threshold in THRESHOLDS:
#         if threshold in track_dict:
#             track_id = track_dict[threshold]
#             if threshold in trajectories_by_threshold and track_id in trajectories_by_threshold[threshold]:
#                 pred_data = trajectories_by_threshold[threshold][track_id]
#                 pred_pos = np.array(pred_data['positions'])
                
#                 if len(pred_pos) > 1:
#                     color = PREDICTION_COLORS[threshold]
#                     is_best = (object_idx in gt_matches and gt_matches[object_idx][1] == threshold)
#                     linewidth = 4 if is_best else 2.5
                    
#                     label = f'χ²={threshold}'
#                     if is_best:
#                         label += f' (Best, error: {best_error:.2f}m)'
                    
#                     ax1.plot(pred_pos[:, 0], pred_pos[:, 1], 
#                             color=color,
#                             linewidth=linewidth,
#                             alpha=0.9 if is_best else 0.7,
#                             label=label,
#                             zorder=10 if is_best else 5)
                    
#                     # Markers
#                     ax1.scatter(pred_pos[0, 0], pred_pos[0, 1], 
#                                color=color, marker='o', s=100, zorder=15)
#                     ax1.scatter(pred_pos[-1, 0], pred_pos[-1, 1], 
#                                color=color, marker='s', s=120, zorder=15)
    
#     # Style left plot
#     ax1.set_xlabel('Lateral Distance (m)', fontsize=12, fontweight='bold')
#     ax1.set_ylabel('Longitudinal Distance (m)', fontsize=12, fontweight='bold')
#     ax1.set_title(f'Object {object_number} - Trajectory Comparison', fontsize=14, fontweight='bold')
#     ax1.grid(True, alpha=0.3)
#     ax1.legend(loc='best', fontsize=10)
#     ax1.set_aspect('equal', adjustable='box')
    
#     # Right plot: Error analysis
#     errors = []
#     thresholds_plotted = []
    
#     for threshold in THRESHOLDS:
#         if threshold in track_dict and object_idx in gt_matches:
#             track_id = track_dict[threshold]
#             if threshold in trajectories_by_threshold and track_id in trajectories_by_threshold[threshold]:
#                 gt_id, _, _ = gt_matches[object_idx]
#                 pred_data = trajectories_by_threshold[threshold][track_id]
#                 gt_data = gt_tracks[gt_id]
                
#                 pred_frames = np.array(pred_data['frames'])
#                 gt_frames = np.array(gt_data['frames'])
#                 pred_pos = np.array(pred_data['positions'])
#                 gt_pos = np.array(gt_data['positions'])
                
#                 common_frames = np.intersect1d(pred_frames, gt_frames)
#                 if len(common_frames) > 0:
#                     pred_indices = [np.where(pred_frames == f)[0][0] for f in common_frames]
#                     gt_indices = [np.where(gt_frames == f)[0][0] for f in common_frames]
                    
#                     pred_common = pred_pos[pred_indices]
#                     gt_common = gt_pos[gt_indices]
                    
#                     frame_errors = np.linalg.norm(pred_common - gt_common, axis=1)
#                     mean_error = np.mean(frame_errors)
#                     errors.append(mean_error)
#                     thresholds_plotted.append(threshold)
    
#     if errors:
#         colors = [PREDICTION_COLORS[t] for t in thresholds_plotted]
#         bars = ax2.bar(range(len(errors)), errors, color=colors, alpha=0.8)
#         ax2.set_xticks(range(len(errors)))
#         ax2.set_xticklabels(thresholds_plotted, rotation=45)
#         ax2.set_ylabel('Mean Position Error (m)', fontsize=12, fontweight='bold')
#         ax2.set_xlabel('χ² Threshold', fontsize=12, fontweight='bold')
#         ax2.set_title('Position Error by Threshold', fontsize=14, fontweight='bold')
#         ax2.grid(True, alpha=0.3, axis='y')
        
#         # Add error values on top of bars
#         for bar, error in zip(bars, errors):
#             height = bar.get_height()
#             ax2.text(bar.get_x() + bar.get_width()/2., height,
#                     f'{error:.2f}', ha='center', va='bottom', fontweight='bold')
    
#     # Overall title
#     fig.suptitle(f'Detailed Analysis - Object {object_number}', fontsize=16, fontweight='bold', y=0.98)
#     plt.tight_layout()
    
#     # Save the figure
#     out_path = os.path.join(OUTPUT_DIR, f"seq_{SEQUENCE}_object_{object_number}_detailed.png")
#     plt.savefig(out_path, dpi=300, bbox_inches='tight', facecolor='white')
#     plt.close()
    
#     print(f"📊 Saved detailed plot for Object {object_number}: {out_path}")

# def main():
#     print("="*70)
#     print("ENHANCED TRAJECTORY VISUALIZATION WITH GROUND TRUTH")
#     print("="*70)
    
#     # Load ground truth
#     print("\n📂 Loading ground truth...")
#     gt_file = os.path.join(GT_DIR, f"{SEQUENCE}.txt")
#     gt_tracks = load_trajectories_from_file(gt_file)
#     print(f"   ✅ Loaded {len(gt_tracks)} ground truth tracks")
    
#     # Load predictions for all thresholds
#     print(f"\n📊 Loading predictions for {len(THRESHOLDS)} thresholds...")
#     trajectories_by_threshold = {}
    
#     for threshold in THRESHOLDS:
#         run_dir = (
#             f"{ROOT}/tracking_det_0_0_seg_0.0_0.0_bbox_0.3_0.2_kf_maha_hybrid_0.0_0.3_a5_12_h2_3_2d_age_5_12_"
#             f"chi2_{threshold}_cleaning_0_3d"
#         )
#         pred_file = os.path.join(run_dir, f"{SEQUENCE}.txt")
        
#         if os.path.exists(pred_file):
#             pred_tracks = load_trajectories_from_file(pred_file)
#             trajectories_by_threshold[threshold] = pred_tracks
#             num_tracks, avg_frames = compute_track_statistics(pred_tracks)
#             print(f"   χ²={threshold}: {num_tracks:3d} tracks, avg {avg_frames:5.0f} frames")
#         else:
#             print(f"   ❌ Missing: χ²={threshold}")
    
#     if len(trajectories_by_threshold) < 3:
#         print("⚠️  Need at least 3 thresholds for analysis")
#         return
    
#     # Find stable tracks
#     print(f"\n🔍 Finding stable tracks across thresholds...")
#     stable_tracks = find_stable_tracks_with_details(trajectories_by_threshold)
    
#     if not stable_tracks:
#         print("⚠️  No stable tracks found")
#         return
    
#     # Match to ground truth
#     print(f"\n🤝 Matching tracks to ground truth...")
#     gt_matches = match_to_ground_truth(stable_tracks, trajectories_by_threshold, gt_tracks)
#     print(f"   ✅ Matched {len(gt_matches)}/{len(stable_tracks)} tracks to ground truth")
    
#     # Create visualizations
#     print(f"\n🎨 Creating visualizations...")
    
#     # Main 2x3 comparison plot
#     main_plot = create_enhanced_comparison_plot(trajectories_by_threshold, stable_tracks, 
#                                                 gt_tracks, gt_matches)
    
#     # Create detailed plots for selected objects
#     if SELECTED_OBJECTS:
#         print(f"\n📈 Creating detailed plots for selected objects...")
#         for obj_idx in range(len(SELECTED_OBJECTS)):
#             create_focused_object_plot(trajectories_by_threshold, stable_tracks, 
#                                       gt_tracks, gt_matches, obj_idx)
    
#     print("\n" + "="*70)
#     print("ANALYSIS COMPLETE")
#     print("="*70)
#     print(f"Output directory: {OUTPUT_DIR}")
    
#     if SELECTED_OBJECTS:
#         print(f"Analyzed objects: {[i+1 for i in SELECTED_OBJECTS]}")
    
#     print("="*70)

# if __name__ == "__main__":
#     main()


#!/usr/bin/env python3
"""
enhanced_trajectory_visualization.py

Combines attractive styling with comprehensive ground truth comparison.
Features from both scripts for professional publication-quality figures.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import os
from collections import defaultdict

# ===================== CONFIGURATION ===================== #
GT_DIR = "/home/umusa/JMODT/data/tracking/training/label_02"
RESULTS_TEMPLATE = "/home/umusa/JMODT/EagerMOT/workspace/training/centerpoint_yolo12_yolo12_val/training/centerpoint_yolo12_yolo12_val/Tracking_results/tracking_det_0_0_seg_0.0_0.0_bbox_0.3_0.2_kf_maha_hybrid_0.0_0.3_a5_12_h2_3_2d_age_5_12_chi2_{TH}_cleaning_0_3d"

SEQ_ID = "0019"
THRESHOLDS = ["3.0", "5.991", "7.815", "9.348", "12.0", "15.0"]
TARGET_GT_IDS = [1, 2]  # Objects to track (1-based ID from ground truth)

# Visual Settings
FIG_SIZE = (24, 14)  # Large size for publication quality
COLORS = plt.cm.Set2.colors  # Attractive color palette
GT_ALPHA = 0.3  # Ground truth transparency
GT_LINEWIDTH = 10  # Thick ground truth lines
PRED_LINEWIDTH = 4  # Prediction line width

# Matching parameters
MATCH_DIST = 2.0  # meters
MIN_OVERLAP = 5   # minimum frames overlap for matching
MIN_TRACK_LENGTH = 10  # minimum frames for a valid track

# Output directory
OUTPUT_DIR = "/home/umusa/JMODT/EagerMOT/Trajectories/final_publication_quality"
# ========================================================= #

os.makedirs(OUTPUT_DIR, exist_ok=True)

def load_kitti(path):
    """Load KITTI format tracking files with error handling."""
    if not os.path.exists(path): 
        print(f"⚠️  File not found: {path}")
        return pd.DataFrame()
    
    cols = ["frame", "track_id", "type", "truncated", "occluded", "alpha", 
            "l", "t", "r", "b", "h", "w", "l3d", "x", "y", "z", "ry", "score"]
    try:
        df = pd.read_csv(path, sep=' ', header=None)
        if len(df.columns) == 17: 
            df.columns = cols[:-1]  # Without score
        else: 
            df.columns = cols
        return df
    except Exception as e:
        print(f"❌ Error loading {path}: {e}")
        return pd.DataFrame()

def load_ground_truth_targets(seq_id, target_ids):
    """Load specific ground truth tracks for visualization."""
    gt_path = os.path.join(GT_DIR, f"{seq_id}.txt")
    gt_all = load_kitti(gt_path)
    
    if gt_all.empty:
        print(f"❌ No ground truth data for sequence {seq_id}")
        return {}
    
    # Filter for target IDs and minimum track length
    gt_targets = {}
    for tid in target_ids:
        gt_data = gt_all[gt_all['track_id'] == tid].copy()
        if len(gt_data) >= MIN_TRACK_LENGTH:
            gt_targets[tid] = gt_data
            print(f"✅ Loaded GT track {tid}: {len(gt_data)} frames")
        else:
            print(f"⚠️  GT track {tid} too short: {len(gt_data)} frames")
    
    return gt_targets

def find_prediction_tracks_for_targets(pred_all, gt_targets):
    """
    Find all prediction tracks that match any of the target ground truth tracks.
    Returns a dictionary: {gt_id: list_of_matching_prediction_dataframes}
    """
    matches_map = {}
    
    for gt_id, gt_data in gt_targets.items():
        matches_map[gt_id] = []
        gt_frames = set(gt_data['frame'].values)
        
        # Find predictions that have overlapping frames with this GT
        common_frames = pred_all[pred_all['frame'].isin(gt_frames)]
        
        if common_frames.empty:
            continue
        
        # Check each unique prediction track
        for pred_id in common_frames['track_id'].unique():
            pred_track = pred_all[pred_all['track_id'] == pred_id].copy()
            
            # Ensure minimum track length
            if len(pred_track) < MIN_TRACK_LENGTH:
                continue
            
            # Merge with ground truth to check overlap and distance
            merged = pd.merge(
                gt_data[['frame', 'x', 'z']], 
                pred_track[['frame', 'x', 'z']], 
                on='frame', 
                suffixes=('_gt', '_pred')
            )
            
            if len(merged) < MIN_OVERLAP:
                continue
            
            # Calculate average distance
            distances = np.sqrt(
                (merged['x_gt'] - merged['x_pred'])**2 + 
                (merged['z_gt'] - merged['z_pred'])**2
            )
            avg_distance = distances.mean()
            
            if avg_distance < MATCH_DIST:
                # Sort by frame and add to matches
                pred_track = pred_track.sort_values('frame')
                matches_map[gt_id].append({
                    'data': pred_track,
                    'avg_distance': avg_distance,
                    'overlap_frames': len(merged),
                    'pred_id': pred_id
                })
    
    return matches_map

def compute_global_statistics(pred_all, gt_targets):
    """
    Compute comprehensive statistics for predictions.
    Returns: dict with statistics
    """
    stats = {
        'n_tracks': 0,
        'avg_len': 0,
        'common_objects': 0,
        'total_frames': len(pred_all) if not pred_all.empty else 0,
        'matched_frames': 0,
        'total_distance_error': 0
    }
    
    if pred_all.empty:
        return stats
    
    # 1. Total tracks (unique IDs)
    unique_ids = pred_all['track_id'].unique()
    stats['n_tracks'] = len(unique_ids)
    
    # 2. Average track length
    track_lengths = pred_all.groupby('track_id').size()
    stats['avg_len'] = track_lengths.mean() if len(track_lengths) > 0 else 0
    
    # 3. Count common objects with target GTs
    common_count = 0
    total_matched_frames = 0
    total_distance = 0
    
    for gt_id, gt_data in gt_targets.items():
        matches_map = find_prediction_tracks_for_targets(pred_all, {gt_id: gt_data})
        
        if gt_id in matches_map and matches_map[gt_id]:
            common_count += 1
            
            # Find the best match (lowest distance)
            best_match = min(matches_map[gt_id], key=lambda x: x['avg_distance'])
            total_matched_frames += best_match['overlap_frames']
            total_distance += best_match['avg_distance'] * best_match['overlap_frames']
    
    stats['common_objects'] = common_count
    stats['matched_frames'] = total_matched_frames
    stats['total_distance_error'] = total_distance
    
    return stats

def create_attractive_visualization(gt_targets, predictions_by_threshold, seq_id):
    """
    Create publication-quality 2x3 visualization.
    """
    # Setup the figure with constrained layout
    fig, axes = plt.subplots(2, 3, figsize=FIG_SIZE, constrained_layout=True)
    axes = axes.flatten()
    
    # Create color mapping for ground truth objects
    gt_color_map = {}
    for i, gt_id in enumerate(gt_targets.keys()):
        gt_color_map[gt_id] = COLORS[i % len(COLORS)]
    
    # For consistent axis limits across all plots
    all_x_vals = []
    all_z_vals = []
    
    # Collect all coordinates for consistent scaling
    for gt_data in gt_targets.values():
        all_x_vals.extend(gt_data['x'].values)
        all_z_vals.extend(gt_data['z'].values)
    
    # Process each threshold
    for idx, threshold in enumerate(THRESHOLDS):
        if idx >= len(axes):
            break
        
        ax = axes[idx]
        
        # Get predictions for this threshold
        pred_all = predictions_by_threshold.get(threshold, pd.DataFrame())
        
        if pred_all.empty:
            ax.set_title(f"$\chi^2$ = {threshold}\nNo Data", fontsize=20)
            continue
        
        # Add predictions to scaling
        all_x_vals.extend(pred_all['x'].values)
        all_z_vals.extend(pred_all['z'].values)
        
        # Compute statistics
        stats = compute_global_statistics(pred_all, gt_targets)
        
        # Find matches for visualization
        matches_map = find_prediction_tracks_for_targets(pred_all, gt_targets)
        
        # Plot ground truth first (background)
        for gt_id, gt_data in gt_targets.items():
            color = gt_color_map[gt_id]
            
            # Plot ground truth as thick semi-transparent line
            ax.plot(gt_data['x'], gt_data['z'], 
                   color=color, 
                   linewidth=GT_LINEWIDTH, 
                   alpha=GT_ALPHA, 
                   zorder=1,
                   solid_capstyle='round')
            
            # Add start marker (circle)
            ax.plot(gt_data.iloc[0]['x'], gt_data.iloc[0]['z'], 
                   'o', color=color, markersize=15, alpha=0.6, zorder=2)
        
        # Plot predictions (foreground)
        for gt_id, matches in matches_map.items():
            if not matches:
                continue
            
            color = gt_color_map[gt_id]
            
            # Plot each matching prediction track
            for match in matches:
                pred_data = match['data']
                
                # Enhanced line styling with gradient effect
                ax.plot(pred_data['x'], pred_data['z'], 
                       color=color, 
                       linewidth=PRED_LINEWIDTH, 
                       linestyle='-', 
                       alpha=0.9, 
                       zorder=3,
                       solid_capstyle='round')
                
                # Add end marker (square)
                ax.scatter(pred_data.iloc[-1]['x'], pred_data.iloc[-1]['z'], 
                          s=100, color=color, marker='s', 
                          edgecolors='white', linewidth=2, zorder=4)
                
                # Optional: Add intermediate markers for long tracks
                if len(pred_data) > 20:
                    step = len(pred_data) // 4
                    for i in range(1, 4):
                        idx = i * step
                        if idx < len(pred_data):
                            ax.scatter(pred_data.iloc[idx]['x'], pred_data.iloc[idx]['z'], 
                                      s=30, color=color, marker='.', zorder=3)
        
        # Calculate axis limits with padding
        if all_x_vals and all_z_vals:
            x_min, x_max = min(all_x_vals), max(all_x_vals)
            z_min, z_max = min(all_z_vals), max(all_z_vals)
            
            x_padding = (x_max - x_min) * 0.15
            z_padding = (z_max - z_min) * 0.15
            
            ax.set_xlim(x_min - x_padding, x_max + x_padding)
            ax.set_ylim(z_min - z_padding, z_max + z_padding)
        
        # Add statistics box (matching your requested format)
        title_str = (f"$\chi^2$ = {threshold}\n"
                     f"{stats['n_tracks']} tracks | Avg: {stats['avg_len']:.0f} frames\n"
                     f"{stats['common_objects']}/{len(gt_targets)} common objects")
        
        ax.set_title(title_str, fontsize=18, fontweight='bold', pad=12)
        
        # Axis labels (only on bottom and left edges)
        if idx >= 3:  # Bottom row
            ax.set_xlabel("Lateral (x) [m]", fontsize=16, labelpad=10)
        if idx % 3 == 0:  # Left column
            ax.set_ylabel("Forward (z) [m]", fontsize=16, labelpad=10)
        
        # Customize ticks
        ax.tick_params(axis='both', which='major', labelsize=14)
        ax.tick_params(axis='both', which='minor', labelsize=12)
        
        # Add grid
        ax.grid(True, linestyle=':', alpha=0.6, linewidth=0.8)
        
        # Set equal aspect ratio
        ax.set_aspect('equal', adjustable='box')
        
        # Add border
        for spine in ax.spines.values():
            spine.set_edgecolor('#cccccc')
            spine.set_linewidth(2)
    
    # Create enhanced legend
    legend_elements = [
        Line2D([0], [0], color='gray', lw=GT_LINEWIDTH, alpha=GT_ALPHA, label='Ground Truth'),
        Line2D([0], [0], color='gray', lw=PRED_LINEWIDTH, linestyle='-', label='Predicted Fragments'),
        Line2D([0], [0], color='gray', marker='o', linestyle='None', 
               markersize=12, markeredgecolor='white', markerfacecolor='gray', label='Track Start'),
        Line2D([0], [0], color='gray', marker='s', linestyle='None', 
               markersize=12, markeredgecolor='white', markerfacecolor='gray', label='Track End')
    ]
    
    # Add global legend
    fig.legend(handles=legend_elements, loc='upper center', 
               ncol=4, fontsize=16, bbox_to_anchor=(0.5, 1.02),
               frameon=True, fancybox=True, shadow=True, framealpha=0.95)
    
    # Add main title
    fig.suptitle(f'Trajectory Analysis - Sequence {seq_id}', 
                 fontsize=22, fontweight='bold', y=0.98)
    
    # Add subtitle with object information
    object_ids = ', '.join([str(id) for id in gt_targets.keys()])
    fig.text(0.5, 0.94, f'Tracking Ground Truth Objects: {object_ids}', 
             ha='center', fontsize=14, style='italic')
    
    return fig

def create_detailed_statistics_table(gt_targets, predictions_by_threshold, seq_id):
    """Create a detailed statistics table for analysis."""
    all_stats = []
    
    for threshold in THRESHOLDS:
        pred_all = predictions_by_threshold.get(threshold, pd.DataFrame())
        
        if pred_all.empty:
            continue
        
        stats = compute_global_statistics(pred_all, gt_targets)
        
        # Calculate additional metrics
        if pred_all.empty:
            track_completeness = 0
            avg_error = 0
        else:
            track_completeness = (stats['matched_frames'] / stats['total_frames'] * 100) if stats['total_frames'] > 0 else 0
            avg_error = stats['total_distance_error'] / stats['matched_frames'] if stats['matched_frames'] > 0 else 0
        
        all_stats.append({
            'Threshold (χ²)': threshold,
            'Total Tracks': stats['n_tracks'],
            'Avg Length': f"{stats['avg_len']:.1f}",
            'Matched Objects': f"{stats['common_objects']}/{len(gt_targets)}",
            'Track Completeness': f"{track_completeness:.1f}%",
            'Avg Error (m)': f"{avg_error:.2f}",
            'Matched Frames': stats['matched_frames']
        })
    
    # Create DataFrame and save
    stats_df = pd.DataFrame(all_stats)
    
    # Save to CSV
    csv_path = os.path.join(OUTPUT_DIR, f"seq_{seq_id}_detailed_statistics.csv")
    stats_df.to_csv(csv_path, index=False)
    
    # Create markdown table for reports
    md_path = os.path.join(OUTPUT_DIR, f"seq_{seq_id}_statistics_report.md")
    with open(md_path, 'w') as f:
        f.write(f"# Tracking Statistics - Sequence {seq_id}\n\n")
        f.write(f"**Target Objects:** {', '.join([str(id) for id in gt_targets.keys()])}\n\n")
        f.write(stats_df.to_markdown(index=False))
        f.write("\n\n## Key Metrics Explanation\n")
        f.write("- **Total Tracks**: Number of unique track IDs in predictions\n")
        f.write("- **Avg Length**: Average number of frames per track\n")
        f.write("- **Matched Objects**: Number of target objects successfully matched\n")
        f.write("- **Track Completeness**: Percentage of frames where predictions match ground truth\n")
        f.write("- **Avg Error**: Average positional error in meters for matched frames\n")
    
    print(f"📊 Statistics saved to:\n  CSV: {csv_path}\n  Markdown: {md_path}")
    
    return stats_df

def create_individual_object_analysis(gt_targets, predictions_by_threshold, seq_id):
    """Create detailed analysis for each target object."""
    
    for gt_id, gt_data in gt_targets.items():
        fig, axes = plt.subplots(2, 3, figsize=(20, 12), constrained_layout=True)
        axes = axes.flatten()
        
        # Object-specific color
        obj_color = plt.cm.Set2((list(gt_targets.keys()).index(gt_id) % len(plt.cm.Set2.colors)))
        
        for idx, threshold in enumerate(THRESHOLDS):
            if idx >= len(axes):
                break
            
            ax = axes[idx]
            pred_all = predictions_by_threshold.get(threshold, pd.DataFrame())
            
            if pred_all.empty:
                ax.set_title(f"χ²={threshold}\nNo Data", fontsize=14)
                continue
            
            # Find matches for this specific object
            matches_map = find_prediction_tracks_for_targets(pred_all, {gt_id: gt_data})
            
            # Plot ground truth
            ax.plot(gt_data['x'], gt_data['z'], 
                   color=obj_color, 
                   linewidth=12, 
                   alpha=0.25, 
                   zorder=1,
                   label='Ground Truth')
            
            # Plot predictions
            if gt_id in matches_map and matches_map[gt_id]:
                for match in matches_map[gt_id]:
                    pred_data = match['data']
                    ax.plot(pred_data['x'], pred_data['z'], 
                           color=obj_color, 
                           linewidth=5, 
                           alpha=0.9, 
                           zorder=2,
                           label='Prediction')
                    
                    # Markers
                    ax.scatter(pred_data.iloc[0]['x'], pred_data.iloc[0]['z'], 
                              s=120, color=obj_color, marker='o', zorder=3)
                    ax.scatter(pred_data.iloc[-1]['x'], pred_data.iloc[-1]['z'], 
                              s=150, color=obj_color, marker='s', zorder=3)
            
            # Customize subplot
            ax.set_title(f"χ² = {threshold}", fontsize=16, fontweight='bold')
            ax.set_xlabel("Lateral (x) [m]", fontsize=12)
            ax.set_ylabel("Forward (z) [m]", fontsize=12)
            ax.grid(True, alpha=0.3)
            ax.set_aspect('equal')
            
            # Add match info if available
            if gt_id in matches_map and matches_map[gt_id]:
                best_match = min(matches_map[gt_id], key=lambda x: x['avg_distance'])
                info_text = f"Match: {best_match['overlap_frames']} frames\nError: {best_match['avg_distance']:.2f}m"
                ax.text(0.05, 0.95, info_text, transform=ax.transAxes,
                       verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        # Main title
        fig.suptitle(f'Object {gt_id} - Detailed Analysis Across Thresholds', 
                    fontsize=18, fontweight='bold')
        
        # Save individual object plot
        out_path = os.path.join(OUTPUT_DIR, f"seq_{seq_id}_object_{gt_id}_analysis.png")
        plt.savefig(out_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"  Saved detailed analysis for Object {gt_id}")

def main():
    print("="*70)
    print("PUBLICATION-QUALITY TRAJECTORY VISUALIZATION")
    print(f"Sequence: {SEQ_ID}")
    print(f"Target Objects: {TARGET_GT_IDS}")
    print("="*70)
    
    # Step 1: Load ground truth targets
    print("\n📂 Loading ground truth targets...")
    gt_targets = load_ground_truth_targets(SEQ_ID, TARGET_GT_IDS)
    
    if not gt_targets:
        print("❌ No valid ground truth targets found.")
        return
    
    print(f"✅ Loaded {len(gt_targets)} ground truth tracks")
    
    # Step 2: Load predictions for all thresholds
    print(f"\n📊 Loading predictions for {len(THRESHOLDS)} thresholds...")
    predictions_by_threshold = {}
    
    for threshold in THRESHOLDS:
        # Construct prediction path
        base_folder = RESULTS_TEMPLATE.replace("{TH}", threshold)
        
        # Try different possible file locations
        possible_paths = [
            os.path.join(base_folder, "data", f"{SEQ_ID}.txt"),
            os.path.join(base_folder, f"{SEQ_ID}.txt"),
            os.path.join(base_folder, f"{SEQ_ID}", f"{SEQ_ID}.txt")
        ]
        
        pred_path = None
        for path in possible_paths:
            if os.path.exists(path):
                pred_path = path
                break
        
        if not pred_path:
            print(f"❌ No prediction file found for χ²={threshold}")
            continue
        
        print(f"  Processing χ²={threshold}...")
        pred_all = load_kitti(pred_path)
        
        if not pred_all.empty:
            predictions_by_threshold[threshold] = pred_all
            stats = compute_global_statistics(pred_all, gt_targets)
            print(f"    ✓ {stats['n_tracks']} tracks, avg {stats['avg_len']:.1f} frames, {stats['common_objects']} matches")
        else:
            print(f"    ✗ No valid data")
    
    if not predictions_by_threshold:
        print("❌ No prediction data loaded.")
        return
    
    # Step 3: Create main visualization
    print("\n🎨 Creating publication-quality visualization...")
    fig = create_attractive_visualization(gt_targets, predictions_by_threshold, SEQ_ID)
    
    # Save main figure
    main_output_path = os.path.join(OUTPUT_DIR, f"seq_{SEQ_ID}_trajectory_analysis.png")
    plt.savefig(main_output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"✅ Main visualization saved: {main_output_path}")
    
    # Step 4: Create detailed statistics
    print("\n📈 Generating detailed statistics...")
    stats_df = create_detailed_statistics_table(gt_targets, predictions_by_threshold, SEQ_ID)
    
    # Step 5: Create individual object analysis
    print("\n🔍 Creating individual object analysis...")
    create_individual_object_analysis(gt_targets, predictions_by_threshold, SEQ_ID)
    
    # Step 6: Print summary
    print("\n" + "="*70)
    print("ANALYSIS COMPLETE")
    print("="*70)
    print(f"Output directory: {OUTPUT_DIR}")
    print(f"Main visualization: {main_output_path}")
    
    # Display best performing threshold
    if not stats_df.empty:
        best_threshold = stats_df.loc[stats_df['Matched Objects'].apply(lambda x: int(x.split('/')[0])).idxmax()]
        print(f"\n🏆 Best performing threshold: χ²={best_threshold['Threshold (χ²)']}")
        print(f"   Matched {best_threshold['Matched Objects']} objects with {best_threshold['Avg Error (m)']}m error")
    
    print("="*70)

if __name__ == "__main__":
    main()