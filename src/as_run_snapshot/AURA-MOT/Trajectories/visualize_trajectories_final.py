# import os
# import numpy as np
# import matplotlib.pyplot as plt
# from collections import defaultdict
# import pandas as pd

# # ===================== CONFIG ===================== #
# ROOT = "/home/umusa/JMODT/EagerMOT/workspace/training/centerpoint_yolo12_yolo12_val/training/centerpoint_yolo12_yolo12_val"
# OUTPUT_DIR = "/home/umusa/JMODT/EagerMOT/Trajectories/final_analysis"

# SEQUENCE = "0019"
# THRESHOLDS = ("3.0", "5.991", "7.815", "9.348", "12.0", "15.0")

# NUM_OBJECTS_TO_VISUALIZE = 5
# MAX_FRAMES = 2500
# MIN_TRACK_LENGTH = 20
# MATCH_DIST_THRESH = 2.0
# MIN_OVERLAP_FRAMES = 15

# # Professional color scheme
# THRESHOLD_COLORS = {
#     "3.0": "#d62728",    # Red - tightest
#     "5.991": "#ff7f0e",   # Orange
#     "7.815": "#2ca02c",   # Green
#     "9.348": "#1f77b4",   # Blue
#     "12.0": "#9467bd",    # Purple
#     "15.0": "#e377c2"     # Pink - loosest
# }
# # ================================================== #

# os.makedirs(OUTPUT_DIR, exist_ok=True)

# def load_trajectories_for_threshold(threshold_str, sequence=SEQUENCE):
#     """Load tracking results for a specific chi-square threshold"""
#     run_dir = (
#         f"{ROOT}/tracking_det_0_0_seg_0.0_0.0_bbox_0.3_0.2_kf_maha_hybrid_0.0_0.3_a5_12_h2_3_2d_age_5_12_"
#         f"chi2_{threshold_str}_cleaning_0_3d"
#     )
#     file_path = f"{run_dir}/{sequence}.txt"
    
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
#                     x = float(parts[13])
#                     z = float(parts[15])
#                 except Exception:
#                     continue

#                 trajectories[track_id]['type'] = obj_type
#                 trajectories[track_id]['frames'].append(frame)
#                 trajectories[track_id]['positions'].append((x, z))
                
#     except FileNotFoundError:
#         print(f"[warn] Missing file for threshold {threshold_str}: {file_path}")
#         return {}
    
#     # Sort by frame and filter short tracks
#     valid_trajectories = {}
#     for track_id, data in trajectories.items():
#         if len(data['frames']) >= MIN_TRACK_LENGTH:
#             order = np.argsort(data['frames'])
#             data['frames'] = list(np.array(data['frames'])[order])
#             data['positions'] = [data['positions'][i] for i in order]
#             valid_trajectories[track_id] = data
            
#     print(f"[info] Threshold {threshold_str}: {len(valid_trajectories)} valid tracks")
#     return valid_trajectories

# def find_common_objects_across_thresholds(trajectories_by_threshold):
#     """Find objects that appear consistently across multiple thresholds"""
    
#     def extract_track_features(track_data):
#         """Extract representative features from a track for matching"""
#         positions = np.array(track_data['positions'])
#         frames = np.array(track_data['frames'])
        
#         if len(positions) > 0:
#             median_pos = np.median(positions, axis=0)
#             start_frame = frames[0]
#             end_frame = frames[-1]
#             duration = end_frame - start_frame
#             return median_pos, start_frame, duration, len(frames)
#         return None, None, None, None
    
#     reference_threshold = "15.0"
#     if reference_threshold not in trajectories_by_threshold:
#         reference_threshold = list(trajectories_by_threshold.keys())[0]
    
#     reference_tracks = trajectories_by_threshold[reference_threshold]
#     common_objects = []
    
#     for ref_track_id, ref_track_data in list(reference_tracks.items())[:30]:
#         ref_features = extract_track_features(ref_track_data)
#         if ref_features[0] is None:
#             continue
            
#         ref_median, ref_start, ref_duration, ref_length = ref_features
        
#         matches_across_thresholds = {reference_threshold: ref_track_id}
        
#         for threshold in THRESHOLDS:
#             if threshold == reference_threshold:
#                 continue
                
#             if threshold not in trajectories_by_threshold:
#                 continue
                
#             best_match_id = None
#             best_match_quality = 0
            
#             for track_id, track_data in trajectories_by_threshold[threshold].items():
#                 features = extract_track_features(track_data)
#                 if features[0] is None:
#                     continue
                    
#                 median_pos, start_frame, duration, length = features
                
#                 temporal_overlap = min(ref_start + ref_duration, start_frame + duration) - max(ref_start, start_frame)
#                 if temporal_overlap < MIN_OVERLAP_FRAMES:
#                     continue
                    
#                 distance = np.linalg.norm(median_pos - ref_median)
#                 if distance < MATCH_DIST_THRESH:
#                     quality = 1.0 - (distance / MATCH_DIST_THRESH)
#                     if quality > best_match_quality:
#                         best_match_quality = quality
#                         best_match_id = track_id
            
#             if best_match_id is not None:
#                 matches_across_thresholds[threshold] = best_match_id
        
#         if len(matches_across_thresholds) >= 4:
#             common_objects.append(matches_across_thresholds)
            
#         if len(common_objects) >= NUM_OBJECTS_TO_VISUALIZE * 2:
#             break
    
#     print(f"[info] Found {len(common_objects)} common objects across thresholds")
#     return common_objects[:NUM_OBJECTS_TO_VISUALIZE]

# def create_publication_quality_plots(trajectories_by_threshold, common_objects):
#     """Create final publication-quality visualizations"""
    
#     # 1. Key Insight: Fragmentation vs Track Length
#     fig1, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
#     # Prepare data
#     thresholds_numeric = [float(th) for th in THRESHOLDS]
#     track_counts = []
#     avg_lengths = []
#     fragmentation_indices = []
#     common_tracked = []
    
#     for threshold in THRESHOLDS:
#         if threshold in trajectories_by_threshold:
#             tracks = trajectories_by_threshold[threshold]
#             num_tracks = len(tracks)
#             track_lengths = [len(data['frames']) for data in tracks.values()]
#             avg_length = np.mean(track_lengths) if track_lengths else 0
            
#             track_counts.append(num_tracks)
#             avg_lengths.append(avg_length)
#             fragmentation_indices.append(num_tracks / avg_length if avg_length > 0 else 0)
            
#             # Count common objects tracked
#             tracked = sum(1 for obj in common_objects if threshold in obj)
#             common_tracked.append(tracked)
    
#     # Plot 1: The Core Trade-off
#     ax1.plot(thresholds_numeric, track_counts, 's-', linewidth=3, markersize=8, 
#              color='#d62728', label='Number of Tracks', alpha=0.8)
#     ax1.set_xlabel('Chi-square Threshold (χ²)', fontsize=12, fontweight='bold')
#     ax1.set_ylabel('Number of Tracks', color='#d62728', fontsize=12, fontweight='bold')
#     ax1.tick_params(axis='y', labelcolor='#d62728')
#     ax1.grid(True, alpha=0.3)
    
#     ax1_twin = ax1.twinx()
#     ax1_twin.plot(thresholds_numeric, avg_lengths, 'o-', linewidth=3, markersize=8,
#                   color='#1f77b4', label='Average Track Length', alpha=0.8)
#     ax1_twin.set_ylabel('Average Track Length (frames)', color='#1f77b4', fontsize=12, fontweight='bold')
#     ax1_twin.tick_params(axis='y', labelcolor='#1f77b4')
    
#     ax1.set_title('The Fragmentation Trade-off:\nTighter Thresholds → More Shorter Tracks', 
#                   fontsize=13, fontweight='bold', pad=20)
    
#     # Plot 2: Fragmentation Index
#     ax2.plot(thresholds_numeric, fragmentation_indices, '^-', linewidth=3, markersize=10,
#              color='#2ca02c', alpha=0.8)
#     ax2.set_xlabel('Chi-square Threshold (χ²)', fontsize=12, fontweight='bold')
#     ax2.set_ylabel('Fragmentation Index\n(Tracks / Length)', fontsize=12, fontweight='bold')
#     ax2.set_title('Track Fragmentation vs Threshold\n(Lower = Better Continuity)', 
#                   fontsize=13, fontweight='bold', pad=20)
#     ax2.grid(True, alpha=0.3)
    
#     # Add value annotations
#     for i, (x, y) in enumerate(zip(thresholds_numeric, fragmentation_indices)):
#         ax2.annotate(f'{y:.3f}', (x, y), textcoords="offset points", 
#                     xytext=(0,10), ha='center', fontweight='bold')
    
#     plt.tight_layout()
#     tradeoff_path = os.path.join(OUTPUT_DIR, f"seq_{SEQUENCE}_fragmentation_tradeoff.png")
#     plt.savefig(tradeoff_path, dpi=300, bbox_inches='tight', facecolor='white')
#     plt.close(fig1)
#     print(f"[ok] Saved fragmentation trade-off: {tradeoff_path}")
    
#     # 2. Object Trajectory Completeness Comparison
#     fig2, axes = plt.subplots(2, 3, figsize=(16, 10))
#     axes = axes.flatten()
    
#     # Find overall bounds for consistent scaling
#     all_x, all_z = [], []
#     for obj in common_objects:
#         for threshold in THRESHOLDS:
#             if threshold in obj and threshold in trajectories_by_threshold:
#                 track_id = obj[threshold]
#                 if track_id in trajectories_by_threshold[threshold]:
#                     positions = np.array(trajectories_by_threshold[threshold][track_id]['positions'])
#                     if len(positions) > 0:
#                         all_x.extend(positions[:, 0])
#                         all_z.extend(positions[:, 1])
    
#     x_margin = (max(all_x) - min(all_x)) * 0.1
#     z_margin = (max(all_z) - min(all_z)) * 0.1
#     x_lim = [min(all_x) - x_margin, max(all_x) + x_margin]
#     z_lim = [min(all_z) - z_margin, max(all_z) + z_margin]
    
#     for idx, threshold in enumerate(THRESHOLDS):
#         if idx >= len(axes) or threshold not in trajectories_by_threshold:
#             continue
            
#         ax = axes[idx]
#         tracks = trajectories_by_threshold[threshold]
        
#         # Plot each common object
#         for obj_idx, obj in enumerate(common_objects):
#             if threshold in obj:
#                 track_id = obj[threshold]
#                 if track_id in tracks:
#                     track_data = tracks[track_id]
#                     positions = np.array(track_data['positions'])
#                     frames = track_data['frames']
                    
#                     if len(positions) > 1:
#                         color = plt.cm.Set1(obj_idx % 9)
#                         track_length = len(frames)
                        
#                         # Plot trajectory
#                         ax.plot(positions[:, 0], positions[:, 1], color=color, 
#                                linewidth=2.5, alpha=0.9, zorder=2,
#                                label=f'Obj {obj_idx+1} ({track_length}f)')
                        
#                         # Start and end markers
#                         ax.scatter(positions[0, 0], positions[0, 1], color=color, 
#                                  marker='o', s=60, alpha=0.9, zorder=3,
#                                  edgecolors='black', linewidth=1.0)
#                         ax.scatter(positions[-1, 0], positions[-1, 1], color=color, 
#                                  marker='s', s=80, alpha=0.9, zorder=3,
#                                  edgecolors='black', linewidth=1.0)
        
#         ax.set_xlim(x_lim)
#         ax.set_ylim(z_lim)
#         ax.set_xlabel('X (m)', fontsize=10)
#         ax.set_ylabel('Z (m)', fontsize=10)
#         ax.grid(True, alpha=0.2)
#         ax.legend(fontsize=8, loc='upper right')
        
#         # Calculate statistics for this threshold
#         total_tracks = len(tracks)
#         track_lengths = [len(data['frames']) for data in tracks.values()]
#         avg_length = np.mean(track_lengths) if track_lengths else 0
#         common_count = sum(1 for obj in common_objects if threshold in obj)
        
#         title = (f'χ² = {threshold}\n'
#                 f'{total_tracks} tracks | Avg: {avg_length:.0f} frames\n'
#                 f'{common_count}/{len(common_objects)} common objects')
#         ax.set_title(title, fontweight='bold', fontsize=11)
    
#     # Remove empty subplots
#     for idx in range(len(THRESHOLDS), len(axes)):
#         axes[idx].set_visible(False)
    
#     plt.tight_layout()
#     trajectories_path = os.path.join(OUTPUT_DIR, f"seq_{SEQUENCE}_trajectory_comparison.png")
#     plt.savefig(trajectories_path, dpi=300, bbox_inches='tight', facecolor='white')
#     plt.close(fig2)
#     print(f"[ok] Saved trajectory comparison: {trajectories_path}")
    
#     # 3. Create comprehensive results table
#     results_data = []
#     for i, threshold in enumerate(THRESHOLDS):
#         if threshold in trajectories_by_threshold:
#             tracks = trajectories_by_threshold[threshold]
#             num_tracks = len(tracks)
#             track_lengths = [len(data['frames']) for data in tracks.values()]
#             avg_length = np.mean(track_lengths) if track_lengths else 0
#             common_count = sum(1 for obj in common_objects if threshold in obj)
#             fragmentation = num_tracks / avg_length if avg_length > 0 else 0
            
#             results_data.append({
#                 'Threshold': f'χ² {threshold}',
#                 'Total Tracks': num_tracks,
#                 'Avg Track Length': f'{avg_length:.1f}',
#                 'Fragmentation Index': f'{fragmentation:.3f}',
#                 'Common Objects Tracked': f'{common_count}/{len(common_objects)}'
#             })
    
#     df = pd.DataFrame(results_data)
#     csv_path = os.path.join(OUTPUT_DIR, f"seq_{SEQUENCE}_comprehensive_results.csv")
#     df.to_csv(csv_path, index=False)
    
#     # Create a visual table
#     fig_table, ax_table = plt.subplots(figsize=(12, 4))
#     ax_table.axis('tight')
#     ax_table.axis('off')
    
#     table = ax_table.table(cellText=df.values, colLabels=df.columns, 
#                           cellLoc='center', loc='center',
#                           bbox=[0, 0, 1, 1])
#     table.auto_set_font_size(False)
#     table.set_fontsize(11)
#     table.scale(1, 2)
    
#     # Style the header
#     for i in range(len(df.columns)):
#         table[(0, i)].set_facecolor('#4d4d4d')
#         table[(0, i)].set_text_props(weight='bold', color='white')
    
#     plt.tight_layout()
#     table_path = os.path.join(OUTPUT_DIR, f"seq_{SEQUENCE}_results_table.png")
#     plt.savefig(table_path, dpi=300, bbox_inches='tight', facecolor='white')
#     plt.close(fig_table)
#     print(f"[ok] Saved results table: {table_path}")
    
#     return results_data

# def generate_final_report(results_data, common_objects):
#     """Generate a comprehensive analysis report"""
#     report_path = os.path.join(OUTPUT_DIR, f"seq_{SEQUENCE}_analysis_report.txt")
    
#     tight = results_data[0]   # χ²=3.0
#     loose = results_data[-1]  # χ²=15.0
    
#     tight_frag = float(tight['Fragmentation Index'])
#     loose_frag = float(loose['Fragmentation Index'])
#     frag_ratio = tight_frag / loose_frag
    
#     tight_length = float(tight['Avg Track Length'])
#     loose_length = float(loose['Avg Track Length'])
#     length_ratio = loose_length / tight_length
    
#     with open(report_path, 'w') as f:
#         f.write("="*80 + "\n")
#         f.write("CHI-SQUARE THRESHOLD ANALYSIS - FINAL REPORT\n")
#         f.write("="*80 + "\n\n")
        
#         f.write("EXECUTIVE SUMMARY\n")
#         f.write("-"*40 + "\n")
#         f.write("Key Finding: Chi-square threshold selection involves a fundamental trade-off\n")
#         f.write("between track association conservatism and trajectory continuity.\n\n")
        
#         f.write("QUANTITATIVE RESULTS\n")
#         f.write("-"*40 + "\n")
#         f.write(f"• Tight threshold (χ²=3.0): {tight['Total Tracks']} tracks, avg length {tight_length:.1f} frames\n")
#         f.write(f"• Loose threshold (χ²=15.0): {loose['Total Tracks']} tracks, avg length {loose_length:.1f} frames\n")
#         f.write(f"• Fragmentation increase: {frag_ratio:.1f}x with tight threshold\n")
#         f.write(f"• Track length improvement: {length_ratio:.1f}x with loose threshold\n")
#         f.write(f"• Common objects analyzed: {len(common_objects)}\n\n")
        
#         f.write("SCIENTIFIC INTERPRETATION\n")
#         f.write("-"*40 + "\n")
#         f.write("1. TIGHTER THRESHOLDS (lower χ²):\n")
#         f.write("   - More conservative data association\n")
#         f.write("   - Higher track fragmentation (objects split into multiple tracks)\n")
#         f.write("   - Shorter track durations\n")
#         f.write("   - May miss some objects entirely\n\n")
        
#         f.write("2. LOOSER THRESHOLDS (higher χ²):\n")
#         f.write("   - More permissive data association  \n")
#         f.write("   - Better track continuity\n")
#         f.write("   - Longer, more complete trajectories\n")
#         f.write("   - Higher risk of incorrect associations\n\n")
        
#         f.write("RECOMMENDATIONS\n")
#         f.write("-"*40 + "\n")
#         f.write("For applications requiring:\n")
#         f.write("- CONTINUOUS TRAJECTORIES (behavior analysis): Use χ² = 12.0-15.0\n")
#         f.write("- CONSERVATIVE ASSOCIATIONS (safety-critical): Use χ² = 3.0-5.991\n")
#         f.write("- BALANCED PERFORMANCE: Use χ² = 7.815-9.348\n\n")
        
#         f.write("DETAILED RESULTS\n")
#         f.write("-"*40 + "\n")
#         for result in results_data:
#             f.write(f"{result['Threshold']:8} | {result['Total Tracks']:3} tracks | "
#                    f"Avg: {result['Avg Track Length']:6} | Frag: {result['Fragmentation Index']:6} | "
#                    f"Common: {result['Common Objects Tracked']}\n")
    
#     print(f"[ok] Saved analysis report: {report_path}")
    
#     # Print key insights to console
#     print("\n" + "="*70)
#     print("KEY SCIENTIFIC INSIGHTS")
#     print("="*70)
#     print(f"• Tight thresholds (χ²=3.0) cause {frag_ratio:.1f}x more fragmentation")
#     print(f"• Loose thresholds (χ²=15.0) produce {length_ratio:.1f}x longer tracks")
#     print(f"• Optimal balance found around χ² = 7.815-12.0")
#     print(f"• All thresholds successfully track {len(common_objects)} common objects")

# def main():
#     print("=== Loading trajectory data ===")
#     trajectories_by_threshold = {}
#     for threshold in THRESHOLDS:
#         trajectories = load_trajectories_for_threshold(threshold, SEQUENCE)
#         if trajectories:
#             trajectories_by_threshold[threshold] = trajectories
    
#     if not trajectories_by_threshold:
#         print("[error] No trajectory data loaded!")
#         return
    
#     print("\n=== Finding common objects across thresholds ===")
#     common_objects = find_common_objects_across_thresholds(trajectories_by_threshold)
    
#     if not common_objects:
#         print("[warn] No common objects found!")
#         return
    
#     print("\n=== Creating publication-quality visualizations ===")
#     results_data = create_publication_quality_plots(trajectories_by_threshold, common_objects)
    
#     print("\n=== Generating final analysis report ===")
#     generate_final_report(results_data, common_objects)
    
#     print(f"\n=== FINAL ANALYSIS COMPLETE ===")
#     print(f"Results saved to: {OUTPUT_DIR}")
#     print("\nYour research clearly demonstrates the fragmentation trade-off in")
#     print("chi-square threshold selection for multi-object tracking systems!")

# if __name__ == "__main__":
#     main()

import os
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict
import pandas as pd

# ===================== CONFIG ===================== #
ROOT = "/home/umusa/JMODT/EagerMOT/workspace/training/centerpoint_yolo12_yolo12_val/training/centerpoint_yolo12_yolo12_val"
OUTPUT_DIR = "/home/umusa/JMODT/EagerMOT/Trajectories/final_2"

SEQUENCE = "0018"
THRESHOLDS = ("3.0", "5.991", "7.815", "9.348", "12.0", "15.0")

NUM_OBJECTS_TO_VISUALIZE = 5
MAX_FRAMES = 2500
MIN_TRACK_LENGTH = 20
MATCH_DIST_THRESH = 2.0
MIN_OVERLAP_FRAMES = 15

# Professional color scheme
THRESHOLD_COLORS = {
    "3.0": "#d62728",    # Red - tightest
    "5.991": "#ff7f0e",   # Orange
    "7.815": "#2ca02c",   # Green
    "9.348": "#1f77b4",   # Blue
    "12.0": "#9467bd",    # Purple
    "15.0": "#e377c2"     # Pink - loosest
}
# ================================================== #

os.makedirs(OUTPUT_DIR, exist_ok=True)

def load_trajectories_for_threshold(threshold_str, sequence=SEQUENCE):
    """Load tracking results for a specific chi-square threshold"""
    run_dir = (
        f"{ROOT}/tracking_det_0_0_seg_0.0_0.0_bbox_0.3_0.2_kf_maha_hybrid_0.0_0.3_a5_12_h2_3_2d_age_5_12_"
        f"chi2_{threshold_str}_cleaning_0_3d"
    )
    file_path = f"{run_dir}/{sequence}.txt"
    
    trajectories = defaultdict(lambda: {'type': '', 'frames': [], 'positions': []})
    
    try:
        with open(file_path, "r") as f:
            for line in f:
                parts = line.strip().replace(",", " ").split()
                if len(parts) < 16:
                    continue
                try:
                    frame = int(parts[0])
                    if frame > MAX_FRAMES:
                        continue
                    track_id = int(parts[1])
                    obj_type = parts[2]
                    x = float(parts[13])
                    z = float(parts[15])
                except Exception:
                    continue

                trajectories[track_id]['type'] = obj_type
                trajectories[track_id]['frames'].append(frame)
                trajectories[track_id]['positions'].append((x, z))
                
    except FileNotFoundError:
        print(f"[warn] Missing file for threshold {threshold_str}: {file_path}")
        return {}
    
    # Sort by frame and filter short tracks
    valid_trajectories = {}
    for track_id, data in trajectories.items():
        if len(data['frames']) >= MIN_TRACK_LENGTH:
            order = np.argsort(data['frames'])
            data['frames'] = list(np.array(data['frames'])[order])
            data['positions'] = [data['positions'][i] for i in order]
            valid_trajectories[track_id] = data
            
    print(f"[info] Threshold {threshold_str}: {len(valid_trajectories)} valid tracks")
    return valid_trajectories

def find_common_objects_across_thresholds(trajectories_by_threshold):
    """Find objects that appear consistently across multiple thresholds"""
    
    def extract_track_features(track_data):
        """Extract representative features from a track for matching"""
        positions = np.array(track_data['positions'])
        frames = np.array(track_data['frames'])
        
        if len(positions) > 0:
            median_pos = np.median(positions, axis=0)
            start_frame = frames[0]
            end_frame = frames[-1]
            duration = end_frame - start_frame
            return median_pos, start_frame, duration, len(frames)
        return None, None, None, None
    
    reference_threshold = "15.0"
    if reference_threshold not in trajectories_by_threshold:
        reference_threshold = list(trajectories_by_threshold.keys())[0]
    
    reference_tracks = trajectories_by_threshold[reference_threshold]
    common_objects = []
    
    for ref_track_id, ref_track_data in list(reference_tracks.items())[:30]:
        ref_features = extract_track_features(ref_track_data)
        if ref_features[0] is None:
            continue
            
        ref_median, ref_start, ref_duration, ref_length = ref_features
        
        matches_across_thresholds = {reference_threshold: ref_track_id}
        
        for threshold in THRESHOLDS:
            if threshold == reference_threshold:
                continue
                
            if threshold not in trajectories_by_threshold:
                continue
                
            best_match_id = None
            best_match_quality = 0
            
            for track_id, track_data in trajectories_by_threshold[threshold].items():
                features = extract_track_features(track_data)
                if features[0] is None:
                    continue
                    
                median_pos, start_frame, duration, length = features
                
                temporal_overlap = min(ref_start + ref_duration, start_frame + duration) - max(ref_start, start_frame)
                if temporal_overlap < MIN_OVERLAP_FRAMES:
                    continue
                    
                distance = np.linalg.norm(median_pos - ref_median)
                if distance < MATCH_DIST_THRESH:
                    quality = 1.0 - (distance / MATCH_DIST_THRESH)
                    if quality > best_match_quality:
                        best_match_quality = quality
                        best_match_id = track_id
            
            if best_match_id is not None:
                matches_across_thresholds[threshold] = best_match_id
        
        if len(matches_across_thresholds) >= 4:
            common_objects.append(matches_across_thresholds)
            
        if len(common_objects) >= NUM_OBJECTS_TO_VISUALIZE * 2:
            break
    
    print(f"[info] Found {len(common_objects)} common objects across thresholds")
    return common_objects[:NUM_OBJECTS_TO_VISUALIZE]

def create_corrected_trajectory_comparison(trajectories_by_threshold, common_objects):
    """Create corrected trajectory comparison with accurate counts"""
    
    # First, let's analyze what's actually being plotted vs what should be plotted
    print("\n=== DEBUG: Checking common object matches ===")
    for threshold in THRESHOLDS:
        if threshold in trajectories_by_threshold:
            tracks = trajectories_by_threshold[threshold]
            actual_plotted = 0
            expected_plotted = 0
            
            for obj_idx, obj in enumerate(common_objects):
                if threshold in obj:
                    expected_plotted += 1
                    track_id = obj[threshold]
                    if track_id in tracks:
                        track_data = tracks[track_id]
                        positions = np.array(track_data['positions'])
                        if len(positions) > 1:
                            actual_plotted += 1
                        else:
                            print(f"  [debug] {threshold}: Object {obj_idx+1} has track {track_id} but only {len(positions)} positions")
                    else:
                        print(f"  [debug] {threshold}: Object {obj_idx+1} track {track_id} not found in trajectories")
            
            print(f"  {threshold}: Expected {expected_plotted}, Actually plotted {actual_plotted}")
    
    # Now create the corrected visualization
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    axes = axes.flatten()
    
    # Find overall bounds for consistent scaling
    all_x, all_z = [], []
    for obj in common_objects:
        for threshold in THRESHOLDS:
            if threshold in obj and threshold in trajectories_by_threshold:
                track_id = obj[threshold]
                if track_id in trajectories_by_threshold[threshold]:
                    positions = np.array(trajectories_by_threshold[threshold][track_id]['positions'])
                    if len(positions) > 0:
                        all_x.extend(positions[:, 0])
                        all_z.extend(positions[:, 1])
    
    x_margin = (max(all_x) - min(all_x)) * 0.1
    z_margin = (max(all_z) - min(all_z)) * 0.1
    x_lim = [min(all_x) - x_margin, max(all_x) + x_margin]
    z_lim = [min(all_z) - z_margin, max(all_z) + z_margin]
    
    for idx, threshold in enumerate(THRESHOLDS):
        if idx >= len(axes) or threshold not in trajectories_by_threshold:
            continue
            
        ax = axes[idx]
        tracks = trajectories_by_threshold[threshold]
        
        # Count ACTUALLY plotted objects (not just expected)
        actually_plotted = 0
        for obj_idx, obj in enumerate(common_objects):
            if threshold in obj:
                track_id = obj[threshold]
                if track_id in tracks:
                    track_data = tracks[track_id]
                    positions = np.array(track_data['positions'])
                    if len(positions) > 1:
                        actually_plotted += 1
                        color = plt.cm.Set1(obj_idx % 9)
                        track_length = len(track_data['frames'])
                        
                        # Plot trajectory
                        ax.plot(positions[:, 0], positions[:, 1], color=color, 
                               linewidth=2.5, alpha=0.9, zorder=2,
                               label=f'Obj {obj_idx+1} ({track_length}f)')
                        
                        # Start and end markers
                        ax.scatter(positions[0, 0], positions[0, 1], color=color, 
                                 marker='o', s=60, alpha=0.9, zorder=3,
                                 edgecolors='black', linewidth=1.0)
                        ax.scatter(positions[-1, 0], positions[-1, 1], color=color, 
                                 marker='s', s=80, alpha=0.9, zorder=3,
                                 edgecolors='black', linewidth=1.0)
        
        # Calculate statistics
        total_tracks = len(tracks)
        track_lengths = [len(data['frames']) for data in tracks.values()]
        avg_length = np.mean(track_lengths) if track_lengths else 0
        
        # Use ACTUAL count in title
        title = (f'χ² = {threshold}\n'
                f'{total_tracks} tracks | Avg: {avg_length:.0f} frames\n'
                f'{actually_plotted}/{len(common_objects)} common objects')
        
        ax.set_xlim(x_lim)
        ax.set_ylim(z_lim)
        ax.set_xlabel('X (m)', fontsize=10)
        ax.set_ylabel('Z (m)', fontsize=10)
        ax.set_title(title, fontweight='bold', fontsize=11)
        ax.grid(True, alpha=0.2)
        ax.legend(fontsize=8, loc='upper right')
    
    # Remove empty subplots
    for idx in range(len(THRESHOLDS), len(axes)):
        axes[idx].set_visible(False)
    
    plt.tight_layout()
    corrected_path = os.path.join(OUTPUT_DIR, f"seq_{SEQUENCE}_corrected_comparison.png")
    plt.savefig(corrected_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"[ok] Saved corrected comparison: {corrected_path}")
    
    return actually_plotted

def create_accurate_analysis(trajectories_by_threshold, common_objects):
    """Create analysis with accurate common object counts"""
    
    # Calculate accurate statistics
    results_data = []
    
    for threshold in THRESHOLDS:
        if threshold not in trajectories_by_threshold:
            continue
            
        tracks = trajectories_by_threshold[threshold]
        
        # Basic statistics
        num_tracks = len(tracks)
        track_lengths = [len(data['frames']) for data in tracks.values()]
        avg_track_length = np.mean(track_lengths) if track_lengths else 0
        
        # ACCURATE common object count (only count if track exists and has positions)
        actually_tracked = 0
        common_lengths = []
        
        for obj in common_objects:
            if threshold in obj:
                track_id = obj[threshold]
                if track_id in tracks:
                    track_data = tracks[track_id]
                    positions = np.array(track_data['positions'])
                    if len(positions) > 1:  # Only count if plottable
                        actually_tracked += 1
                        common_lengths.append(len(track_data['frames']))
        
        avg_common_length = np.mean(common_lengths) if common_lengths else 0
        
        results_data.append({
            'threshold': threshold,
            'num_tracks': num_tracks,
            'avg_track_length': avg_track_length,
            'common_objects_tracked': actually_tracked,  # Use accurate count
            'avg_common_length': avg_common_length,
            'fragmentation_index': num_tracks / avg_track_length if avg_track_length > 0 else 0
        })
    
    # Create accurate metrics plot
    fig_metrics, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(14, 10))
    
    thresholds_numeric = [float(res['threshold']) for res in results_data]
    
    # Plot 1: Track count vs length
    ax1.plot(thresholds_numeric, [res['num_tracks'] for res in results_data], 
             'bo-', linewidth=3, markersize=8, label='Total Tracks')
    ax1.set_xlabel('Chi-square Threshold (χ²)', fontweight='bold')
    ax1.set_ylabel('Number of Tracks', color='b', fontweight='bold')
    ax1.tick_params(axis='y', labelcolor='b')
    ax1.grid(True, alpha=0.2)
    
    ax1_twin = ax1.twinx()
    ax1_twin.plot(thresholds_numeric, [res['avg_track_length'] for res in results_data], 
                  'ro-', linewidth=3, markersize=8, label='Avg Track Length')
    ax1_twin.set_ylabel('Average Track Length (frames)', color='r', fontweight='bold')
    ax1_twin.tick_params(axis='y', labelcolor='r')
    
    ax1.set_title('Track Count vs Length Trade-off', fontweight='bold', fontsize=12)
    
    # Plot 2: Fragmentation trend
    ax2.plot(thresholds_numeric, [res['fragmentation_index'] for res in results_data], 
             'go-', linewidth=3, markersize=8)
    ax2.set_xlabel('Chi-square Threshold (χ²)', fontweight='bold')
    ax2.set_ylabel('Fragmentation Index\n(Lower = Better)', fontweight='bold')
    ax2.set_title('Track Fragmentation vs Threshold', fontweight='bold', fontsize=12)
    ax2.grid(True, alpha=0.2)
    
    # Plot 3: ACCURATE Common object tracking
    ax3.bar(thresholds_numeric, [res['common_objects_tracked'] for res in results_data], 
            color='skyblue', alpha=0.7, width=0.6)
    ax3.set_xlabel('Chi-square Threshold (χ²)', fontweight='bold')
    ax3.set_ylabel('Common Objects Tracked', fontweight='bold')
    ax3.set_title('Consistent Object Tracking (Accurate Count)', fontweight='bold', fontsize=12)
    ax3.grid(True, alpha=0.2)
    
    # Add value labels on bars
    for i, v in enumerate([res['common_objects_tracked'] for res in results_data]):
        ax3.text(thresholds_numeric[i], v + 0.1, str(v), ha='center', va='bottom', fontweight='bold')
    
    # Plot 4: Common object track lengths
    common_lengths_data = []
    threshold_labels = []
    
    for threshold in THRESHOLDS:
        if threshold in trajectories_by_threshold:
            lengths = []
            for obj in common_objects:
                if threshold in obj:
                    track_id = obj[threshold]
                    if track_id in trajectories_by_threshold[threshold]:
                        track_data = trajectories_by_threshold[threshold][track_id]
                        if len(track_data['positions']) > 1:  # Only include plottable tracks
                            length = len(track_data['frames'])
                            lengths.append(length)
            if lengths:
                common_lengths_data.append(lengths)
                threshold_labels.append(threshold)
    
    ax4.boxplot(common_lengths_data, labels=threshold_labels)
    ax4.set_xlabel('Chi-square Threshold (χ²)', fontweight='bold')
    ax4.set_ylabel('Common Object Track Length (frames)', fontweight='bold')
    ax4.set_title('Common Object Track Length Distribution', fontweight='bold', fontsize=12)
    ax4.grid(True, alpha=0.2)
    
    plt.tight_layout()
    metrics_path = os.path.join(OUTPUT_DIR, f"seq_{SEQUENCE}_accurate_metrics.png")
    plt.savefig(metrics_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig_metrics)
    print(f"[ok] Saved accurate metrics: {metrics_path}")
    
    # Save accurate results
    df = pd.DataFrame(results_data)
    csv_path = os.path.join(OUTPUT_DIR, f"seq_{SEQUENCE}_accurate_results.csv")
    df.to_csv(csv_path, index=False)
    
    # Print accurate summary
    print("\n" + "="*70)
    print("ACCURATE TRACKING PERFORMANCE SUMMARY")
    print("="*70)
    for result in results_data:
        print(f"χ² {result['threshold']:6}: "
              f"{result['num_tracks']:3} tracks | "
              f"Avg length: {result['avg_track_length']:5.1f} | "
              f"Fragmentation: {result['fragmentation_index']:5.3f} | "
              f"Common: {result['common_objects_tracked']}/{len(common_objects)}")
    
    return results_data

def main():
    print("=== Loading trajectory data ===")
    trajectories_by_threshold = {}
    for threshold in THRESHOLDS:
        trajectories = load_trajectories_for_threshold(threshold, SEQUENCE)
        if trajectories:
            trajectories_by_threshold[threshold] = trajectories
    
    if not trajectories_by_threshold:
        print("[error] No trajectory data loaded!")
        return
    
    print("\n=== Finding common objects across thresholds ===")
    common_objects = find_common_objects_across_thresholds(trajectories_by_threshold)
    
    if not common_objects:
        print("[warn] No common objects found!")
        return
    
    print("\n=== Creating corrected visualizations ===")
    create_corrected_trajectory_comparison(trajectories_by_threshold, common_objects)
    
    print("\n=== Creating accurate analysis ===")
    results_data = create_accurate_analysis(trajectories_by_threshold, common_objects)
    
    # Print final key insights
    print("\n=== CORRECTED KEY INSIGHTS ===")
    tight = results_data[0]
    loose = results_data[-1]
    frag_ratio = tight['fragmentation_index'] / loose['fragmentation_index']
    length_ratio = loose['avg_track_length'] / tight['avg_track_length']
    
    print(f"• Tight threshold (χ²=3.0): {tight['num_tracks']} tracks, {tight['common_objects_tracked']}/{len(common_objects)} common objects")
    print(f"• Loose threshold (χ²=15.0): {loose['num_tracks']} tracks, {loose['common_objects_tracked']}/{len(common_objects)} common objects")
    print(f"• Fragmentation increase: {frag_ratio:.1f}x with tight threshold")
    print(f"• Track length improvement: {length_ratio:.1f}x with loose threshold")
    
    print(f"\n=== CORRECTED ANALYSIS COMPLETE ===")
    print(f"Results saved to: {OUTPUT_DIR}")

if __name__ == "__main__":
    main()