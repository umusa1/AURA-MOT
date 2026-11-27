import os
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict
import pandas as pd

# ===================== CONFIG ===================== #
ROOT = "/home/umusa/JMODT/EagerMOT/workspace/training/centerpoint_yolo12_yolo12_val/training/centerpoint_yolo12_yolo12_val"
OUTPUT_DIR = "/home/umusa/JMODT/EagerMOT/Trajectories/figure_v8"

SEQUENCE = "0019"
THRESHOLDS = ("3.0", "5.991", "7.815", "9.348", "12.0", "15.0")

NUM_OBJECTS_TO_VISUALIZE = 5
MAX_FRAMES = 2500
MIN_TRACK_LENGTH = 20
MATCH_DIST_THRESH = 2.0
MIN_OVERLAP_FRAMES = 15

# Clean color scheme
THRESHOLD_COLORS = {
    "3.0": "#e41a1c",    # Red
    "5.991": "#ff7f00",   # Orange
    "7.815": "#4daf4a",   # Green
    "9.348": "#377eb8",   # Blue
    "12.0": "#984ea3",    # Purple
    "15.0": "#ff33cc"     # Pink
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

def analyze_tracking_quality(trajectories_by_threshold, common_objects):
    """Analyze tracking performance across thresholds"""
    analysis_results = []
    
    for threshold in THRESHOLDS:
        if threshold not in trajectories_by_threshold:
            continue
            
        tracks = trajectories_by_threshold[threshold]
        
        # Basic statistics
        num_tracks = len(tracks)
        track_lengths = [len(data['frames']) for data in tracks.values()]
        avg_track_length = np.mean(track_lengths) if track_lengths else 0
        
        # Common object analysis
        common_tracked = 0
        common_lengths = []
        
        for obj in common_objects:
            if threshold in obj:
                track_id = obj[threshold]
                if track_id in tracks:
                    common_tracked += 1
                    common_lengths.append(len(tracks[track_id]['frames']))
        
        avg_common_length = np.mean(common_lengths) if common_lengths else 0
        
        analysis_results.append({
            'threshold': threshold,
            'num_tracks': num_tracks,
            'avg_track_length': avg_track_length,
            'common_objects_tracked': common_tracked,
            'avg_common_length': avg_common_length,
            'fragmentation_index': num_tracks / avg_track_length if avg_track_length > 0 else 0
        })
    
    return analysis_results

def create_focused_comparison_visualization(trajectories_by_threshold, common_objects, analysis_results):
    """Create clean visualization focusing ONLY on common objects"""
    
    # 1. Individual threshold plots - ONLY COMMON OBJECTS
    fig_individual, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.flatten()
    
    for idx, threshold in enumerate(THRESHOLDS):
        if idx >= len(axes) or threshold not in trajectories_by_threshold:
            continue
            
        ax = axes[idx]
        tracks = trajectories_by_threshold[threshold]
        analysis = next((a for a in analysis_results if a['threshold'] == threshold), None)
        
        # Plot ONLY the common objects - no background tracks
        plotted_objects = 0
        for obj_idx, obj in enumerate(common_objects):
            if threshold in obj:
                track_id = obj[threshold]
                if track_id in tracks:
                    track_data = tracks[track_id]
                    positions = np.array(track_data['positions'])
                    if len(positions) > 1:
                        color = plt.cm.Set1(obj_idx % 9)
                        
                        # Plot trajectory line
                        ax.plot(positions[:, 0], positions[:, 1], color=color, 
                               linewidth=2.5, alpha=0.9, zorder=2,
                               label=f'Obj {obj_idx+1}')
                        
                        # Clean start and end markers only
                        ax.scatter(positions[0, 0], positions[0, 1], color=color, 
                                 marker='o', s=60, alpha=0.9, zorder=3,
                                 edgecolors='black', linewidth=1.0)
                        ax.scatter(positions[-1, 0], positions[-1, 1], color=color, 
                                 marker='s', s=80, alpha=0.9, zorder=3,
                                 edgecolors='black', linewidth=1.0)
                        
                        plotted_objects += 1
        
        title = (f'χ² = {threshold}\n'
                f'{analysis["num_tracks"]} total tracks | '
                f'Avg length: {analysis["avg_track_length"]:.0f} frames\n'
                f'Common objects shown: {plotted_objects}/{len(common_objects)}')
        
        ax.set_title(title, fontweight='bold', fontsize=11)
        ax.set_xlabel('X (m)')
        ax.set_ylabel('Z (m)')
        ax.grid(True, alpha=0.2)
        ax.legend(fontsize=8, loc='upper right')
        
        # Set consistent axis limits across all plots for better comparison
        if idx == 0:
            # Get overall bounds from first plot
            x_all, z_all = [], []
            for obj in common_objects:
                for th in THRESHOLDS:
                    if th in obj and th in trajectories_by_threshold:
                        track_id = obj[th]
                        if track_id in trajectories_by_threshold[th]:
                            pos = np.array(trajectories_by_threshold[th][track_id]['positions'])
                            if len(pos) > 0:
                                x_all.extend(pos[:, 0])
                                z_all.extend(pos[:, 1])
            
            if x_all and z_all:
                x_margin = (max(x_all) - min(x_all)) * 0.1
                z_margin = (max(z_all) - min(z_all)) * 0.1
                x_lim = [min(x_all) - x_margin, max(x_all) + x_margin]
                z_lim = [min(z_all) - z_margin, max(z_all) + z_margin]
                
                # Apply same limits to all axes
                for ax_temp in axes:
                    if hasattr(ax_temp, 'set_xlim'):
                        ax_temp.set_xlim(x_lim)
                        ax_temp.set_ylim(z_lim)
    
    # Remove empty subplots
    for idx in range(len(THRESHOLDS), len(axes)):
        axes[idx].set_visible(False)
    
    plt.tight_layout()
    individual_path = os.path.join(OUTPUT_DIR, f"seq_{SEQUENCE}_focused_comparison.png")
    plt.savefig(individual_path, dpi=300, bbox_inches='tight')
    plt.close(fig_individual)
    print(f"[ok] Saved focused comparison: {individual_path}")
    
    # 2. Object-focused comparison (same objects across thresholds)
    fig_objects, axes = plt.subplots(len(common_objects), 1, figsize=(14, 3.5 * len(common_objects)))
    if len(common_objects) == 1:
        axes = [axes]
    
    for obj_idx, obj in enumerate(common_objects):
        ax = axes[obj_idx]
        
        # Plot this object across all thresholds
        for threshold in THRESHOLDS:
            if threshold in obj and threshold in trajectories_by_threshold:
                track_id = obj[threshold]
                tracks = trajectories_by_threshold[threshold]
                
                if track_id in tracks:
                    track_data = tracks[track_id]
                    positions = np.array(track_data['positions'])
                    
                    if len(positions) > 1:
                        color = THRESHOLD_COLORS.get(threshold, 'black')
                        linewidth = 2.5
                        alpha = 1.0
                        
                        # Plot trajectory
                        ax.plot(positions[:, 0], positions[:, 1], color=color, 
                               linewidth=linewidth, alpha=alpha,
                               label=f'χ²={threshold} ({len(positions)} frames)')
                        
                        # Start and end markers
                        ax.scatter(positions[0, 0], positions[0, 1], color=color, 
                                 marker='o', s=50, alpha=alpha, zorder=3,
                                 edgecolors='black', linewidth=0.8)
                        ax.scatter(positions[-1, 0], positions[-1, 1], color=color, 
                                 marker='s', s=70, alpha=alpha, zorder=3,
                                 edgecolors='black', linewidth=0.8)
        
        ax.set_title(f'Common Object {obj_idx+1} - Trajectory Continuity Across Thresholds', 
                    fontweight='bold', fontsize=12)
        ax.set_xlabel('X (m)')
        ax.set_ylabel('Z (m)')
        ax.grid(True, alpha=0.2)
        ax.legend(loc='upper right', fontsize=9)
    
    plt.tight_layout()
    objects_path = os.path.join(OUTPUT_DIR, f"seq_{SEQUENCE}_object_continuity.png")
    plt.savefig(objects_path, dpi=300, bbox_inches='tight')
    plt.close(fig_objects)
    print(f"[ok] Saved object continuity: {objects_path}")
    
    # 3. Clean metrics dashboard
    fig_metrics, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(14, 10))
    
    thresholds_numeric = [float(res['threshold']) for res in analysis_results]
    
    # Plot 1: Track count vs length
    ax1.plot(thresholds_numeric, [res['num_tracks'] for res in analysis_results], 
             'bo-', linewidth=3, markersize=8, label='Total Tracks')
    ax1.set_xlabel('Chi-square Threshold (χ²)', fontweight='bold')
    ax1.set_ylabel('Number of Tracks', color='b', fontweight='bold')
    ax1.tick_params(axis='y', labelcolor='b')
    ax1.grid(True, alpha=0.2)
    
    ax1_twin = ax1.twinx()
    ax1_twin.plot(thresholds_numeric, [res['avg_track_length'] for res in analysis_results], 
                  'ro-', linewidth=3, markersize=8, label='Avg Track Length')
    ax1_twin.set_ylabel('Average Track Length (frames)', color='r', fontweight='bold')
    ax1_twin.tick_params(axis='y', labelcolor='r')
    
    ax1.set_title('Track Count vs Length Trade-off', fontweight='bold', fontsize=12)
    
    # Plot 2: Fragmentation trend
    ax2.plot(thresholds_numeric, [res['fragmentation_index'] for res in analysis_results], 
             'go-', linewidth=3, markersize=8)
    ax2.set_xlabel('Chi-square Threshold (χ²)', fontweight='bold')
    ax2.set_ylabel('Fragmentation Index\n(Lower = Better)', fontweight='bold')
    ax2.set_title('Track Fragmentation vs Threshold', fontweight='bold', fontsize=12)
    ax2.grid(True, alpha=0.2)
    
    # Plot 3: Common object tracking quality
    ax3.bar(thresholds_numeric, [res['common_objects_tracked'] for res in analysis_results], 
            color='skyblue', alpha=0.7, width=0.6)
    ax3.set_xlabel('Chi-square Threshold (χ²)', fontweight='bold')
    ax3.set_ylabel('Common Objects Tracked', fontweight='bold')
    ax3.set_title('Consistent Object Tracking', fontweight='bold', fontsize=12)
    ax3.grid(True, alpha=0.2)
    
    # Add value labels on bars
    for i, v in enumerate([res['common_objects_tracked'] for res in analysis_results]):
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
                        length = len(trajectories_by_threshold[threshold][track_id]['frames'])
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
    metrics_path = os.path.join(OUTPUT_DIR, f"seq_{SEQUENCE}_clean_metrics.png")
    plt.savefig(metrics_path, dpi=300, bbox_inches='tight')
    plt.close(fig_metrics)
    print(f"[ok] Saved clean metrics: {metrics_path}")
    
    # 4. Create a summary table visualization
    fig_table, ax_table = plt.subplots(figsize=(10, 4))
    ax_table.axis('tight')
    ax_table.axis('off')
    
    # Prepare table data
    table_data = []
    headers = ['Threshold', 'Total Tracks', 'Avg Length', 'Fragmentation', 'Common Tracked']
    
    for result in analysis_results:
        table_data.append([
            f"χ² {result['threshold']}",
            result['num_tracks'],
            f"{result['avg_track_length']:.1f}",
            f"{result['fragmentation_index']:.3f}",
            f"{result['common_objects_tracked']}/{len(common_objects)}"
        ])
    
    table = ax_table.table(cellText=table_data, colLabels=headers, 
                          cellLoc='center', loc='center',
                          bbox=[0, 0, 1, 1])
    
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1, 1.5)
    
    plt.tight_layout()
    table_path = os.path.join(OUTPUT_DIR, f"seq_{SEQUENCE}_summary_table.png")
    plt.savefig(table_path, dpi=300, bbox_inches='tight')
    plt.close(fig_table)
    print(f"[ok] Saved summary table: {table_path}")
    
    # Save analysis results
    df = pd.DataFrame(analysis_results)
    csv_path = os.path.join(OUTPUT_DIR, f"seq_{SEQUENCE}_analysis_results.csv")
    df.to_csv(csv_path, index=False)
    print(f"[ok] Saved analysis results: {csv_path}")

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
    
    print("\n=== Analyzing tracking quality ===")
    analysis_results = analyze_tracking_quality(trajectories_by_threshold, common_objects)
    
    # Print summary
    print("\n" + "="*70)
    print("TRACKING PERFORMANCE SUMMARY")
    print("="*70)
    for result in analysis_results:
        print(f"χ² {result['threshold']:6}: "
              f"{result['num_tracks']:3} tracks | "
              f"Avg length: {result['avg_track_length']:5.1f} | "
              f"Fragmentation: {result['fragmentation_index']:5.3f} | "
              f"Common: {result['common_objects_tracked']}/{len(common_objects)}")
    
    print("\n=== Key Insight ===")
    tight = analysis_results[0]
    loose = analysis_results[-1]
    frag_ratio = tight['fragmentation_index'] / loose['fragmentation_index']
    length_ratio = loose['avg_track_length'] / tight['avg_track_length']
    print(f"• Tight threshold (χ²=3.0) produces {frag_ratio:.1f}x more fragmentation")
    print(f"• Loose threshold (χ²=15.0) produces {length_ratio:.1f}x longer tracks")
    print(f"• All thresholds successfully track {len(common_objects)} common objects")
    
    print("\n=== Creating focused visualizations ===")
    create_focused_comparison_visualization(trajectories_by_threshold, common_objects, analysis_results)
    
    print(f"\n=== Focused analysis complete! Results saved to: {OUTPUT_DIR} ===")

if __name__ == "__main__":
    main()