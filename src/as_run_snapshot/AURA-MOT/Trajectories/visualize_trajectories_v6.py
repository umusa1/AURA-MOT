import os
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict
import pandas as pd

# ===================== CONFIG ===================== #
ROOT = "/home/umusa/JMODT/EagerMOT/workspace/training/centerpoint_yolo12_yolo12_val/training/centerpoint_yolo12_yolo12_val"
OUTPUT_DIR = "/home/umusa/JMODT/EagerMOT/Trajectories/figure_v6"

SEQUENCE = "0019"
# Ordered from tightest to loosest threshold
THRESHOLDS = ("3.0", "5.991", "7.815", "9.348", "12.0", "15.0")

NUM_OBJECTS_TO_VISUALIZE = 5
MAX_FRAMES = 2500
MIN_TRACK_LENGTH = 20
MATCH_DIST_THRESH = 2.0
MIN_OVERLAP_FRAMES = 15

# Colors for different thresholds (tight to loose)
THRESHOLD_COLORS = {
    "3.0": "red",      # Tightest
    "5.991": "orange",
    "7.815": "yellow",
    "9.348": "green",
    "12.0": "blue",
    "15.0": "purple"   # Loosest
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
            # Sort by frame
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
        
        # Use median position as representative point
        if len(positions) > 0:
            median_pos = np.median(positions, axis=0)
            start_frame = frames[0]
            end_frame = frames[-1]
            duration = end_frame - start_frame
            return median_pos, start_frame, duration
        return None, None, None
    
    # Use the loosest threshold (15.0) as reference for finding objects
    reference_threshold = "15.0"
    if reference_threshold not in trajectories_by_threshold:
        print("[warn] Reference threshold not found, using first available")
        reference_threshold = list(trajectories_by_threshold.keys())[0]
    
    reference_tracks = trajectories_by_threshold[reference_threshold]
    
    common_objects = []
    
    for ref_track_id, ref_track_data in list(reference_tracks.items())[:20]:  # Check first 20 tracks
        ref_features = extract_track_features(ref_track_data)
        if ref_features[0] is None:
            continue
            
        ref_median, ref_start, ref_duration = ref_features
        
        # Check if this object appears in other thresholds
        matches_across_thresholds = {reference_threshold: ref_track_id}
        
        for threshold in THRESHOLDS:
            if threshold == reference_threshold:
                continue
                
            if threshold not in trajectories_by_threshold:
                continue
                
            best_match_id = None
            best_match_dist = float('inf')
            
            for track_id, track_data in trajectories_by_threshold[threshold].items():
                features = extract_track_features(track_data)
                if features[0] is None:
                    continue
                    
                median_pos, start_frame, duration = features
                
                # Check temporal overlap and spatial proximity
                temporal_overlap = min(ref_start + ref_duration, start_frame + duration) - max(ref_start, start_frame)
                if temporal_overlap < MIN_OVERLAP_FRAMES:
                    continue
                    
                distance = np.linalg.norm(median_pos - ref_median)
                if distance < MATCH_DIST_THRESH and distance < best_match_dist:
                    best_match_dist = distance
                    best_match_id = track_id
            
            if best_match_id is not None:
                matches_across_thresholds[threshold] = best_match_id
        
        # Only consider objects that appear in at least 3 different thresholds
        if len(matches_across_thresholds) >= 3:
            common_objects.append(matches_across_thresholds)
            
        if len(common_objects) >= NUM_OBJECTS_TO_VISUALIZE:
            break
    
    print(f"[info] Found {len(common_objects)} common objects across thresholds")
    return common_objects

def analyze_threshold_effects(trajectories_by_threshold, common_objects):
    """Analyze how tracking changes with different thresholds"""
    analysis_results = []
    
    for threshold in THRESHOLDS:
        if threshold not in trajectories_by_threshold:
            continue
            
        tracks = trajectories_by_threshold[threshold]
        
        # Basic statistics
        num_tracks = len(tracks)
        track_lengths = [len(data['frames']) for data in tracks.values()]
        avg_track_length = np.mean(track_lengths) if track_lengths else 0
        
        # Count how many common objects are tracked
        common_tracked = 0
        for obj in common_objects:
            if threshold in obj:
                common_tracked += 1
        
        analysis_results.append({
            'threshold': threshold,
            'num_tracks': num_tracks,
            'avg_track_length': avg_track_length,
            'common_objects_tracked': common_tracked,
            'total_common_objects': len(common_objects)
        })
    
    return analysis_results

def plot_comparison_visualization(trajectories_by_threshold, common_objects, analysis_results):
    """Create comprehensive visualization comparing thresholds"""
    
    # 1. Individual threshold plots
    fig_individual, axes_individual = plt.subplots(2, 3, figsize=(18, 12))
    axes_individual = axes_individual.flatten()
    
    for idx, threshold in enumerate(THRESHOLDS):
        if idx >= len(axes_individual) or threshold not in trajectories_by_threshold:
            continue
            
        ax = axes_individual[idx]
        tracks = trajectories_by_threshold[threshold]
        
        # Plot all tracks in light gray for context
        for track_id, track_data in tracks.items():
            positions = np.array(track_data['positions'])
            if len(positions) > 1:
                ax.plot(positions[:, 0], positions[:, 1], 'lightgray', alpha=0.3, linewidth=0.5)
        
        # Highlight common objects
        for obj_idx, obj in enumerate(common_objects):
            if threshold in obj:
                track_id = obj[threshold]
                if track_id in tracks:
                    track_data = tracks[track_id]
                    positions = np.array(track_data['positions'])
                    if len(positions) > 1:
                        color = plt.cm.Set1(obj_idx % 10)
                        ax.plot(positions[:, 0], positions[:, 1], color=color, linewidth=2, 
                               label=f'Obj {obj_idx+1}')
                        # Mark start and end
                        ax.scatter(positions[0, 0], positions[0, 1], color=color, marker='o', s=30)
                        ax.scatter(positions[-1, 0], positions[-1, 1], color=color, marker='s', s=50)
        
        ax.set_title(f'χ² = {threshold}\n{len(tracks)} tracks', fontweight='bold')
        ax.set_xlabel('X (m)')
        ax.set_ylabel('Z (m)')
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    
    # Remove empty subplots
    for idx in range(len(THRESHOLDS), len(axes_individual)):
        axes_individual[idx].set_visible(False)
    
    plt.tight_layout()
    individual_path = os.path.join(OUTPUT_DIR, f"seq_{SEQUENCE}_individual_thresholds.png")
    plt.savefig(individual_path, dpi=300, bbox_inches='tight')
    plt.close(fig_individual)
    print(f"[ok] Saved individual thresholds: {individual_path}")
    
    # 2. Side-by-side comparison for each object
    fig_objects, axes_objects = plt.subplots(NUM_OBJECTS_TO_VISUALIZE, 1, figsize=(15, 4 * NUM_OBJECTS_TO_VISUALIZE))
    if NUM_OBJECTS_TO_VISUALIZE == 1:
        axes_objects = [axes_objects]
    
    for obj_idx, obj in enumerate(common_objects):
        if obj_idx >= NUM_OBJECTS_TO_VISUALIZE:
            break
            
        ax = axes_objects[obj_idx]
        
        for threshold in THRESHOLDS:
            if threshold in obj and threshold in trajectories_by_threshold:
                track_id = obj[threshold]
                tracks = trajectories_by_threshold[threshold]
                
                if track_id in tracks:
                    track_data = tracks[track_id]
                    positions = np.array(track_data['positions'])
                    
                    if len(positions) > 1:
                        color = THRESHOLD_COLORS.get(threshold, 'black')
                        line_style = '-' if threshold in ["3.0", "15.0"] else '--'
                        line_width = 3 if threshold in ["3.0", "15.0"] else 2
                        
                        ax.plot(positions[:, 0], positions[:, 1], color=color, 
                               linestyle=line_style, linewidth=line_width, 
                               label=f'χ²={threshold}')
        
        ax.set_title(f'Common Object {obj_idx+1} - Tracked across thresholds', fontweight='bold')
        ax.set_xlabel('X (m)')
        ax.set_ylabel('Z (m)')
        ax.grid(True, alpha=0.3)
        ax.legend()
    
    plt.tight_layout()
    objects_path = os.path.join(OUTPUT_DIR, f"seq_{SEQUENCE}_object_comparison.png")
    plt.savefig(objects_path, dpi=300, bbox_inches='tight')
    plt.close(fig_objects)
    print(f"[ok] Saved object comparison: {objects_path}")
    
    # 3. Statistical analysis plot
    fig_stats, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 5))
    
    thresholds_numeric = [float(res['threshold']) for res in analysis_results]
    
    # Plot 1: Number of tracks
    ax1.plot(thresholds_numeric, [res['num_tracks'] for res in analysis_results], 
             'bo-', linewidth=2, markersize=8)
    ax1.set_xlabel('Chi-square Threshold')
    ax1.set_ylabel('Number of Tracks')
    ax1.set_title('Total Tracks vs Threshold')
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Average track length
    ax2.plot(thresholds_numeric, [res['avg_track_length'] for res in analysis_results], 
             'go-', linewidth=2, markersize=8)
    ax2.set_xlabel('Chi-square Threshold')
    ax2.set_ylabel('Average Track Length (frames)')
    ax2.set_title('Track Duration vs Threshold')
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Common objects tracked
    ax3.plot(thresholds_numeric, [res['common_objects_tracked'] for res in analysis_results], 
             'ro-', linewidth=2, markersize=8)
    ax3.set_xlabel('Chi-square Threshold')
    ax3.set_ylabel('Common Objects Tracked')
    ax3.set_title('Consistent Tracking vs Threshold')
    ax3.grid(True, alpha=0.3)
    
    plt.tight_layout()
    stats_path = os.path.join(OUTPUT_DIR, f"seq_{SEQUENCE}_statistical_analysis.png")
    plt.savefig(stats_path, dpi=300, bbox_inches='tight')
    plt.close(fig_stats)
    print(f"[ok] Saved statistical analysis: {stats_path}")
    
    # Save analysis results to CSV
    df = pd.DataFrame(analysis_results)
    csv_path = os.path.join(OUTPUT_DIR, f"seq_{SEQUENCE}_analysis_results.csv")
    df.to_csv(csv_path, index=False)
    print(f"[ok] Saved analysis results: {csv_path}")

def main():
    print("=== Loading trajectory data ===")
    # Load trajectories for all thresholds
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
        print("[warn] No common objects found! Try adjusting MATCH_DIST_THRESH or MIN_OVERLAP_FRAMES")
        return
    
    print("\n=== Analyzing threshold effects ===")
    analysis_results = analyze_threshold_effects(trajectories_by_threshold, common_objects)
    
    # Print summary
    print("\n=== SUMMARY ===")
    for result in analysis_results:
        print(f"χ² {result['threshold']}: {result['num_tracks']} tracks, "
              f"avg length {result['avg_track_length']:.1f} frames, "
              f"common objects: {result['common_objects_tracked']}/{result['total_common_objects']}")
    
    print("\n=== Creating visualizations ===")
    plot_comparison_visualization(trajectories_by_threshold, common_objects, analysis_results)
    
    print(f"\n=== Analysis complete! Results saved to: {OUTPUT_DIR} ===")

if __name__ == "__main__":
    main()