import os
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict
import pandas as pd

# ===================== CONFIG ===================== #
ROOT = "/home/umusa/JMODT/EagerMOT/workspace/training/centerpoint_yolo12_yolo12_val/training/centerpoint_yolo12_yolo12_val"
OUTPUT_DIR = "/home/umusa/JMODT/EagerMOT/Trajectories/figure_v7"

SEQUENCE = "0019"
THRESHOLDS = ("3.0", "5.991", "7.815", "9.348", "12.0", "15.0")

NUM_OBJECTS_TO_VISUALIZE = 5
MAX_FRAMES = 2500
MIN_TRACK_LENGTH = 20
MATCH_DIST_THRESH = 2.0
MIN_OVERLAP_FRAMES = 15

# Color scheme for thresholds (tight to loose)
THRESHOLD_COLORS = {
    "3.0": "#e41a1c",    # Red - tightest
    "5.991": "#ff7f00",   # Orange
    "7.815": "#ffff33",   # Yellow
    "9.348": "#4daf4a",   # Green
    "12.0": "#377eb8",    # Blue
    "15.0": "#984ea3"     # Purple - loosest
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
        
        if len(positions) > 0:
            median_pos = np.median(positions, axis=0)
            start_frame = frames[0]
            end_frame = frames[-1]
            duration = end_frame - start_frame
            return median_pos, start_frame, duration, len(frames)
        return None, None, None, None
    
    # Use the loosest threshold (15.0) as reference for finding objects
    reference_threshold = "15.0"
    if reference_threshold not in trajectories_by_threshold:
        reference_threshold = list(trajectories_by_threshold.keys())[0]
    
    reference_tracks = trajectories_by_threshold[reference_threshold]
    
    common_objects = []
    
    for ref_track_id, ref_track_data in list(reference_tracks.items())[:30]:  # Check more tracks
        ref_features = extract_track_features(ref_track_data)
        if ref_features[0] is None:
            continue
            
        ref_median, ref_start, ref_duration, ref_length = ref_features
        
        # Check if this object appears in other thresholds
        matches_across_thresholds = {reference_threshold: ref_track_id}
        match_qualities = {reference_threshold: 1.0}
        
        for threshold in THRESHOLDS:
            if threshold == reference_threshold:
                continue
                
            if threshold not in trajectories_by_threshold:
                continue
                
            best_match_id = None
            best_match_quality = 0
            best_match_dist = float('inf')
            
            for track_id, track_data in trajectories_by_threshold[threshold].items():
                features = extract_track_features(track_data)
                if features[0] is None:
                    continue
                    
                median_pos, start_frame, duration, length = features
                
                # Check temporal overlap and spatial proximity
                temporal_overlap = min(ref_start + ref_duration, start_frame + duration) - max(ref_start, start_frame)
                if temporal_overlap < MIN_OVERLAP_FRAMES:
                    continue
                    
                distance = np.linalg.norm(median_pos - ref_median)
                if distance < MATCH_DIST_THRESH:
                    # Quality score based on distance and length similarity
                    quality = 1.0 - (distance / MATCH_DIST_THRESH) * 0.5
                    length_similarity = 1.0 - abs(length - ref_length) / max(length, ref_length) * 0.5
                    total_quality = (quality + length_similarity) / 2
                    
                    if total_quality > best_match_quality:
                        best_match_quality = total_quality
                        best_match_id = track_id
                        best_match_dist = distance
            
            if best_match_id is not None:
                matches_across_thresholds[threshold] = best_match_id
                match_qualities[threshold] = best_match_quality
        
        # Only consider objects that appear in at least 4 different thresholds with good quality
        good_matches = sum(1 for th, qual in match_qualities.items() if qual > 0.6)
        if good_matches >= 4:
            common_objects.append({
                'matches': matches_across_thresholds,
                'qualities': match_qualities,
                'reference_id': ref_track_id
            })
            
        if len(common_objects) >= NUM_OBJECTS_TO_VISUALIZE * 2:  # Get more for selection
            break
    
    # Select the best common objects by quality and consistency
    common_objects.sort(key=lambda x: (-len(x['matches']), -sum(x['qualities'].values())))
    final_objects = common_objects[:NUM_OBJECTS_TO_VISUALIZE]
    
    print(f"[info] Found {len(final_objects)} high-quality common objects across thresholds")
    return [obj['matches'] for obj in final_objects]

def analyze_fragmentation(trajectories_by_threshold, common_objects):
    """Analyze track fragmentation across thresholds"""
    fragmentation_analysis = []
    
    for threshold in THRESHOLDS:
        if threshold not in trajectories_by_threshold:
            continue
            
        tracks = trajectories_by_threshold[threshold]
        
        # Basic statistics
        num_tracks = len(tracks)
        track_lengths = [len(data['frames']) for data in tracks.values()]
        avg_track_length = np.mean(track_lengths) if track_lengths else 0
        std_track_length = np.std(track_lengths) if track_lengths else 0
        
        # Fragmentation metrics
        short_tracks = sum(1 for length in track_lengths if length < 50)
        long_tracks = sum(1 for length in track_lengths if length > 150)
        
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
        
        fragmentation_analysis.append({
            'threshold': threshold,
            'num_tracks': num_tracks,
            'avg_track_length': avg_track_length,
            'std_track_length': std_track_length,
            'short_tracks_ratio': short_tracks / num_tracks if num_tracks > 0 else 0,
            'long_tracks_ratio': long_tracks / num_tracks if num_tracks > 0 else 0,
            'common_objects_tracked': common_tracked,
            'avg_common_length': avg_common_length,
            'fragmentation_index': num_tracks / avg_track_length if avg_track_length > 0 else 0
        })
    
    return fragmentation_analysis

def create_comprehensive_visualization(trajectories_by_threshold, common_objects, analysis_results):
    """Create enhanced visualizations focusing on fragmentation analysis"""
    
    # 1. Main comparison plot: Same objects across thresholds
    fig_main, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.flatten()
    
    # Plot each threshold
    for idx, threshold in enumerate(THRESHOLDS):
        if idx >= len(axes) or threshold not in trajectories_by_threshold:
            continue
            
        ax = axes[idx]
        tracks = trajectories_by_threshold[threshold]
        analysis = next((a for a in analysis_results if a['threshold'] == threshold), None)
        
        # Plot all tracks in light gray for context
        for track_id, track_data in tracks.items():
            positions = np.array(track_data['positions'])
            if len(positions) > 1:
                alpha = 0.15 if len(positions) < 100 else 0.25
                ax.plot(positions[:, 0], positions[:, 1], 'gray', alpha=alpha, linewidth=0.8)
        
        # Highlight common objects with consistent colors
        for obj_idx, obj in enumerate(common_objects):
            if threshold in obj:
                track_id = obj[threshold]
                if track_id in tracks:
                    track_data = tracks[track_id]
                    positions = np.array(track_data['positions'])
                    if len(positions) > 1:
                        color = plt.cm.Set1(obj_idx % 9)
                        linewidth = 3 if threshold in ["3.0", "15.0"] else 2
                        
                        ax.plot(positions[:, 0], positions[:, 1], color=color, 
                               linewidth=linewidth, alpha=0.9, label=f'Obj {obj_idx+1}')
                        
                        # Mark fragmentation points (gaps in tracking)
                        frames = np.array(track_data['frames'])
                        if len(frames) > 1:
                            frame_gaps = np.diff(frames)
                            large_gaps = frame_gaps > 5  # Gap of more than 5 frames
                            
                            if np.any(large_gaps):
                                gap_indices = np.where(large_gaps)[0]
                                for gap_idx in gap_indices:
                                    ax.scatter(positions[gap_idx, 0], positions[gap_idx, 1], 
                                             color='red', marker='x', s=50, zorder=5)
                                    ax.scatter(positions[gap_idx+1, 0], positions[gap_idx+1, 1], 
                                             color='red', marker='x', s=50, zorder=5)
        
        title = (f'χ² = {threshold}\n'
                f'Tracks: {analysis["num_tracks"]} | '
                f'Avg Length: {analysis["avg_track_length"]:.1f}\n'
                f'Common Objects: {analysis["common_objects_tracked"]}/{len(common_objects)}')
        
        ax.set_title(title, fontweight='bold', fontsize=11)
        ax.set_xlabel('X (m)')
        ax.set_ylabel('Z (m)')
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8, loc='upper right')
    
    # Remove empty subplots
    for idx in range(len(THRESHOLDS), len(axes)):
        axes[idx].set_visible(False)
    
    plt.tight_layout()
    main_path = os.path.join(OUTPUT_DIR, f"seq_{SEQUENCE}_fragmentation_analysis.png")
    plt.savefig(main_path, dpi=300, bbox_inches='tight')
    plt.close(fig_main)
    print(f"[ok] Saved fragmentation analysis: {main_path}")
    
    # 2. Fragmentation metrics plot
    fig_metrics, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(12, 10))
    
    thresholds_numeric = [float(res['threshold']) for res in analysis_results]
    
    # Plot 1: Track count and length
    ax1.plot(thresholds_numeric, [res['num_tracks'] for res in analysis_results], 
             'bo-', linewidth=3, markersize=8, label='Total Tracks')
    ax1.set_xlabel('Chi-square Threshold')
    ax1.set_ylabel('Number of Tracks', color='b')
    ax1.tick_params(axis='y', labelcolor='b')
    ax1.grid(True, alpha=0.3)
    
    ax1_twin = ax1.twinx()
    ax1_twin.plot(thresholds_numeric, [res['avg_track_length'] for res in analysis_results], 
                  'ro-', linewidth=3, markersize=8, label='Avg Track Length')
    ax1_twin.set_ylabel('Average Track Length (frames)', color='r')
    ax1_twin.tick_params(axis='y', labelcolor='r')
    
    ax1.set_title('Track Count vs Length', fontweight='bold')
    
    # Plot 2: Fragmentation index
    ax2.plot(thresholds_numeric, [res['fragmentation_index'] for res in analysis_results], 
             'go-', linewidth=3, markersize=8)
    ax2.set_xlabel('Chi-square Threshold')
    ax2.set_ylabel('Fragmentation Index\n(Tracks/Length)')
    ax2.set_title('Track Fragmentation vs Threshold', fontweight='bold')
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Short vs Long tracks
    ax3.plot(thresholds_numeric, [res['short_tracks_ratio']*100 for res in analysis_results], 
             'ro-', linewidth=3, markersize=8, label='Short Tracks (<50 frames)')
    ax3.plot(thresholds_numeric, [res['long_tracks_ratio']*100 for res in analysis_results], 
             'bo-', linewidth=3, markersize=8, label='Long Tracks (>150 frames)')
    ax3.set_xlabel('Chi-square Threshold')
    ax3.set_ylabel('Percentage of Tracks (%)')
    ax3.set_title('Track Length Distribution', fontweight='bold')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # Plot 4: Common object tracking quality
    ax4.plot(thresholds_numeric, [res['common_objects_tracked'] for res in analysis_results], 
             'mo-', linewidth=3, markersize=8, label='Common Objects Tracked')
    ax4_twin = ax4.twinx()
    ax4_twin.plot(thresholds_numeric, [res['avg_common_length'] for res in analysis_results], 
                  'co-', linewidth=3, markersize=8, label='Avg Common Object Length')
    ax4.set_xlabel('Chi-square Threshold')
    ax4.set_ylabel('Common Objects Tracked', color='m')
    ax4.tick_params(axis='y', labelcolor='m')
    ax4_twin.set_ylabel('Average Length (frames)', color='c')
    ax4_twin.tick_params(axis='y', labelcolor='c')
    ax4.set_title('Common Object Tracking Quality', fontweight='bold')
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    metrics_path = os.path.join(OUTPUT_DIR, f"seq_{SEQUENCE}_fragmentation_metrics.png")
    plt.savefig(metrics_path, dpi=300, bbox_inches='tight')
    plt.close(fig_metrics)
    print(f"[ok] Saved fragmentation metrics: {metrics_path}")
    
    # 3. Individual object trajectories across thresholds
    fig_objects, axes = plt.subplots(len(common_objects), 1, figsize=(15, 4 * len(common_objects)))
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
                        line_style = '-'  # Solid line for all
                        line_width = 2.5 if threshold in ["3.0", "15.0"] else 1.5
                        alpha = 1.0 if threshold in ["3.0", "15.0"] else 0.8
                        
                        line = ax.plot(positions[:, 0], positions[:, 1], color=color, 
                                     linestyle=line_style, linewidth=line_width, alpha=alpha,
                                     label=f'χ²={threshold} ({len(positions)} frames)')
                        
                        # Mark start and end points
                        ax.scatter(positions[0, 0], positions[0, 1], color=color, 
                                 marker='o', s=40, alpha=alpha)
                        ax.scatter(positions[-1, 0], positions[-1, 1], color=color, 
                                 marker='s', s=60, alpha=alpha)
        
        ax.set_title(f'Common Object {obj_idx+1} - Trajectory Completeness Across Thresholds', 
                    fontweight='bold', fontsize=12)
        ax.set_xlabel('X (m)')
        ax.set_ylabel('Z (m)')
        ax.grid(True, alpha=0.3)
        ax.legend(loc='upper right')
    
    plt.tight_layout()
    objects_path = os.path.join(OUTPUT_DIR, f"seq_{SEQUENCE}_object_trajectories.png")
    plt.savefig(objects_path, dpi=300, bbox_inches='tight')
    plt.close(fig_objects)
    print(f"[ok] Saved object trajectories: {objects_path}")
    
    # Save detailed analysis results
    df = pd.DataFrame(analysis_results)
    csv_path = os.path.join(OUTPUT_DIR, f"seq_{SEQUENCE}_fragmentation_analysis.csv")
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
        print("[warn] No common objects found! Try adjusting parameters")
        return
    
    print("\n=== Analyzing fragmentation patterns ===")
    fragmentation_analysis = analyze_fragmentation(trajectories_by_threshold, common_objects)
    
    # Print comprehensive summary
    print("\n" + "="*80)
    print("FRAGMENTATION ANALYSIS SUMMARY")
    print("="*80)
    for result in fragmentation_analysis:
        print(f"χ² {result['threshold']:6}: "
              f"{result['num_tracks']:3} tracks | "
              f"Avg length: {result['avg_track_length']:5.1f} | "
              f"Fragmentation: {result['fragmentation_index']:5.3f} | "
              f"Short tracks: {result['short_tracks_ratio']*100:5.1f}% | "
              f"Common: {result['common_objects_tracked']}/{len(common_objects)}")
    
    print("\n=== Key Insights ===")
    tight = fragmentation_analysis[0]  # χ²=3.0
    loose = fragmentation_analysis[-1] # χ²=15.0
    
    print(f"• Tighter threshold (χ²=3.0): {tight['num_tracks']} tracks, avg length {tight['avg_track_length']:.1f}")
    print(f"• Looser threshold (χ²=15.0): {loose['num_tracks']} tracks, avg length {loose['avg_track_length']:.1f}")
    print(f"• Fragmentation change: {tight['fragmentation_index']/loose['fragmentation_index']:.2f}x more fragmented with tight threshold")
    print(f"• Common objects tracked: {tight['common_objects_tracked']} vs {loose['common_objects_tracked']}")
    
    print("\n=== Creating visualizations ===")
    create_comprehensive_visualization(trajectories_by_threshold, common_objects, fragmentation_analysis)
    
    print(f"\n=== Analysis complete! Results saved to: {OUTPUT_DIR} ===")

if __name__ == "__main__":
    main()