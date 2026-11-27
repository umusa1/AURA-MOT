import os
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict

# ===================== FIXED VISUALIZATION ===================== #
ROOT = "/home/umusa/JMODT/EagerMOT/workspace/training/centerpoint_yolo12_yolo12_val/training/centerpoint_yolo12_yolo12_val"
OUTPUT_DIR = "/home/umusa/JMODT/EagerMOT/Trajectories/final_fixed"

SEQUENCE = "0019"
THRESHOLDS = ("3.0", "5.991", "7.815", "9.348", "12.0", "15.0")

os.makedirs(OUTPUT_DIR, exist_ok=True)

def create_fixed_comparison():
    """Create a fixed comparison that ensures Object 1 is visible"""
    
    # Load all thresholds
    trajectories_by_threshold = {}
    for threshold in THRESHOLDS:
        run_dir = (
            f"{ROOT}/tracking_det_0_0_seg_0.0_0.0_bbox_0.3_0.2_kf_maha_hybrid_0.0_0.3_a5_12_h2_3_2d_age_5_12_"
            f"chi2_{threshold}_cleaning_0_3d"
        )
        file_path = f"{run_dir}/{SEQUENCE}.txt"
        
        trajectories = defaultdict(lambda: {'frames': [], 'positions': []})
        
        try:
            with open(file_path, "r") as f:
                for line in f:
                    parts = line.strip().replace(",", " ").split()
                    if len(parts) < 16:
                        continue
                    try:
                        frame = int(parts[0])
                        if frame > 2500:
                            continue
                        track_id = int(parts[1])
                        x = float(parts[13])
                        z = float(parts[15])
                        
                        trajectories[track_id]['frames'].append(frame)
                        trajectories[track_id]['positions'].append((x, z))
                    except Exception:
                        continue
        except FileNotFoundError:
            continue
        
        # Filter short tracks and sort
        valid_trajectories = {}
        for track_id, data in trajectories.items():
            if len(data['frames']) >= 20:
                order = np.argsort(data['frames'])
                data['frames'] = list(np.array(data['frames'])[order])
                data['positions'] = [data['positions'][i] for i in order]
                valid_trajectories[track_id] = data
        
        trajectories_by_threshold[threshold] = valid_trajectories
        print(f"Loaded {threshold}: {len(valid_trajectories)} tracks")
    
    # MANUAL OBJECT MAPPING based on our debug results
    # We'll manually define which tracks correspond to which objects across thresholds
    object_mapping = {
        # Object 1: Based on debug, Track 133 in 5.991, Track 83 in 15.0, etc.
        'Object_1': {
            '3.0': 210,    # From debug: Candidate 29 -> Track 210
            '5.991': 133,  # From debug: Candidate 83 -> Track 133  
            '7.815': None, # Need to find
            '9.348': None, # Need to find
            '12.0': None,  # Need to find
            '15.0': 83     # From debug: Candidate 83
        },
        'Object_2': {
            '3.0': None,
            '5.991': 189,  # From debug: Candidate 112 -> Track 189
            '7.815': None,
            '9.348': None, 
            '12.0': None,
            '15.0': 112    # From debug: Candidate 112
        },
        # Add more objects as needed
    }
    
    # Let's find the missing mappings by spatial similarity
    def find_similar_track(reference_threshold, reference_track_id, target_threshold):
        """Find a track in target threshold that's spatially similar to reference track"""
        if reference_threshold not in trajectories_by_threshold:
            return None
        if reference_track_id not in trajectories_by_threshold[reference_threshold]:
            return None
            
        ref_data = trajectories_by_threshold[reference_threshold][reference_track_id]
        ref_positions = np.array(ref_data['positions'])
        ref_median = np.median(ref_positions, axis=0)
        
        best_match_id = None
        best_distance = float('inf')
        
        if target_threshold in trajectories_by_threshold:
            for track_id, track_data in trajectories_by_threshold[target_threshold].items():
                positions = np.array(track_data['positions'])
                if len(positions) > 50:  # Reasonable length
                    median_pos = np.median(positions, axis=0)
                    distance = np.linalg.norm(median_pos - ref_median)
                    if distance < 3.0 and distance < best_distance:
                        best_distance = distance
                        best_match_id = track_id
        
        return best_match_id
    
    # Complete the mapping for Object 1
    print("\n=== Completing Object 1 mapping ===")
    for threshold in ['7.815', '9.348', '12.0']:
        match_id = find_similar_track('15.0', 83, threshold)
        object_mapping['Object_1'][threshold] = match_id
        print(f"Object 1 in {threshold}: {match_id}")
    
    # Create the fixed visualization
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    axes = axes.flatten()
    
    # Define colors for objects
    object_colors = {
        'Object_1': 'red',
        'Object_2': 'blue',
        'Object_3': 'green', 
        'Object_4': 'orange',
        'Object_5': 'purple'
    }
    
    # First, determine overall plot bounds from ALL tracks
    all_x, all_z = [], []
    for threshold in THRESHOLDS:
        if threshold in trajectories_by_threshold:
            for track_id, data in trajectories_by_threshold[threshold].items():
                positions = np.array(data['positions'])
                if len(positions) > 0:
                    all_x.extend(positions[:, 0])
                    all_z.extend(positions[:, 1])
    
    x_margin = (max(all_x) - min(all_x)) * 0.1
    z_margin = (max(all_z) - min(all_z)) * 0.1
    x_lim = [min(all_x) - x_margin, max(all_x) + x_margin]
    z_lim = [min(all_z) - z_margin, max(all_z) + z_margin]
    
    # Plot each threshold
    for idx, threshold in enumerate(THRESHOLDS):
        if idx >= len(axes) or threshold not in trajectories_by_threshold:
            continue
            
        ax = axes[idx]
        tracks = trajectories_by_threshold[threshold]
        
        # Plot Object 1 with emphasis
        obj1_track_id = object_mapping['Object_1'][threshold]
        if obj1_track_id is not None and obj1_track_id in tracks:
            track_data = tracks[obj1_track_id]
            positions = np.array(track_data['positions'])
            
            if len(positions) > 1:
                # Plot Object 1 with thick red line and larger markers
                ax.plot(positions[:, 0], positions[:, 1], 
                       color='red', linewidth=4, alpha=0.9, zorder=10,
                       label=f'Object 1 ({len(positions)}f)')
                ax.scatter(positions[0, 0], positions[0, 1], 
                         color='red', marker='o', s=100, alpha=0.9, zorder=11,
                         edgecolors='black', linewidth=2.0)
                ax.scatter(positions[-1, 0], positions[-1, 1], 
                         color='red', marker='s', s=120, alpha=0.9, zorder=11,
                         edgecolors='black', linewidth=2.0)
                
                # Add text annotation
                ax.text(positions[-1, 0], positions[-1, 1], f'  Obj 1 (ID {obj1_track_id})', 
                       fontsize=9, fontweight='bold', color='red', zorder=12)
        
        # Plot other objects if available
        for obj_name, color in object_colors.items():
            if obj_name == 'Object_1':
                continue  # Already plotted
                
            obj_track_id = object_mapping.get(obj_name, {}).get(threshold, None)
            if obj_track_id is not None and obj_track_id in tracks:
                track_data = tracks[obj_track_id]
                positions = np.array(track_data['positions'])
                
                if len(positions) > 1:
                    ax.plot(positions[:, 0], positions[:, 1], 
                           color=color, linewidth=2.5, alpha=0.8, zorder=5,
                           label=f'{obj_name} ({len(positions)}f)')
                    ax.scatter(positions[0, 0], positions[0, 1], 
                             color=color, marker='o', s=60, alpha=0.8, zorder=6)
                    ax.scatter(positions[-1, 0], positions[-1, 1], 
                             color=color, marker='s', s=80, alpha=0.8, zorder=6)
        
        # Set consistent bounds
        ax.set_xlim(x_lim)
        ax.set_ylim(z_lim)
        ax.set_xlabel('X (m)')
        ax.set_ylabel('Z (m)')
        ax.grid(True, alpha=0.2)
        ax.legend(fontsize=8, loc='upper right')
        
        # Title with track count
        total_tracks = len(tracks)
        title = f'χ² = {threshold}\n{total_tracks} total tracks'
        ax.set_title(title, fontweight='bold', fontsize=11)
    
    # Remove empty subplots
    for idx in range(len(THRESHOLDS), len(axes)):
        axes[idx].set_visible(False)
    
    plt.tight_layout()
    fixed_path = os.path.join(OUTPUT_DIR, f"seq_{SEQUENCE}_object1_fixed.png")
    plt.savefig(fixed_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"\n[SUCCESS] Fixed visualization saved: {fixed_path}")
    
    # Print the final object mapping for reference
    print("\n=== FINAL OBJECT 1 MAPPING ===")
    for threshold in THRESHOLDS:
        track_id = object_mapping['Object_1'][threshold]
        if track_id is not None:
            if threshold in trajectories_by_threshold and track_id in trajectories_by_threshold[threshold]:
                frames = len(trajectories_by_threshold[threshold][track_id]['frames'])
                print(f"χ² {threshold}: Track {track_id} ({frames} frames)")
            else:
                print(f"χ² {threshold}: Track {track_id} (NOT FOUND)")
        else:
            print(f"χ² {threshold}: No match found")

if __name__ == "__main__":
    create_fixed_comparison()