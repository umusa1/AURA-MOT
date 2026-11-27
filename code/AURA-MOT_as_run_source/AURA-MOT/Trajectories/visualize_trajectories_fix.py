import os
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict

# ===================== DEBUG CONFIG ===================== #
ROOT = "/home/umusa/JMODT/EagerMOT/workspace/training/centerpoint_yolo12_yolo12_val/training/centerpoint_yolo12_yolo12_val"
SEQUENCE = "0019"
PROBLEM_THRESHOLD = "5.991"
# ======================================================= #

def debug_object_1_issue():
    """Debug why Object 1 isn't visible in threshold 5.991"""
    
    # Load the specific problematic threshold
    run_dir = (
        f"{ROOT}/tracking_det_0_0_seg_0.0_0.0_bbox_0.3_0.2_kf_maha_hybrid_0.0_0.3_a5_12_h2_3_2d_age_5_12_"
        f"chi2_{PROBLEM_THRESHOLD}_cleaning_0_3d"
    )
    file_path = f"{run_dir}/{SEQUENCE}.txt"
    
    print(f"=== DEBUGGING THRESHOLD {PROBLEM_THRESHOLD} ===")
    print(f"File path: {file_path}")
    
    # Load all tracks for this threshold
    trajectories = defaultdict(lambda: {'frames': [], 'positions': []})
    
    try:
        with open(file_path, "r") as f:
            for line in f:
                parts = line.strip().replace(",", " ").split()
                if len(parts) < 16:
                    continue
                try:
                    frame = int(parts[0])
                    track_id = int(parts[1])
                    x = float(parts[13])
                    z = float(parts[15])
                    
                    trajectories[track_id]['frames'].append(frame)
                    trajectories[track_id]['positions'].append((x, z))
                    
                except Exception as e:
                    continue
                    
    except FileNotFoundError:
        print(f"ERROR: File not found: {file_path}")
        return
    
    print(f"Total tracks found: {len(trajectories)}")
    
    # Show track statistics
    print("\nTrack Statistics:")
    for track_id, data in list(trajectories.items())[:10]:  # First 10 tracks
        frames = data['frames']
        positions = data['positions']
        if len(frames) > 0:
            print(f"Track {track_id}: {len(frames)} frames, "
                  f"frames {min(frames)}-{max(frames)}, "
                  f"first position {positions[0]}")
    
    # Now let's check what our common object matching thinks Object 1 should be
    print(f"\n=== Checking Common Object Matching ===")
    
    # We need to replicate the common object finding logic briefly
    # Let's assume Object 1 corresponds to one of the first few tracks in the reference threshold
    reference_threshold = "15.0"
    ref_file_path = f"{ROOT}/tracking_det_0_0_seg_0.0_0.0_bbox_0.3_0.2_kf_maha_hybrid_0.0_0.3_a5_12_h2_3_2d_age_5_12_chi2_{reference_threshold}_cleaning_0_3d/{SEQUENCE}.txt"
    
    ref_trajectories = defaultdict(lambda: {'frames': [], 'positions': []})
    with open(ref_file_path, "r") as f:
        for line in f:
            parts = line.strip().replace(",", " ").split()
            if len(parts) < 16:
                continue
            try:
                frame = int(parts[0])
                track_id = int(parts[1])
                x = float(parts[13])
                z = float(parts[15])
                ref_trajectories[track_id]['frames'].append(frame)
                ref_trajectories[track_id]['positions'].append((x, z))
            except Exception:
                continue
    
    print(f"Reference threshold ({reference_threshold}) has {len(ref_trajectories)} tracks")
    
    # Let's find potential Object 1 candidates (long tracks that start early)
    candidate_tracks = []
    for track_id, data in ref_trajectories.items():
        if len(data['frames']) > 100:  # Long tracks
            start_frame = min(data['frames'])
            positions = np.array(data['positions'])
            median_pos = np.median(positions, axis=0)
            candidate_tracks.append((track_id, len(data['frames']), start_frame, median_pos))
    
    # Sort by length and start frame
    candidate_tracks.sort(key=lambda x: (-x[1], x[2]))
    
    print(f"\nTop candidate tracks in reference:")
    for track_id, length, start_frame, median_pos in candidate_tracks[:5]:
        print(f"Track {track_id}: {length} frames, starts {start_frame}, median position {median_pos}")
    
    # Now let's see if any of these candidates exist in our problem threshold
    print(f"\n=== Checking if candidates exist in threshold {PROBLEM_THRESHOLD} ===")
    for candidate_id, length, start_frame, ref_median in candidate_tracks[:5]:
        # Simple matching: check if any track in problem threshold has similar characteristics
        best_match_id = None
        best_match_dist = float('inf')
        
        for track_id, data in trajectories.items():
            if len(data['positions']) > 50:  # Reasonable length
                positions = np.array(data['positions'])
                median_pos = np.median(positions, axis=0)
                distance = np.linalg.norm(median_pos - ref_median)
                
                if distance < 5.0:  # Within 5 meters
                    if distance < best_match_dist:
                        best_match_dist = distance
                        best_match_id = track_id
        
        if best_match_id is not None:
            match_data = trajectories[best_match_id]
            print(f"Candidate {candidate_id} -> Matches track {best_match_id} "
                  f"(distance: {best_match_dist:.2f}m, "
                  f"frames: {len(match_data['frames'])}, "
                  f"position range: X[{min(np.array(match_data['positions'])[:,0]):.1f}, "
                  f"{max(np.array(match_data['positions'])[:,0]):.1f}], "
                  f"Z[{min(np.array(match_data['positions'])[:,1]):.1f}, "
                  f"{max(np.array(match_data['positions'])[:,1]):.1f}])")
        else:
            print(f"Candidate {candidate_id} -> NO MATCH FOUND")

def create_debug_visualization():
    """Create a focused visualization to see what's happening with threshold 5.991"""
    
    # Load the problematic threshold
    run_dir = (
        f"{ROOT}/tracking_det_0_0_seg_0.0_0.0_bbox_0.3_0.2_kf_maha_hybrid_0.0_0.3_a5_12_h2_3_2d_age_5_12_"
        f"chi2_{PROBLEM_THRESHOLD}_cleaning_0_3d"
    )
    file_path = f"{run_dir}/{SEQUENCE}.txt"
    
    trajectories = defaultdict(lambda: {'frames': [], 'positions': []})
    
    with open(file_path, "r") as f:
        for line in f:
            parts = line.strip().replace(",", " ").split()
            if len(parts) < 16:
                continue
            try:
                frame = int(parts[0])
                if frame > 2500:  # Same limit as before
                    continue
                track_id = int(parts[1])
                x = float(parts[13])
                z = float(parts[15])
                
                trajectories[track_id]['frames'].append(frame)
                trajectories[track_id]['positions'].append((x, z))
                
            except Exception:
                continue
    
    # Create a detailed debug plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Plot 1: All tracks with different colors
    colors = plt.cm.tab10(np.linspace(0, 1, min(10, len(trajectories))))
    for i, (track_id, data) in enumerate(list(trajectories.items())[:10]):  # First 10 tracks
        positions = np.array(data['positions'])
        if len(positions) > 1:
            ax1.plot(positions[:, 0], positions[:, 1], 
                    color=colors[i % len(colors)], linewidth=2,
                    label=f'Track {track_id} ({len(positions)} frames)')
            ax1.scatter(positions[0, 0], positions[0, 1], 
                       color=colors[i % len(colors)], marker='o', s=50)
            ax1.scatter(positions[-1, 0], positions[-1, 1], 
                       color=colors[i % len(colors)], marker='s', s=70)
    
    ax1.set_title(f'All Tracks in Threshold {PROBLEM_THRESHOLD}\n(First 10 tracks shown)')
    ax1.set_xlabel('X (m)')
    ax1.set_ylabel('Z (m)')
    ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Only long tracks (>100 frames)
    ax2.set_title(f'Long Tracks Only (>100 frames) in Threshold {PROBLEM_THRESHOLD}')
    long_tracks = 0
    for track_id, data in trajectories.items():
        positions = np.array(data['positions'])
        if len(positions) > 100:  # Long tracks
            long_tracks += 1
            ax2.plot(positions[:, 0], positions[:, 1], linewidth=2,
                    label=f'Track {track_id} ({len(positions)} frames)')
            ax2.scatter(positions[0, 0], positions[0, 1], marker='o', s=50)
            ax2.scatter(positions[-1, 0], positions[-1, 1], marker='s', s=70)
    
    ax2.set_xlabel('X (m)')
    ax2.set_ylabel('Z (m)')
    ax2.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax2.grid(True, alpha=0.3)
    
    print(f"Total tracks: {len(trajectories)}")
    print(f"Long tracks (>100 frames): {long_tracks}")
    
    plt.tight_layout()
    debug_path = f"/home/umusa/JMODT/EagerMOT/Trajectories/seq_{SEQUENCE}_threshold_{PROBLEM_THRESHOLD}_debug.png"
    plt.savefig(debug_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Debug visualization saved: {debug_path}")

if __name__ == "__main__":
    debug_object_1_issue()
    create_debug_visualization()