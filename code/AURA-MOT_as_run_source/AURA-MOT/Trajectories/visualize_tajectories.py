# """ visualize_trajectory_comparison.py """

# import os
# import numpy as np
# import matplotlib.pyplot as plt
# from pathlib import Path

# def load_trajectories_for_threshold(threshold, sequence='0019'):
#     """Load tracking results for a specific threshold"""
#     base_path = f"/home/umusa/JMODT/EagerMOT/workspace/training/centerpoint_yolo12_yolo12_val/training/centerpoint_yolo12_yolo12_val/tracking_det_0_0_seg_0.0_0.0_bbox_0.3_0.2_kf_maha_hybrid_0.0_0.3_a5_12_h2_3_2d_age_5_12_chi2_{threshold}_cleaning_0_3d/data/{sequence}.txt"
    
#     trajectories = {}
    
#     try:
#         with open(base_path, 'r') as f:
#             for line in f:
#                 data = line.strip().split()
#                 if len(data) >= 16:  # KITTI 3D format
#                     frame = int(data[0])
#                     track_id = int(data[1])
#                     obj_type = data[2]
#                     x = float(data[13])  # 3D center x
#                     z = float(data[15])  # 3D center z (forward direction)
                    
#                     if track_id not in trajectories:
#                         trajectories[track_id] = {
#                             'type': obj_type,
#                             'frames': [],
#                             'positions': []
#                         }
#                     trajectories[track_id]['frames'].append(frame)
#                     trajectories[track_id]['positions'].append((x, z))
#     except FileNotFoundError:
#         print(f"File not found for threshold {threshold}")
    
#     return trajectories

# def plot_trajectory_comparison():
#     """Plot trajectory comparisons for different thresholds"""
    
#     thresholds = [3.000, 5.991, 7.815, 9.348, 12.00, 15.00]
#     sequence = '0019'  # Choose a sequence with good activity
    
#     fig, axes = plt.subplots(2, 3, figsize=(18, 12))
#     axes = axes.flatten()
    
#     # Track a few specific trajectories across thresholds
#     reference_trajectories = {}
    
#     for idx, threshold in enumerate(thresholds):
#         ax = axes[idx]
#         trajectories = load_trajectories_for_threshold(threshold, sequence)
        
#         # Store first threshold as reference
#         if idx == 0:
#             reference_trajectories = trajectories
        
#         # Plot all trajectories
#         colors = plt.cm.Set3(np.linspace(0, 1, len(trajectories)))
#         for color_idx, (track_id, track_data) in enumerate(trajectories.items()):
#             if len(track_data['positions']) > 10:  # Only substantial trajectories
#                 positions = np.array(track_data['positions'])
#                 x, z = positions[:, 0], positions[:, 1]
                
#                 # Plot trajectory
#                 ax.plot(x, z, color=colors[color_idx], alpha=0.7, linewidth=2)
                
#                 # Mark start and end
#                 ax.scatter(x[0], z[0], color=colors[color_idx], marker='o', s=30, alpha=0.8)
#                 ax.scatter(x[-1], z[-1], color=colors[color_idx], marker='s', s=30, alpha=0.8)
        
#         ax.set_title(f'χ² = {threshold}\nMatch Ratio: {get_match_ratio(threshold):.3f}', 
#                     fontsize=12, fontweight='bold')
#         ax.set_xlabel('X Position (m)')
#         ax.set_ylabel('Z Position (m)')
#         ax.grid(True, alpha=0.3)
#         ax.set_aspect('equal')
    
#     plt.suptitle(f'3D Trajectory Comparison Across Mahalanobis Thresholds - Sequence {sequence}\n(Minimal Variation Demonstrates Pipeline Robustness)', 
#                 fontsize=14, fontweight='bold')
#     plt.tight_layout()
#     plt.savefig('trajectory_comparison_all_thresholds.png', dpi=300, bbox_inches='tight')
#     plt.show()

# def get_match_ratio(threshold):
#     """Get match ratio from your co-design summary"""
#     ratios = {
#         3.000: 0.678,
#         5.991: 0.686, 
#         7.815: 0.689,
#         9.348: 0.686,
#         12.00: 0.691,
#         15.00: 0.697
#     }
#     return ratios.get(threshold, 0.0)

# def plot_performance_trends():
#     """Plot performance trends across thresholds"""
    
#     thresholds = [3.000, 5.991, 7.815, 9.348, 12.00, 15.00]
    
#     # Your actual performance data
#     car_mota = [88.06, 88.03, 87.90, 87.82, 87.93, 87.99]
#     ped_mota = [79.09, 78.90, 79.10, 78.97, 78.89, 79.21]
#     match_ratios = [0.678, 0.686, 0.689, 0.686, 0.691, 0.697]
    
#     fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
#     # Plot 1: MOTA vs Threshold
#     ax1.plot(thresholds, car_mota, 'o-', linewidth=2, markersize=8, label='Car MOTA', color='red')
#     ax1.plot(thresholds, ped_mota, 's-', linewidth=2, markersize=8, label='Pedestrian MOTA', color='blue')
#     ax1.set_xlabel('Mahalanobis Threshold (χ²)')
#     ax1.set_ylabel('MOTA (%)')
#     ax1.set_title('3D Tracking Performance vs. Threshold')
#     ax1.legend()
#     ax1.grid(True, alpha=0.3)
    
#     # Highlight optimal threshold
#     ax1.axvline(x=7.815, color='green', linestyle='--', alpha=0.7, label='Optimal (7.815)')
    
#     # Plot 2: Match Ratio vs Threshold
#     ax2.plot(thresholds, match_ratios, 'o-', linewidth=2, markersize=8, color='purple')
#     ax2.set_xlabel('Mahalanobis Threshold (χ²)')
#     ax2.set_ylabel('First-Stage Match Ratio')
#     ax2.set_title('Pipeline Behavior vs. Threshold')
#     ax2.grid(True, alpha=0.3)
#     ax2.axvline(x=7.815, color='green', linestyle='--', alpha=0.7, label='Optimal (7.815)')
#     ax2.legend()
    
#     plt.tight_layout()
#     plt.savefig('performance_trends_analysis.png', dpi=300, bbox_inches='tight')
#     plt.show()

# def main():
#     print("Generating trajectory visualizations...")
#     plot_trajectory_comparison()
#     plot_performance_trends()
    
#     print("\nCo-Design Analysis Complete!")
#     print("Generated files:")
#     print("  - trajectory_comparison_all_thresholds.png")
#     print("  - performance_trends_analysis.png")

# if __name__ == "__main__":
#     main()


# visualize_trajectory_comparison.py

import os
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

ROOT = "/home/umusa/JMODT/EagerMOT/workspace/training/centerpoint_yolo12_yolo12_val/training/centerpoint_yolo12_yolo12_val"

def load_trajectories_for_threshold(threshold_str, sequence='0019'):
    """
    Load tracking results for a specific threshold.
    threshold_str: e.g., '3.0', '5.991', '12.0'
    """
    run_dir = (
        f"{ROOT}/tracking_det_0_0_seg_0.0_0.0_bbox_0.3_0.2_kf_maha_hybrid_0.0_0.3_a5_12_h2_3_2d_age_5_12_"
        f"chi2_{threshold_str}_cleaning_0_3d"
    )
    file_path = f"{run_dir}/{sequence}.txt"

    trajectories = {}
    try:
        with open(file_path, "r") as f:
            for line in f:
                # robust split: accept commas or spaces
                parts = line.strip().replace(",", " ").split()
                if len(parts) < 16:
                    continue
                frame = int(parts[0])
                track_id = int(parts[1])
                obj_type = parts[2]
                # KITTI tracking result format: ... h w l x y z ry score
                # x,y,z expected at indices 13,14,15 in space-delimited version
                try:
                    x = float(parts[13])
                    z = float(parts[15])
                except (ValueError, IndexError):
                    continue

                if track_id not in trajectories:
                    trajectories[track_id] = {
                        'type': obj_type,
                        'frames': [],
                        'positions': []
                    }
                trajectories[track_id]['frames'].append(frame)
                trajectories[track_id]['positions'].append((x, z))
    except FileNotFoundError:
        print(f"File not found for threshold {threshold_str}: {file_path}")

    return trajectories

def get_match_ratio(threshold_val):
    """Get match ratio from your co-design summary"""
    ratios = {
        3.0:   0.678,
        5.991: 0.686, 
        7.815: 0.689,
        9.348: 0.686,
        12.0:  0.691,
        15.0:  0.697
    }
    return ratios.get(threshold_val, 0.0)

def plot_trajectory_comparison():
    """Plot trajectory comparisons for different thresholds"""
    thresholds_str = ['3.0', '5.991', '7.815', '9.348', '12.0', '15.0']
    sequence = '0019'  # choose any of 0016..0020

    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.flatten()

    for idx, th_s in enumerate(thresholds_str):
        th_v = float(th_s)
        ax = axes[idx]
        trajectories = load_trajectories_for_threshold(th_s, sequence)

        # color map (continuous) sized to number of tracks
        n_tracks = max(len(trajectories), 1)
        colors = plt.cm.Set3(np.linspace(0, 1, n_tracks))

        for color_idx, (track_id, track_data) in enumerate(trajectories.items()):
            if len(track_data['positions']) > 10:  # only substantial trajectories
                positions = np.array(track_data['positions'])
                x, z = positions[:, 0], positions[:, 1]

                ax.plot(x, z, color=colors[color_idx], alpha=0.7, linewidth=2)
                ax.scatter(x[0], z[0], color=colors[color_idx], marker='o', s=30, alpha=0.8)
                ax.scatter(x[-1], z[-1], color=colors[color_idx], marker='s', s=30, alpha=0.8)

        ax.set_title(f'$\chi^2$ = {th_s} | Match Ratio: {get_match_ratio(th_v):.3f}',
                     fontsize=12, fontweight='bold')
        ax.set_xlabel('X Position (m)')
        ax.set_ylabel('Z Position (m)')
        ax.grid(True, alpha=0.3)
        ax.set_aspect('equal')

    # plt.suptitle(
    #     f'3D Trajectory Comparison Across Mahalanobis Thresholds - Sequence {sequence}\n'
    #     f'(Minimal Variation Demonstrates Pipeline Robustness)',
    #     fontsize=14, fontweight='bold'
    # )
    plt.tight_layout()
    plt.savefig('trajectory_comparison_all_thresholds.png', dpi=300, bbox_inches='tight')
    plt.show()

def plot_performance_trends():
    """Plot performance trends across thresholds"""
    thresholds = [3.0, 5.991, 7.815, 9.348, 12.0, 15.0]

    car_mota = [88.06, 88.03, 87.90, 87.82, 87.93, 87.99]
    ped_mota = [79.09, 78.90, 79.10, 78.97, 78.89, 79.21]
    match_ratios = [0.678, 0.686, 0.689, 0.686, 0.691, 0.697]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

    ax1.plot(thresholds, car_mota, 'o-', linewidth=2, markersize=8, label='Car MOTA')
    ax1.plot(thresholds, ped_mota, 's-', linewidth=2, markersize=8, label='Pedestrian MOTA')
    ax1.set_xlabel('Mahalanobis Threshold ($\chi^2$)')
    ax1.set_ylabel('MOTA (%)')
    ax1.set_title('3D Tracking Performance vs. Threshold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.axvline(x=7.815, linestyle='--', alpha=0.7, label='Reference (7.815)')

    ax2.plot(thresholds, match_ratios, 'o-', linewidth=2, markersize=8)
    ax2.set_xlabel('Mahalanobis Threshold ($\chi^2$)')
    ax2.set_ylabel('First-Stage Match Ratio')
    ax2.set_title('Pipeline Behavior vs. Threshold')
    ax2.grid(True, alpha=0.3)
    ax2.axvline(x=7.815, linestyle='--', alpha=0.7, label='Reference (7.815)')
    ax2.legend()

    plt.tight_layout()
    plt.savefig('performance_trends_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()

def main():
    print("Generating trajectory visualizations...")
    plot_trajectory_comparison()
    plot_performance_trends()

    print("\nCo-Design Analysis Complete!")
    print("Generated files:")
    print("  - trajectory_comparison_all_thresholds.png")
    print("  - performance_trends_analysis.png")

if __name__ == "__main__":
    main()
