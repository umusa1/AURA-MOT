import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import os

# ===================== CONFIGURATION ===================== #
# 1. Directories (Update these if needed)
GT_DIR = "/home/umusa/JMODT/data/tracking/training/label_02"
# Use {TH} as placeholder
RESULTS_TEMPLATE = "/home/umusa/JMODT/EagerMOT/workspace/training/centerpoint_yolo12_yolo12_val/training/centerpoint_yolo12_yolo12_val/Tracking_results/tracking_det_0_0_seg_0.0_0.0_bbox_0.3_0.2_kf_maha_hybrid_0.0_0.3_a5_12_h2_3_2d_age_5_12_chi2_{TH}_cleaning_0_3d"

SEQ_ID = "0020"
THRESHOLDS = ["3.0", "5.991", "7.815", "9.348", "12.0", "15.0"]

# 2. Target Objects (The 5 cars to visualize)
TARGET_GT_IDS = [1, 2, 3, 4, 5] 

# 3. Visual Settings
FIG_SIZE = (18, 12)
# Using Set1 or Tab10 for distinct colors
COLORS = plt.cm.tab10.colors 

# Matching Thresholds
MATCH_DIST = 2.0     # Meters
MIN_OVERLAP = 5      # Frames
# ========================================================= #

def load_kitti(path):
    """Robust loader for KITTI txt files"""
    if not os.path.exists(path): return pd.DataFrame()
    cols = ["frame", "track_id", "type", "truncated", "occluded", "alpha", 
            "l", "t", "r", "b", "h", "w", "l3d", "x", "y", "z", "ry", "score"]
    try:
        df = pd.read_csv(path, sep=' ', header=None)
        if len(df.columns) == 17: df.columns = cols[:-1]
        else: df.columns = cols
        return df
    except: return pd.DataFrame()

def get_global_stats(pred_df, gt_targets):
    """
    Calculates statistics for the Subtitle.
    Matches your Table II methodology (Global Counts).
    """
    # 1. Total Fragments (Global unique IDs in the whole file)
    unique_ids = pred_df['track_id'].unique()
    total_tracks = len(unique_ids)
    
    # 2. Avg Length (Global)
    if total_tracks > 0:
        track_lengths = pred_df.groupby('track_id').size()
        avg_len = track_lengths.mean()
    else:
        avg_len = 0
        
    # 3. Common Objects (Target Specific)
    # Count how many of our 5 targets were tracked at all
    common_count = 0
    for gt_id, gt_data in gt_targets.items():
        # Quick spatial check
        common_frames = pred_df[pred_df['frame'].isin(gt_data['frame'])]
        if not common_frames.empty:
            for pid in common_frames['track_id'].unique():
                ptrack = pred_df[pred_df['track_id'] == pid]
                merged = pd.merge(gt_data[['frame', 'x', 'z']], ptrack[['frame', 'x', 'z']], on='frame')
                if len(merged) >= MIN_OVERLAP:
                    dist = np.sqrt((merged['x_x'] - merged['x_y'])**2 + (merged['z_x'] - merged['z_y'])**2).mean()
                    if dist < MATCH_DIST:
                        common_count += 1
                        break

    return {
        "n_tracks": total_tracks,
        "avg_len": avg_len,
        "common": common_count
    }

def get_plot_matches(gt_targets, pred_df):
    """
    Finds prediction fragments that match our specific GT targets.
    Returns: {gt_id: [list of prediction DataFrames]}
    """
    matches_map = {}
    for gt_id, gt_data in gt_targets.items():
        matches_map[gt_id] = []
        common_frames = pred_df[pred_df['frame'].isin(gt_data['frame'])]
        
        for pid in common_frames['track_id'].unique():
            ptrack = pred_df[pred_df['track_id'] == pid]
            
            merged = pd.merge(gt_data[['frame', 'x', 'z']], ptrack[['frame', 'x', 'z']], on='frame')
            if len(merged) < MIN_OVERLAP: continue
            
            dist = np.sqrt((merged['x_x'] - merged['x_y'])**2 + (merged['z_x'] - merged['z_y'])**2).mean()
            
            if dist < MATCH_DIST:
                matches_map[gt_id].append(ptrack)
                
    return matches_map

def main():
    print(f"--- Processing Seq {SEQ_ID} (Color-Matched) ---")
    
    # Load GT
    gt_path = os.path.join(GT_DIR, f"{SEQ_ID}.txt")
    gt_all = load_kitti(gt_path)
    if gt_all.empty: return

    # Filter GT Targets
    gt_targets = {tid: gt_all[gt_all['track_id'] == tid] for tid in TARGET_GT_IDS}
    gt_targets = {k: v for k, v in gt_targets.items() if not v.empty}
    
    # Assign persistent colors to GT IDs
    gt_color_map = {tid: COLORS[i % len(COLORS)] for i, tid in enumerate(gt_targets.keys())}

    # Setup Plot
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

        # Get Stats
        stats = get_global_stats(pred_all, gt_targets)
        # Get Matches for Plotting
        matches_map = get_plot_matches(gt_targets, pred_all)

        # --- PLOTTING ---
        
        # Iterate over each Target Object
        for gt_id, gt_data in gt_targets.items():
            color = gt_color_map[gt_id]
            
            # 1. GROUND TRUTH (Thick, Semi-Transparent, Same Color)
            ax.plot(gt_data['x'], gt_data['z'], color=color, 
                    linewidth=7, alpha=0.3, zorder=1,
                    label='Ground Truth' if idx==0 and gt_id==TARGET_GT_IDS[0] else "")
            
            # GT Start Marker
            ax.plot(gt_data.iloc[0]['x'], gt_data.iloc[0]['z'], 'o', 
                    color=color, markersize=6, alpha=0.4)

            # 2. PREDICTIONS (Thin, Solid/Dashed, Same Color)
            if gt_id in matches_map:
                fragments = matches_map[gt_id]
                for frag in fragments:
                    # Plot Prediction on top of the "Ghost"
                    ax.plot(frag['x'], frag['z'], color=color, 
                            linewidth=2, linestyle='-', alpha=1.0, zorder=2)
                    
                    # Optional: Mark ends of fragments to show breaks clearly
                    ax.scatter(frag.iloc[-1]['x'], frag.iloc[-1]['z'], s=20, 
                               color=color, marker='x', zorder=3)

        # --- SUBTITLES ---
        # Matches your Table II format
        title_str = (f"$\chi^2$ = {th}\n"
                     f"{stats['n_tracks']} tracks | Avg: {stats['avg_len']:.0f} frames\n"
                     f"{stats['common']}/{len(gt_targets)} common objects")
        
        ax.set_title(title_str, fontsize=13, fontweight='bold')
        ax.set_xlabel("Lateral (x) [m]")
        ax.set_ylabel("Forward (z) [m]")
        ax.grid(True, linestyle=':', alpha=0.6)
        
        # Consistent Scaling
        if idx == 0:
            xlim = ax.get_xlim()
            ylim = ax.get_ylim()
        else:
            ax.set_xlim(xlim)
            ax.set_ylim(ylim)
        ax.set_aspect('equal')

    # Legend
    legend_elements = [
        Line2D([0], [0], color='gray', lw=7, alpha=0.4, label='Ground Truth (Thick)'),
        Line2D([0], [0], color='gray', lw=2, linestyle='-', label='Prediction (Thin)'),
        Line2D([0], [0], color='black', marker='x', linestyle='None', label='Fragment Break'),
        Line2D([0], [0], color=COLORS[0], lw=4, label='Object 1'),
        Line2D([0], [0], color=COLORS[1], lw=4, label='Object 2'),
        # Add more if needed
    ]
    fig.legend(handles=legend_elements, loc='upper center', ncol=5, fontsize=12, bbox_to_anchor=(0.5, 0.98))
    
    plt.tight_layout()
    plt.subplots_adjust(top=0.88, hspace=0.35)
    
    out_path = os.path.join(os.getcwd(), "figs", f"trajectory_paper_colormatched_{SEQ_ID}.png")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, dpi=300)
    print(f"Saved: {out_path}")

if __name__ == "__main__":
    main()