import os
import glob

# ================= CONFIGURATION =================
# Your specific input path provided
INPUT_BASE_DIR = "/home/umusa/JMODT/EagerMOT/workspace/training/centerpoint_yolo12_yolo12_val/training/centerpoint_yolo12_yolo12_val/detections_3d"

# New output path (safe copy)
OUTPUT_BASE_DIR = "/home/umusa/JMODT/EagerMOT/workspace/training/centerpoint_yolo12_yolo12_val/training/centerpoint_yolo12_yolo12_val/detections_3d_fixed"

# The sequences to process
SEQUENCES = ['0016', '0017', '0018', '0019', '0020']
# =================================================

def fix_pedestrian_dimensions():
    total_files_fixed = 0
    
    print(f"Starting repair from: {INPUT_BASE_DIR}")
    print(f"Saving fixed files to: {OUTPUT_BASE_DIR}")

    for seq in SEQUENCES:
        # Construct path: input_dir/0016/*.txt
        input_seq_dir = os.path.join(INPUT_BASE_DIR, seq)
        output_seq_dir = os.path.join(OUTPUT_BASE_DIR, seq)
        
        # Create output sequence folder
        os.makedirs(output_seq_dir, exist_ok=True)
        
        # Find all frame text files in this sequence
        txt_files = glob.glob(os.path.join(input_seq_dir, "*.txt"))
        
        if not txt_files:
            print(f"[WARNING] No files found for sequence {seq} in {input_seq_dir}")
            continue
            
        print(f"Processing Sequence {seq}: {len(txt_files)} frames...")
        
        for file_path in txt_files:
            filename = os.path.basename(file_path)
            
            with open(file_path, 'r') as f:
                lines = f.readlines()
            
            new_lines = []
            for line in lines:
                parts = line.strip().split()
                
                # Skip empty or malformed lines
                if len(parts) < 8:
                    new_lines.append(line)
                    continue
                
                try:
                    cls_id = int(parts[0])
                    
                    # TARGET: Class 1 (Pedestrian)
                    # Format: Class x y z yaw l w h Score
                    # Indices: 0    1 2 3  4  5 6 7   8
                    if cls_id == 1:
                        # Get current values
                        width_val = parts[6]  # Currently 1.65 (Too wide)
                        height_val = parts[7] # Currently 0.60 (Too short)
                        
                        # SWAP THEM
                        parts[6] = height_val
                        parts[7] = width_val
                        
                    # Reconstruct line
                    new_lines.append(" ".join(parts) + "\n")
                    
                except ValueError:
                    # If parsing fails, keep line as is
                    new_lines.append(line)
            
            # Write to new location
            with open(os.path.join(output_seq_dir, filename), 'w') as f_out:
                f_out.writelines(new_lines)
                
            total_files_fixed += 1

    print(f"\nDone! Processed {total_files_fixed} files.")
    print(f"Update your tracking script to point to: {OUTPUT_BASE_DIR}")

if __name__ == "__main__":
    fix_pedestrian_dimensions()