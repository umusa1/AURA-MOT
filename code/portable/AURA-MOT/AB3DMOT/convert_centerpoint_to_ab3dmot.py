#!/usr/bin/env python3
"""
Convert CenterPoint detections to AB3DMOT KITTI input format.

CenterPoint format (per line):
  class_id x y z yaw l w h score

AB3DMOT KITTI format (per line):
  frame, class_id, x1, y1, x2, y2, score, h, w, l, x, y, z, yaw, score2

Notes:
- class_id: 0=Car, 1=Pedestrian in CenterPoint
- class_id: 2=Car, 1=Pedestrian in AB3DMOT
- x1,y1,x2,y2 (2D bbox) are not available from 3D-only CenterPoint,
  so we fill with -1 placeholders (AB3DMOT uses 3D only for KITTI anyway)
- score2 is a second score field, filled with same score
- AB3DMOT reads one .txt file per sequence containing ALL frames
- CenterPoint has one .txt file per frame

Usage:
  python convert_centerpoint_to_ab3dmot.py \
      --det_root /path/to/detections_3d \
      --out_root /path/to/AB3DMOT/data/KITTI/detection \
      --det_name centerpoint_yolo12 \
      --sequences 0001 0006 0008 0010 0012 0013 0014 0015 0016 0018 0019
"""

import os
import argparse
import glob

# AB3DMOT val sequences for KITTI
AB3DMOT_VAL_SEQS = [
    '0001', '0006', '0008', '0010', '0012',
    '0013', '0014', '0015', '0016', '0018', '0019'
]

# Class ID mapping: CenterPoint -> AB3DMOT
# CenterPoint: 0=Car, 1=Pedestrian
# AB3DMOT:     2=Car, 1=Pedestrian
CENTERPOINT_TO_AB3DMOT_CLASS = {0: 2, 1: 1}
CLASS_ID_TO_NAME = {2: 'Car', 1: 'Pedestrian'}


def convert_sequence(det_root, seq, det_name, out_root):
    """Convert all frames of a sequence from CenterPoint to AB3DMOT format."""

    seq_det_dir = os.path.join(det_root, seq)
    if not os.path.isdir(seq_det_dir):
        print(f"[WARN] Detection folder not found for sequence {seq}: {seq_det_dir}")
        return

    # Get all frame detection files sorted
    frame_files = sorted(glob.glob(os.path.join(seq_det_dir, '*.txt')))
    if not frame_files:
        print(f"[WARN] No detection files found in {seq_det_dir}")
        return

    # Prepare output files — one per class + one combined
    out_lines = {'Car': [], 'Pedestrian': [], 'all': []}

    for frame_file in frame_files:
        # Extract frame number from filename e.g. 000000.txt -> 0
        frame_num = int(os.path.splitext(os.path.basename(frame_file))[0])

        with open(frame_file, 'r') as f:
            lines = f.readlines()

        for line in lines:
            line = line.strip()
            if not line:
                continue

            parts = line.split()
            if len(parts) < 9:
                continue

            # Parse CenterPoint format
            cls_id_cp = int(parts[0])       # 0=Car, 1=Ped
            x = float(parts[1])             # 3D center x
            y = float(parts[2])             # 3D center y
            z = float(parts[3])             # 3D center z
            yaw = float(parts[4])           # rotation around y-axis
            l = float(parts[5])             # length
            w = float(parts[6])             # width
            h = float(parts[7])             # height
            score = float(parts[8])         # detection confidence

            # Map class ID
            if cls_id_cp not in CENTERPOINT_TO_AB3DMOT_CLASS:
                continue
            cls_id_ab3 = CENTERPOINT_TO_AB3DMOT_CLASS[cls_id_cp]
            cls_name = CLASS_ID_TO_NAME[cls_id_ab3]

            # AB3DMOT format:
            # frame, cls_id, x1, y1, x2, y2, score, h, w, l, x, y, z, yaw, score2
            # 2D bbox not available from 3D detector — use -1 placeholders
            x1, y1, x2, y2 = -1.0, -1.0, -1.0, -1.0

            out_line = (
                f"{frame_num},{cls_id_ab3},"
                f"{x1:.4f},{y1:.4f},{x2:.4f},{y2:.4f},"
                f"{score:.4f},"
                f"{h:.4f},{w:.4f},{l:.4f},"
                f"{x:.4f},{y:.4f},{z:.4f},"
                f"{yaw:.4f},{score:.4f}"
            )

            out_lines[cls_name].append(out_line)
            out_lines['all'].append(out_line)

    # Write output files
    for cls_name, lines in out_lines.items():
        if cls_name == 'all':
            out_dir = os.path.join(out_root, f'{det_name}_all_val')
        else:
            out_dir = os.path.join(out_root, f'{det_name}_{cls_name}_val')

        os.makedirs(out_dir, exist_ok=True)
        out_file = os.path.join(out_dir, f'{seq}.txt')

        with open(out_file, 'w') as f:
            f.write('\n'.join(lines))
            if lines:
                f.write('\n')

        print(f"[OK] Written {len(lines)} detections -> {out_file}")


def main():
    parser = argparse.ArgumentParser(
        description='Convert CenterPoint detections to AB3DMOT KITTI format'
    )
    parser.add_argument(
        '--det_root',
        type=str,
        required=True,
        help='Path to CenterPoint detections_3d folder (contains sequence subfolders)'
    )
    parser.add_argument(
        '--out_root',
        type=str,
        required=True,
        help='Path to AB3DMOT data/KITTI/detection folder'
    )
    parser.add_argument(
        '--det_name',
        type=str,
        default='centerpoint_yolo12',
        help='Name for the detection method (used in output folder names)'
    )
    parser.add_argument(
        '--sequences',
        nargs='+',
        default=AB3DMOT_VAL_SEQS,
        help='Sequences to convert (default: AB3DMOT val split)'
    )
    args = parser.parse_args()

    print(f"Converting CenterPoint detections to AB3DMOT format")
    print(f"Source: {args.det_root}")
    print(f"Output: {args.out_root}")
    print(f"Det name: {args.det_name}")
    print(f"Sequences: {args.sequences}")
    print()

    for seq in args.sequences:
        print(f"--- Processing sequence {seq} ---")
        convert_sequence(args.det_root, seq, args.det_name, args.out_root)

    print()
    print("Conversion complete.")
    print(f"Output folders created in: {args.out_root}")
    print(f"  {args.det_name}_Car_val/")
    print(f"  {args.det_name}_Pedestrian_val/")
    print(f"  {args.det_name}_all_val/")
    print()
    print("Next step: run AB3DMOT with --det_name", args.det_name)


if __name__ == '__main__':
    main()