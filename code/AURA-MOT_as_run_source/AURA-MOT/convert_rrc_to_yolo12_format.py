#!/usr/bin/env python3
"""
Convert RRC 2D detections to AURA-MOT yolo12_val per-frame format.

RRC format (per sequence file, comma-separated):
  frame, x1, y1, x2, y2, score
  (separate files for Car and Pedestrian)

AURA-MOT yolo12_val format (per frame file, space-separated):
  class_id x1 y1 x2 y2 score
  (class_id: 0=Car, 1=Pedestrian)
  (one file per frame: {seq_name}/{frame_name}.txt)

Usage:
    python convert_rrc_to_yolo12_format.py

Output:
    /home/umusa/JMODT/EagerMOT/inputs/rrc_val/{seq_name}/{frame:06d}.txt
"""

import os
import glob
from collections import defaultdict

RRC_ROOT = "/home/umusa/JMODT/DeepFusionMOT/data/detections/2D/rrc/training"
OUTPUT_ROOT = "/home/umusa/JMODT/EagerMOT/inputs/rrc_val"

# Validation sequences
VAL_SEQS = ['0016', '0017', '0018', '0019', '0020']

# Class mapping: RRC has separate Car/Pedestrian files
# AURA-MOT class_id: 0=Car, 1=Pedestrian
CLASS_DIRS = {'Car': 0, 'Pedestrian': 1}


def convert_sequence(seq_name):
    """Convert RRC detections for one sequence to per-frame yolo12_val format."""

    # Collect all detections per frame
    frame_detections = defaultdict(list)

    for cls_name, cls_id in CLASS_DIRS.items():
        src_file = os.path.join(RRC_ROOT, cls_name, f'{seq_name}.txt')
        if not os.path.exists(src_file):
            print(f"[WARN] Not found: {src_file}")
            continue

        with open(src_file) as f:
            lines = f.readlines()

        for line in lines:
            line = line.strip()
            if not line:
                continue
            parts = line.split(',')
            if len(parts) < 6:
                continue

            frame_num = int(parts[0])
            x1 = float(parts[1])
            y1 = float(parts[2])
            x2 = float(parts[3])
            y2 = float(parts[4])
            score = float(parts[5])

            # AURA-MOT format: class_id x1 y1 x2 y2 score
            out_line = f"{cls_id} {x1:.4f} {y1:.4f} {x2:.4f} {y2:.4f} {score:.6f}"
            frame_detections[frame_num].append(out_line)

    # Write per-frame files
    out_seq_dir = os.path.join(OUTPUT_ROOT, seq_name)
    os.makedirs(out_seq_dir, exist_ok=True)

    if not frame_detections:
        print(f"[WARN] No detections for sequence {seq_name}")
        return 0

    total_dets = 0
    max_frame = max(frame_detections.keys())

    for frame_num in range(max_frame + 1):
        out_file = os.path.join(out_seq_dir, f'{frame_num:06d}.txt')
        dets = frame_detections.get(frame_num, [])
        with open(out_file, 'w') as f:
            if dets:
                f.write('\n'.join(dets) + '\n')
        total_dets += len(dets)

    print(f"[OK] Sequence {seq_name}: {max_frame+1} frames, {total_dets} total detections")
    return total_dets


def main():
    print("=" * 60)
    print("Converting RRC detections to AURA-MOT yolo12_val format")
    print(f"Source: {RRC_ROOT}")
    print(f"Output: {OUTPUT_ROOT}")
    print(f"Sequences: {VAL_SEQS}")
    print("=" * 60)

    total = 0
    for seq in VAL_SEQS:
        total += convert_sequence(seq)

    print()
    print(f"Conversion complete. Total detections written: {total}")
    print(f"Output directory: {OUTPUT_ROOT}")
    print()
    print("Next steps:")
    print("1. Add 'rrc_val' loader to inputs/loading.py")
    print("2. Run AURA-MOT with --method_2d rrc_val")


if __name__ == '__main__':
    main()