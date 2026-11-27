"""
EagerMOT reproduction using AURA-MOT codebase.
Parameters: dist_2d_full association, no Mahalanobis, no ByteTrack
Detectors: CenterPoint 3D + YOLOv12 2D
Sequences: 0016-0020 (5-seq KITTI val split)
"""
import time
import sys
sys.path.insert(0, '/home/umusa/JMODT/EagerMOT')

import dataset_classes.kitti.mot_kitti as mot_kitti
from configs.local_variables import SPLIT
from configs.params import build_params_dict

KITTI_WORK_DIR = "/home/umusa/JMODT/EagerMOT/workspace/training/eagermot_repro_centerpoint_yolo12"

EAGERMOT_PARAMS = build_params_dict(
    max_ages=(3, 3),
    min_hits=(1, 2),
    det_scores=(0.0, 0.0),
    seg_scores=(0.0, 0.9),
    fusion_iou_threshold=(0.01, 0.01),
    first_matching_method="dist_2d_full",
    thresholds_per_class={1: -3.5, 2: -0.3},
    max_age_2d=(3, 3),
    leftover_matching_thres=0.3,
    compensate_ego=False,
)
EAGERMOT_PARAMS["det_source"] = "centerpoint_yolo12"
EAGERMOT_PARAMS["seg_source"] = "yolo12_val"

TARGET_SEQUENCES = ["0016", "0017", "0018", "0019", "0020"]

print("=" * 60)
print("EagerMOT Reproduction: CenterPoint + YOLOv12")
print("Association: dist_2d_full | No Mahalanobis | No ByteTrack")
print(f"Sequences: {TARGET_SEQUENCES}")
print("=" * 60)

mot_dataset = mot_kitti.MOTDatasetKITTI(
    work_dir=KITTI_WORK_DIR,
    det_source="centerpoint_yolo12",
    seg_source="yolo12_val"
)

total_frames = 0
total_time = 0.0

for seq_name in TARGET_SEQUENCES:
    print(f"\nStarting sequence: {seq_name}")
    start = time.time()
    sequence = mot_dataset.get_sequence('training', seq_name)
    sequence.mot.set_track_manager_params(EAGERMOT_PARAMS)
    sequence.perform_tracking_for_eval(EAGERMOT_PARAMS)
    elapsed = time.time() - start
    n_frames = len(sequence.frame_names)
    total_frames += n_frames
    total_time += elapsed
    print(f"  {seq_name}: {n_frames} frames in {elapsed:.2f}s ({n_frames/elapsed:.1f} FPS)")

print(f"\n{'='*60}")
print(f"TOTAL: {total_frames} frames in {total_time:.2f}s")
print(f"Overall FPS: {total_frames/total_time:.1f}")
print("=" * 60)
