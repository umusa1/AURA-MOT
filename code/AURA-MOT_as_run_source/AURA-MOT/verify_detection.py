import sys
import os
sys.path.append(os.getcwd())  # Add current directory to path

from EagerMOT.dataset_classes.kitti.mot_kitti_backup import MOTSequenceKITTI

def verify_detections(seq_name="0016"):
    """Test detection loading for a sequence"""
    print("\n" + "="*50)
    print(f"Verifying detections for sequence {seq_name}")
    print("="*50)
    
    # Create a sequence instance
    seq = MOTSequenceKITTI(
        det_source="centerpoint_yolo12",
        seg_source="yolo12_val",
        split_dir="/home/umusa/JMODT/data/trackingeagermot_workspace",  # Update this path
        split="training",
        name=seq_name,
        frame_names=[str(i).zfill(6) for i in range(200)]  # Adjust to actual frame count
    )
    
    # Test 3D detections
    print("\n[3D Detections]")
    dets_3d = seq.load_detections_3d()
    frame_ids = sorted(dets_3d.keys())[:3]  # First 3 frames with detections
    for frame_id in frame_ids:
        boxes = dets_3d[frame_id]
        print(f"\nFrame {frame_id}: {len(boxes)} boxes")
        if boxes:
            print(f"First box: {boxes[0]}")
            print(f"  Class: {boxes[0].seg_class_id}")
            print(f"  Confidence: {boxes[0].confidence}")
            print(f"  Center: {boxes[0].center}")
            print(f"  Dimensions: {boxes[0].dimensions}")

    # Test 2D detections
    print("\n[2D Detections]")
    dets_2d = seq.load_detections_2d()
    frame_ids = sorted(dets_2d.keys())[:3]  # First 3 frames with detections
    for frame_id in frame_ids:
        cams = dets_2d[frame_id]
        print(f"\nFrame {frame_id}:")
        for cam, detections in cams.items():
            print(f"  Camera {cam}: {len(detections)} detections")
            if detections:
                det = detections[0]
                print(f"  First detection: {det}")
                print(f"    Class: {det.seg_class_id}")
                print(f"    Confidence: {det.score}")
                print(f"    BBox: {det.bbox}")

if __name__ == "__main__":
    verify_detections()