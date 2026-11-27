# MOUNT_PATH = "/home/umusa/JMODT/data/tracking"  # in case you are mounting data storage externally
# SPLIT = 'training'

# KITTI_WORK_DIR = MOUNT_PATH + "eagermot_workspace"
# KITTI_DATA_DIR = MOUNT_PATH #+ "/storage/slurm/osep/datasets/kitti"

# MOUNT_PATH = "/home/umusa/JMODT/data/tracking"  # Base path (keep if used elsewhere)
# SPLIT = 'training'  # Dataset split (e.g., 'training', 'validation')

# # Define workspace and data directories
# KITTI_WORK_DIR = "/home/umusa/JMODT/EagerMOT/workspace"  # Where EagerMOT stores intermediate files
# KITTI_DATA_DIR = "/home/umusa/JMODT/EagerMOT/inputs"     # Where your detections (2D/3D) are stored

# # Directly specify detection paths (override default structure)
# DETECTIONS_2D_DIR = f"{KITTI_DATA_DIR}/yolo12_val"          # 2D detections (YOLO)
# DETECTIONS_3D_DIR = f"{KITTI_DATA_DIR}/centerpoint_yolo12"  # 3D detections (CenterPoint)

MOUNT_PATH = "/home/umusa/JMODT/data/tracking"  # Base path (keep if used elsewhere)
import os as _os
# KITTI uses 'training'; nuScenes uses 'val'. Override with SPLIT_NAME.
SPLIT = _os.getenv('SPLIT_NAME', 'training')

# Update these paths to match your actual structure
KITTI_WORK_DIR = "/home/umusa/JMODT/EagerMOT/workspace"
KITTI_DATA_DIR = "/home/umusa/JMODT/EagerMOT/inputs"

# Correct detection paths (modified to match your actual structure)
DETECTIONS_2D_DIR = f"{KITTI_DATA_DIR}/centerpoint_yolo12_yolo12_val/detections_2d"  # 2D detections
DETECTIONS_3D_DIR = f"{KITTI_DATA_DIR}/centerpoint_yolo12_yolo12_val/detections_3d"  # 3D detections




NUSCENES_WORK_DIR = "/home/umusa/JMODT/EagerMOT/workspace/nuscenes"
NUSCENES_DATA_DIR = "/home/umusa/Bi-LRFusion/Bi-LRFusion/data/nuscenes"
