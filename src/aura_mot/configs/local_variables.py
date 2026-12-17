"""Portable dataset and workspace paths for AURA-MOT.

Set the environment variables below for a local dataset layout. Defaults point
inside the repository and are intended for the accompanying release bundle.
"""
from pathlib import Path
import os

PROJECT_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_DATA_ROOT = PROJECT_ROOT / "data"

SPLIT = os.getenv("SPLIT_NAME", "training")
MOUNT_PATH = os.getenv("AURA_MOT_MOUNT_PATH", str(_DEFAULT_DATA_ROOT))

KITTI_DATA_DIR = os.getenv("AURA_MOT_KITTI_DATA_DIR", MOUNT_PATH)
KITTI_WORK_DIR = os.getenv("AURA_MOT_KITTI_WORK_DIR", str(PROJECT_ROOT / "workspace"))

# Detection roots may point either to conventional per-sequence directories or
# to the matching subset in detector_outputs from the release bundle.
DETECTIONS_2D_DIR = os.getenv(
    "AURA_MOT_KITTI_2D_DIR", str(PROJECT_ROOT / "detector_outputs" / "KITTI" / "targets_0016_0020" / "yolo" / "detections_2d")
)
DETECTIONS_3D_DIR = os.getenv(
    "AURA_MOT_KITTI_3D_DIR", str(PROJECT_ROOT / "detector_outputs" / "KITTI" / "targets_0016_0020" / "centerpoint" / "detections_3d")
)

NUSCENES_WORK_DIR = os.getenv(
    "AURA_MOT_NUSCENES_WORK_DIR", str(PROJECT_ROOT / "workspace" / "nuscenes")
)
NUSCENES_DATA_DIR = os.getenv(
    "AURA_MOT_NUSCENES_DATA_DIR", str(_DEFAULT_DATA_ROOT / "nuscenes")
)

NUSCENES_CASCADE_2D_DIR = os.getenv(
    "AURA_MOT_NUSCENES_CASCADE_2D_DIR",
    str(PROJECT_ROOT / "detector_outputs" / "nuScenes" / "cascade_2d"),
)
NUSCENES_CENTERPOINT_3D_DIR = os.getenv(
    "AURA_MOT_NUSCENES_CENTERPOINT_3D_DIR",
    str(PROJECT_ROOT / "detector_outputs" / "nuScenes" / "centerpoint_3d"),
)

EDGE_AURA_ROOT = os.getenv("AURA_MOT_EDGE_AURA_ROOT", "")
EDGE_AURA_CHECKPOINT = os.getenv("AURA_MOT_EDGE_AURA_CHECKPOINT", "")
