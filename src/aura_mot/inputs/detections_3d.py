from __future__ import annotations
import os
import ujson as json
from typing import Dict, List, Optional
from collections import defaultdict

import numpy as np

import inputs.utils_io_ab3dmot as ab3dmot_io
from inputs.bbox import Bbox2d, Bbox3d
import inputs.detections_2d as detections_2d
import inputs.utils as utils
import dataset_classes.nuscenes.classes as nu_classes
import dataset_classes.kitti.classes as kitti_classes
from configs.local_variables import KITTI_DATA_DIR, SPLIT, MOUNT_PATH

CLASS_STR_TO_SEG_CLASS = {'Car': 0, 'Pedestrian': 1}


# Adapted from AB3DMOT https://github.com/xinshuoweng/AB3DMOT
def _load_detections_ab3dmot(target_seq_name):
    detections_per_frame = []
    for seq_file_list in utils.det_pointrcnn_files_lists_all():
        target_seq_file = [seq_file for seq_file in seq_file_list if ab3dmot_io.fileparts(seq_file)[
            1] == target_seq_name]
        assert len(target_seq_file) == 1
        seq_dets = np.loadtxt(target_seq_file[0], delimiter=',')  # load detections
        for frame_int in range(int(seq_dets[:, 0].min()), int(seq_dets[:, 0].max()) + 1):
            utils.pad_lists_if_necessary(frame_int, [detections_per_frame])
            frame_det = seq_dets[seq_dets[:, 0] == frame_int]
            if len(frame_det) == 0:
                continue

            detections_per_frame[frame_int].extend(parse_pointrcnn_dets_for_frame(frame_det))
    return detections_per_frame


def _load_detections_pointgnn(target_seq_dirs):
    detections_per_frame = []
    for class_dir in target_seq_dirs:
        for file_name in sorted(os.listdir(class_dir)):
            frame_int = int(file_name.split('.')[0])
            utils.pad_lists_if_necessary(frame_int, [detections_per_frame])

            with open(os.path.join(class_dir, file_name)) as f:
                lines = [line.strip() for line in f.readlines()]
            if lines:
                detections_per_frame[frame_int].extend(
                    [parse_pointgnn_det(line.split(' ')) for line in lines if line])
    return detections_per_frame


def _load_detections_motsfison_rrc(target_seq_name, scores, boxes):
    motsfusion_rrc_detections_dir = utils.det_motsfusion_rrc_dir(target_seq_name)
    for file_name in sorted(os.listdir(motsfusion_rrc_detections_dir)):
        scores.append([])
        boxes.append([])
        with open(os.path.join(motsfusion_rrc_detections_dir, file_name)) as f:
            lines = f.readlines()
            for line in lines:
                line = line.split(' ')
                scores[-1].append(float(line[4]))
                boxes[-1].append((int(round(float(line[0]))), int(round(float(line[1]))),
                                  int(round(float(line[2]))), int(round(float(line[3])))))


def parse_pointrcnn_dets_for_frame(dets_for_frame):
    dets_coordinates = dets_for_frame[:, 7:14]
    reorder = [3, 4, 5, 6, 2, 1, 0]  # from [h, w, l, x, y, z, theta] to [x,y,z,theta,l,w,h]
    dets_coordinates = dets_coordinates[:, reorder]

    alpha_orientation = dets_for_frame[:, -1].reshape((-1, 1))
    other_array = dets_for_frame[:, 1:7]  # det type, x1, y1, x2, y2, score
    additional_info = np.concatenate((alpha_orientation, other_array), axis=1)
    return [Bbox3d.from_pointrcnn(det_coordinates, info=info, det_to_track_seg_class=detections_2d.DET_TO_TRACK_SEG_CLASS)
            for det_coordinates, info in zip(dets_coordinates[:], additional_info[:])]


def parse_pointgnn_det(det_values):
    confidence = float(det_values[15])
    seg_class_id = CLASS_STR_TO_SEG_CLASS[det_values[0]]
    bbox_2d_coordinates = (int(round(float(det_values[4]))), int(round(float(det_values[5]))),
                           int(round(float(det_values[6]))), int(round(float(det_values[7]))))
    bbox_3d_coordinates = np.array(det_values[8:15], dtype=np.float)
    reorder = [3, 4, 5, 6, 2, 1, 0]  # from [h, w, l, x, y, z, theta] to [x,y,z,theta,l,w,h]
    bbox_3d_coordinates = bbox_3d_coordinates[reorder]
    info = np.array([-1, -1, *bbox_2d_coordinates, confidence], dtype=np.float)

    return Bbox3d.from_pointgnn(bbox_3d_coordinates, confidence=confidence, seg_class_id=seg_class_id,
                                bbox_2d_in_cam={"image_02": bbox_2d_coordinates}, info=info)


def confidence_distribution_for_detections(detections_per_frame):
    return [[detection.confidence for detections_list in detections_per_frame
             for detection in detections_list
             if detection.seg_class_id == target_class]
            for target_class in [detections_2d.CAR_CLASS, detections_2d.PED_CLASS]]


def load_detections_centerpoint() -> Dict[str, List[Bbox3d]]:
    filepath = os.path.join(utils.DETECTIONS_CENTER_POINT_NUSCENES, "detections.json")
    print(f"Parsing {filepath}")
    with open(filepath, 'r') as f:
        full_results_json = json.load(f)

    all_detections = full_results_json["results"]
    all_frames_to_bboxes: Dict[str, List[Bbox3d]] = {}
    for frame_token, frame_dets in all_detections.items():
        assert frame_token not in all_frames_to_bboxes
        all_frames_to_bboxes[frame_token] = [Bbox3d.from_nu_det(det) for det in frame_dets
                                             if det["detection_name"] in nu_classes.ALL_NUSCENES_CLASS_NAMES]
    return all_frames_to_bboxes


def load_annotations_kitti(seq_name: str) -> Dict[str, List[Bbox3d]]:
    filepath = os.path.join(KITTI_DATA_DIR, SPLIT, "label_02", f"{seq_name}.txt")
    print(f"Parsing {filepath}")
    with open(filepath) as f:
        content = f.readlines()

    all_frames_to_bboxes: Dict[str, List[Bbox3d]] = defaultdict(list)
    for line in content:
        entries = line.split(" ")
        class_str = entries[2]
        if class_str != "Car" and class_str != "Pedestrian":
            continue

        class_id = kitti_classes.id_from_name(class_str.lower())
        frame_int = int(entries[0])
        track_id = int(entries[1])
        occlusion = int(entries[4])
        bbox_2d_coords = (float(entries[6]), float(entries[7]), float(entries[8]), float(entries[9]))
        bbox_2d_in_cam: Dict[str, Optional[Bbox2d]] = {"image_02": Bbox2d(*bbox_2d_coords)}
        dims_hwl = (float(entries[10]), float(entries[11]), float(entries[12]))
        dims_lwh = (dims_hwl[2], dims_hwl[1], dims_hwl[0])
        center_xyz = (float(entries[13]), float(entries[14]), float(entries[15]))
        rotation_around_y = float(entries[16])

        # 7 elements: (x y z rotation-around-y l w h)
        bbox_3d = Bbox3d(np.array([*center_xyz, rotation_around_y, *dims_lwh]),
                         track_id, confidence=1.0, obs_angle=occlusion, seg_class_id=class_id,
                         bbox_2d_in_cam=bbox_2d_in_cam)
        all_frames_to_bboxes[str(frame_int).zfill(6)].append(bbox_3d)

    return all_frames_to_bboxes


# def load_detections_3dop(seq_name: str) -> Dict[str, List[Bbox3d]]:
#     filepath = os.path.join(utils.DETECTIONS_3DOP_PATH, seq_name)

#     all_frames_to_bboxes: Dict[str, List[Bbox3d]] = defaultdict(list)
#     for file_name in sorted(os.listdir(filepath)):
#         frame_str = int(file_name.split('.')[0])

#         lines = []
#         with open(os.path.join(filepath, file_name)) as f:
#             lines = [line.strip() for line in f.readlines()]

#         for line in lines:
#             entries = line.split(" ")
#             class_str = entries[0]
#             if class_str == "car":
#                 class_id = 1
#             elif class_str == "pedestrian":
#                 class_id = 2
#             else:
#                 continue

#             bbox_2d_coords = (float(entries[4]), float(entries[5]), float(entries[6]), float(entries[7]))
#             bbox_2d_in_cam = {"image_02": Bbox2d(*bbox_2d_coords)}
#             dims_hwl = (float(entries[8]), float(entries[9]), float(entries[10]))
#             dims_lwh = (dims_hwl[2], dims_hwl[1], dims_hwl[0])
#             center_xyz = (float(entries[11]), float(entries[12]), float(entries[13]))
#             rotation_around_y = float(entries[14])
#             confidence = float(entries[15])

#             # 7 elements: (x y z rotation-around-y l w h)
#             bbox_3d = Bbox3d(np.array([*center_xyz, rotation_around_y, *dims_lwh]),
#                              obs_angle=-1, confidence=confidence, seg_class_id=class_id,
#                              bbox_2d_in_cam=bbox_2d_in_cam)
#             all_frames_to_bboxes[str(frame_str).zfill(6)].append(bbox_3d)
#     return all_frames_to_bboxes

# def _load_detections_txt(det_folder_path: str) -> Dict[str, List[Bbox3d]]:
#     """
#     Load 3D detections from text files in KITTI format: one file per frame.
#     Each line should have 9 values: class_id x y z yaw l w h score
#     """
#     from inputs.bbox import Bbox3d
#     import glob

#     all_frames_to_bboxes: Dict[str, List[Bbox3d]] = {}

#     txt_files = sorted(glob.glob(os.path.join(det_folder_path, "*.txt")))
#     for txt_file in txt_files:
#         frame_str = os.path.basename(txt_file).replace(".txt", "").zfill(6)
#         all_frames_to_bboxes[frame_str] = []

#         with open(txt_file, 'r') as f:
#             lines = f.readlines()

#         for line in lines:
#             parts = line.strip().split()
#             if len(parts) != 9:
#                 continue  # skip invalid lines

#             #cls_id = int(parts[0])
#             raw_cls_id = int(parts[0])
#             # Map: 0 → 1 (Car), 1 → 2 (Pedestrian)
#             cls_id = 1 if raw_cls_id == 0 else 2

#             x, y, z = map(float, parts[1:4])
#             yaw = float(parts[4])
#             l, w, h = map(float, parts[5:8])
#             score = float(parts[8])

#             bbox_3d = Bbox3d(np.array([x, y, z, yaw, l, w, h]),
#                              confidence=score,
#                              seg_class_id=cls_id)

#             all_frames_to_bboxes[frame_str].append(bbox_3d)
#         #print(f"[DEBUG][3D] Frame {frame_str}: {len(all_frames_to_bboxes[frame_str])} 3D detections loaded")
#         for frame_id, dets in all_frames_to_bboxes.items():
#             assert all(isinstance(det, Bbox3d) for det in dets), f"Frame {frame_id} contains non-Bbox3d objects"


#     return all_frames_to_bboxes


##Newly added section

# def _load_detections_txt(det_folder_path: str) -> Dict[str, List[Bbox3d]]:
#     """
#     Load 3D detections from text files in KITTI format: one file per frame.
#     Each line should have 8 values: x y z dx dy dz yaw score
#     """
#     from inputs.bbox import Bbox3d
#     import glob

#     all_frames_to_bboxes: Dict[str, List[Bbox3d]] = {}

#     txt_files = sorted(glob.glob(os.path.join(det_folder_path, "*.txt")))
#     for txt_file in txt_files:
#         frame_str = os.path.basename(txt_file).replace(".txt", "").zfill(6)
#         all_frames_to_bboxes[frame_str] = []

#         with open(txt_file, 'r') as f:
#             lines = f.readlines()

#         for line in lines:
#             parts = list(map(float, line.strip().split()))
#             if len(parts) != 8:
#                 continue  # skip invalid lines

#             x, y, z, dx, dy, dz, yaw, score = parts
#             bbox_3d = Bbox3d(np.array([x, y, z, yaw, dx, dy, dz]), confidence=score, seg_class_id=1)
#             all_frames_to_bboxes[frame_str].append(bbox_3d)

#     return all_frames_to_bboxes


# def _load_detections_txt(det_folder_path: str) -> Dict[str, List[Bbox3d]]:
#     """
#     Load 3D detections from text files in KITTI format: one file per frame.
#     Each line should have 9 values: class_id x y z yaw l w h score
#     """
#     from inputs.bbox import Bbox3d
#     import glob

#     all_frames_to_bboxes: Dict[str, List[Bbox3d]] = {}

#     txt_files = sorted(glob.glob(os.path.join(det_folder_path, "*.txt")))
#     for txt_file in txt_files:
#         frame_str = os.path.basename(txt_file).replace(".txt", "").zfill(6)
#         all_frames_to_bboxes[frame_str] = []

#         with open(txt_file, 'r') as f:
#             lines = f.readlines()

#         for line in lines:
#             parts = line.strip().split()
#             if len(parts) != 9:
#                 print(f"[WARNING] Skipping line with invalid format: {line}")
#                 continue  # skip invalid lines

#             try:
#                 raw_cls_id = int(parts[0])
#                 # Map: 0 → 1 (Car), 1 → 2 (Pedestrian)
#                 cls_id = 1 if raw_cls_id == 0 else 2

#                 x, y, z = map(float, parts[1:4])
#                 yaw = float(parts[4])
#                 l, w, h = map(float, parts[5:8])
#                 score = float(parts[8])

#                 bbox_array = np.array([x, y, z, yaw, l, w, h], dtype=np.float32)
#                 bbox_3d = Bbox3d(
#                     bbox_array,
#                     confidence=float(score),
#                     seg_class_id=int(cls_id)
#                 )

#                 all_frames_to_bboxes[frame_str].append(bbox_3d)
#             except Exception as e:
#                 print(f"[ERROR] Failed to parse line: {line}")
#                 print(f"[DETAILS] {e}")
#                 continue

#         print(f"[DEBUG][3D] Frame {frame_str}: {len(all_frames_to_bboxes[frame_str])} 3D detections loaded")

#     # Sanity check to ensure everything is a Bbox3d
#     for frame_id, dets in all_frames_to_bboxes.items():
#         assert all(isinstance(det, Bbox3d) for det in dets), f"[ERROR] Frame {frame_id} contains non-Bbox3d objects"

#     return all_frames_to_bboxes



# def _load_detections_txt(det_folder_path: str) -> Dict[str, List[Bbox3d]]:
#     """
#     Load 3D detections from text files in KITTI format: one file per frame.
#     Each line should have 9 values: class_id x y z yaw l w h score
#     Now converts from camera coordinates (X,Y,Z) to LiDAR coordinates (Z,-X,-Y)
#     """
#     from inputs.bbox import Bbox3d
#     import glob
#     import numpy as np

#     MAX_VALID_Z = 50.0  # Maximum valid Z distance in meters
#     all_frames_to_bboxes: Dict[str, List[Bbox3d]] = {}

#     txt_files = sorted(glob.glob(os.path.join(det_folder_path, "*.txt")))
#     for txt_file in txt_files:
#         frame_str = os.path.basename(txt_file).replace(".txt", "").zfill(6)
#         all_frames_to_bboxes[frame_str] = []

#         with open(txt_file, 'r') as f:
#             lines = f.readlines()

#         for line in lines:
#             parts = line.strip().split()
#             if len(parts) != 9:
#                 print(f"[WARNING] Skipping line with invalid format: {line}")
#                 continue

#             try:
#                 raw_cls_id = int(parts[0])
#                 # Map: 0 → 1 (Car), 1 → 2 (Pedestrian)
#                 cls_id = 1 if raw_cls_id == 0 else 2

#                 # Convert camera to LiDAR coordinates (X,Y,Z) → (Z,-X,-Y)
#                 x_cam, y_cam, z_cam = map(float, parts[1:4])
#                 x_lidar = z_cam
#                 y_lidar = -x_cam
#                 z_lidar = -y_cam

#                 # Clip invalid Z-values
#                 if z_lidar > MAX_VALID_Z:
#                     print(f"[WARNING] Clipped Z-value {z_lidar} to {MAX_VALID_Z} in frame {frame_str}")
#                     z_lidar = MAX_VALID_Z

#                 yaw = float(parts[4])
#                 l, w, h = map(float, parts[5:8])
#                 score = float(parts[8])
                
#                 # ADD THESE DEBUG LINES:
#                 # print(f"\nRaw detection in frame {frame_str}:")
#                 # print(f"Class: {cls_id}, Coords: ({x:.2f}, {y:.2f}, {z:.2f})")
#                 # print(f"Dimensions: L:{l:.2f} W:{w:.2f} H:{h:.2f}, Score: {score:.2f}")
                
                
#                 ### BEGIN PATCH (inputs/detections_3d.py / _load_detections_txt)

#                 # ------- cleaner & correct debug print-----
#                 print(f"\nRaw detection in frame {frame_str}:")
#                 print(f"Class: {cls_id}, "
#                     f"LiDAR-coords: ({x_lidar:.2f}, {y_lidar:.2f}, {z_lidar:.2f}), "
#                     f"yaw: {yaw:.2f}, "
#                     f"L:{l:.2f} W:{w:.2f} H:{h:.2f}, "
#                     f"score: {score:.2f}")

#                     ### END PATCH


#                 # if any(np.isnan([x, y, z, yaw, l, w, h])):
#                 #     print(f"WARNING: Invalid (NaN) values in detection: {line.strip()}")
#                 #     continue
                
#                 if any(np.isnan([x_lidar, y_lidar, z_lidar, yaw, l, w, h])):
#                     print(f"[WARNING] Invalid (NaN) values in detection: {line.strip()}")
#                     continue
                
#                 #END OF NEWLY ADDED LINES

#                 # Create bbox with transformed coordinates
#                 bbox_array = np.array([x_lidar, y_lidar, z_lidar, yaw, l, w, h], dtype=np.float32)
#                 bbox_3d = Bbox3d(
#                     bbox_array,
#                     confidence=score,
#                     seg_class_id=cls_id
#                 )

#                 all_frames_to_bboxes[frame_str].append(bbox_3d)

#             except Exception as e:
#                 print(f"[ERROR] Failed to parse line: {line}")
#                 print(f"[DETAILS] {e}")
#                 continue

#         print(f"[DEBUG][3D] Frame {frame_str}: {len(all_frames_to_bboxes[frame_str])} 3D detections loaded")
#         if all_frames_to_bboxes[frame_str]:
#             sample = all_frames_to_bboxes[frame_str][0]
#             print(f"Sample detection: Camera=({x_cam:.1f},{y_cam:.1f},{z_cam:.1f}) -> "
#                   f"LiDAR=({sample.kf_coordinates[0]:.1f},{sample.kf_coordinates[1]:.1f},{sample.kf_coordinates[2]:.1f})")

#     # Sanity check
#     for frame_id, dets in all_frames_to_bboxes.items():
#         assert all(isinstance(det, Bbox3d) for det in dets), f"[ERROR] Frame {frame_id} contains non-Bbox3d objects"

#     return all_frames_to_bboxes


# def _load_detections_txt(det_folder_path: str) -> Dict[str, List[Bbox3d]]:
#     """
#     Load 3-D detections saved in the (x y z yaw l w h score) KITTI camera-frame format.
#     Each TXT line:  class_id  x  y  z  yaw  l  w  h  score
#                     (0 → Car, 1 → Pedestrian)
#     Returned coords stay in the **rectified camera frame** – no LiDAR conversion!
#     """
#     import glob
#     from inputs.bbox import Bbox3d

#     all_frames_to_bboxes: Dict[str, List[Bbox3d]] = {}

#     for txt_file in sorted(glob.glob(os.path.join(det_folder_path, "*.txt"))):
#         frame_str = os.path.basename(txt_file).replace(".txt", "").zfill(6)
#         all_frames_to_bboxes[frame_str] = []

#         with open(txt_file, "r") as f:
#             for line in f:
#                 parts = line.strip().split()
#                 if len(parts) != 9:
#                     # bad line – skip it
#                     continue

#                 raw_cls_id = int(parts[0])
#                 cls_id = 1 if raw_cls_id == 0 else 2          # 0→Car, 1→Pedestrian

#                 try:
#                     x, y, z = map(float, parts[1:4])           # camera coords
#                     yaw = float(parts[4])
#                     l, w, h = map(float, parts[5:8])
#                     score = float(parts[8])
#                 except ValueError:
#                     # non-numeric – skip it
#                     continue

#                 if np.isnan([x, y, z, yaw, l, w, h]).any():
#                     # invalid numeric values – skip it
#                     continue

#                 bbox_cam = np.array([x, y, z, yaw, l, w, h], dtype=np.float32)
#                 all_frames_to_bboxes[frame_str].append(
#                     Bbox3d(bbox_cam, confidence=score, seg_class_id=cls_id)
#                 )

#     return all_frames_to_bboxes


# ────────────────────────────────────────────────────────────────────────────────
#  REPLACE the entire current _load_detections_txt implementation with this one
# ────────────────────────────────────────────────────────────────────────────────
# def _load_detections_txt(det_folder_path: str) -> Dict[str, List[Bbox3d]]:
#     """
#     Load 3-D detections from text files in KITTI format (one file per frame).
#     Each line:  class_id  x  y  z  yaw  l  w  h  score      ← camera coordinates
#     It converts (X_cam, Y_cam, Z_cam) → LiDAR (Z, -X, -Y).
#     """
#     from inputs.bbox import Bbox3d
#     from dataset_classes.kitti.classes import id_from_name   # add near the other imports
#     import glob
#     import numpy as np

#     # …
#     raw_cls = int(parts[0])
#     # Map 0→'car', 1→'pedestrian' using the shared helper
#     cls_id  = id_from_name('car') if raw_cls == 0 else id_from_name('pedestrian')
#     MAX_VALID_Z = 50.0          # clip extremely distant objects
#     all_frames: Dict[str, List[Bbox3d]] = {}

#     for txt in sorted(glob.glob(os.path.join(det_folder_path, "*.txt"))):
#         frame_id = os.path.basename(txt).replace(".txt", "").zfill(6)
#         all_frames[frame_id] = []

#         with open(txt) as f:
#             for line in f:
#                 parts = line.strip().split()
#                 if len(parts) != 9:         # skip malformed rows
#                     continue

#                 raw_cls = int(parts[0])
#                 cls_id  = 1 if raw_cls == 0 else 2   # 0→Car, 1→Pedestrian

#                 # camera → LiDAR coordinate conversion
#                 x_cam, y_cam, z_cam = map(float, parts[1:4])
#                 x_lid, y_lid, z_lid =  z_cam, -x_cam, -y_cam
#                 z_lid = min(z_lid, MAX_VALID_Z)

#                 yaw              = float(parts[4])
#                 l, w, h          = map(float, parts[5:8])
#                 score            = float(parts[8])

#                 # guard against corrupt/NaN numbers
#                 if np.isnan([x_lid, y_lid, z_lid, yaw, l, w, h]).any():
#                     continue

#                 arr = np.array([x_lid, y_lid, z_lid, yaw, l, w, h],
#                                dtype=np.float32)
#                 all_frames[frame_id].append(
#                     Bbox3d(arr, confidence=score, seg_class_id=cls_id)
#                 )

#     return all_frames



def _load_detections_txt(det_folder_path: str) -> Dict[str, List[Bbox3d]]:
    """
    Load 3-D detections from text files in KITTI format (one file per frame).

    Expected line format
        class_id  x  y  z  yaw  l  w  h  score      # camera coordinates

    It converts (X_cam, Y_cam, Z_cam) → LiDAR (Z, -X, -Y) **and**
    assigns seg_class_id via `dataset_classes.kitti.classes.id_from_name`
    so the IDs are guaranteed to match the 2-D branch of the tracker.
    """
    import glob, os
    import numpy as np
    from inputs.bbox import Bbox3d
    from dataset_classes.kitti.classes import id_from_name   # unified ID helper

    MAX_VALID_Z = 50.0                      # clip very distant objects
    all_frames: Dict[str, List[Bbox3d]] = {}

    for txt_path in sorted(glob.glob(os.path.join(det_folder_path, "*.txt"))):
        frame_id = os.path.basename(txt_path).replace(".txt", "").zfill(6)
        all_frames[frame_id] = []

        with open(txt_path) as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) != 9:             # malformed row → skip
                    continue

                raw_cls = int(parts[0])
                # Map raw IDs from your txt files to tracker-wide IDs
                if raw_cls == 0:                # 0 → Car
                    cls_id = id_from_name("car")        # returns 0
                elif raw_cls == 1:              # 1 → Pedestrian
                    cls_id = id_from_name("pedestrian") # returns 1
                else:
                    continue                    # any other class → ignore

                # camera → LiDAR  (X,Y,Z) → (Z, -X, -Y)
                x_cam, y_cam, z_cam = map(float, parts[1:4])
                x_lid, y_lid, z_lid =  z_cam, -x_cam, -y_cam
                z_lid = min(z_lid, MAX_VALID_Z)

                yaw         = float(parts[4])
                l, w, h     = map(float, parts[5:8])
                score       = float(parts[8])

                if np.isnan([x_lid, y_lid, z_lid, yaw, l, w, h]).any():
                    continue                    # guard against corrupt numbers

                coords = np.array(
                    [x_lid, y_lid, z_lid, yaw, l, w, h], dtype=np.float32
                )
                all_frames[frame_id].append(
                    Bbox3d(coords, confidence=score, seg_class_id=cls_id)
                )

    return all_frames

