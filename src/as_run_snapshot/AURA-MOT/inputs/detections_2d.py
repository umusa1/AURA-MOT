from __future__ import annotations
import os
import ujson as json
from typing import Dict, List
from collections import defaultdict

import numpy as np

from configs.local_variables import MOUNT_PATH
import inputs.utils as utils
import inputs.detection_2d as detection_2d
# from inputs.bbox import Bbox2d
import inputs.bbox as inputs_bbox
from dataset_classes.nuscenes.classes import ALL_NUSCENES_CLASS_IDS

NO_LABEL = -1
CAR_CLASS = 0
PED_CLASS = 1

# MOTS does not support cyclists
DET_TO_TRACK_SEG_CLASS = {1: ('Pedestrian', PED_CLASS),
                          2: ('Car', CAR_CLASS), 3: ('Cyclist', -1)}
SEG_TO_TRACK_CLASS = {CAR_CLASS: 'Car', PED_CLASS: 'Pedestrian', 3: 'Cyclist'}


# credit to TrackR-CNN https://github.com/VisualComputingInstitute/TrackR-CNN
def _load_segmentations_trackrcnn(target_seq_name,
                                  classes, scores, masks, boxes, reids, classes_to_load=None, motsfusion=False):
    if motsfusion:
        with open(utils.det_motsfusion_trackrcnn_dir(target_seq_name)) as f:
            content = f.readlines()
    else:
        with open(utils.seg_trackrcnn_dir(target_seq_name)) as f:
            content = f.readlines()

    for line in content:
        entries = line.split(' ')
        frame = int(entries[0])
        utils.pad_lists_if_necessary(frame, (classes, scores, masks, boxes, reids))
        utils.parse_and_add_seg_for_frame(frame, entries, classes_to_load, parse_trackrcnn_seg,
                                          classes, scores, masks, boxes, reids)


def _load_segmentations_motsfusion(motsfusion_dir, target_seq_name,
                                   classes, scores, masks, boxes, reids, classes_to_load=None):
    with open(os.path.join(motsfusion_dir, 'segmentations.json'), 'r') as file:
        sequence_json = json.load(file)

    for frame, frame_masks in enumerate(sequence_json):
        utils.pad_lists_if_necessary(frame, (classes, scores, masks, boxes, reids))
        for seg in frame_masks:
            utils.parse_and_add_seg_for_frame(frame, seg, classes_to_load, parse_motsfusion_seg,
                                              classes, scores, masks, boxes, reids)


def parse_trackrcnn_seg(seg_values):
    """ Returns class, score, mask, bbox and reid parsed from input """
    mask = {'size': [int(seg_values[7]), int(seg_values[8])],
            'counts': seg_values[9].strip().encode(encoding='UTF-8')}
    box = (int(float(seg_values[1])), int(float(seg_values[2])),
           int(float(seg_values[3])), int(float(seg_values[4])))
    return (int(seg_values[6]), float(seg_values[5]), mask, box, [float(e) for e in seg_values[10:]])


def parse_motsfusion_seg(seg_json):
    """ 
    Returns class, score, mask, bbox and reid parsed from input 

    If throws error, need to run methods in adapt_input.py to adapt MOTSFusion segmentations - 
    to have a class field taken from the corresponding TrackRCNN files, see functions below:
    * add_detection_info_to_motsfusion_trackrcnn_segmentations()
    * add_detection_info_to_motsfusion_rrc_segmentations()
    """
    mask = {'size': seg_json['size'],
            'counts': seg_json['counts'].strip().encode(encoding='UTF-8')}
    return (int(seg_json['class']), float(seg_json['score']),
            mask, seg_json['box_det'], None)  # No ReID for MOTSFusion


def load_detections_2d_efficient_det(seq_name: str) -> Dict[str, Dict[str, List[detection_2d.Detection2D]]]:
    all_dets = utils.load_json_for_sequence(utils.DETECTIONS_EFFICIENT_DET_NUSCENES, seq_name)
    frames_cam_tokens_detections: Dict[str, Dict[str, List[detection_2d.Detection2D]]
                                       ] = defaultdict(lambda: defaultdict(list))

    # frame_token: cam_data_token: [ [image_id, ymin, xmin, ymax, xmax, score, class] ]
    for frame_token, cam_detections in all_dets.items():
        for cam_data_token, detections in cam_detections.items():
            for detection_data in detections:
                class_id = utils.coco_class_id_mapping.get(int(detection_data[6]), None)
                if class_id is None:
                    continue

                bbox = inputs_bbox.Bbox2d(detection_data[2], detection_data[1], detection_data[4], detection_data[3])
                score = float(detection_data[5])
                detection = detection_2d.Detection2D(bbox, "", score, class_id)
                frames_cam_tokens_detections[frame_token][cam_data_token].append(detection)
    return frames_cam_tokens_detections


def load_detections_2d_mmdetection_nuscenes(seq_name: str) -> Dict[str, Dict[str, List[detection_2d.Detection2D]]]:
    all_dets = utils.load_json_for_sequence(utils.DETECTIONS_MMDETECTION_CASCADE_NUIMAGES_NUSCENES, seq_name)
    frames_cam_tokens_detections: Dict[str, Dict[str, List[detection_2d.Detection2D]]
                                       ] = defaultdict(lambda: defaultdict(list))

    # frame_token: cam_data_token: class_label: [ [xmin, ymin, xmax, ymax, score] ]
    for frame_token, cam_detections in all_dets.items():
        for cam_data_token, class_detections in cam_detections.items():
            for class_label, detections_list in class_detections.items():
                for detection_data in detections_list:
                    class_id = utils.mmdetection_nuimages_class_mapping_nuscenes.get(class_label, None)
                    if class_id is None:  # non-tracking class
                        continue

                    bbox = inputs_bbox.Bbox2d(detection_data[0], detection_data[1], detection_data[2], detection_data[3])
                    score = float(detection_data[4])
                    detection = detection_2d.Detection2D(bbox, "", score, class_id)
                    frames_cam_tokens_detections[frame_token][cam_data_token].append(detection)
    return frames_cam_tokens_detections


def load_detections_2d_mmdetection_kitti(seq_name: str) -> Dict[str, Dict[str, List[detection_2d.Detection2D]]]:
    all_dets = utils.load_json_for_sequence(utils.DETECTIONS_MMDETECTION_CASCADE_NUIMAGES_KITTI, seq_name)
    cam = "image_02"
    frames_cam_detections: Dict[str, Dict[str, List[detection_2d.Detection2D]]
                                ] = defaultdict(lambda: defaultdict(list))

    # frame_token: cam_data_token: class_label: [ [xmin, ymin, xmax, ymax, score] ]
    for frame_token, class_detections in all_dets.items():
        for class_label, detections_list in class_detections.items():
            for detection_data in detections_list:
                class_id = utils.mmdetection_nuimages_class_mapping_kitti.get(class_label, None)
                if class_id is None:  # non-tracking class
                    continue

                bbox = inputs_bbox.Bbox2d(detection_data[0], detection_data[1], detection_data[2], detection_data[3])
                score = float(detection_data[4])
                detection = detection_2d.Detection2D(bbox, cam, score, class_id)
                frames_cam_detections[frame_token][cam].append(detection)
    return frames_cam_detections

# def load_detections_yolo12_val(folder_path: str):
#     from inputs.detection_2d import Detection2D
#     import glob

#     classes, scores, masks, boxes, reids = [], [], [], [], []

#     txt_files = sorted(glob.glob(os.path.join(folder_path, "*.txt")))
#     for file_path in txt_files:
#         frame_idx = int(os.path.basename(file_path).replace(".txt", ""))
#         classes.append([])
#         scores.append([])
#         masks.append([])
#         boxes.append([])
#         reids.append([])

#         with open(file_path, 'r') as f:
#             lines = f.readlines()

#         for line in lines:
#             parts = line.strip().split()
#             if len(parts) != 6:  # class_id, x1, y1, x2, y2, score
#                 continue
#             cls, x1, y1, x2, y2, conf = int(parts[0]), float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4]), float(parts[5])
#             classes[-1].append(cls)
#             scores[-1].append(conf)
#             masks[-1].append(None)
#             boxes[-1].append((x1, y1, x2, y2))
#             reids[-1].append(-1)

#     return utils.convert_nested_lists_to_numpy(classes, scores, masks, boxes, reids)


def load_detections_yolo12_val(folder_path: str):
    from inputs.detection_2d import Detection2D
    import glob

    classes, scores, masks, boxes, reids = [], [], [], [], []

    # Recursively search for all .txt files in subfolders (e.g., yolo12_val_format/0016/*.txt)
    txt_files = sorted(glob.glob(os.path.join(folder_path, "*/*.txt")))

    # Sort by full path, then extract sequence and frame from the filename
    for file_path in txt_files:
        frame_name = os.path.splitext(os.path.basename(file_path))[0]  # e.g., 000001
        sequence_name = os.path.basename(os.path.dirname(file_path))   # e.g., 0016

        frame_idx = int(sequence_name + frame_name)  # Unique frame index like 0016000001
        utils.pad_lists_if_necessary(frame_idx, (classes, scores, masks, boxes, reids))

        with open(file_path, 'r') as f:
            lines = f.readlines()

        for line in lines:
            parts = line.strip().split()
            if len(parts) != 6:  # class_id, x1, y1, x2, y2, score
                continue
            #cls, x1, y1, x2, y2, conf = int(parts[0]), float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4]), float(parts[5])
            raw_cls = int(parts[0])
            # Map: 0 → 1 (Car), 1 → 2 (Pedestrian)
            cls = 1 if raw_cls == 0 else 2
            classes[frame_idx].append(cls)
            scores[frame_idx].append(conf)
            masks[frame_idx].append(None)
            boxes[frame_idx].append((x1, y1, x2, y2))
            reids[frame_idx].append(-1)
        print(f"[DEBUG][2D] Frame {frame_idx}: {len(boxes[frame_idx])} 2D detections loaded")

    return utils.convert_nested_lists_to_numpy(classes, scores, masks, boxes, reids)
