from __future__ import annotations
import glob
import os
from collections import defaultdict
from typing import Optional, Dict, List, Set, Iterable, Sequence, IO, Tuple, Callable

import matplotlib.image as mpimg
import imageio
import numpy as np
import cv2

import dataset_classes.mot_dataset as mot_dataset
import dataset_classes.mot_sequence as mot_sequence
import dataset_classes.mot_frame as mot_frame
import utils.io as io
from configs.local_variables import KITTI_DATA_DIR
import inputs.loading as loading
import inputs.utils as utils
from inputs.detections_2d import CAR_CLASS, PED_CLASS
from inputs.bbox import Bbox2d, Bbox3d
from inputs.detection_2d import Detection2D
from objects.fused_instance import FusedInstance
import dataset_classes.kitti.reporting as reporting
from transform.kitti import TransformationKitti
from transform.transformation import to_homogeneous
from utils.utils_geometry import angles_from_rotation_matrix

from inputs.detections_2d import CAR_CLASS, PED_CLASS



# noinspection SpellCheckingInspection
class MOTFrameKITTI(mot_frame.MOTFrame):
    def __init__(self, sequence, name):
        super().__init__(sequence, name)
        self.image_path = os.path.join(sequence.image_path, f'{name}.png')
        self.pcd_path = os.path.join(sequence.pcd_path, f'{name}.bin')
        self._ego_transform: Optional[np.ndarray] = None
        self._angle_around_vertical: Optional[float] = None

    def get_image_original(self, cam: str = "image_02"):
        return self._read_image(cam, mpimg.imread)

    def get_image_original_uint8(self, cam: str = "image_02"):
        return self._read_image(cam, imageio.imread)

    def _read_image(self, cam: str, read_function: Callable):
        image = read_function(self.image_path % cam)
        # need to remember actual image size
        self.sequence.img_shape_per_cam[cam] = image.shape[:2]
        return image

    def load_raw_pcd(self):
        pcd = np.fromfile(self.pcd_path, dtype=np.float32)
        return pcd.reshape((-1, 4))[:, :3]

    @property
    def points_world(self):
        points = (self.ego_transform @ to_homogeneous(self.points_rect).T).T
        return points[:, :-1]

    @property
    def center_world_point(self) -> np.ndarray:
        return np.zeros((1, 3), dtype=float)  # 3D points are already centered

    ##########################################################
    # Ego motion

    @property
    def ego_transform(self):  # apply left-side to go from ego to world
        if self._ego_transform is None:
            self._ego_transform = self.sequence.ego_transform_for_frame(self.name)
        return self._ego_transform

    @property
    def angle_around_vertical(self):
        if self._angle_around_vertical is None:
            self._angle_around_vertical = angles_from_rotation_matrix(self.ego_transform[:3, :3])[1]
        return self._angle_around_vertical

    @property
    def images_for_vo(self):
        images = [mpimg.imread(self.image_path % 'image_02'), mpimg.imread(self.image_path % 'image_03')]
        images = [np.mean(x, -1) for x in images]
        return images

    def transform_instances_to_world_frame(self) -> Tuple[np.ndarray, float]:
        for fused_object in self.fused_instances:
            fused_object.transform(self.ego_transform, self.angle_around_vertical)
        return self.ego_transform, self.angle_around_vertical

    @property
    def bboxes_3d_ego(self) -> List[Bbox3d]:
        return self.bboxes_3d

    @property
    def bboxes_3d_world(self):
        bboxes = self.bboxes_3d.copy()
        for bbox in bboxes:
            bbox.transform(self.ego_transform, self.angle_around_vertical)
        return bboxes

    def bbox_3d_annotations(self, world: bool = False) -> List[Bbox3d]:  # List[Box]
        assert not world  # kitti only provides annotations in the ego frame
        return self.sequence.bbox_3d_annotations[self.name]

    def bbox_2d_annotation_projections(self) -> Dict[str, List[Detection2D]]:
        cam = "image_02"
        return {cam: [Detection2D(bbox_3d.bbox_2d_in_cam(cam), cam, bbox_3d.confidence,
                                  bbox_3d.seg_class_id) for bbox_3d in self.bbox_3d_annotations(False)]}


class MOTSequenceKITTI(mot_sequence.MOTSequence):
    def __init__(self, det_source: str, seg_source: str, split_dir: str, split: str,
                 name: str, frame_names: List[str]):
        super().__init__(det_source, seg_source, split_dir, name, frame_names)
        self.data_dir = os.path.join(KITTI_DATA_DIR, split)
        self.image_path = os.path.join(self.data_dir, "%s", self.name)
        self.pcd_path = os.path.join(self.data_dir, "velodyne", self.name)
        # ego_motion_folder = os.path.join(split_dir, "ego_motion")
        # io.makedirs_if_new(ego_motion_folder)
        # self.ego_motion_filepath = os.path.join(ego_motion_folder, self.name + ".npy")
        
        self.ego_motion_filepath = f"/home/umusa/JMODT/data/tracking/training/ego_motion/{self.name}.npy"


        self._transformation: Optional[TransformationKitti] = None
        self.mot.transformation = self.transformation

        self.transform_accumulated = None
        self.ego_motion_transforms = np.ones(shape=(len(self.frame_names), 4, 4), dtype=np.float)
        self.has_full_ego_motion_transforms_loaded = False

        fusion_name = 'det_%s_%s_seg_%s_%s_iou_%s_%s'
        self.instance_fusion_bbox_dir = os.path.join(
            self.work_split_input_dir, 'instance_fusion_bbox', fusion_name, self.name)

        self._bbox_3d_annotations: Dict[str, List[Bbox3d]] = {}

    @property
    def transformation(self) -> TransformationKitti:
        if self._transformation is None:
            self._transformation = TransformationKitti(self.data_dir, self.name)
        return self._transformation

    def get_frame(self, frame_name: str):
        frame = MOTFrameKITTI(self, frame_name)
        if not self.img_shape_per_cam:  # get the true cam image shape by loading a frame for the first time
            for cam in self.cameras:
                frame.get_image_original(cam)
            self.mot.img_shape_per_cam = self.img_shape_per_cam
        return frame

    # def load_detections_3d(self) -> Dict[str, List[Bbox3d]]:
    #     bboxes_3d_all = loading.load_detections_3d(self.det_source, self.name)
    #     return {str(frame_i).zfill(6): bboxes_3d
    #             for frame_i, bboxes_3d in enumerate(bboxes_3d_all)}
    
    # def load_detections_3d(self) -> Dict[str, List[Bbox3d]]:
    #     """Load 3D detections in CenterPoint format"""
    #     detections_path = os.path.join(self.work_split_input_dir, 'detections_3d', f'{self.name}.txt')
    #     print(f"Looking for 3D detections at: {detections_path}")
    #     frame_detections = defaultdict(list)
    
    #     if not os.path.exists(detections_path):
    #         print(f"3D detections not found at {detections_path}")
    #         return {}

    #     with open(detections_path, 'r') as f:
    #         for line_num, line in enumerate(f):
    #             line = line.strip()
    #             if not line:
    #                 continue

    #             parts = line.split()
    #             if len(parts) != 9:
    #                 print(f"Skipping malformed line {line_num}: {line}")
    #                 continue

    #             try:
    #                 # Add debug print for raw values
    #                 print(f"\nRaw detection (line {line_num}): {line}")
                    
    #                 # Parse CenterPoint format
    #                 cls_id = int(parts[0])
    #                 x, y, z = map(float, parts[1:4])
    #                 rotation_y = float(parts[4])
    #                 length, width, height = map(float, parts[5:8])
    #                 confidence = float(parts[8])

    #                 # Create 3D bounding box
    #                 bbox = Bbox3d(
    #                     np.array([x, y, z, rotation_y, length, width, height]),
    #                     confidence=confidence,
    #                     seg_class_id=cls_id
    #                 )
                
    #                 # Using line number as frame index (adjust if needed)
    #                 frame_name = str(line_num).zfill(6)
    #                 frame_detections[frame_name].append(bbox)

    #             except (ValueError, IndexError) as e:
    #                 print(f"Error parsing line {line_num}: {e}")
    #                 continue
    #     #Debugging Lines       
    #     # Print sample loaded data
    #     if frame_detections:
    #         sample_frame = next(iter(frame_detections))
    #         print(f"\nSample loaded frame {sample_frame}: {len(frame_detections[sample_frame])} detections")
    #         for i, det in enumerate(frame_detections[sample_frame][:3]):  # First 3 detections
    #             print(f"Det {i}: Class {det.seg_class_id}, "
    #                 f"Pos: {det.kf_coordinates[:3]}, "
    #                 f"Conf: {det.confidence:.2f}")   
                
    #             #End of Debugging Lines     

    #     return dict(frame_detections)
    
    
    
    def load_detections_3d(self) -> Dict[str, List[Bbox3d]]:
        """
        Loads 3D detections for this sequence, supporting two input layouts:

        A) Per-frame files:
            {work_split_input_dir}/detections_3d/{seq}/{frame}.txt
            Each line: class x y z yaw l w h score      (9 values)

        B) Single file with frame id on each line:
            {work_split_input_dir}/detections_3d/{seq}.txt
            Each line: frame_id class x y z yaw l w h score   (10 values)

        Coordinates are assumed to be in KITTI rect-camera frame:
        (x right, y down, z forward), yaw around +Y, and (l, w, h).
        """
        from collections import defaultdict
        #from dataset_classes.kitti.classes import id_from_name
        dets = defaultdict(list)

        dir_path  = os.path.join(self.work_split_input_dir, 'detections_3d', self.name)
        file_path = os.path.join(self.work_split_input_dir, 'detections_3d', f'{self.name}.txt')

        #def _cls_map(raw_cls: int) -> int:
            # Keep class IDs consistent with the rest of the pipeline
            # raw: 0=car, 1=pedestrian  → use shared helper
        #    return id_from_name('car') if raw_cls == 0 else id_from_name('pedestrian')
        
        def _cls_map(raw_cls: int) -> int:
            # raw: 0=car, 1=pedestrian  → tracker IDs: 0=car, 1=pedestrian
            return CAR_CLASS if raw_cls == 0 else PED_CLASS
        
        
        # Helper: convert (l, h, w) → (l, w, h) robustly
        def _lhw_to_lwh(raw_cls: int, s2: float, s3: float) -> tuple[float, float]:
            """
            For cars, width > height typically; for pedestrians, height > width.
            We reorder s2,s3 accordingly:
            cars       → (w=max, h=min)
            pedestrians→ (h=max, w=min)
            """
            if raw_cls == 0:  # car
                w, h = max(s2, s3), min(s2, s3)
            else:             # pedestrian
                h, w = max(s2, s3), min(s2, s3)
            return w, h

        # ---------- Case A: per-frame directory ----------
        if os.path.isdir(dir_path):
            for frame in self.frame_names:
                p = os.path.join(dir_path, f'{frame}.txt')
                if not os.path.isfile(p):
                    continue
                with open(p) as f:
                    for line in f:
                        parts = line.strip().split()
                        if len(parts) != 9:
                            continue
                        raw_cls = int(parts[0])
                        x, y, z = map(float, parts[1:4])
                        yaw     = float(parts[4])
                        #l, w, h = map(float, parts[5:8])
                        
                        # >>> CHANGE HERE: sizes come as (l, h, w)
                        l, s2, s3 = map(float, parts[5:8])
                        w, h = _lhw_to_lwh(raw_cls, s2, s3)
                        # <<<
                        
                        score   = float(parts[8])

                        bbox = Bbox3d(
                            np.array([x, y, z, yaw, l, w, h], dtype=np.float32),
                            confidence=score,
                            seg_class_id=_cls_map(raw_cls),
                        )
                        dets[frame].append(bbox)
            return dict(dets)

        # ---------- Case B: single file with frame id ----------
        if os.path.isfile(file_path):
            with open(file_path) as f:
                for ln, line in enumerate(f):
                    parts = line.strip().split()
                    if not parts:
                        continue
                    if len(parts) != 10:
                        print(f"[3D] Skipping malformed line {ln}: {line.strip()}")
                        continue

                    frame_id = parts[0]
                    raw_cls  = int(parts[1])
                    x, y, z  = map(float, parts[2:5])
                    yaw      = float(parts[5])
                    
                    
                    #l, w, h  = map(float, parts[6:9])
                    
                    # >>> CHANGE HERE: sizes come as (l, h, w)
                    l, s2, s3 = map(float, parts[6:9])
                    w, h = _lhw_to_lwh(raw_cls, s2, s3)
                    # <<<
                    
                    
                    score    = float(parts[9])

                    if frame_id not in self.frame_names:
                        # If your exporter writes ints like "42", normalize to 6-digit zero padded
                        frame_id = str(int(frame_id)).zfill(6)
                    if frame_id not in self.frame_names:
                        # Still not valid? Then this detection won't be used for this sequence.
                        continue

                    bbox = Bbox3d(
                        np.array([x, y, z, yaw, l, w, h], dtype=np.float32),
                        confidence=score,
                        seg_class_id=_cls_map(raw_cls),
                    )
                    dets[frame_id].append(bbox)
            return dict(dets)

        print(f"[3D] No detections found for sequence {self.name} in either {dir_path} or {file_path}")
        return {}
 
    
    
    

    # def load_detections_2d(self) -> Dict[str, Dict[str, List[Detection2D]]]:
    #     if self.seg_source == utils.MMDETECTION_CASCADE_NUIMAGES:
    #         return loading.load_detections_2d_kitti_new(self.seg_source, self.name)

    #     """ Load and construct 2D Detections for this sequence, sorted by score ascending """
    #     bboxes_all, scores_all, reids_all, classes_all, masks_all = loading.load_detections_2d_kitti(
    #         self.seg_source, self.name)

    #     return {str(frame_i).zfill(6): self.construct_detections_2d(bboxes, scores, classes, masks, reids)
    #             for frame_i, (bboxes, scores, classes, masks, reids)
    #             in enumerate(zip(bboxes_all, scores_all, classes_all, masks_all, reids_all))}
    
    
    # def load_detections_2d(self) -> Dict[str, Dict[str, List[Detection2D]]]:
    #     """Load 2D detections in YOLO format"""
    #     detections_path = os.path.join(self.work_split_input_dir, 'detections_2d', f'{self.name}.txt')
    #     frame_detections = defaultdict(lambda: defaultdict(list))
    
    #     if not os.path.exists(detections_path):
    #         print(f"2D detections not found at {detections_path}")
    #         return {}

    #     with open(detections_path, 'r') as f:
    #         for line_num, line in enumerate(f):
    #             line = line.strip()
    #             if not line:
    #                 continue

    #             parts = line.split()
    #             if len(parts) != 6:
    #                 print(f"Skipping malformed line {line_num}: {line}")
    #                 continue

    #             try:
    #                 # Parse YOLO format
    #                 cls_id = int(parts[0])
    #                 x1, y1, x2, y2 = map(float, parts[1:5])
    #                 confidence = float(parts[5])

    #                 # Create 2D detection
    #                 detection = Detection2D(
    #                     bbox=(x1, y1, x2, y2,),
    #                     #bbox=Bbox2d(x1, y1, x2, y2, confidence, cam="image_02"),
    #                     cam=self.camera_default,
    #                     score=confidence,
    #                     seg_class_id=cls_id
    #                 )
                
    #                 # Using line number as frame index (adjust if needed)
    #                 frame_name = str(line_num).zfill(6)
    #                 frame_detections[frame_name][self.camera_default].append(detection)

    #             except (ValueError, IndexError) as e:
    #                 print(f"Error parsing line {line_num}: {e}")
    #                 continue

    #     return dict(frame_detections)

    # def construct_detections_2d(self, bboxes, scores, classes,
    #                             masks, reids) -> Dict[str, List[Detection2D]]:
    #     dets = [Detection2D(Bbox2d(*box), self.cameras[0], score, seg_class_id, mask=mask, reid=reid) for
    #             box, score, seg_class_id, mask, reid
    #             in zip(bboxes, scores, classes, masks, reids)]
    #     dets.sort(key=lambda x: x.score)  # sort detections by ascending score
    #     return {self.cameras[0]: dets}
    
    
    # def load_detections_2d(self) -> Dict[str, Dict[str, List[Detection2D]]]:
    #     """Load 2D detections in YOLO format"""
    #     detections_path = os.path.join(self.work_split_input_dir, 'detections_2d', f'{self.name}.txt')
    #     frame_detections = defaultdict(lambda: defaultdict(list))

    #     if not os.path.exists(detections_path):
    #         print(f"2D detections not found at {detections_path}")
    #         return {}

    #     with open(detections_path, 'r') as f:
    #         for line_num, line in enumerate(f):
    #             line = line.strip()
    #             if not line:
    #                 continue

    #             parts = line.split()
    #             if len(parts) != 6:
    #                 print(f"Skipping malformed line {line_num}: {line}")
    #                 continue

    #             try:
    #                 # Parse YOLO format (class_id, x1, y1, x2, y2, confidence)
    #                 raw_cls = int(parts[0])
    #                 x1, y1, x2, y2 = map(float, parts[1:5])
    #                 confidence = float(parts[5])
                
    #                 # Convert YOLO class IDs to KITTI format
    #                 # YOLO: 0=car, 1=pedestrian
    #                 # KITTI: 1=car, 2=pedestrian
    #                 cls_id = raw_cls + 1
    #                 if cls_id not in self.classes_to_track:  # Skip unwanted classes
    #                     continue

    #                 # Create Bbox2d namedtuple
    #                 bbox_2d = Bbox2d(x1=x1, y1=y1, x2=x2, y2=y2)
                
    #                 # Create Detection2D with all required parameters
    #                 detection = Detection2D(
    #                     bbox=bbox_2d,
    #                     cam=self.camera_default,  # Using sequence's default camera
    #                     score=confidence,
    #                     seg_class_id=cls_id
    #                 )
            
    #                 # Using line number as frame index
    #                 frame_name = str(line_num).zfill(6)
    #                 frame_detections[frame_name][self.camera_default].append(detection)

    #             except (ValueError, IndexError) as e:
    #                 print(f"Error parsing line {line_num}: {e}")
    #                 continue

    #     return dict(frame_detections)
    
    
    
    def load_detections_2d(self) -> Dict[str, Dict[str, List[Detection2D]]]:
        """
        Loads 2D detections, supporting two input layouts:

        A) Per-frame files:
            {work_split_input_dir}/detections_2d/{seq}/{frame}.txt
            Each line: class x1 y1 x2 y2 score                   (6 values)

        B) Single file with frame id on each line:
            {work_split_input_dir}/detections_2d/{seq}.txt
            Each line: frame_id class x1 y1 x2 y2 score          (7 values)

            Class IDs: raw 0=car, 1=pedestrian → map to the shared IDs (1,2) used across the pipeline.
            """
        from collections import defaultdict
        #from dataset_classes.kitti.classes import id_from_name
        dets = defaultdict(lambda: defaultdict(list))

        dir_path  = os.path.join(self.work_split_input_dir, 'detections_2d', self.name)
        file_path = os.path.join(self.work_split_input_dir, 'detections_2d', f'{self.name}.txt')

        #def _cls_map(raw_cls: int) -> int:
        #    return id_from_name('car') if raw_cls == 0 else id_from_name('pedestrian')
        
        
        def _cls_map(raw_cls: int) -> int:
            return CAR_CLASS if raw_cls == 0 else PED_CLASS

        # ---------- Case A: per-frame directory ----------
        if os.path.isdir(dir_path):
            for frame in self.frame_names:
                p = os.path.join(dir_path, f'{frame}.txt')
                if not os.path.isfile(p):
                    continue
                with open(p) as f:
                    for line in f:
                        parts = line.strip().split()
                        if len(parts) != 6:
                            continue
                        raw_cls = int(parts[0])
                        x1, y1, x2, y2 = map(float, parts[1:5])
                        score          = float(parts[5])

                        cls_id = _cls_map(raw_cls)
                        if cls_id not in self.classes_to_track:
                            continue

                        bbox_2d = Bbox2d(x1=x1, y1=y1, x2=x2, y2=y2)
                        dets[frame][self.camera_default].append(
                            Detection2D(bbox=bbox_2d, cam=self.camera_default, score=score, seg_class_id=cls_id)
                    )
            return dict(dets)

        # ---------- Case B: single file with frame id ----------
        if os.path.isfile(file_path):
            with open(file_path) as f:
                for ln, line in enumerate(f):
                    parts = line.strip().split()
                    if not parts:
                        continue
                    if len(parts) != 7:
                        print(f"[2D] Skipping malformed line {ln}: {line.strip()}")
                        continue

                    frame_id = parts[0]
                    raw_cls  = int(parts[1])
                    x1, y1, x2, y2 = map(float, parts[2:6])
                    score    = float(parts[6])

                    if frame_id not in self.frame_names:
                        frame_id = str(int(frame_id)).zfill(6)
                    if frame_id not in self.frame_names:
                        continue

                    cls_id = _cls_map(raw_cls)
                    if cls_id not in self.classes_to_track:
                        continue

                    bbox_2d = Bbox2d(x1=x1, y1=y1, x2=x2, y2=y2)
                    dets[frame_id][self.camera_default].append(
                        Detection2D(bbox=bbox_2d, cam=self.camera_default, score=score, seg_class_id=cls_id)
                    )
            return dict(dets)

        print(f"[2D] No detections found for sequence {self.name} in either {dir_path} or {file_path}")
        return {}

    
    

    @property
    def bbox_3d_annotations(self) -> Dict[str, List[Bbox3d]]:
        if not self._bbox_3d_annotations:
            self._bbox_3d_annotations = loading.load_annotations_kitti(self.name)
        return self._bbox_3d_annotations

    ##########################################################
    # Ego motion

    def ego_transform_for_frame(self, frame_name: str) -> np.ndarray:
        """
        :param frame_name: for which frame to get the transformation, only works consecutively
        :return: full transform 4x4 from the current frame/3D pose, in the first frame's coordinate system
        """
        assert self.has_full_ego_motion_transforms_loaded
        frame_int = int(frame_name)
        return self.ego_motion_transforms[frame_int]

    def save_ego_motion_transforms_if_new(self) -> None:
        if not self.has_full_ego_motion_transforms_loaded:
            with open(self.ego_motion_filepath, 'wb') as np_file:
                np.save(np_file, self.ego_motion_transforms)

    def load_ego_motion_transforms(self) -> None:
        assert os.path.isfile(self.ego_motion_filepath), "Missing ego motion files"
        with open(self.ego_motion_filepath, 'rb') as np_file:
            self.ego_motion_transforms = np.load(np_file)
        self.has_full_ego_motion_transforms_loaded = True

    def report_mot_results(self, frame_name: str, predicted_instances: Iterable[FusedInstance],
                           mot_3d_file: IO,
                           mot_2d_from_3d_only_file: Optional[IO]) -> None:
        reporting.write_to_mot_file(frame_name, predicted_instances, mot_3d_file, mot_2d_from_3d_only_file)

    def save_mot_results(self, mot_3d_file: IO, mot_2d_from_3d_file: Optional[IO]) -> None:
        io.close_files((mot_3d_file, mot_2d_from_3d_file))

    ##########################################################
    # Cameras

    @property
    def camera_params(self): return MOTDatasetKITTI.CAMERA_PARAMS

    @property
    def cameras(self) -> List[str]:
        return ["image_02"]  # "image_03"

    @property
    def camera_default(self) -> str:
        return "image_02"

    @property
    def classes_to_track(self) -> List[int]:
        return [CAR_CLASS, PED_CLASS]


class MOTDatasetKITTI(mot_dataset.MOTDataset):
    FOCAL = 721.537700
    CU = 609.559300
    CV = 172.854000
    BASELINE = 0.532719
    CAMERA_PARAMS = [FOCAL, CU, CV, BASELINE]

    def __init__(self, work_dir, det_source: str, seg_source: str):
        super().__init__(work_dir, det_source, seg_source)
        self.splits: Set[str] = {"training", "testing"}
        self.split_sequence_frame_names_map: Dict[str, Dict[str, List[str]]] = {sp: {} for sp in self.splits}

        for split in self.splits:
            seq_dir = os.path.join(KITTI_DATA_DIR, split, 'image_02')
            if not os.path.isdir(seq_dir):
                raise NotADirectoryError(seq_dir)

            # Parse sequences
            for sequence in sorted(os.listdir(seq_dir)):
                img_dir = os.path.join(seq_dir, sequence)
                if os.path.isdir(img_dir):
                    images = glob.glob(os.path.join(img_dir, '*.png'))
                    self.split_sequence_frame_names_map[split][sequence] = [os.path.splitext(os.path.basename(image))[0]
                                                                            for image in sorted(images)]

    def sequence_names(self, split: str) -> List[str]:
        self.assert_split_exists(split)
        return list(self.split_sequence_frame_names_map[split].keys())

    def get_sequence(self, split: str, sequence_name: str) -> MOTSequenceKITTI:
        self.assert_sequence_in_split_exists(split, sequence_name)
        split_dir = os.path.join(self.work_dir, split)
        return MOTSequenceKITTI(self.det_source, self.seg_source, split_dir, split, sequence_name,
                                self.split_sequence_frame_names_map[split][sequence_name])

    def save_all_mot_results(self, folder_name: str) -> None:
        """ KITTI saves results per-sequence, so this method does not apply here """
        pass




# if __name__ == "__main__":
#     def verify_detections(seq_name="0016"):  # Use your sequence name
#         """Test detection loading for a sequence"""
#         print("\n" + "="*50)
#         print(f"Verifying detections for sequence {seq_name}")
#         print("="*50)
        
#         # Create a sequence instance
#         seq = MOTSequenceKITTI(
#             det_source="centerpoint_yolo12",
#             seg_source="yolo12_val",
#             split_dir="/home/umusa/JMODT/data/trackingeagermot_workspace",  # Update this path
#             split="training",
#             name=seq_name,
#             frame_names=[str(i).zfill(6) for i in range(200)]  # Adjust to actual frame count
#         )
        
#         # Test 3D detections
#         print("\n[3D Detections]")
#         dets_3d = seq.load_detections_3d()
#         frame_ids = sorted(dets_3d.keys())[:3]  # First 3 frames with detections
#         for frame_id in frame_ids:
#             boxes = dets_3d[frame_id]
#             print(f"\nFrame {frame_id}: {len(boxes)} boxes")
#             if boxes:
#                 print(f"First box: {boxes[0]}")
#                 print(f"  Class: {boxes[0].seg_class_id}")
#                 print(f"  Confidence: {boxes[0].confidence}")
#                 print(f"  Center: {boxes[0].center}")
#                 print(f"  Dimensions: {boxes[0].dimensions}")

#         # Test 2D detections
#         print("\n[2D Detections]")
#         dets_2d = seq.load_detections_2d()
#         frame_ids = sorted(dets_2d.keys())[:3]  # First 3 frames with detections
#         for frame_id in frame_ids:
#             cams = dets_2d[frame_id]
#             print(f"\nFrame {frame_id}:")
#             for cam, detections in cams.items():
#                 print(f"  Camera {cam}: {len(detections)} detections")
#                 if detections:
#                     det = detections[0]
#                     print(f"  First detection: {det}")
#                     print(f"    Class: {det.seg_class_id}")
#                     print(f"    Confidence: {det.score}")
#                     print(f"    BBox: {det.bbox}")

#     verify_detections()sss