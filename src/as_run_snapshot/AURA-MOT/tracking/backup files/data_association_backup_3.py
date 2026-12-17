import time
from typing import List, Iterable, Tuple, Sequence, Mapping, Dict, Set, Any
from collections import defaultdict

import logging
from tracking.utils_association import build_cost_3d_maha_hybrid

import numpy as np
from scipy.optimize import linear_sum_assignment

from inputs.bbox import Bbox2d, Bbox3d, ProjectsToCam
from inputs.detection_2d import Detection2D
from utils.utils_geometry import convert_bbox_coordinates_to_corners, box_2d_area
from tracking.utils_association import (iou_bbox_2d_matrix, iou_bbox_3d_matrix,
                                        distance_2d_matrix, distance_2d_dims_matrix, distance_2d_full_matrix)
from tracking.tracks import Track
from objects.fused_instance import FusedInstance


CamDetectionIndices = Tuple[str, int]


def associate_instances_to_tracks_3d_iou(detected_instances, tracks, params: Mapping):
    """
    Assigns detected_objects to tracked objects
    Returns 3 lists of matches, unmatched_detections and unmatched_trackers
    """
    if len(tracks) == 0:  # original association
        return np.empty((0, 2), dtype=int), list(range(len(detected_instances))), []
    if len(detected_instances) == 0:  # nothing detected in the current frame
        return np.empty((0, 2), dtype=int), [], list(range(len(tracks)))

    track_coordinates = [track.predict_motion()[:7] for track in tracks]
    track_classes = [track.class_id for track in tracks]

    if params['first_matching_method'] == 'iou_3d':
        detected_corners = [instance.bbox3d.corners_3d for instance in detected_instances]
        tracks_corners = [convert_bbox_coordinates_to_corners(state) for state in track_coordinates]
        detections_dims = [instance.bbox3d.kf_coordinates[4:7] for instance in detected_instances]
        tracks_dims = [state[4:7] for state in track_coordinates]
        matrix_3d_sim = iou_bbox_3d_matrix(detected_corners, tracks_corners, detections_dims, tracks_dims)
    elif params['first_matching_method'] == "dist_2d":
        detected_centers = [instance.bbox3d.kf_coordinates[:3] for instance in detected_instances]
        track_centers = [state[:3] for state in track_coordinates]
        matrix_3d_sim = distance_2d_matrix(detected_centers, track_centers)
        matrix_3d_sim *= -1
    elif params['first_matching_method'] == "dist_2d_dims":
        detected_coordinates = [instance.bbox3d.kf_coordinates for instance in detected_instances]
        matrix_3d_sim = distance_2d_dims_matrix(detected_coordinates, track_coordinates)
        matrix_3d_sim *= -1
    elif params['first_matching_method'] == "dist_2d_full":
        detected_coordinates = [instance.bbox3d.kf_coordinates for instance in detected_instances]
        matrix_3d_sim = distance_2d_full_matrix(detected_coordinates, track_coordinates)
        matrix_3d_sim *= -1
        
    elif params['first_matching_method'] == "maha_hybrid":
        # Build a cost matrix using Mahalanobis gating + BEV IoU hybrid.
        # We need a tiny wrapper for detections to expose .xyz and .bev_rect
        class _DetWrap:
            __slots__ = ("xyz", "bev_rect")
            def __init__(self, inst):
                c = inst.bbox3d.kf_coordinates  # [x,y,z, yaw, l, w, h]
                x, y, z, l, w = float(c[0]), float(c[1]), float(c[2]), float(c[4]), float(c[5])
                self.xyz = np.array([x, y, z], dtype=np.float32)
                # BEV rect: [xmin, zmin, xmax, zmax] (x along width, z along length)
                self.bev_rect = np.array([x - 0.5 * w, z - 0.5 * l, x + 0.5 * w, z + 0.5 * l], dtype=np.float32)

        det_wrapped = [_DetWrap(inst) for inst in detected_instances]

        # Per-class lambda (optional); since tracks list here is one class, pick that id
        cls_id = tracks[0].class_id if len(tracks) else 1
        lam_map = params.get("maha_lambda_per_class", {})   # e.g., {1:0.6, 2:0.75}
        lam = lam_map.get(cls_id, params.get("maha_lambda", 0.6))
        chi2_gate = float(params.get("chi2_gate", 7.815))
        use_bev_iou = bool(params.get("maha_use_bev_iou", True))

        # # Build COST (lower is better) then convert to SIMILARITY for our generic solver
        cost = build_cost_3d_maha_hybrid(tracks, det_wrapped, lam=lam, chi2_gate=chi2_gate, use_bev_iou=use_bev_iou)
        
        # Keep a mask of which pairs were gated out (inf) BEFORE replacement
        _gated_mask = ~np.isfinite(cost)
        _gated_pairs_cnt = int(np.sum(_gated_mask))

        
        
        
        # Replace inf with a very large number to keep Hungarian stable
        cost = np.where(np.isfinite(cost), cost, 1e6).astype(np.float32)
        # Our association helper expects similarity (higher better), so flip sign.
        # Transpose to get (D × T): rows = detections, cols = tracks.
        matrix_3d_sim = -cost.T
        
        
        # keep a D×T view of the *true* cost for filtering matches post-Hungarian
        cost_DT = cost.T  # shape matches matrix_3d_sim
        
        # >>> NEW: quick gating stats (per frame / per class) <<<
        if "codesign" in params:
            T, D = cost.shape
            total_pairs = int(T * D)
            gated_pairs = _gated_pairs_cnt
            passed_pairs = total_pairs - gated_pairs
            params["codesign"]["last_frame_stats"] = {
                "total_pairs": total_pairs,
                "gated_pairs": gated_pairs,
                "passed_pairs": passed_pairs,
                "gating_rate": (gated_pairs / total_pairs) if total_pairs else 0.0
            }
        # <<< END NEW >>>
    
    
    # UPDATED: solver choice + clean thresholding 
    use_hungarian = params.get('use_hungarian', True)

    matched_indices, unmatched_det_ids, unmatched_track_ids = perform_association_from_similarity(
        len(detected_instances), len(tracks), matrix_3d_sim, use_hungarian=use_hungarian
    )
    
    if params.get('first_matching_method') == 'maha_hybrid' and matched_indices.size:
        keep = []
        drop_det, drop_trk = [], []
        for (di, ti) in matched_indices:
            c = cost_DT[int(di), int(ti)]
            if np.isfinite(c) and (c <= 1.0):
                keep.append([di, ti])
            else:
                drop_det.append(int(di))
                drop_trk.append(int(ti))
        matched_indices = np.asarray(keep, dtype=int) if keep else np.empty((0, 2), dtype=int)
        if drop_det:
            unmatched_det_ids = sorted(set(unmatched_det_ids).union(drop_det))
        if drop_trk:
            unmatched_track_ids = sorted(set(unmatched_track_ids).union(drop_trk))

    
    
    method = params.get('first_matching_method')
    if method == "maha_hybrid":
        # Valid costs are in [0,1] (so sim in [-1,0]); invalid were ~1e6 (sim ~ -1e6).
        # Keep only real (ungated) matches:
        thr = -1.0
        classes = None
        per_class = None
    elif method and method.startswith("dist_"):
        # For distance-based methods we used similarity = -distance.
        # Accept if distance <= dmax  <=>  -dist >= -dmax
        dmax = params.get("dist_2d_max", None)  # (Optionally: add per-method keys)
        if dmax is not None:
            thr = -float(dmax)
            classes = None
            per_class = None
        else:
            thr = None
            classes = None
            per_class = None
    else:
        per_class = params.get("thresholds_per_class")
        if per_class:
            thr = None
            classes = track_classes
        else:
            thr = params.get("iou_3d_threshold", None)
            classes = None
            per_class = None    
    

    return filter_matches(
        matched_indices, unmatched_det_ids, unmatched_track_ids,
        matrix_3d_sim, thr, classes, per_class
    )


def associate_instances_to_tracks_2d_iou(instances_leftover: Iterable[FusedInstance],
                                         tracks_leftover: Iterable[Track],
                                         iou_threshold: float,
                                         ego_transform, angle_around_y,
                                         transformation, img_shape_per_cam: Mapping[str, Any],
                                         cam: str, frame_data: Mapping[str, Any]):
    detected_bboxes_2d = [instance.bbox_2d_best(cam) for instance in instances_leftover]
    tracked_bboxes_2d = [track.predicted_bbox_2d_in_cam(ego_transform, angle_around_y,
                                                        transformation, img_shape_per_cam,
                                                        cam, frame_data) for track in tracks_leftover]
    return associate_boxes_2d(detected_bboxes_2d, tracked_bboxes_2d, iou_threshold)


def associate_boxes_2d(detected_bboxes_2d, tracked_bboxes_2d, iou_threshold):
    """
    Links two sets of 2D bounding boxes based on their IoU.
    Returns 3 lists of matches, unmatched_detection_indices and unmatched_track_indices
    """
    iou_matrix = iou_bbox_2d_matrix(detected_bboxes_2d, tracked_bboxes_2d)
    matched_indices, unmatched_detection_indices, unmatched_track_indices = \
        perform_association_from_similarity(len(detected_bboxes_2d), len(tracked_bboxes_2d), iou_matrix)
    return filter_matches(matched_indices, unmatched_detection_indices, unmatched_track_indices, iou_matrix, iou_threshold)


# def filter_matches(matched_indices, unmatched_first_indices, unmatched_second_indices, matrix,
#                    threshold=None, classes_second=None, thresholds_per_class=None):
#     assert threshold is None or not thresholds_per_class
#     matches = []

#     if threshold is not None:
#         for m in matched_indices:
#             if matrix[m[0], m[1]] < threshold:
#                 unmatched_first_indices.append(m[0])
#                 unmatched_second_indices.append(m[1])
#             else:
#                 matches.append(m.reshape(1, 2))
#     else:
#         for m in matched_indices:
#             second_i = m[1]
#             if matrix[m[0], second_i] < thresholds_per_class[classes_second[second_i]]:
#                 unmatched_first_indices.append(m[0])
#                 unmatched_second_indices.append(m[1])
#             else:
#                 matches.append(m.reshape(1, 2))

#     matches = np.vstack(matches) if len(matches) > 0 else np.empty((0, 2), dtype=int)

#     return matches, unmatched_first_indices, unmatched_second_indices

def filter_matches(matched_indices, unmatched_first_indices, unmatched_second_indices, matrix,
                   threshold=None, classes_second=None, thresholds_per_class=None):
    assert threshold is None or not thresholds_per_class
    matches = []

    if threshold is not None:
        for m in matched_indices:
            if matrix[m[0], m[1]] < threshold:
                unmatched_first_indices.append(m[0])
                unmatched_second_indices.append(m[1])
            else:
                matches.append(m.reshape(1, 2))
    else:
        for m in matched_indices:
            second_i = m[1]
            class_id = classes_second[second_i]
            
            # Handle case where class_id is None or not in thresholds
            if class_id is None:
                logging.warning(f"Skipping match with None class_id (track {second_i})")
                unmatched_first_indices.append(m[0])
                unmatched_second_indices.append(m[1])
                continue
                
            if class_id not in thresholds_per_class:
                logging.warning(f"Skipping match with unknown class_id {class_id}")
                unmatched_first_indices.append(m[0])
                unmatched_second_indices.append(m[1])
                continue
                
            if matrix[m[0], second_i] < thresholds_per_class[class_id]:
                unmatched_first_indices.append(m[0])
                unmatched_second_indices.append(m[1])
            else:
                matches.append(m.reshape(1, 2))

    matches = np.vstack(matches) if len(matches) > 0 else np.empty((0, 2), dtype=int)
    return matches, unmatched_first_indices, unmatched_second_indices

# def perform_association_from_similarity(first_items_len, second_items_len, similarity_matrix):
#     # return _perform_association_from_cost_hu(first_items_len, second_items_len, -similarity_matrix)
#     return _perform_association_from_cost_greedy(first_items_len, second_items_len, -similarity_matrix)

def perform_association_from_similarity(first_items_len, second_items_len, similarity_matrix, use_hungarian=False):
    """Route to greedy or Hungarian using cost = -similarity."""
    cost = -similarity_matrix
    if use_hungarian:
        return _perform_association_from_cost_hu(first_items_len, second_items_len, cost)
    else:
        return _perform_association_from_cost_greedy(first_items_len, second_items_len, cost)



def _perform_association_from_cost_hu(first_items_len, second_items_len, cost_matrix
                                      ) -> Tuple[np.ndarray, List[int], List[int]]:
    
    # # Run the Hungarian algorithm for assignment from the cost matrix
    # matched_indices = linear_sum_assignment(cost_matrix)
    
    # Run the Hungarian algorithm for assignment from the cost matrix
    if first_items_len == 0 or second_items_len == 0:
        return np.empty((0, 2), dtype=int), list(range(first_items_len)), list(range(second_items_len))
    matched_indices = linear_sum_assignment(cost_matrix)
    
    matched_indices = np.asarray(matched_indices).T

    unmatched_first_items = [i for i in range(first_items_len) if i not in matched_indices[:, 0]]
    unmatched_second_items = [i for i in range(second_items_len) if i not in matched_indices[:, 1]]
    return matched_indices, unmatched_first_items, unmatched_second_items


def _perform_association_from_cost_greedy(first_items_len, second_items_len, cost_matrix):
    # Match greedily based on the cost matrix
    matched_indices = greedy_match(cost_matrix)
    matched_indices = matched_indices.reshape((-1, 2))

    unmatched_first_items = [i for i in range(first_items_len) if i not in matched_indices[:, 0]]
    unmatched_second_items = [i for i in range(second_items_len) if i not in matched_indices[:, 1]]
    return matched_indices, unmatched_first_items, unmatched_second_items


# Adapted from https://github.com/eddyhkchiu/mahalanobis_3d_multi_object_tracking
def greedy_match(cost_matrix):
    """ Find the one-to-one matching using greedy allgorithm choosing small distance
    distance_matrix: (num_detections, num_tracks)
    """
    num_detections, num_tracks = cost_matrix.shape
    distance_1d = cost_matrix.reshape(-1)
    index_1d = np.argsort(distance_1d)
    index_2d = np.stack([index_1d // num_tracks, index_1d % num_tracks], axis=1).astype(int, copy=False)

    matched_indices = []
    matched_firsts = set()
    matched_seconds = set()

    for (first_id, second_id) in index_2d:
        if first_id not in matched_firsts and second_id not in matched_seconds:
            matched_seconds.add(second_id)
            matched_firsts.add(first_id)
            matched_indices.append([first_id, second_id])
    return np.array(matched_indices)


def match_3d_2d_detections(dets_3d: Sequence[Bbox3d], cam: str, dets_2d: Sequence[Detection2D],
                           fusion_iou_threshold: Tuple[float, ...], classes_to_match: Iterable[int]
                           ) -> Tuple[Dict[int, int], Set[int], List[int]]:
    matched_indices: Dict[int, int] = {}
    unmatched_dets_3d_ids: Set[int] = set()
    unmatched_dets_2d_ids: List[int] = []
    for class_id in classes_to_match:
        indices_dets_3d_current_class = [i for (i, det_3d) in enumerate(dets_3d)
                                         if det_3d.seg_class_id == class_id]
        indices_dets_2d_current_class = [i for (i, det_2d) in enumerate(dets_2d)
                                         if det_2d.seg_class_id == class_id]

        bboxes_detections_3d_current_class = [
            dets_3d[i].bbox_2d_in_cam(cam) for i in indices_dets_3d_current_class]
        bboxes_detections_2d_current_class = [
            (dets_2d[i].bbox) for i in indices_dets_2d_current_class]

        matched_indices_class, unmatched_dets_3d_ids_class, unmatched_dets_2d_ids_class = \
            associate_boxes_2d(bboxes_detections_3d_current_class,
                               bboxes_detections_2d_current_class, fusion_iou_threshold[class_id])

        for det_3d_i, det_2d_i in matched_indices_class:
            matched_indices[indices_dets_3d_current_class[det_3d_i]] = indices_dets_2d_current_class[det_2d_i]
        unmatched_dets_3d_ids.update([indices_dets_3d_current_class[det_3d_i]
                                      for det_3d_i in unmatched_dets_3d_ids_class])
        unmatched_dets_2d_ids.extend([indices_dets_2d_current_class[det_2d_i]
                                      for det_2d_i in unmatched_dets_2d_ids_class])
    return matched_indices, unmatched_dets_3d_ids, unmatched_dets_2d_ids


def match_multicam(candidate_matches: Mapping[int, Sequence[CamDetectionIndices]],
                   instances_3d: Sequence[ProjectsToCam]) -> Dict[int, CamDetectionIndices]:
    """ 
    Matches each 3D instance (3D detection / track) with a single 2D detection given 
    a list of possible detections to match to. Decides which candidate detection to assign
    based on the area of the 2D projection of the 3D instance in that camera.
    The intuition is that the cam where the 3D object is most prevalent 
    will most likely have its 2D projection recognized correctly

    :param candidate_matches: maps entities to a *sequence* of possible 2D detections
    :param instances_3d: entities that need unique matches
    :return: dict mapping original entities to a *single* 2D detection
    """
    matched_indices: Dict[int, CamDetectionIndices] = {}
    for instance_i, cam_det_2d_indices in candidate_matches.items():
        assert cam_det_2d_indices  # has to be at least 1 candidate match
        if len(cam_det_2d_indices) == 1:
            matched_indices[instance_i] = cam_det_2d_indices[0]
        else:
            # if matches were made in multiple cameras,
            # select the camera with the largest projection of the 3D detection
            instance_3d = instances_3d[instance_i]
            largest_area = 0.0

            for cam, det_2d_i in cam_det_2d_indices:
                area = box_2d_area(instance_3d.bbox_2d_in_cam(cam))
                assert area > 0, f"All of the candidate 2D projections have to be valid {instance_3d.bbox_2d_in_cam(cam)}"
                if area > largest_area:
                    largest_area = area
                    chosen_cam_det = (cam, det_2d_i)
            assert largest_area > 0, "3D instance has to have at least one valid 2D projection"
            matched_indices[instance_i] = chosen_cam_det
            # assuming that matches were correct in multiple cameras
            # simply discard duplicate 2D detections and don't treat them as unmatched
            # another option is to allow multiple 2D detections for each 3D instance and ignore this function
            #
            # if matches were incorrect, then these "duplicates" should be added
            # to the rest of unmatched detections, but we will assume matches are correct
    return matched_indices

# --- ByteTrack-style second-stage matching (2D) ---

def _iou_matrix(boxes_a, boxes_b):
    """boxes: (N,4) [x1,y1,x2,y2]"""
    boxes_a = np.asarray(boxes_a, dtype=np.float32)
    boxes_b = np.asarray(boxes_b, dtype=np.float32)
    if boxes_a.size == 0 or boxes_b.size == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)
    xA = np.maximum(boxes_a[:, None, 0], boxes_b[None, :, 0])
    yA = np.maximum(boxes_a[:, None, 1], boxes_b[None, :, 1])
    xB = np.minimum(boxes_a[:, None, 2], boxes_b[None, :, 2])
    yB = np.minimum(boxes_a[:, None, 3], boxes_b[None, :, 3])
    inter = np.clip(xB - xA, 0, None) * np.clip(yB - yA, 0, None)
    area_a = (boxes_a[:, 2] - boxes_a[:, 0]) * (boxes_a[:, 3] - boxes_a[:, 1])
    area_b = (boxes_b[:, 2] - boxes_b[:, 0]) * (boxes_b[:, 3] - boxes_b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    union = np.clip(union, 1e-6, None)
    return inter / union

def _assign_by_cost(cost, max_cost):
    """Hungarian on cost; keep only pairs <= max_cost."""
    M, N = cost.shape
    if M == 0 or N == 0:
        return [], list(range(M)), list(range(N))
    r, c = linear_sum_assignment(cost)
    matches, ur, uc = [], set(range(M)), set(range(N))
    for i, j in zip(r, c):
        if cost[i, j] <= max_cost:
            matches.append((i, j))
            ur.discard(i); uc.discard(j)
    return matches, sorted(ur), sorted(uc)

def bytetrack_match_2d(track_boxes, det_boxes, det_scores,
                       iou_thr_high=0.3, iou_thr_low=0.15,
                       sigma_high=0.6, sigma_low=0.1):
    """
    track_boxes: (T,4) predicted/last boxes
    det_boxes:   (D,4)
    det_scores:  (D,)
    Returns:
      matches (track_idx, det_idx),
      u_tracks (list of unmatched track idx),
      birth_det_idx (list of det idx we are allowed to start new tracks with)
    """
    det_scores = np.asarray(det_scores)
    high_mask = det_scores >= sigma_high
    low_mask  = (det_scores >= sigma_low) & (~high_mask)

    idx_high = np.where(high_mask)[0]
    idx_low  = np.where(low_mask)[0]

    # Stage 1: high-confidence only
    iou_high = _iou_matrix(track_boxes, det_boxes[idx_high])  # T x H
    cost_high = 1.0 - iou_high
    m1, uT, _ = _assign_by_cost(cost_high, max_cost=1.0 - iou_thr_high)

    # Stage 2: rescue unmatched tracks with low-confidence detections
    iou_low = _iou_matrix(np.asarray(track_boxes)[uT], det_boxes[idx_low])  # |uT| x L
    cost_low = 1.0 - iou_low
    m2_rel, _, _ = _assign_by_cost(cost_low, max_cost=1.0 - iou_thr_low)
    # Map back to original indices
    m2 = [(uT[i], idx_low[j]) for (i, j) in m2_rel]

    matches = [(ti, idx_high[dj]) for (ti, dj) in m1] + m2
    matched_tracks = {ti for (ti, _) in matches}
    u_tracks = [ti for ti in range(len(track_boxes)) if ti not in matched_tracks]

    # We *only* allow births from **unmatched high-confidence** detections
    matched_dets = {dj for (_, dj) in matches}
    birth_det_idx = [idx for idx in idx_high if idx not in matched_dets]

    return matches, u_tracks, birth_det_idx

