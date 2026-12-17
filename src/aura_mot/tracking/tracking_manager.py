import time
import os, csv, datetime

from typing import Iterable, List, Dict, Set, Optional, Sequence, Any

import numpy as np
from tracking.data_association import bytetrack_match_2d
from tracking.coverage_gate_shadow import begin_coverage_frame

from tracking.data_association import (
    associate_instances_to_tracks_3d_iou,
    associate_instances_to_tracks_2d_iou,
    match_multicam, CamDetectionIndices
)
from tracking.tracks import Track
from collections import defaultdict
from objects.fused_instance import FusedInstance
from transform.transformation import Transformation
#import dataset_classes.nuscenes.classes as nu_classes
from utils.utils_geometry import project_bbox_3d_to_2d
from inputs.bbox import Bbox2d


def _codesign_log_row(params, class_id, frame_idx, run_info,
                      stage1_matched, stage1_leftover_tracks,
                      stage2_matched, stage2_unmatched_tracks, stage2_unmatched_dets):
    cd = params.get("codesign", None)
    if not cd: 
        return
    chi2_gate = float(params.get("chi2_gate", 7.815))
    seq = cd.get("sequence", "unknown")
    out_csv = cd.get("csv_path", f"codesign_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.csv")
    last = params["codesign"].get("last_frame_stats", {})
    row = {
        "sequence": seq,
        "frame": frame_idx,
        "class": class_id,
        "chi2_gate": chi2_gate,
        "stage1_matched": int(stage1_matched),
        "stage1_leftover_tracks": int(stage1_leftover_tracks),
        "stage2_matched": int(stage2_matched),
        "stage2_unmatched_tracks": int(stage2_unmatched_tracks),
        "stage2_unmatched_dets": int(stage2_unmatched_dets),
        "total_pairs": int(last.get("total_pairs", 0)),
        "gated_pairs": int(last.get("gated_pairs", 0)),
        "passed_pairs": int(last.get("passed_pairs", 0)),
        "gating_rate": float(last.get("gating_rate", 0.0)),
    }
    first_write = not os.path.exists(out_csv)
    with open(out_csv, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if first_write:
            w.writeheader()
        w.writerow(row)


class TrackManager(object):
    def __init__(self, cameras: Sequence[str], classes_to_track: Iterable[int]):
        self.trackers: List[Track] = []
        self.frame_count = 0
        self.cameras = cameras
        self.classes_to_track = classes_to_track

        Track.count = 0
        self.track_ids_map: Dict[int, int] = {}
        self.track_id_latest = 1  # evaluations expect positive track ids

        # will be set by the calling MOTSequence
        self.transformation: Optional[Transformation] = None
        # maps cameras to their image plane shapes whose len need to be 2: tuple, array, etc.
        self.img_shape_per_cam: Optional[Dict[str, Any]] = None

    def set_track_manager_params(self, params):
        self.is_angular = params.get('is_angular', False)
        # How many frames a track gets to match with something before it is killed (2?)
        self.max_ages = params.get('max_ages')
        self.max_age_2d = params.get("max_age_2d")
        # How many matches a track needs to get in its lifetime to be considered confirmed
        self.min_hits = params.get('min_hits')

        self.second_matching_method = params.get('second_matching_method', 'iou')
        self.leftover_thres = params.get('leftover_matching_thres')
        
        self.bytetrack_cfg = params.get('bytetrack', None)

    def update(self, fused_instances: Iterable[FusedInstance], params: Dict,
               frame_data: Dict, run_info: Dict, ego_transform=None, angle_around_y=None):
        """ Matches current frame's detections with existing tracks and manages their lifecycle. Should be called for each frame even with empty detections

        :param fused_instances: list of FusedInstance objects from the current frame
        :param params: dictionary of tracking parameters, see configs.params
        :param ego_transform: 4x4 transformation matrix to convert from current to world coordinates
        :param angle_around_y: [description], defaults to None
        :return: [description]
        :rtype: [type]
        """
        self.frame_count += 1
        if (params.get("innovation_log") or {}).get("enabled", False):
            params["innovation_log"]["frame"] = self.frame_count - 1
        if (params.get("first_stage_decision_log") or {}).get("enabled", False):
            params["first_stage_decision_log"]["frame"] = self.frame_count - 1
        if (params.get("coverage_shadow") or {}).get("enabled", False):
            params["coverage_shadow"]["frame"] = self.frame_count - 1
            begin_coverage_frame(params)
        visual_cfg = params.get("visual_stage2") or {}
        if visual_cfg.get("enabled", False):
            from tracking.visual_stage2 import populate_instance_embeddings
            populate_instance_embeddings(fused_instances, frame_data, params)
        for track in self.trackers:
            track.reset_for_new_frame()

        for class_target in self.classes_to_track:
            # select which objects to consider for tracking
            # filter instances suitable/not suitable for the 1st matching stage
            det_instances_3d = [instance for instance in fused_instances
                                if instance.bbox3d is not None and instance.class_id == class_target]
            # det_instances_from_mask = [instance for instance in fused_instances
            #                            if not instance.bbox3d is not None and instance.class_id == class_target]
            
            det_instances_from_mask = [
                instance for instance in fused_instances
                if (instance.bbox3d is None) and (instance.class_id == class_target)
]

            tracks_with_3d_models = []
            track_indices_with_motion_models = []
            track_indices_without_motion_models = []
            for track_i, track in enumerate(self.trackers):
                if track.class_id != class_target:
                    continue

                if track.has_motion_model:
                    tracks_with_3d_models.append(track)
                    track_indices_with_motion_models.append(track_i)
                else:
                    track_indices_without_motion_models.append(track_i)

            # print(f"Frame: {self.frame_count - 1}")
            # The 1st matching stage via 3D IoU
            matched_instances_to_tracks_first, unmatched_det_indices_first, unmatched_motion_track_indices_first = \
                associate_instances_to_tracks_3d_iou(det_instances_3d, tracks_with_3d_models, params,
                                                     ego_transform=ego_transform, angle_around_y=angle_around_y)
                
          


            # # map indices of motion tracks back to original indices among all tracks
            # for i in range(len(matched_instances_to_tracks_first)):
            #     matched_instances_to_tracks_first[i, 1] = \
            #         track_indices_with_motion_models[matched_instances_to_tracks_first[i, 1]]

            # Normalize to an (N,2) int array
            matched_instances_to_tracks_first = np.asarray(matched_instances_to_tracks_first, dtype=np.int64)
            if matched_instances_to_tracks_first.size == 0:
                matched_instances_to_tracks_first = np.empty((0, 2), dtype=np.int64)

            # Drop any invalid pairs BEFORE remapping track indices
            if matched_instances_to_tracks_first.size:
                det_idx = matched_instances_to_tracks_first[:, 0]
                trk_loc = matched_instances_to_tracks_first[:, 1]  # local idx in tracks_with_3d_models
                det_ok = (det_idx >= 0) & (det_idx < len(det_instances_3d))
                trk_ok = (trk_loc >= 0) & (trk_loc < len(tracks_with_3d_models))
                keep = det_ok & trk_ok
                if not np.all(keep):
                    dropped = int((~keep).sum())
                    print(f"[Warn] dropping {dropped} invalid 3D matches (frame {self.frame_count-1})")
                matched_instances_to_tracks_first = matched_instances_to_tracks_first[keep]

            # Remap local track indices to GLOBAL indices among self.trackers
            if matched_instances_to_tracks_first.size:
                trk_loc = matched_instances_to_tracks_first[:, 1]
                matched_instances_to_tracks_first[:, 1] = np.take(
                    np.asarray(track_indices_with_motion_models, dtype=np.int64),
                    trk_loc
                )
            
            
            # Gather tracks that have no motion model
            leftover_track_indices = [track_indices_with_motion_models[i]
                                      for i in unmatched_motion_track_indices_first]
            leftover_track_indices.extend(track_indices_without_motion_models)
            leftover_tracks = [self.trackers[track_i] for track_i in leftover_track_indices]

            run_info["matched_tracks_first_total"] += len(matched_instances_to_tracks_first)
            run_info["unmatched_tracks_first_total"] += len(leftover_tracks)

            assert len(unmatched_det_indices_first) == len(set(unmatched_det_indices_first))
            assert len(unmatched_motion_track_indices_first) == len(set(unmatched_motion_track_indices_first))
            assert len(leftover_track_indices) == len(set(leftover_track_indices))

            # Gather all unmatched detected instances (no 3D box + failed 1st stage)
            leftover_det_instance_multicam: Dict[str, List[FusedInstance]] = defaultdict(list)
            leftover_det_instances_no_2d: List[FusedInstance] = []
            total_leftover_det_instances = len(det_instances_from_mask)
            for instance in det_instances_from_mask:
                assert instance.detection_2d
                leftover_det_instance_multicam[instance.detection_2d.cam].append(instance)
            for det_i in unmatched_det_indices_first:
                instance = det_instances_3d[det_i]
                # #431 do not use instances with 3D in the 2nd stage
                if instance.detection_2d and instance.bbox3d is None:
                    leftover_det_instance_multicam[instance.detection_2d.cam].append(instance)
                    total_leftover_det_instances += 1
                else:
                    leftover_det_instances_no_2d.append(instance)

            # print(f"leftover_det_instance_multicam:\n{leftover_det_instance_multicam}")
            # print(f"leftover_det_instances_no_2d:\n{leftover_det_instances_no_2d}")

            # The 2nd matching stage via 2D bbox IoU (multicam)
            matched_indices: Dict[int, List[CamDetectionIndices]] = defaultdict(list)
            unmatched_track_indices_final: Set[int] = set(range(len(leftover_tracks)))
            unmatched_det_indices_final: Dict[str, Set[int]] = {
                cam: set(range(len(det_instances))) for cam, det_instances in leftover_det_instance_multicam.items()
            }
            
            
            byte_cfg = params.get("byte_stage2") or {}
            if byte_cfg.get("enabled", False) and class_target in byte_cfg["classes"]:
                from tracking.byte_stage2 import associate as associate_byte_stage2
                for cam, instances_list in leftover_det_instance_multicam.items():
                    matches_byte, _, _ = associate_byte_stage2(
                        instances_list, leftover_tracks, byte_cfg,
                        ego_transform, angle_around_y, self.transformation,
                        self.img_shape_per_cam, cam, frame_data)
                    for instance_i, track_i in matches_byte:
                        matched_indices[int(track_i)].append((cam, int(instance_i)))
                        unmatched_det_indices_final[cam].discard(int(instance_i))
            elif self.bytetrack_cfg is not None:
                # ---- ByteTrack-style two-tier matching per camera ----
                # class_target is the loop variable (current class); convert to 0-based index if your classes are 1-based
                cls_idx = (class_target) #if class_target > 0 else class_target
                
                
                #Guarding
                assert 0 <= class_target < len(self.min_hits)
                #assert 0 <= track.class_id < len(self.min_hits)
                
                sigma_high = float(self.bytetrack_cfg.get("sigma_high", 0.6))
                sigma_low  = float(self.bytetrack_cfg.get("sigma_low", 0.1))
                iou_high_c = float(self.bytetrack_cfg.get("iou_high", (0.30, 0.20))[cls_idx])
                iou_low_c  = float(self.bytetrack_cfg.get("iou_low",  (0.15, 0.12))[cls_idx])

                # For each camera, predict track 2D boxes and collect det 2D boxes + scores
                for cam, instances_list in leftover_det_instance_multicam.items():
                    # We only allow 2D-only detections here (as before)
                    assert all(inst.bbox3d is None for inst in instances_list)

                    # Build track_boxes (T,4) and keep a map from local idx -> leftover_tracks idx
                    track_boxes, t_map = [], []
                    for t_local, tr in enumerate(leftover_tracks):
                        
                        # per-track guard (valid class id)
                        assert 0 <= tr.class_id < len(self.min_hits), \
                            f"class_id={tr.class_id} out of range for min_hits len={len(self.min_hits)}"
                        
                        bb = tr.predicted_bbox_2d_in_cam(
                            ego_transform, angle_around_y, self.transformation, self.img_shape_per_cam, cam, frame_data
                        )
                        if bb is None:
                            continue
                        # Bbox2d -> [x1,y1,x2,y2]
                        track_boxes.append([bb.x1, bb.y1, bb.x2, bb.y2])
                        t_map.append(t_local)
                    track_boxes = np.array(track_boxes, dtype=np.float32)

                    # Build det_boxes (D,4) and det_scores (D,)
                    det_boxes, det_scores = [], []
                    for inst in instances_list:
                        bb2d = inst.bbox_2d_best(cam)  # returns Bbox2d
                        if bb2d is None:
                            det_boxes.append([0, 0, 0, 0]); det_scores.append(0.0)  # safe fallback
                        else:
                            det_boxes.append([bb2d.x1, bb2d.y1, bb2d.x2, bb2d.y2])
                            # Pull a reasonable score: prefer 2D detection score; fall back to fused score if present
                            s = getattr(inst.detection_2d, "score", None)
                            if s is None:
                                s = getattr(inst, "score", 0.0)
                            det_scores.append(float(s))
                    det_boxes  = np.array(det_boxes, dtype=np.float32)
                    det_scores = np.array(det_scores, dtype=np.float32)

                    if track_boxes.size == 0 or det_boxes.size == 0:
                        continue  # nothing to match for this camera

                    # Run two-tier matching
                    matches, u_tracks_rel, birth_det_idx = bytetrack_match_2d(
                        track_boxes=track_boxes,
                        det_boxes=det_boxes,
                        det_scores=det_scores,
                        iou_thr_high=iou_high_c,
                        iou_thr_low=iou_low_c,
                        sigma_high=sigma_high,
                        sigma_low=sigma_low
                    )

                    # Map matches back to 'leftover_tracks' indices
                    for t_rel, d_idx in matches:
                        t_global = t_map[t_rel]
                        matched_indices[t_global].append((cam, d_idx))
                        # mark this det as consumed
                        unmatched_det_indices_final[cam].discard(d_idx)

                    # # IMPORTANT: Only allow births from **unmatched high-confidence** detections
                    # # Overwrite the unmatched set for this cam with birth-only indices
                    #unmatched_det_indices_final[cam] = set(birth_det_idx)

            else:
                # ---- Fallback: original IoU thresholding path ----
                if self.leftover_thres is not None and self.leftover_thres < 1.0:
                    for cam, instances_list in leftover_det_instance_multicam.items():
                        assert self.second_matching_method == "iou"
                        assert all(instance.bbox3d is None for instance in instances_list)  # 431
                        (matched_instances_to_tracks_second_cam, unmatched_det_indices_cam,
                            unmatched_track_indices_cam) = \
                            associate_instances_to_tracks_2d_iou(
                                instances_list, leftover_tracks, self.leftover_thres,
                                ego_transform, angle_around_y, self.transformation, self.img_shape_per_cam, cam, frame_data)

                        for instance_i, track_i in matched_instances_to_tracks_second_cam:
                            matched_indices[track_i].append((cam, instance_i))
                            unmatched_det_indices_final[cam].discard(instance_i)
                # print(f"2nd stage: {time.time() - second_start_time:.2f}")
                # print()

            # remove matched track indices from the unmatched indices set
            unmatched_track_indices_final.difference_update(matched_indices.keys())


        

            assert unmatched_track_indices_final.union(
                matched_indices.keys()) == set(range(len(leftover_tracks)))

            total_matched_leftover_instances = 0
            for list_matches in matched_indices.values():
                assert not len(list_matches) > len(self.cameras)
                total_matched_leftover_instances += len(list_matches)
                for (cam, det_i) in list_matches:
                    assert det_i not in unmatched_det_indices_final[cam]

            total_unmatched_leftover_instances = 0
            for unmatched_det_indices in unmatched_det_indices_final.values():
                total_unmatched_leftover_instances += len(unmatched_det_indices)
            assert total_matched_leftover_instances + total_unmatched_leftover_instances == total_leftover_det_instances

            matched_tracks_to_cam_instances_second = match_multicam(matched_indices, leftover_tracks)
            run_info["matched_tracks_second_total"] += len(matched_tracks_to_cam_instances_second)
            run_info["unmatched_tracks_second_total"] += len(unmatched_track_indices_final)
            run_info["unmatched_dets2d_second_total"] += total_unmatched_leftover_instances

            # --- NEW: one CSV row per frame/class with co-design stats ---
            stage1_matched = len(matched_instances_to_tracks_first)
            stage1_leftover_tracks = len(leftover_tracks)
            stage2_matched = len(matched_tracks_to_cam_instances_second)
            stage2_unmatched_tracks = len(unmatched_track_indices_final)
            stage2_unmatched_dets = total_unmatched_leftover_instances

            _codesign_log_row(
                params=params,
                class_id=class_target,
                frame_idx=self.frame_count - 1,
                run_info=run_info,
                stage1_matched=stage1_matched,
                stage1_leftover_tracks=stage1_leftover_tracks,
                stage2_matched=stage2_matched,
                stage2_unmatched_tracks=stage2_unmatched_tracks,
                stage2_unmatched_dets=stage2_unmatched_dets
            )
            # --- END NEW ---
            
            
            # update tracks that were matched with fully fused instances (3D stage)
            for det_idx, track_i in matched_instances_to_tracks_first:
                track_i = int(track_i); det_idx = int(det_idx)
                assert track_i not in leftover_track_indices
                if det_idx < 0 or det_idx >= len(det_instances_3d):
                    print(f"[Warn] det_idx {det_idx} out of range [0,{len(det_instances_3d)-1}] (frame {self.frame_count-1})")
                    continue
                track = self.trackers[track_i]
                if track.class_id != class_target:
                    # extremely rare, but don’t crash if class changed
                    continue
                matched_instance = det_instances_3d[det_idx]
                track.update_with_match(matched_instance)


            # update tracks that were watched with instances based on 2D IoU (may or may not have 3D boxes)
            for track_i_secondary, (cam, instance_i) in matched_tracks_to_cam_instances_second.items():
                track = leftover_tracks[track_i_secondary]
                assert track.class_id == class_target
                track.update_with_match(leftover_det_instance_multicam[cam][instance_i])

            # create and initialise new tracks for all unmatched detections
            for cam, indices in unmatched_det_indices_final.items():
                for instance_i in indices:
                    instance = leftover_det_instance_multicam[cam][instance_i]
                    
                    # +++ ADD THIS BLOCK +++
                    # Enforce ByteTrack Birth Rule: Only start tracks from High Confidence detections
                    if self.bytetrack_cfg:
                        sigma_h = float(self.bytetrack_cfg.get("sigma_high", 0.6))
                        # Get score safely
                        s = instance.detection_2d.score if instance.detection_2d else instance.score
                        if s is not None and s < sigma_h:
                            continue
                    #End    
                    if instance.bbox3d is not None:
                        self.trackers.append(Track(instance, self.is_angular))
            self.trackers.extend([Track(instance, self.is_angular)
                                  for instance in leftover_det_instances_no_2d if instance.bbox3d is not None])

        # Report, remove obsolete tracks for all classes
        instances_tracked = self.report_tracks(ego_transform, angle_around_y)
        self.remove_obsolete_tracks()
        return instances_tracked

    def report_tracks(self, ego_transform, angle_around_y):
        # from [x,y,z,theta,l,w,h] to [h, w, l, x, y, z, theta]
        reorder_back = [6, 5, 4, 0, 1, 2, 3]
        instances_tracked = []
        for track in reversed(self.trackers):
            if self.is_recent(track.class_id, track.time_since_update):
                track_id = self.unique_track_id(track.id)
                # Expose the evaluator-facing ID to optional association diagnostics.
                # This attribute is observational only and is never read by tracking logic.
                track.evaluation_id = track_id
                instance = track.current_instance(
                    ego_transform, angle_around_y, self.min_hits[track.class_id])
                instance.track_id = track_id

                instance.report_mot = (self.is_confirmed_track(track.class_id, track.hits, track.age_total)
                                       and track.time_since_update == 0)

                if track.has_motion_model:  # report MOT
                    bbox_3d = track.current_bbox_3d(ego_transform, angle_around_y)  # current 3D bbox
                    
                    
                    # --- NEW: wrap ry to [-pi, pi] in KF state ([x,y,z,ry,l,w,h]) ---
                    kfc = bbox_3d.kf_coordinates
                    kfc[3] = (kfc[3] + np.pi) % (2*np.pi) - np.pi
                    # -----------------------------------------------------------------
                    
                    instance.coordinates_3d = bbox_3d.kf_coordinates[reorder_back]
                    instance.bbox3d.obs_angle = track.obs_angle

                    if len(self.cameras) < 2:  # KITTI
                        bbox_2d = project_bbox_3d_to_2d(
                            bbox_3d, self.transformation, self.img_shape_per_cam, self.cameras[0], None)
                        instance.projected_bbox_3d = Bbox2d(*bbox_2d) if bbox_2d is not None else None

                    max_age_2d_for_class = self.max_age_2d[track.class_id]
                    if track.time_since_2d_update < max_age_2d_for_class:
                        instance.bbox3d.confidence = track.confidence
                    else:
                        frames_since_allowed_no_2d_update = track.time_since_2d_update + 1 - max_age_2d_for_class
                        instance.bbox3d.confidence = track.confidence / \
                            (2.0 * frames_since_allowed_no_2d_update)
                else:
                    instance.report_mot = False

                instances_tracked.append(instance)
        return instances_tracked

    def remove_obsolete_tracks(self):
        track_i = len(self.trackers) - 1
        for track in reversed(self.trackers):
            if track.time_since_update >= self.max_ages[track.class_id]:
                del self.trackers[track_i]
            track_i -= 1

    def is_confirmed_track(self, class_id, hits, age_total):
        required_hits = self.min_hits[class_id]
        if self.frame_count < required_hits:
            return hits >= age_total
        else:
            return hits >= required_hits

    def is_recent(self, class_id, time_since_update):
        return time_since_update < self.max_ages[class_id]

    def unique_track_id(self, original_track_id):  
        # this was a necessary workaround for MOTS, which has a limit on submitted track IDs
        # If the submitted track.id was larger than some threshold, evaluation did not work correctly
        # This might have been patched since then, we alerted the MOTS team, but this might be safer still
        if original_track_id not in self.track_ids_map:
            self.track_ids_map[original_track_id] = self.track_id_latest
            self.track_id_latest += 1
        return self.track_ids_map[original_track_id]
