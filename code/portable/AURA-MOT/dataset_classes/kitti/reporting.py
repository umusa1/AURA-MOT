# from typing import Optional, IO, Mapping, Any, Iterable, List
# from objects.fused_instance import FusedInstance
# import inputs.detections_2d as detections_2d


# def write_to_mot_file(frame_name: str, predicted_instances: Iterable[FusedInstance],
#                       mot_3d_file: IO,
#                       mot_2d_from_3d_only_file: Optional[IO]) -> None:
#     mot_3d_results_str, mot_2d_results_str = "", ""
#     tracking_3d_format = "%d %d %s 0 0 %f -1 -1 -1 -1 %f %f %f %f %f %f %f %f\n"
#     tracking_2d_format = "%d %d %s 0 0 -10 %f %f %f %f -1 -1 -1 -1000 -1000 -1000 -10 %f\n"

#     for instance in predicted_instances:
#         if not instance.report_mot:
#             continue

#         assert instance.class_id is not None
#         track_type = detections_2d.SEG_TO_TRACK_CLASS[instance.class_id]

#         bbox3d_coords = instance.coordinates_3d
#         if bbox3d_coords is not None:
#             bbox3d = instance.bbox3d

#             res_3d = (tracking_3d_format % (int(frame_name), instance.track_id, track_type, bbox3d.obs_angle,
#                                             bbox3d_coords[0], bbox3d_coords[1], bbox3d_coords[2],
#                                             bbox3d_coords[3], bbox3d_coords[4], bbox3d_coords[5], bbox3d_coords[6], bbox3d.confidence))
#             mot_3d_results_str += res_3d

#         if mot_2d_from_3d_only_file is not None:
#             bbox2d = instance.projected_bbox_3d
#             if bbox2d is not None:
#                 res_2d = (tracking_2d_format % (int(frame_name), instance.track_id, track_type,
#                                                 bbox2d[0], bbox2d[1], bbox2d[2], bbox2d[3], instance.bbox3d.confidence))
#                 mot_2d_results_str += res_2d

#     mot_3d_file.write(mot_3d_results_str)
#     if mot_2d_from_3d_only_file is not None:
#         mot_2d_from_3d_only_file.write(mot_2d_results_str)


# from typing import Optional, IO, Mapping, Any, Iterable, List
# from objects.fused_instance import FusedInstance
# import inputs.detections_2d as detections_2d
# import logging

# logging.basicConfig(level=logging.INFO)

# def write_to_mot_file(frame_name: str, predicted_instances: Iterable[FusedInstance],
#                      mot_3d_file: IO,
#                      mot_2d_from_3d_only_file: Optional[IO]) -> None:
#     mot_3d_results_str, mot_2d_results_str = "", ""
#     tracking_3d_format = "%d %d %s 0 0 %f -1 -1 -1 -1 %f %f %f %f %f %f %f %f\n"
#     tracking_2d_format = "%d %d %s 0 0 -10 %f %f %f %f -1 -1 -1 -1000 -1000 -1000 -10 %f\n"

#     for instance in predicted_instances:
#         if not instance.report_mot:
#             continue

#         try:
#             assert instance.class_id is not None
#             track_type = detections_2d.SEG_TO_TRACK_CLASS.get(instance.class_id, 'Unknown')

#             bbox3d_coords = instance.coordinates_3d
#             if bbox3d_coords is not None:
#                 bbox3d = instance.bbox3d
                
#                 # Validate all required values are present
#                 required_values = [
#                     bbox3d.obs_angle,
#                     *bbox3d_coords[:7],  # x,y,z,rotation,l,w,h
#                     bbox3d.confidence
#                 ]
                
#                 if any(v is None for v in required_values):
#                     logging.warning(f"Skipping instance {instance.track_id} in frame {frame_name} due to None values")
#                     continue

#                 res_3d = tracking_3d_format % (
#                     int(frame_name), instance.track_id, track_type,
#                     bbox3d.obs_angle or 0.0,  # Default to 0 if None
#                     bbox3d_coords[0] or 0.0,
#                     bbox3d_coords[1] or 0.0,
#                     bbox3d_coords[2] or 0.0,
#                     bbox3d_coords[3] or 0.0,
#                     bbox3d_coords[4] or 0.0,
#                     bbox3d_coords[5] or 0.0,
#                     bbox3d_coords[6] or 0.0,
#                     bbox3d.confidence or 1.0  # Default to 1.0 if None
#                 )
#                 mot_3d_results_str += res_3d

#             if mot_2d_from_3d_only_file is not None:
#                 bbox2d = instance.projected_bbox_3d
#                 if bbox2d is not None and None not in bbox2d and instance.bbox3d.confidence is not None:
#                     res_2d = tracking_2d_format % (
#                         int(frame_name), instance.track_id, track_type,
#                         bbox2d[0], bbox2d[1], bbox2d[2], bbox2d[3],
#                         instance.bbox3d.confidence
#                     )
#                     mot_2d_results_str += res_2d

#         except Exception as e:
#             logging.error(f"Error processing instance {instance.track_id} in frame {frame_name}: {str(e)}")
#             continue

#     mot_3d_file.write(mot_3d_results_str)
#     if mot_2d_from_3d_only_file is not None:
#         mot_2d_from_3d_only_file.write(mot_2d_results_str)


from typing import Optional, IO, Iterable
from objects.fused_instance import FusedInstance
import inputs.detections_2d as detections_2d
import logging
import os
import math

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

def _safe(v, default=0.0):
    # Accepts None and NaN → default
    try:
        return default if (v is None or (isinstance(v, float) and math.isnan(v))) else v
    except Exception:
        return default

def write_to_mot_file(frame_name: str,
                      predicted_instances: Iterable[FusedInstance],
                      mot_3d_file: IO,
                      mot_2d_from_3d_only_file: Optional[IO]) -> None:
    mot_3d_results_str, mot_2d_results_str = "", ""
    tracking_3d_format = "%d %d %s 0 0 %f -1 -1 -1 -1 %f %f %f %f %f %f %f %f\n"
    tracking_2d_format = "%d %d %s 0 0 -10 %f %f %f %f -1 -1 -1 -1000 -1000 -1000 -10 %f\n"

    debug = os.getenv("AURA_MOT_DEBUG") == "1"
    skipped_count = 0

    for instance in predicted_instances:
        if not getattr(instance, "report_mot", True):
            continue

        try:
            if instance.class_id is None:
                skipped_count += 1
                if debug:
                    logger.warning(f"[{frame_name}] Skip: class_id=None (track {getattr(instance,'track_id',-1)})")
                continue

            track_type = detections_2d.SEG_TO_TRACK_CLASS.get(instance.class_id, 'Unknown')

            # -------- 3D write --------
            coords = getattr(instance, "coordinates_3d", None)
            bbox3d = getattr(instance, "bbox3d", None)
            if coords is not None and bbox3d is not None and len(coords) >= 7:
                # Fill with safe defaults rather than skipping outright
                obs = _safe(getattr(bbox3d, "obs_angle", 0.0), 0.0)
                x, y, z, ry, l, w, h = (_safe(coords[i], 0.0) for i in range(7))
                conf = _safe(getattr(bbox3d, "confidence", 1.0), 1.0)

                res_3d = tracking_3d_format % (
                    int(frame_name), getattr(instance, "track_id", -1), track_type,
                    obs, x, y, z, ry, l, w, h, conf
                )
                mot_3d_results_str += res_3d
            else:
                # No usable 3D → count as skip (it may still have 2D)
                skipped_count += 1
                if debug:
                    logger.warning(f"[{frame_name}] Skip 3D for track {getattr(instance,'track_id',-1)} "
                                   f"(coords or bbox3d missing/short)")

            # -------- 2D write from 3D projection (optional file) --------
            if mot_2d_from_3d_only_file is not None and bbox3d is not None:
                bbox2d = getattr(instance, "projected_bbox_3d", None)
                if bbox2d is not None and all(v is not None for v in bbox2d):
                    conf2d = _safe(getattr(bbox3d, "confidence", 1.0), 1.0)
                    x1, y1, x2, y2 = (float(bbox2d[0]), float(bbox2d[1]),
                                      float(bbox2d[2]), float(bbox2d[3]))
                    res_2d = tracking_2d_format % (
                        int(frame_name), getattr(instance, "track_id", -1), track_type,
                        x1, y1, x2, y2, conf2d
                    )
                    mot_2d_results_str += res_2d

        except Exception as e:
            logger.error(f"[{frame_name}] Error on track {getattr(instance,'track_id','?')}: {e}")
            continue

    # Write once per frame
    mot_3d_file.write(mot_3d_results_str)
    if mot_2d_from_3d_only_file is not None:
        mot_2d_from_3d_only_file.write(mot_2d_results_str)

    # One summary line instead of many warnings
    if skipped_count and not debug:
        logger.info(f"[{frame_name}] Skipped {skipped_count} instances with incomplete fields")
