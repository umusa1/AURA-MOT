import numpy as np

from utils.utils_geometry import (iou_3d_from_corners, box_2d_overlap_union,
                                  tracking_center_distance_2d, tracking_distance_2d_dims, tracking_distance_2d_full)


def iou_bbox_3d_matrix(detections, predictions, detections_dims, predictions_dims):
    return generic_similarity_matrix_two_args(detections, predictions,
                                              detections_dims, predictions_dims, iou_3d_from_corners)


def distance_2d_matrix(centers_0, centers_1):
    return generic_similarity_matrix(centers_0, centers_1, tracking_center_distance_2d)


def distance_2d_dims_matrix(coords_0, coords_1):
    return generic_similarity_matrix(coords_0, coords_1, tracking_distance_2d_dims)


def distance_2d_full_matrix(coords_0, coords_1):
    return generic_similarity_matrix(coords_0, coords_1, tracking_distance_2d_full)


def iou_bbox_2d_matrix(det_bboxes, seg_bboxes):
    return generic_similarity_matrix(det_bboxes, seg_bboxes, box_2d_overlap_union)


def generic_similarity_matrix(list_0, list_1, similarity_function):
    matrix = np.zeros((len(list_0), len(list_1)), dtype=np.float32)
    for i, element_0 in enumerate(list_0):
        for j, element_1 in enumerate(list_1):
            matrix[i, j] = similarity_function(element_0, element_1)
    return matrix


def generic_similarity_matrix_two_args(list_0, list_1, attrs_0, attrs_1, similarity_function):
    matrix = np.zeros((len(list_0), len(list_1)), dtype=np.float32)
    for i, element_0 in enumerate(list_0):
        for j, element_1 in enumerate(list_1):
            matrix[i, j] = similarity_function(element_0, element_1, attrs_0[i], attrs_1[j])
    return matrix


# -----------------------------
# Mahalanobis + hybrid 3D cost
# -----------------------------
import numpy as np

_CHI2_3D_95 = 7.815  # chi-square threshold for 3 DOF (x,y,z) at ~95%

def mahalanobis_sq_3d(det_xyz, mean_state, cov_state, H=None, R=None):
    """
    det_xyz: (3,) measurement in ego/world coords
    mean_state: (n,) KF mean (assumed [x,y,z,...])
    cov_state: (n,n) KF covariance
    H: optional measurement matrix; if None, selects first 3 states as position
    R: optional measurement noise (3,3)
    Returns squared Mahalanobis distance.
    """
    n = mean_state.shape[0]
    if H is None:
        H = np.zeros((3, n), dtype=np.float32)
        H[0, 0] = H[1, 1] = H[2, 2] = 1.0
    z_pred = H @ mean_state
    S = H @ cov_state @ H.T
    if R is not None:
        S = S + R
    v = det_xyz - z_pred
    try:
        Sinv = np.linalg.inv(S)
    except np.linalg.LinAlgError:
        Sinv = np.linalg.pinv(S)
    return float(v.T @ Sinv @ v)

def _bev_iou_rect_matrix(rects_a, rects_b):
    """
    IoU for axis-aligned BEV rectangles given arrays shaped (N,4)/(M,4)
    with [xmin, zmin, xmax, zmax] (x along width, z along length).
    """
    N, M = len(rects_a), len(rects_b)
    if N == 0 or M == 0:
        return np.zeros((N, M), dtype=np.float32)
    A = rects_a.astype(np.float32)
    B = rects_b.astype(np.float32)
    xA = np.maximum(A[:, None, 0], B[None, :, 0])
    zA = np.maximum(A[:, None, 1], B[None, :, 1])
    xB = np.minimum(A[:, None, 2], B[None, :, 2])
    zB = np.minimum(A[:, None, 3], B[None, :, 3])
    inter = np.clip(xB - xA, 0, None) * np.clip(zB - zA, 0, None)
    area_a = (A[:, 2] - A[:, 0]) * (A[:, 3] - A[:, 1])
    area_b = (B[:, 2] - B[:, 0]) * (B[:, 3] - B[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    union = np.clip(union, 1e-6, None)
    return inter / union


def build_cost_3d_maha_hybrid(tracks, dets,
                               lam=0.5,              # weight on Mahalanobis; (1-lam) on geometry
                               chi2_gate=_CHI2_3D_95,
                               use_bev_iou=True,
                               lam_per_class=None,   # dict {class_id: lam} overrides lam per track
                               class_id=None,        # current class being associated
                               diagnostic_rows=None,
                               detection_minima=None):
    """
    Hybrid cost for 3D association with Mahalanobis gating.
    tracks: list of objects exposing .mean (n,), .cov (n,n), and .bev_rect (4,)
    dets:   list of objects exposing .xyz (3,) and .bev_rect (4,) if use_bev_iou=True
    lam_per_class: optional dict {class_id: float} for per-class blend weights
    class_id: current class id being associated; used to look up lam_per_class
    Returns: cost matrix (T,D) with np.inf for gated-out pairs.
    """
    T, D = len(tracks), len(dets)
    if T == 0 or D == 0:
        return np.zeros((T, D), dtype=np.float32)

    # Resolve effective lambda: per-class override > argument > default
    if lam_per_class is not None and class_id is not None and class_id in lam_per_class:
        effective_lam = float(lam_per_class[class_id])
    else:
        effective_lam = float(lam)

    maha = np.zeros((T, D), dtype=np.float32)
    collect_raw = diagnostic_rows is not None or detection_minima is not None
    raw_d2 = np.zeros((T, D), dtype=np.float64) if collect_raw else None
    for i in range(T):
        mi = tracks[i].mean
        Pi = tracks[i].cov
        for j in range(D):
            d2 = mahalanobis_sq_3d(dets[j].xyz, mi, Pi, H=None, R=None)
            if raw_d2 is not None:
                raw_d2[i, j] = d2
            maha[i, j] = np.inf if d2 > chi2_gate else (d2 / chi2_gate)

    if detection_minima is not None and raw_d2.size:
        detection_minima.extend(np.min(raw_d2, axis=0).astype(float).tolist())

    if use_bev_iou:
        trk_bev = np.stack([t.bev_rect for t in tracks], axis=0) if T else np.zeros((0, 4), np.float32)
        det_bev = np.stack([d.bev_rect for d in dets],   axis=0) if D else np.zeros((0, 4), np.float32)
        iou = _bev_iou_rect_matrix(trk_bev, det_bev)
        geom = 1.0 - iou  # lower is better
    else:
        # Fallback: Euclidean distance on (x,z) normalized by a radius
        trk_xz = np.stack([[t.mean[0], t.mean[2]] for t in tracks], axis=0) if T else np.zeros((0, 2), np.float32)
        det_xz = np.stack([[d.xyz[0], d.xyz[2]] for d in dets],   axis=0) if D else np.zeros((0, 2), np.float32)
        dist = np.linalg.norm(trk_xz[:, None, :] - det_xz[None, :, :], axis=-1)
        geom = np.clip(dist / 10.0, 0.0, 1.0)

    if diagnostic_rows is not None:
        for i in range(T):
            mean = np.asarray(tracks[i].mean, dtype=np.float64)
            cov = np.asarray(tracks[i].cov, dtype=np.float64)
            projected_cov = cov[:3, :3]
            for j in range(D):
                residual = np.asarray(dets[j].xyz, dtype=np.float64) - mean[:3]
                d2 = float(raw_d2[i, j])
                diagnostic_rows.append({
                    "class_id": class_id,
                    "track_index": i,
                    "track_id": getattr(tracks[i], "id", i),
                    "evaluation_track_id": getattr(tracks[i], "evaluation_id", ""),
                    "detection_index": j,
                    "track_age": getattr(tracks[i], "age_total", ""),
                    "track_hits": getattr(tracks[i], "hits", ""),
                    "track_time_since_update": getattr(tracks[i], "time_since_update", ""),
                    "detection_confidence": getattr(dets[j], "confidence", ""),
                    "track_pred_x": float(mean[0]),
                    "track_pred_y": float(mean[1]),
                    "track_pred_z": float(mean[2]),
                    "detection_x": float(dets[j].xyz[0]),
                    "detection_y": float(dets[j].xyz[1]),
                    "detection_z": float(dets[j].xyz[2]),
                    "residual_x": float(residual[0]),
                    "residual_y": float(residual[1]),
                    "residual_z": float(residual[2]),
                    "s_xx": float(projected_cov[0, 0]),
                    "s_xy": float(projected_cov[0, 1]),
                    "s_xz": float(projected_cov[0, 2]),
                    "s_yy": float(projected_cov[1, 1]),
                    "s_yz": float(projected_cov[1, 2]),
                    "s_zz": float(projected_cov[2, 2]),
                    "d2_projected_covariance": d2,
                    "chi2_gate": float(chi2_gate),
                    "passed_gate": int(d2 <= chi2_gate),
                    "bev_iou": float(iou[i, j]) if use_bev_iou else "",
                    "effective_lambda": effective_lam,
                    "hybrid_cost": (
                        float(effective_lam * (d2 / chi2_gate) +
                              (1.0 - effective_lam) * geom[i, j])
                        if d2 <= chi2_gate else ""
                    ),
                })

    # Combine (respect gating): per-class lam controls Mahalanobis vs geometry trade-off
    cost = np.where(np.isfinite(maha), effective_lam * maha + (1.0 - effective_lam) * geom, np.inf)
    return cost
