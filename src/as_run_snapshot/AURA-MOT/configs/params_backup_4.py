# # params.py
# from typing import Mapping, Any, Dict, Tuple, Optional
# import os

# # =========================
# # KITTI SPLITS (unchanged)
# # =========================
# # Object detection splits
# TRAIN_SEQ = ['0000', '0001', '0003', '0004', '0005', '0009', '0011', '0012', '0015', '0017', '0019', '0020']
# VAL_SEQ   = ['0002', '0006', '0007', '0008', '0010', '0013', '0014', '0016', '0018']

# # Tracking val split, others are train
# # TRACK_VAL_SEQ = ['0001', '0006', '0008', '0010', '0012', '0013', '0014', '0015', '0016', '0018', '0019']
# TRACK_VAL_SEQ = ['0016', '0017', '0018', '0019', '0020']

# BOTH_VAL_SEQ = [
#     '0001', '0002', '0006', '0007', '0008', '0010',
#     '0012', '0013', '0014', '0015', '0016', '0018', '0019'
# ]

# # =========================================================
# # Param builder & naming helpers (extendable, type-safe-ish)
# # =========================================================
# def build_params_dict(
#     det_scores: Tuple[float, float],
#     seg_scores: Tuple[float, float],
#     max_ages: Tuple[int, int],
#     min_hits: Tuple[int, int],
#     max_age_2d: Tuple[int, int],
#     fusion_iou_threshold: Tuple[float, float],
#     fusion_mode: str = "bbox",
#     is_angular: bool = False,
#     compensate_ego: bool = True,
#     first_matching_method: str = "iou_3d",
#     iou_3d_threshold: Optional[float] = None,
#     thresholds_per_class: Dict[int, float] = {},
#     second_matching_method: str = "iou",
#     leftover_matching_thres: float = 0.01,
#     use_hungarian: bool = True
# ) -> Dict[str, Any]:

#     # Exactly one of (iou_3d_threshold, thresholds_per_class) should be set
#     assert ((iou_3d_threshold is not None) ^ bool(thresholds_per_class)), \
#         "Set exactly one of iou_3d_threshold or thresholds_per_class"

#     return {
#         "det_scores": det_scores,                     # score thresholds per class (car, ped)
#         "seg_scores": seg_scores,                     # semantic seg/conf thresholds per class
#         "fusion_iou_threshold": fusion_iou_threshold, # IoU thresholds per class for fusion pass
#         "max_ages": max_ages,                         # patience (3D) per class
#         "min_hits": min_hits,                         # confirm hits per class
#         "fusion_mode": fusion_mode,                   # bbox | mask (if supported)
#         "is_angular": is_angular,                     # use angular KF
#         "compensate_ego": compensate_ego,             # motion compensation
#         "first_matching_method": first_matching_method,  # e.g., maha_hybrid, iou_3d, dist_2d
#         "iou_3d_threshold": iou_3d_threshold,
#         "leftover_matching_thres": leftover_matching_thres,
#         "second_matching_method": second_matching_method,
#         "thresholds_per_class": thresholds_per_class,   # if using class-specific iou gates
#         "max_age_2d": max_age_2d,                       # patience (2D) per class
#         "use_hungarian": use_hungarian,                 # global toggle for Hungarian
#     }

# def _fmt_tuple(x: Tuple[Any, Any]) -> str:
#     return "_".join(str(i) for i in x)

# def variant_name_from_params(params: Mapping[str, Any]) -> str:
#     fusion_str = (
#         f'det_{_fmt_tuple(params["det_scores"])}'
#         f'_seg_{_fmt_tuple(params["seg_scores"])}'
#         f'_{params["fusion_mode"]}_{_fmt_tuple(params["fusion_iou_threshold"])}'
#     )
#     kf_str = f'{"akf" if params.get("is_angular", False) else "kf"}'
#     thresholds_per_class = params.get("thresholds_per_class", None)
#     thresholds_str = (
#         f'[{"_".join(str(i) for i in thresholds_per_class.values())}]'
#         if thresholds_per_class else str(params["iou_3d_threshold"])
#     )
#     first_matching_str = f'{params["first_matching_method"]}_{thresholds_str}_{params["leftover_matching_thres"]}'
#     max_age_str = f'a{_fmt_tuple(params["max_ages"])}'
#     min_hits_str = f'h{_fmt_tuple(params["min_hits"])}'
#     max_age_2_str = f'2d_age_{_fmt_tuple(params["max_age_2d"])}'
#     chi2_val = params.get("chi2_gate", "NA")
#     chi2_str = f'chi2_{chi2_val}'

#     # Short flags for optional modules
#     bytetrack = params.get("bytetrack", None)
#     bt_str = 'bt_ON' if bytetrack else 'bt_OFF'

#     # Optional per-class gates
#     chi2_pc = params.get("chi2_gate_per_class", None)
#     chi2pc_str = ''
#     if chi2_pc:
#         chi2pc_str = f'_chi2pc_[{chi2_pc.get(0,"")}_{chi2_pc.get(1,"")}]'

#     maha_lambda_pc = params.get("maha_lambda_per_class", None)
#     maha_str = ''
#     if maha_lambda_pc:
#         maha_str = f'_mlpc_[{maha_lambda_pc.get(0,"")}_{maha_lambda_pc.get(1,"")}]'

#     return f"{fusion_str}_{kf_str}_{first_matching_str}_{max_age_str}_{min_hits_str}_{max_age_2_str}_{chi2_str}_{bt_str}{chi2pc_str}{maha_str}"

# # =========================
# # Baseline (your current)
# # =========================
# KITTI_BEST_PARAMS = build_params_dict(
#     max_ages=(5, 12),            # car, ped
#     min_hits=(2, 3),             # confirm
#     det_scores=(0.0, 0.0),
#     seg_scores=(0.0, 0.0),
#     fusion_iou_threshold=(0.30, 0.20),

#     # Keep maha-hybrid and make IoU thresholds a no-op for it
#     first_matching_method="maha_hybrid",
#     iou_3d_threshold=0.0,         # dummy, not used by maha_hybrid
#     thresholds_per_class={},

#     max_age_2d=(5, 12),
#     leftover_matching_thres=0.3,
#     compensate_ego=True,
#     use_hungarian=True,
# )

# # Your advanced knobs (kept)
# KITTI_BEST_PARAMS["maha_lambda"] = 0.6
# KITTI_BEST_PARAMS["maha_lambda_per_class"] = {0: 0.6, 1: 0.75}  # car, ped
# KITTI_BEST_PARAMS["chi2_gate"] = 7.815                           # df=3 ~ 95%
# KITTI_BEST_PARAMS["maha_use_bev_iou"] = True

# # ByteTrack-style rescue defaults (kept)
# KITTI_BEST_PARAMS["bytetrack"] = {
#     "sigma_high": 0.60,
#     "sigma_low":  0.10,
#     "iou_high":   (0.30, 0.20),  # (car, ped)
#     "iou_low":    (0.15, 0.12),
# }

# # Sources (kept)
# KITTI_BEST_PARAMS["det_source"] = "centerpoint_yolo12"
# KITTI_BEST_PARAMS["seg_source"] = "yolo12_val"

# # =========================
# # New tuned profiles
# # =========================
# # Profile A: prioritize pedestrian HOTA/IDF1
# PEDBOOST_PARAMS = KITTI_BEST_PARAMS.copy()
# PEDBOOST_PARAMS.update({
#     "max_ages": (6, 16),
#     "max_age_2d": (6, 16),
#     "min_hits": (2, 4),
#     "fusion_iou_threshold": (0.32, 0.24),
#     "leftover_matching_thres": 0.20,
#     "chi2_gate": 9.348,  # a bit looser keeps ped tracks alive
# })
# PEDBOOST_PARAMS["maha_lambda_per_class"] = {0: 0.58, 1: 0.72}
# PEDBOOST_PARAMS["bytetrack"] = {
#     "sigma_high": 0.60,
#     "sigma_low":  0.10,
#     "iou_high":   (0.32, 0.24),
#     "iou_low":    (0.16, 0.13),
# }

# # Profile B: favor car stability/ID
# CARSAFE_PARAMS = KITTI_BEST_PARAMS.copy()
# CARSAFE_PARAMS.update({
#     "max_ages": (6, 14),
#     "max_age_2d": (6, 14),
#     "min_hits": (3, 4),
#     "fusion_iou_threshold": (0.35, 0.22),  # cars stricter, peds modest
#     "leftover_matching_thres": 0.18,
#     "chi2_gate": 5.991,  # tighter gate helps avoid cross-ID snaps
# })
# CARSAFE_PARAMS["maha_lambda_per_class"] = {0: 0.55, 1: 0.72}
# CARSAFE_PARAMS["bytetrack"] = {
#     "sigma_high": 0.62,
#     "sigma_low":  0.12,
#     "iou_high":   (0.35, 0.22),
#     "iou_low":    (0.18, 0.12),
# }

# # Profile C: balanced small lift for both classes
# BALANCED_PARAMS = KITTI_BEST_PARAMS.copy()
# BALANCED_PARAMS.update({
#     "max_ages": (6, 15),
#     "max_age_2d": (6, 15),
#     "min_hits": (3, 4),
#     "fusion_iou_threshold": (0.33, 0.23),
#     "leftover_matching_thres": 0.20,
#     "chi2_gate": 7.815,
# })
# BALANCED_PARAMS["maha_lambda_per_class"] = {0: 0.58, 1: 0.73}
# BALANCED_PARAMS["bytetrack"] = {
#     "sigma_high": 0.60,
#     "sigma_low":  0.10,
#     "iou_high":   (0.33, 0.23),
#     "iou_low":    (0.16, 0.125),
# }

# # Profile D: OPTIMIZED_FUSION
# # Goal: Boost Pedestrian Recall (MOTA) and Hold Tracks Longer (HOTA)
# OPTIMIZED_PARAMS = KITTI_BEST_PARAMS.copy()
# OPTIMIZED_PARAMS.update({
#     # Max Age: Increase to 15 (approx 1.5 sec) to bridge long occlusions
#     "max_ages": (6, 15),
    
#     # Min Hits: Decrease Pedestrian (index 1) to 2. 
#     # Since we added the "Smart Confirmation" logic in tracks.py, 
#     # we can safely lower this to capture Peds earlier without adding False Positives.
#     "min_hits": (2, 2),
    
#     # Fusion IoU: Loosen Pedestrian IoU to 0.15. 
#     # 3D projection often misaligns slightly; this helps fuse more often.
#     "fusion_iou_threshold": (0.35, 0.15),
    
#     # Gating: Loosen to 9.0 (allows for 3-sigma deviation)
#     "chi2_gate": 7.815,
# })

# # Class-specific Mahalanobis weights
# # Cars (0): Trust geometry (high lambda). Peds (1): Trust Overlap/IoU more (lower lambda)
# OPTIMIZED_PARAMS["maha_lambda_per_class"] = {0: 0.65, 1: 0.45} 

# # OPTIMIZED_PARAMS["bytetrack"] = {
# #     "sigma_high": 0.6,
# #     "sigma_low":  0.1,
# #     "iou_high":   (0.35, 0.25),
# #     # Tighter low-score matching (0.20) prevents the "Zombie Track" ID switches
# #     "iou_low":    (0.15, 0.20), 

# OPTIMIZED_PARAMS["bytetrack"] = {
#     "sigma_high": 0.4,
#     "sigma_low":  0.1,
#     "iou_high":   (0.1, 0.1),
#     # Tighter low-score matching (0.20) prevents the "Zombie Track" ID switches
#     "iou_low":    (0.1, 0.1), 
# }

# # =========================
# # χ² sweep helpers
# # =========================
# CHI2_GATE_VALUES = [3.00, 5.991, 7.815, 9.348, 12.00, 15.00]

# def get_params_for_threshold(base: Dict[str, Any], chi2_gate: float) -> Dict[str, Any]:
#     p = base.copy()
#     p["chi2_gate"] = float(chi2_gate)
#     return p

# # =========================
# # ENV overrides (quality-of-life)
# # =========================
# # Choose profile by env var: BASELINE | PEDBOOST | CARSAFE | BALANCED | OPTIMIZED
# PROFILE = os.getenv("EAGER_PROFILE", "BASELINE").upper()

# if PROFILE == "PEDBOOST":
#     ACTIVE_PARAMS = PEDBOOST_PARAMS
# elif PROFILE == "CARSAFE":
#     ACTIVE_PARAMS = CARSAFE_PARAMS
# elif PROFILE == "BALANCED":
#     ACTIVE_PARAMS = BALANCED_PARAMS
# elif PROFILE == "OPTIMIZED":
#     ACTIVE_PARAMS = OPTIMIZED_PARAMS
# else:
#     ACTIVE_PARAMS = KITTI_BEST_PARAMS  # BASELINE

# # Override chi2 gate from env if provided
# _chi = os.getenv("EAGER_CHI2_GATE", None)
# if _chi is not None:
#     try:
#         ACTIVE_PARAMS["chi2_gate"] = float(_chi)
#     except ValueError:
#         pass

# # Optional codesign logging helpers
# _csv = os.getenv("EAGER_CODESIGN_CSV", None)
# _seq = os.getenv("EAGER_CODESIGN_SEQ", None)
# if _csv is not None:
#     ACTIVE_PARAMS["codesign"] = {"csv_path": _csv, "sequence": _seq or ""}

# def get_active_params() -> Dict[str, Any]:
#     """Single accessor for the rest of the codebase."""
#     return ACTIVE_PARAMS

# # Also expose a human-friendly variant name for logging/paths
# def get_active_variant_name() -> str:
#     return variant_name_from_params(ACTIVE_PARAMS)


# params.py
from typing import Mapping, Any, Dict, Tuple, Optional
import os

# =========================
# KITTI SPLITS (unchanged)
# =========================
# Object detection splits
TRAIN_SEQ = ['0000', '0001', '0003', '0004', '0005', '0009', '0011', '0012', '0015', '0017', '0019', '0020']
VAL_SEQ   = ['0002', '0006', '0007', '0008', '0010', '0013', '0014', '0016', '0018']

# Tracking val split, others are train
# TRACK_VAL_SEQ = ['0001', '0006', '0008', '0010', '0012', '0013', '0014', '0015', '0016', '0018', '0019']
TRACK_VAL_SEQ = ['0016', '0017', '0018', '0019', '0020']

BOTH_VAL_SEQ = [
    '0001', '0002', '0006', '0007', '0008', '0010',
    '0012', '0013', '0014', '0015', '0016', '0018', '0019'
]

# =========================================================
# Param builder & naming helpers (extendable, type-safe-ish)
# =========================================================
def build_params_dict(
    det_scores: Tuple[float, float],
    seg_scores: Tuple[float, float],
    max_ages: Tuple[int, int],
    min_hits: Tuple[int, int],
    max_age_2d: Tuple[int, int],
    fusion_iou_threshold: Tuple[float, float],
    fusion_mode: str = "bbox",
    is_angular: bool = False,
    compensate_ego: bool = True,
    first_matching_method: str = "iou_3d",
    iou_3d_threshold: Optional[float] = None,
    thresholds_per_class: Dict[int, float] = {},
    second_matching_method: str = "iou",
    leftover_matching_thres: float = 0.01,
    use_hungarian: bool = True
) -> Dict[str, Any]:

    # Exactly one of (iou_3d_threshold, thresholds_per_class) should be set
    assert ((iou_3d_threshold is not None) ^ bool(thresholds_per_class)), \
        "Set exactly one of iou_3d_threshold or thresholds_per_class"

    return {
        "det_scores": det_scores,                     # score thresholds per class (car, ped)
        "seg_scores": seg_scores,                     # semantic seg/conf thresholds per class
        "fusion_iou_threshold": fusion_iou_threshold, # IoU thresholds per class for fusion pass
        "max_ages": max_ages,                         # patience (3D) per class
        "min_hits": min_hits,                         # confirm hits per class
        "fusion_mode": fusion_mode,                   # bbox | mask (if supported)
        "is_angular": is_angular,                     # use angular KF
        "compensate_ego": compensate_ego,             # motion compensation
        "first_matching_method": first_matching_method,  # e.g., maha_hybrid, iou_3d, dist_2d
        "iou_3d_threshold": iou_3d_threshold,
        "leftover_matching_thres": leftover_matching_thres,
        "second_matching_method": second_matching_method,
        "thresholds_per_class": thresholds_per_class,   # if using class-specific iou gates
        "max_age_2d": max_age_2d,                       # patience (2D) per class
        "use_hungarian": use_hungarian,                 # global toggle for Hungarian
    }

def _fmt_tuple(x: Tuple[Any, Any]) -> str:
    return "_".join(str(i) for i in x)

def variant_name_from_params(params: Mapping[str, Any]) -> str:
    fusion_str = (
        f'det_{_fmt_tuple(params["det_scores"])}'
        f'_seg_{_fmt_tuple(params["seg_scores"])}'
        f'_{params["fusion_mode"]}_{_fmt_tuple(params["fusion_iou_threshold"])}'
    )
    kf_str = f'{"akf" if params.get("is_angular", False) else "kf"}'
    thresholds_per_class = params.get("thresholds_per_class", None)
    thresholds_str = (
        f'[{"_".join(str(i) for i in thresholds_per_class.values())}]'
        if thresholds_per_class else str(params["iou_3d_threshold"])
    )
    first_matching_str = f'{params["first_matching_method"]}_{thresholds_str}_{params["leftover_matching_thres"]}'
    max_age_str = f'a{_fmt_tuple(params["max_ages"])}'
    min_hits_str = f'h{_fmt_tuple(params["min_hits"])}'
    max_age_2_str = f'2d_age_{_fmt_tuple(params["max_age_2d"])}'
    chi2_val = params.get("chi2_gate", "NA")
    chi2_str = f'chi2_{chi2_val}'

    # Short flags for optional modules
    bytetrack = params.get("bytetrack", None)
    bt_str = 'bt_ON' if bytetrack else 'bt_OFF'

    # Optional per-class gates
    chi2_pc = params.get("chi2_gate_per_class", None)
    chi2pc_str = ''
    if chi2_pc:
        chi2pc_str = f'_chi2pc_[{chi2_pc.get(0,"")}_{chi2_pc.get(1,"")}]'

    maha_lambda_pc = params.get("maha_lambda_per_class", None)
    maha_str = ''
    if maha_lambda_pc:
        maha_str = f'_mlpc_[{maha_lambda_pc.get(0,"")}_{maha_lambda_pc.get(1,"")}]'

    return f"{fusion_str}_{kf_str}_{first_matching_str}_{max_age_str}_{min_hits_str}_{max_age_2_str}_{chi2_str}_{bt_str}{chi2pc_str}{maha_str}"

# =========================
# Baseline (your current)
# =========================
KITTI_BEST_PARAMS = build_params_dict(
    max_ages=(5, 12),            # car, ped
    min_hits=(2, 3),             # confirm
    det_scores=(0.0, 0.0),
    seg_scores=(0.0, 0.0),
    fusion_iou_threshold=(0.30, 0.20),

    # Keep maha-hybrid and make IoU thresholds a no-op for it
    first_matching_method="maha_hybrid",
    iou_3d_threshold=0.0,         # dummy, not used by maha_hybrid
    thresholds_per_class={},

    max_age_2d=(5, 12),
    leftover_matching_thres=0.3,
    compensate_ego=True,
    use_hungarian=True,
)

# Your advanced knobs (kept)
KITTI_BEST_PARAMS["maha_lambda"] = 0.6
KITTI_BEST_PARAMS["maha_lambda_per_class"] = {0: 0.6, 1: 0.75}  # car, ped
KITTI_BEST_PARAMS["chi2_gate"] = 7.815                           # df=3 ~ 95%
KITTI_BEST_PARAMS["maha_use_bev_iou"] = True

# ByteTrack-style rescue defaults (kept)
KITTI_BEST_PARAMS["bytetrack"] = {
    "sigma_high": 0.60,
    "sigma_low":  0.10,
    "iou_high":   (0.30, 0.20),  # (car, ped)
    "iou_low":    (0.15, 0.12),
}

# Sources (kept)
KITTI_BEST_PARAMS["det_source"] = "centerpoint_yolo12"
KITTI_BEST_PARAMS["seg_source"] = "yolo12_val"

# =========================
# New tuned profiles
# =========================
# Profile A: prioritize pedestrian HOTA/IDF1
PEDBOOST_PARAMS = KITTI_BEST_PARAMS.copy()
PEDBOOST_PARAMS.update({
    "max_ages": (6, 16),
    "max_age_2d": (6, 16),
    "min_hits": (2, 4),
    "fusion_iou_threshold": (0.32, 0.24),
    "leftover_matching_thres": 0.20,
    "chi2_gate": 9.348,  # a bit looser keeps ped tracks alive
})
PEDBOOST_PARAMS["maha_lambda_per_class"] = {0: 0.58, 1: 0.72}
PEDBOOST_PARAMS["bytetrack"] = {
    "sigma_high": 0.60,
    "sigma_low":  0.10,
    "iou_high":   (0.32, 0.24),
    "iou_low":    (0.16, 0.13),
}

# Profile B: favor car stability/ID
CARSAFE_PARAMS = KITTI_BEST_PARAMS.copy()
CARSAFE_PARAMS.update({
    "max_ages": (6, 14),
    "max_age_2d": (6, 14),
    "min_hits": (3, 4),
    "fusion_iou_threshold": (0.35, 0.22),  # cars stricter, peds modest
    "leftover_matching_thres": 0.18,
    "chi2_gate": 5.991,  # tighter gate helps avoid cross-ID snaps
})
CARSAFE_PARAMS["maha_lambda_per_class"] = {0: 0.55, 1: 0.72}
CARSAFE_PARAMS["bytetrack"] = {
    "sigma_high": 0.62,
    "sigma_low":  0.12,
    "iou_high":   (0.35, 0.22),
    "iou_low":    (0.18, 0.12),
}

# Profile C: balanced small lift for both classes
BALANCED_PARAMS = KITTI_BEST_PARAMS.copy()
BALANCED_PARAMS.update({
    "max_ages": (6, 15),
    "max_age_2d": (6, 15),
    "min_hits": (3, 4),
    "fusion_iou_threshold": (0.33, 0.23),
    "leftover_matching_thres": 0.20,
    "chi2_gate": 7.815,
})
BALANCED_PARAMS["maha_lambda_per_class"] = {0: 0.58, 1: 0.73}
BALANCED_PARAMS["bytetrack"] = {
    "sigma_high": 0.60,
    "sigma_low":  0.10,
    "iou_high":   (0.33, 0.23),
    "iou_low":    (0.16, 0.125),
}

# Profile D: OPTIMIZED_FUSION
# Goal: Boost Pedestrian Recall (MOTA) and Hold Tracks Longer (HOTA)
OPTIMIZED_PARAMS = KITTI_BEST_PARAMS.copy()
OPTIMIZED_PARAMS.update({
    # Max Age: Increase to 15 (approx 1.5 sec) to bridge long occlusions
    "max_ages": (6, 15),
    
    # Min Hits: Decrease Pedestrian (index 1) to 2. 
    # Since we added the "Smart Confirmation" logic in tracks.py, 
    # we can safely lower this to capture Peds earlier without adding False Positives.
    "min_hits": (2, 2),
    
    # Fusion IoU: Loosen Pedestrian IoU to 0.15. 
    # 3D projection often misaligns slightly; this helps fuse more often.
    "fusion_iou_threshold": (0.35, 0.15),
    
    # Gating: Loosen to 9.0 (allows for 3-sigma deviation)
    "chi2_gate": 7.815,
})

# Class-specific Mahalanobis weights
# Cars (0): Trust geometry (high lambda). Peds (1): Trust Overlap/IoU more (lower lambda)
OPTIMIZED_PARAMS["maha_lambda_per_class"] = {0: 0.65, 1: 0.45} 

# OPTIMIZED_PARAMS["bytetrack"] = {
#     "sigma_high": 0.6,
#     "sigma_low":  0.1,
#     "iou_high":   (0.35, 0.25),
#     # Tighter low-score matching (0.20) prevents the "Zombie Track" ID switches
#     "iou_low":    (0.15, 0.20), 

OPTIMIZED_PARAMS["bytetrack"] = {
    "sigma_high": 0.4,
    "sigma_low":  0.1,
    "iou_high":   (0.1, 0.1),
    # Tighter low-score matching (0.20) prevents the "Zombie Track" ID switches
    "iou_low":    (0.1, 0.1), 
}

# Profile E: SOTA_CHASER
# Goal: Sacrifice a tiny bit of Precision (which is currently 100%) 
# to aggressively boost Recall and reduce Fragmentation.
SOTA_CHASER_PARAMS = KITTI_BEST_PARAMS.copy()
SOTA_CHASER_PARAMS.update({
    # Max Age: Increase Pedestrian memory to ~2.5 seconds (25 frames).
    # This bridges long occlusions where the 3D detector misses a few frames.
    "max_ages": (6, 25),
    
    # Min Hits: Keep low to initialize tracks quickly.
    "min_hits": (2, 2),
    
    # Fusion IoU: Loosen Pedestrian 2D-3D matching to 0.1.
    # 3D boxes projected to 2D are often slightly misaligned; this captures those edge cases.
    "fusion_iou_threshold": (0.35, 0.10),
    
    # Gating: Loosen to 12.0 (approx 99.5% confidence interval).
    # This prevents the tracker from "losing" a pedestrian just because they accelerated suddenly.
    "chi2_gate": 12.0,
})

# Class-specific Mahalanobis weights
# Cars (0): 0.65 (Unchanged, cars move predictably)
# Peds (1): 0.25 (Lowered significantly! We mostly ignore velocity and trust position/IoU)
SOTA_CHASER_PARAMS["maha_lambda_per_class"] = {0: 0.65, 1: 0.25} 

# ByteTrack: Aggressive low-score matching
SOTA_CHASER_PARAMS["bytetrack"] = {
    # Lower high-score threshold to catch weaker initial detections
    "sigma_high": 0.35, 
    "sigma_low":  0.1,
    
    # Very loose IoU for the "rescue" phase
    "iou_high":   (0.30, 0.20),
    "iou_low":    (0.15, 0.10), 
}

# =========================
# χ² sweep helpers
# =========================
CHI2_GATE_VALUES = [3.00, 5.991, 7.815, 9.348, 12.00, 15.00]

def get_params_for_threshold(base: Dict[str, Any], chi2_gate: float) -> Dict[str, Any]:
    p = base.copy()
    p["chi2_gate"] = float(chi2_gate)
    return p

# =========================
# ENV overrides (quality-of-life)
# =========================
# Choose profile by env var: BASELINE | PEDBOOST | CARSAFE | BALANCED | OPTIMIZED | SOTA_CHASER
PROFILE = os.getenv("EAGER_PROFILE", "BASELINE").upper()

if PROFILE == "PEDBOOST":
    ACTIVE_PARAMS = PEDBOOST_PARAMS
elif PROFILE == "CARSAFE":
    ACTIVE_PARAMS = CARSAFE_PARAMS
elif PROFILE == "BALANCED":
    ACTIVE_PARAMS = BALANCED_PARAMS
elif PROFILE == "OPTIMIZED":
    ACTIVE_PARAMS = OPTIMIZED_PARAMS
elif PROFILE == "SOTA_CHASER":
    ACTIVE_PARAMS = SOTA_CHASER_PARAMS
else:
    ACTIVE_PARAMS = KITTI_BEST_PARAMS  # BASELINE

# Override chi2 gate from env if provided
_chi = os.getenv("EAGER_CHI2_GATE", None)
if _chi is not None:
    try:
        ACTIVE_PARAMS["chi2_gate"] = float(_chi)
    except ValueError:
        pass

# Optional codesign logging helpers
_csv = os.getenv("EAGER_CODESIGN_CSV", None)
_seq = os.getenv("EAGER_CODESIGN_SEQ", None)
if _csv is not None:
    ACTIVE_PARAMS["codesign"] = {"csv_path": _csv, "sequence": _seq or ""}

def get_active_params() -> Dict[str, Any]:
    """Single accessor for the rest of the codebase."""
    return ACTIVE_PARAMS

# Also expose a human-friendly variant name for logging/paths
def get_active_variant_name() -> str:
    return variant_name_from_params(ACTIVE_PARAMS)
