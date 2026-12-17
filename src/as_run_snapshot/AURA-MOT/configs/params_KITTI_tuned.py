# params.py
from typing import Mapping, Any, Dict, Tuple, Optional
import os

# =========================
# KITTI SPLITS (unchanged)
# =========================
TRAIN_SEQ = ['0000', '0001', '0003', '0004', '0005', '0009', '0011', '0012', '0015', '0017', '0019', '0020']
VAL_SEQ   = ['0002', '0006', '0007', '0008', '0010', '0013', '0014', '0016', '0018']
TRACK_VAL_SEQ = ['0016', '0017', '0018', '0019', '0020']
BOTH_VAL_SEQ = [
    '0001', '0002', '0006', '0007', '0008', '0010',
    '0012', '0013', '0014', '0015', '0016', '0018', '0019'
]

def build_params_dict(
    det_scores, seg_scores, max_ages, min_hits, max_age_2d,
    fusion_iou_threshold, fusion_mode="bbox", is_angular=False,
    compensate_ego=True, first_matching_method='iou_3d',
    iou_3d_threshold=None, thresholds_per_class={},
    second_matching_method='iou', leftover_matching_thres=0.01,
    use_hungarian=True
) -> Dict[str, Any]:
    assert ((iou_3d_threshold is not None) ^ bool(thresholds_per_class)), \
        "Set exactly one of iou_3d_threshold or thresholds_per_class"
    return {
        "det_scores": det_scores, "seg_scores": seg_scores,
        "fusion_iou_threshold": fusion_iou_threshold,
        "max_ages": max_ages, "min_hits": min_hits,
        "fusion_mode": fusion_mode, "is_angular": is_angular,
        "compensate_ego": compensate_ego,
        "first_matching_method": first_matching_method,
        "iou_3d_threshold": iou_3d_threshold,
        "leftover_matching_thres": leftover_matching_thres,
        "second_matching_method": second_matching_method,
        "thresholds_per_class": thresholds_per_class,
        "max_age_2d": max_age_2d, "use_hungarian": use_hungarian,
    }

def _fmt_tuple(x):
    return "_".join(str(i) for i in x)

def variant_name_from_params(params):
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
    bytetrack = params.get("bytetrack", None)
    bt_str = 'bt_ON' if bytetrack else 'bt_OFF'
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
# KITTI BEST PARAMS
# =========================
KITTI_BEST_PARAMS = build_params_dict(
    max_ages=(5, 12), min_hits=(2, 3),
    det_scores=(0.0, 0.0), seg_scores=(0.0, 0.0),
    fusion_iou_threshold=(0.30, 0.20),
    first_matching_method="maha_hybrid",
    iou_3d_threshold=0.0, thresholds_per_class={},
    max_age_2d=(5, 12), leftover_matching_thres=0.3,
    compensate_ego=True, use_hungarian=True,
)
KITTI_BEST_PARAMS["maha_lambda"] = 0.6
KITTI_BEST_PARAMS["maha_lambda_per_class"] = {0: 0.6, 1: 0.75}
KITTI_BEST_PARAMS["chi2_gate"] = 7.815
KITTI_BEST_PARAMS["maha_use_bev_iou"] = True
KITTI_BEST_PARAMS["bytetrack"] = {
    "sigma_high": 0.60, "sigma_low": 0.10,
    "iou_high": (0.30, 0.20), "iou_low": (0.15, 0.12),
}
KITTI_BEST_PARAMS["det_source"] = "centerpoint_yolo12"

# ── Edge-AURA: Attention hybrid variant ──────────────────
ATTN_HYBRID_PARAMS = KITTI_BEST_PARAMS.copy()
ATTN_HYBRID_PARAMS["first_matching_method"] = "attn_hybrid"
ATTN_HYBRID_PARAMS["maha_lambda"] = 0.4   # alpha: Mahalanobis weight
ATTN_HYBRID_PARAMS["attn_gamma"]  = 0.2   # gamma: attention weight
# beta (BEV IoU) = 1 - alpha - gamma = 0.4 automatically

# ── Edge-AURA: Relational attention (fully learned cost, AURA-MOT+) ─────
RELATIONAL_ATTN_PARAMS = KITTI_BEST_PARAMS.copy()
RELATIONAL_ATTN_PARAMS["first_matching_method"] = "relational_attn"
RELATIONAL_ATTN_PARAMS["relational_affinity_min"] = 0.3
RELATIONAL_ATTN_PARAMS["seg_source"] = "yolo12_val"

KITTI_BEST_PARAMS["seg_source"] = "yolo12_val"

# Tuned profiles
PEDBOOST_PARAMS = KITTI_BEST_PARAMS.copy()
PEDBOOST_PARAMS.update({
    "max_ages": (6, 16), "max_age_2d": (6, 16), "min_hits": (2, 4),
    "fusion_iou_threshold": (0.32, 0.24), "leftover_matching_thres": 0.20, "chi2_gate": 9.348,
})
PEDBOOST_PARAMS["maha_lambda_per_class"] = {0: 0.58, 1: 0.72}
PEDBOOST_PARAMS["bytetrack"] = {
    "sigma_high": 0.60, "sigma_low": 0.10,
    "iou_high": (0.32, 0.24), "iou_low": (0.16, 0.13),
}

CARSAFE_PARAMS = KITTI_BEST_PARAMS.copy()
CARSAFE_PARAMS.update({
    "max_ages": (6, 14), "max_age_2d": (6, 14), "min_hits": (3, 4),
    "fusion_iou_threshold": (0.35, 0.22), "leftover_matching_thres": 0.18, "chi2_gate": 5.991,
})
CARSAFE_PARAMS["maha_lambda_per_class"] = {0: 0.55, 1: 0.72}
CARSAFE_PARAMS["bytetrack"] = {
    "sigma_high": 0.62, "sigma_low": 0.12,
    "iou_high": (0.35, 0.22), "iou_low": (0.18, 0.12),
}

BALANCED_PARAMS = KITTI_BEST_PARAMS.copy()
BALANCED_PARAMS.update({
    "max_ages": (6, 15), "max_age_2d": (6, 15), "min_hits": (3, 4),
    "fusion_iou_threshold": (0.33, 0.23), "leftover_matching_thres": 0.20, "chi2_gate": 7.815,
})
BALANCED_PARAMS["maha_lambda_per_class"] = {0: 0.58, 1: 0.73}
BALANCED_PARAMS["bytetrack"] = {
    "sigma_high": 0.60, "sigma_low": 0.10,
    "iou_high": (0.33, 0.23), "iou_low": (0.16, 0.125),
}

OPTIMIZED_PARAMS = KITTI_BEST_PARAMS.copy()
OPTIMIZED_PARAMS.update({
    "max_ages": (6, 15), "min_hits": (2, 2),
    "fusion_iou_threshold": (0.35, 0.15), "chi2_gate": 7.815,
})
OPTIMIZED_PARAMS["maha_lambda_per_class"] = {0: 0.65, 1: 0.45}
OPTIMIZED_PARAMS["bytetrack"] = {
    "sigma_high": 0.4, "sigma_low": 0.1,
    "iou_high": (0.1, 0.1), "iou_low": (0.1, 0.1),
}

SOTA_CHASER_PARAMS = KITTI_BEST_PARAMS.copy()
SOTA_CHASER_PARAMS.update({
    "max_ages": (6, 25), "min_hits": (2, 2),
    "fusion_iou_threshold": (0.35, 0.10), "chi2_gate": 12.0,
})
SOTA_CHASER_PARAMS["maha_lambda_per_class"] = {0: 0.65, 1: 0.25}
SOTA_CHASER_PARAMS["bytetrack"] = {
    "sigma_high": 0.35, "sigma_low": 0.1,
    "iou_high": (0.30, 0.20), "iou_low": (0.15, 0.10),
}

CHI2_GATE_VALUES = [3.00, 5.991, 7.815, 9.348, 12.00, 15.00]

def get_params_for_threshold(base, chi2_gate):
    p = base.copy()
    p["chi2_gate"] = float(chi2_gate)
    return p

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
elif PROFILE == "RELATIONAL_ATTN":
    ACTIVE_PARAMS = RELATIONAL_ATTN_PARAMS
elif PROFILE == "ATTN_HYBRID":
    ACTIVE_PARAMS = ATTN_HYBRID_PARAMS
else:
    ACTIVE_PARAMS = KITTI_BEST_PARAMS

_chi = os.getenv("EAGER_CHI2_GATE", None)
if _chi is not None:
    try:
        ACTIVE_PARAMS["chi2_gate"] = float(_chi)
    except ValueError:
        pass

_lam_car = os.getenv("EAGER_LAM_CAR", None)
_lam_ped = os.getenv("EAGER_LAM_PED", None)
if _lam_car is not None:
    try:
        ACTIVE_PARAMS["maha_lambda_per_class"][0] = float(_lam_car)
    except ValueError:
        pass
if _lam_ped is not None:
    try:
        ACTIVE_PARAMS["maha_lambda_per_class"][1] = float(_lam_ped)
    except ValueError:
        pass

_csv = os.getenv("EAGER_CODESIGN_CSV", None)
_seq = os.getenv("EAGER_CODESIGN_SEQ", None)
if _csv is not None:
    ACTIVE_PARAMS["codesign"] = {"csv_path": _csv, "sequence": _seq or ""}

def get_active_params():
    return ACTIVE_PARAMS

def get_active_variant_name():
    return variant_name_from_params(ACTIVE_PARAMS)

# =========================
# NuScenes Best Params
# =========================
NUSCENES_BEST_PARAMS = build_params_dict(
    max_ages=(0, 7, 7, 7, 7, 7, 7, 7),
    min_hits=(0, 1, 1, 1, 1, 1, 1, 1),
    det_scores=(0, 0, 0, 0, 0, 0, 0, 0),
    seg_scores=(0, 0, 0, 0, 0, 0, 0, 0),
    fusion_iou_threshold=(0.0, 0.3, 0.3, 0.3, 0.3, 0.3, 0.01, 0.3),
    first_matching_method="maha_hybrid",
    iou_3d_threshold=0.0,
    thresholds_per_class={},
    max_age_2d=(0, 4, 5, 3, 5, 5, 4, 4),
    leftover_matching_thres=0.5,
    compensate_ego=False
)
NUSCENES_BEST_PARAMS["maha_lambda"] = 0.6
NUSCENES_BEST_PARAMS["maha_lambda_per_class"] = {1: 0.6, 2: 0.75}
NUSCENES_BEST_PARAMS["chi2_gate"] = 15.0
NUSCENES_BEST_PARAMS["maha_use_bev_iou"] = True
