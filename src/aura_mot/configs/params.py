# params.py
from typing import Mapping, Any, Dict, Tuple, Optional
import os

# =========================
# KITTI SPLITS (unchanged)
# =========================
TRAIN_SEQ = ['0000', '0001', '0003', '0004', '0005', '0009', '0011', '0012', '0015', '0017', '0019', '0020']
VAL_SEQ   = ['0002', '0006', '0007', '0008', '0010', '0013', '0014', '0016', '0018']
TRACK_VAL_SEQ = ['0000','0001','0002','0003','0004','0005','0006','0007','0008','0009','0010','0011','0012','0013','0014','0015','0016','0017','0018','0019','0020']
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
    if thresholds_per_class:
        _thr_str = "_".join(str(i) for i in thresholds_per_class.values())
        thresholds_str = f'[{_thr_str}]' if len(_thr_str) <= 20 else f'[thr{len(thresholds_per_class)}cls]'
    else:
        thresholds_str = str(params.get("iou_3d_threshold", 0.0))
    first_matching_str = f'{params["first_matching_method"]}_{thresholds_str}_{params["leftover_matching_thres"]}'
    max_age_str = f'a{_fmt_tuple(params["max_ages"])}'
    min_hits_str = f'h{_fmt_tuple(params["min_hits"])}'
    max_age_2_str = f'2d_age_{_fmt_tuple(params["max_age_2d"])}'
    chi2_val = params.get("chi2_gate", "NA")
    chi2_str = f'chi2_{chi2_val}'
    bytetrack = params.get("bytetrack", None)
    bt_str = 'bt_ON' if bytetrack else 'bt_OFF'
    byte_cfg = params.get("byte_stage2") or {}
    if byte_cfg.get("enabled", False):
        import hashlib, json
        fingerprint = hashlib.sha256(json.dumps(byte_cfg, sort_keys=True).encode()).hexdigest()[:6]
        bt_str = 'b2' + fingerprint
    chi2_pc = params.get("chi2_gate_per_class", None)
    chi2pc_str = ''
    if chi2_pc:
        chi2pc_str = f'_chi2pc_[{chi2_pc.get(0,"")}_{chi2_pc.get(1,"")}]'
    maha_lambda_pc = params.get("maha_lambda_per_class", None)
    maha_str = ''
    if maha_lambda_pc:
        maha_str = f'_mlpc_[{maha_lambda_pc.get(0,"")}_{maha_lambda_pc.get(1,"")}]'
    visual_cfg = params.get("visual_stage2") or {}
    visual_str = ""
    if visual_cfg.get("enabled", False):
        mode = visual_cfg.get("mode", "shadow")
        if mode == "rescue":
            classes = tuple(int(value) for value in visual_cfg.get("classes", (1, 2)))
            # r = audited car+pedestrian rescue; p = pedestrian-only rescue.
            scope = "p" if classes == (2,) else "r"
            visual_str = (f'_v2{scope}'
                          f'{int(round(100 * visual_cfg.get("cosine_min", 0.8)))}'
                          f'{int(round(100 * visual_cfg.get("candidate_iou_min", 0.05)))}'
                          f'{int(round(100 * visual_cfg.get("mutual_margin", 0.05)))}')
        else:
            visual_str = '_v2s'
    return f"{fusion_str}_{kf_str}_{first_matching_str}_{max_age_str}_{min_hits_str}_{max_age_2_str}_{chi2_str}_{bt_str}{chi2pc_str}{maha_str}{visual_str}"

# =========================
# KITTI BEST PARAMS
# =========================
KITTI_BEST_PARAMS = build_params_dict(
    max_ages=(5, 12), min_hits=(2, 3),
    det_scores=(0.0, 0.0), seg_scores=(0.0, 0.0),
    fusion_iou_threshold=(0.30, 0.20),
    first_matching_method="dist_2d_full",
    iou_3d_threshold=0.1, thresholds_per_class={},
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

# ── Edge-AURA: Attention hybrid variant ──────────────────
ATTN_HYBRID_PARAMS = KITTI_BEST_PARAMS.copy()
ATTN_HYBRID_PARAMS["first_matching_method"] = "attn_hybrid"
ATTN_HYBRID_PARAMS["maha_lambda"] = 0.4
ATTN_HYBRID_PARAMS["attn_gamma"]  = 0.2

# MAHA_HYBRID baseline (mirrors params_KITTI_tuned)
MAHA_HYBRID_PARAMS = KITTI_BEST_PARAMS.copy()
MAHA_HYBRID_PARAMS["first_matching_method"] = "maha_hybrid"
MAHA_HYBRID_PARAMS["maha_lambda"] = 0.6
MAHA_HYBRID_PARAMS["maha_lambda_per_class"] = {0: 0.6, 1: 0.75}

# ── Edge-AURA: Relational attention (fully learned cost, AURA-MOT+) ─────
RELATIONAL_ATTN_PARAMS = MAHA_HYBRID_PARAMS.copy()
RELATIONAL_ATTN_PARAMS["first_matching_method"] = "relational_attn"
RELATIONAL_ATTN_PARAMS["relational_affinity_min"] = float(os.getenv("REL_AFF_MIN", 0.3))

# ── Edge-AURA: conservative hybrid (geometry gates, learned term re-ranks) ──
MAHA_RELATIONAL_PARAMS = MAHA_HYBRID_PARAMS.copy()
MAHA_RELATIONAL_PARAMS["first_matching_method"] = "maha_relational"
MAHA_RELATIONAL_PARAMS["maha_rel_alpha"] = float(os.getenv("MR_ALPHA", 0.4))
MAHA_RELATIONAL_PARAMS["maha_rel_gamma"] = float(os.getenv("MR_GAMMA", 0.2))
MAHA_RELATIONAL_PARAMS["maha_rel_beta"]  = max(0.0, 1.0
    - MAHA_RELATIONAL_PARAMS["maha_rel_alpha"]
    - MAHA_RELATIONAL_PARAMS["maha_rel_gamma"])


CHI2_GATE_VALUES = [3.00, 5.991, 7.815, 9.348, 12.00, 15.00]

def get_params_for_threshold(base, chi2_gate):
    p = base.copy()
    p["chi2_gate"] = float(chi2_gate)
    return p

PROFILE = os.getenv("AURA_MOT_PROFILE", "BASELINE").upper()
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
elif PROFILE == "MAHA_RELATIONAL":
    ACTIVE_PARAMS = MAHA_RELATIONAL_PARAMS
elif PROFILE == "ATTN_HYBRID":
    ACTIVE_PARAMS = ATTN_HYBRID_PARAMS
elif PROFILE == "BASELINE":
    ACTIVE_PARAMS = MAHA_HYBRID_PARAMS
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
    max_ages=(0, 3, 3, 5, 5, 5, 7, 5),       # v7: per-class tuned
    #            bg car ped bic bus mot tra tru
    # car=3,ped=3: best MOTA; bic=5,mot=5,tru=5: compromise; tra=7: rare/slow
    min_hits=(0, 1, 1, 1, 1, 1, 1, 1),
    det_scores=(0, 0, 0, 0, 0, 0, 0, 0),
    seg_scores=(0, 0, 0, 0, 0, 0, 0, 0),
    fusion_iou_threshold=(0.0, 0.3, 0.3, 0.3, 0.3, 0.3, 0.01, 0.3),
    first_matching_method="maha_hybrid",
    iou_3d_threshold=0.1,
    max_age_2d=(0, 2, 3, 1, 3, 3, 2, 2),     # retained reference setting
    leftover_matching_thres=0.5,
    compensate_ego=False
)
NUSCENES_BEST_PARAMS["maha_lambda"] = 0.6
NUSCENES_BEST_PARAMS["maha_lambda_per_class"] = {1: 0.6, 2: 0.75}
NUSCENES_BEST_PARAMS["chi2_gate"] = 7.815
NUSCENES_BEST_PARAMS["dist_2d_max"] = 50.0
NUSCENES_BEST_PARAMS["maha_use_bev_iou"] = True

# ── Edge-AURA: nuScenes per-class dispatch ───────────────────────────────
# The learned module handles the classes it was trained on (car = 1,
# pedestrian = 2 in NuScenesClasses); every other class falls back to
# maha_hybrid, so overall AMOTA stays comparable to the geometric baseline.
NUSCENES_RELATIONAL_PARAMS = NUSCENES_BEST_PARAMS.copy()
NUSCENES_RELATIONAL_PARAMS["first_matching_method"] = "relational_perclass"
NUSCENES_RELATIONAL_PARAMS["relational_classes"] = (1, 2)
NUSCENES_RELATIONAL_PARAMS["relational_affinity_min"] = float(
    os.getenv("REL_AFF_MIN", 0.3))
NUSCENES_RELATIONAL_PARAMS["dataset_profile"] = "nuscenes"

# Frozen-appearance Stage-2 audit. Shadow mode computes statistics but leaves
# every first- and second-stage assignment identical to the relational profile.
NUSCENES_RELATIONAL_VISUAL_PARAMS = NUSCENES_RELATIONAL_PARAMS.copy()
NUSCENES_RELATIONAL_VISUAL_PARAMS["visual_stage2"] = {
    "enabled": True,
    "mode": "shadow",
    "classes": (1, 2),
    "weights_path": os.getenv(
        "REL_VISUAL_WEIGHTS",
        os.path.join(os.path.expanduser("~"), ".cache", "torch", "hub", "checkpoints", "resnet50-0676ba61.pth")),
    "device": os.getenv("REL_VISUAL_DEVICE", "cuda"),
    "crop_size": int(os.getenv("REL_VISUAL_CROP_SIZE", "128")),
    "batch_size": int(os.getenv("REL_VISUAL_BATCH_SIZE", "64")),
    "ema_momentum": float(os.getenv("REL_VISUAL_EMA", "0.9")),
}

# Conservative active cascade: original IoU matches are immutable; appearance
# can only rescue pairs remaining unmatched after the original Stage 2.
NUSCENES_RELATIONAL_VISUAL_RESCUE_PARAMS = NUSCENES_RELATIONAL_PARAMS.copy()
NUSCENES_RELATIONAL_VISUAL_RESCUE_PARAMS["visual_stage2"] = dict(
    NUSCENES_RELATIONAL_VISUAL_PARAMS["visual_stage2"])
NUSCENES_RELATIONAL_VISUAL_RESCUE_PARAMS["visual_stage2"].update({
    "mode": "rescue",
    # nuScenes IDs: 1=car, 2=pedestrian. The default exactly
    # preserves the audited all-scope rescue; REL_VISUAL_CLASSES=2 is the
    # controlled pedestrian-only experiment.
    "classes": tuple(
        int(value.strip())
        for value in os.getenv("REL_VISUAL_CLASSES", "1,2").split(",")
        if value.strip()),
    "cosine_min": float(os.getenv("REL_VISUAL_COS_MIN", "0.80")),
    "candidate_iou_min": float(os.getenv("REL_VISUAL_IOU_MIN", "0.05")),
    "mutual_margin": float(os.getenv("REL_VISUAL_MARGIN", "0.05")),
    "iou_weight": float(os.getenv("REL_VISUAL_IOU_WEIGHT", "0.15")),
})

# A3-Base: the same 65,443-parameter associator trained per class on all seven
# evaluated nuScenes tracking classes.  Kept separate from the A2-S control.
NUSCENES_RELATIONAL_ALL_PARAMS = NUSCENES_BEST_PARAMS.copy()
NUSCENES_RELATIONAL_ALL_PARAMS["first_matching_method"] = "relational_perclass"
NUSCENES_RELATIONAL_ALL_PARAMS["relational_classes"] = (1, 2, 3, 4, 5, 6, 7)
NUSCENES_RELATIONAL_ALL_PARAMS["relational_affinity_min"] = float(
    os.getenv("REL_AFF_MIN", 0.3))
NUSCENES_RELATIONAL_ALL_PARAMS["dataset_profile"] = "nuscenes_all"

# =========================
# Reference baseline profile (Table XII):
# KITTI_BEST_PARAMS minus AURA-MOT contributions.
# dist_2d_full association only; no Mahalanobis, no chi2 gate, no ByteTrack.
# =========================
AURA_MOT_REFERENCE_BASELINE_PARAMS = build_params_dict(
    max_ages=(5, 12), min_hits=(2, 3),
    det_scores=(0.0, 0.0), seg_scores=(0.0, 0.0),
    fusion_iou_threshold=(0.30, 0.20),
    first_matching_method="dist_2d_full",
    iou_3d_threshold=0.1, thresholds_per_class={},
    max_age_2d=(5, 12), leftover_matching_thres=0.3,
    compensate_ego=True, use_hungarian=True,
)
AURA_MOT_REFERENCE_BASELINE_PARAMS["det_source"] = "centerpoint_yolo12"
AURA_MOT_REFERENCE_BASELINE_PARAMS["seg_source"] = "yolo12_val"

# Select repro profile via env var (placed after definition; overrides chain above)
if PROFILE == "AURA_MOT_REPRO":
    ACTIVE_PARAMS = AURA_MOT_REFERENCE_BASELINE_PARAMS

# Isolated A3-GA hybrid diagnostic: confidence-tier CAMERA association only.
NUSCENES_RELATIONAL_BYTE_PARAMS = NUSCENES_RELATIONAL_PARAMS.copy()
NUSCENES_RELATIONAL_BYTE_PARAMS["bytetrack"] = None
NUSCENES_RELATIONAL_BYTE_PARAMS.pop("visual_stage2", None)
NUSCENES_RELATIONAL_BYTE_PARAMS["byte_stage2"] = {
    "enabled": True,
    "classes": tuple(int(x.strip()) for x in os.getenv("REL_BYTE_CLASSES", "1,2").split(",") if x.strip()),
    "sigma_high": float(os.getenv("REL_BYTE_HIGH", "0.60")),
    "sigma_low": float(os.getenv("REL_BYTE_LOW", "0.10")),
    "iou_high": float(os.getenv("REL_BYTE_IOU_HIGH", "0.50")),
    "iou_low": float(os.getenv("REL_BYTE_IOU_LOW", "0.30")),
}
_byte = NUSCENES_RELATIONAL_BYTE_PARAMS["byte_stage2"]
assert _byte["classes"] and set(_byte["classes"]).issubset({1,2,3,4,5,6,7})
assert 0 <= _byte["sigma_low"] < _byte["sigma_high"] <= 1
assert 0 < _byte["iou_low"] <= _byte["iou_high"] <= 1
assert NUSCENES_RELATIONAL_BYTE_PARAMS["seg_scores"] == NUSCENES_RELATIONAL_PARAMS["seg_scores"]
