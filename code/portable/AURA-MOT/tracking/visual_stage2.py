"""Opt-in visual descriptor support for second-stage association.

Shadow mode never changes matches.  It measures whether historical appearance
can separate the IoU-selected candidate from competing detections before an
active visual-rescue rule is chosen.
"""

from __future__ import annotations

import atexit
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np


_ENCODER = None
_STATS = defaultdict(float)
_HIST_EDGES = np.linspace(-1.0, 1.0, 41)
_STATS["schema_version"] = 1


def _cfg(params):
    value = params.get("visual_stage2") or {}
    return value if value.get("enabled", False) else None


def enabled(params):
    return _cfg(params) is not None


def _valid_feature(value):
    if value is None:
        return None
    array = np.asarray(value, dtype=np.float32).reshape(-1)
    if array.size < 8 or not np.all(np.isfinite(array)):
        return None
    norm = float(np.linalg.norm(array))
    return array / norm if norm > 1e-12 else None


class FrozenResNet50:
    def __init__(self, config):
        import torch
        from torchvision import models

        checkpoint = Path(config["weights_path"])
        if not checkpoint.is_file():
            raise FileNotFoundError(
                f"Visual Stage-2 checkpoint is missing: {checkpoint}")
        self.torch = torch
        self.device = torch.device(
            config.get("device", "cuda") if torch.cuda.is_available() else "cpu")
        model = models.resnet50(weights=None)
        state = torch.load(str(checkpoint), map_location="cpu")
        model.load_state_dict(state, strict=True)
        model.fc = torch.nn.Identity()
        model.eval().to(self.device)
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        self.model = model
        self.size = int(config.get("crop_size", 128))
        self.batch_size = int(config.get("batch_size", 64))
        self.mean = torch.tensor(
            [0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(
            [0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)
        print("[visual_stage2] frozen ResNet-50 loaded from", checkpoint,
              "on", self.device)

    def encode(self, image, boxes):
        from PIL import Image
        torch = self.torch
        crops = []
        valid = []
        width, height = image.size
        for index, box in enumerate(boxes):
            x1, y1, x2, y2 = [float(x) for x in box]
            x1 = max(0, min(width - 1, int(np.floor(x1))))
            y1 = max(0, min(height - 1, int(np.floor(y1))))
            x2 = max(x1 + 1, min(width, int(np.ceil(x2))))
            y2 = max(y1 + 1, min(height, int(np.ceil(y2))))
            if x2 - x1 < 4 or y2 - y1 < 4:
                continue
            crop = image.crop((x1, y1, x2, y2)).convert("RGB")
            crop = crop.resize((self.size, self.size), Image.BILINEAR)
            array = np.asarray(crop, dtype=np.float32) / 255.0
            crops.append(torch.from_numpy(array).permute(2, 0, 1))
            valid.append(index)
        result = [None] * len(boxes)
        if not crops:
            return result
        with torch.no_grad():
            for start in range(0, len(crops), self.batch_size):
                batch = torch.stack(crops[start:start + self.batch_size]).to(self.device)
                batch = (batch - self.mean) / self.std
                features = self.model(batch)
                features = torch.nn.functional.normalize(features, dim=1)
                features = features.detach().cpu().numpy().astype(np.float32)
                for offset, feature in enumerate(features):
                    result[valid[start + offset]] = feature
        return result


def _encoder(config):
    global _ENCODER
    if _ENCODER is None:
        _ENCODER = FrozenResNet50(config)
    return _ENCODER


def populate_instance_embeddings(instances, frame_data, params):
    config = _cfg(params)
    if config is None:
        return
    image_paths = frame_data.get("_visual_image_paths", {})
    classes = set(int(x) for x in config.get("classes", (1, 2)))
    grouped = defaultdict(list)
    for instance in instances:
        detection = getattr(instance, "detection_2d", None)
        if detection is None or int(instance.class_id) not in classes:
            continue
        if _valid_feature(getattr(detection, "reid", None)) is not None:
            continue
        grouped[detection.cam].append(instance)

    if not grouped:
        return
    from PIL import Image
    encoder = _encoder(config)
    for cam, cam_instances in grouped.items():
        path = image_paths.get(cam)
        if not path or not os.path.isfile(path):
            _STATS["missing_camera_images"] += 1
            continue
        boxes = []
        kept = []
        for instance in cam_instances:
            bbox = instance.bbox_2d_best(cam)
            if bbox is None:
                continue
            boxes.append((bbox.x1, bbox.y1, bbox.x2, bbox.y2))
            kept.append(instance)
        if not boxes:
            continue
        with Image.open(path) as image:
            features = encoder.encode(image, boxes)
        for instance, feature in zip(kept, features):
            if feature is not None:
                instance.detection_2d.reid = feature
                _STATS["descriptors_computed"] += 1


def observe(instances, tracks, iou_matrix, matches):
    if len(instances) == 0 or len(tracks) == 0:
        return
    det_features = [_valid_feature(getattr(instance, "reid", None))
                    for instance in instances]
    track_features = [_valid_feature(getattr(track, "appearance_feature", None))
                      for track in tracks]
    valid_dets = [i for i, value in enumerate(det_features) if value is not None]
    valid_tracks = [j for j, value in enumerate(track_features) if value is not None]
    _STATS["stage2_calls"] += 1
    _STATS["stage2_detections"] += len(instances)
    _STATS["stage2_tracks"] += len(tracks)
    _STATS["detections_with_descriptor"] += len(valid_dets)
    _STATS["tracks_with_memory"] += len(valid_tracks)
    if not valid_dets or not valid_tracks:
        return

    selected = {(int(pair[0]), int(pair[1])) for pair in matches}
    for det_index in valid_dets:
        for track_index in valid_tracks:
            cosine = float(np.dot(det_features[det_index], track_features[track_index]))
            iou = float(iou_matrix[det_index, track_index])
            chosen = (det_index, track_index) in selected
            prefix = "selected" if chosen else "competing"
            _STATS[prefix + "_pairs"] += 1
            _STATS[prefix + "_cosine_sum"] += cosine
            _STATS[prefix + "_iou_sum"] += iou
            bin_index = int(np.clip(
                np.searchsorted(_HIST_EDGES, cosine, side="right") - 1,
                0, len(_HIST_EDGES) - 2))
            _STATS[f"{prefix}_cosine_bin_{bin_index:02d}"] += 1


def _margin(values, chosen_index, eligible):
    alternatives = [float(values[index]) for index in eligible if index != chosen_index]
    if not alternatives:
        return 1.0
    return float(values[chosen_index]) - max(alternatives)


def rescue_after_iou(instances, tracks, iou_matrix, original_result, config):
    """Append conservative appearance matches without altering IoU matches."""
    from scipy.optimize import linear_sum_assignment

    original_matches, unmatched_dets, unmatched_tracks = original_result
    unmatched_dets = sorted(int(x) for x in unmatched_dets)
    unmatched_tracks = sorted(int(x) for x in unmatched_tracks)
    if not unmatched_dets or not unmatched_tracks:
        observe(instances, tracks, iou_matrix, original_matches)
        return original_result

    det_features = {i: _valid_feature(getattr(instances[i], "reid", None))
                    for i in unmatched_dets}
    track_features = {
        j: _valid_feature(getattr(tracks[j], "appearance_feature", None))
        for j in unmatched_tracks}
    det_ids = [i for i in unmatched_dets if det_features[i] is not None]
    track_ids = [j for j in unmatched_tracks if track_features[j] is not None]
    if not det_ids or not track_ids:
        observe(instances, tracks, iou_matrix, original_matches)
        return original_result

    cosine_min = float(config.get("cosine_min", 0.80))
    iou_min = float(config.get("candidate_iou_min", 0.05))
    margin_min = float(config.get("mutual_margin", 0.05))
    iou_weight = float(config.get("iou_weight", 0.15))
    cosine = np.empty((len(det_ids), len(track_ids)), dtype=np.float32)
    ious = np.empty_like(cosine)
    for row, det_id in enumerate(det_ids):
        for col, track_id in enumerate(track_ids):
            cosine[row, col] = float(np.dot(det_features[det_id], track_features[track_id]))
            ious[row, col] = float(iou_matrix[det_id, track_id])
    eligible = (cosine >= cosine_min) & (ious >= iou_min)
    _STATS["rescue_candidate_pairs"] += int(eligible.sum())
    if not np.any(eligible):
        observe(instances, tracks, iou_matrix, original_matches)
        return original_result

    score = cosine + iou_weight * ious
    safe = np.where(eligible, score, -1e6)
    rows, cols = linear_sum_assignment(-safe)
    rescues = []
    for row, col in zip(rows.tolist(), cols.tolist()):
        if not eligible[row, col]:
            continue
        row_eligible = np.flatnonzero(eligible[row]).tolist()
        col_eligible = np.flatnonzero(eligible[:, col]).tolist()
        row_margin = _margin(score[row], col, row_eligible)
        col_margin = _margin(score[:, col], row, col_eligible)
        if min(row_margin, col_margin) < margin_min:
            _STATS["rescue_margin_rejections"] += 1
            continue
        rescues.append((det_ids[row], track_ids[col]))

    if not rescues:
        observe(instances, tracks, iou_matrix, original_matches)
        return original_result
    original_pairs = [(int(pair[0]), int(pair[1])) for pair in original_matches]
    combined = original_pairs + rescues
    rescued_dets = {pair[0] for pair in rescues}
    rescued_tracks = {pair[1] for pair in rescues}
    remaining_dets = [i for i in unmatched_dets if i not in rescued_dets]
    remaining_tracks = [j for j in unmatched_tracks if j not in rescued_tracks]
    _STATS["visual_rescues"] += len(rescues)
    _STATS["visual_rescue_cosine_sum"] += sum(
        float(np.dot(det_features[i], track_features[j])) for i, j in rescues)
    _STATS["visual_rescue_iou_sum"] += sum(float(iou_matrix[i, j]) for i, j in rescues)
    observe(instances, tracks, iou_matrix, combined)
    return np.asarray(combined, dtype=np.int64), remaining_dets, remaining_tracks


def _write_stats():
    if _STATS.get("stage2_calls", 0) == 0:
        return
    output = Path(os.getenv(
        "REL_VISUAL_STATS",
        "/tmp/a3_visual_stage2_shadow_stats.json"))
    payload = dict(_STATS)
    payload["cosine_histogram_edges"] = _HIST_EDGES.tolist()
    for prefix in ("selected", "competing"):
        count = payload.get(prefix + "_pairs", 0.0)
        if count:
            payload[prefix + "_cosine_mean"] = (
                payload[prefix + "_cosine_sum"] / count)
            payload[prefix + "_iou_mean"] = payload[prefix + "_iou_sum"] / count
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print("[visual_stage2] shadow statistics saved to", output)
    print("[visual_stage2] summary:", {
        key: payload.get(key) for key in (
            "descriptors_computed", "stage2_calls", "tracks_with_memory",
            "selected_pairs", "selected_cosine_mean", "competing_pairs",
            "competing_cosine_mean")})


atexit.register(_write_stats)
