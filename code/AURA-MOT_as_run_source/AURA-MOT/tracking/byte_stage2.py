"""Online, camera-only confidence-tier association; no new track births."""
import atexit
import json
import os
from collections import Counter
from pathlib import Path
import numpy as np

STATS = Counter()
CONFIG = {}

def match_tiers(boxes, tracks, scores, cfg, matcher):
    """matcher returns (detection, track) pairs and unmatched detection/track IDs."""
    scores = np.asarray(scores, dtype=np.float64)
    assert scores.shape == (len(boxes),)
    high = [i for i, s in enumerate(scores) if np.isfinite(s) and s >= cfg['sigma_high']]
    low = [i for i, s in enumerate(scores)
           if np.isfinite(s) and cfg['sigma_low'] <= s < cfg['sigma_high']]
    remaining = list(range(len(tracks)))
    matches = []
    counts = []
    for indices, threshold in ((high, cfg['iou_high']), (low, cfg['iou_low'])):
        if not indices or not remaining:
            counts.append(0)
            continue
        pairs, _, unmatched = matcher(
            [boxes[i] for i in indices], [tracks[i] for i in remaining], threshold)
        matches.extend((indices[int(d)], remaining[int(t)]) for d, t in pairs)
        remaining = [remaining[int(t)] for t in unmatched]
        counts.append(len(pairs))
    consumed = {d for d, _ in matches}
    assert len(consumed) == len(matches)
    assert len({t for _, t in matches}) == len(matches)
    return (np.asarray(matches, dtype=np.int64).reshape(-1, 2),
            [i for i in range(len(boxes)) if i not in consumed], remaining,
            {'high_detections': len(high), 'low_detections': len(low),
             'excluded_detections': len(boxes) - len(high) - len(low),
             'high_camera_matches': counts[0], 'low_camera_matches': counts[1]})

def associate(instances, tracks, cfg, ego_transform, angle_around_y,
              transformation, img_shape_per_cam, cam, frame_data):
    from tracking.data_association import associate_boxes_2d
    instances, tracks = list(instances), list(tracks)
    assert all(inst.bbox3d is None for inst in instances)
    CONFIG.update(cfg)
    boxes = [inst.bbox_2d_best(cam) for inst in instances]
    projected = [tr.predicted_bbox_2d_in_cam(
        ego_transform, angle_around_y, transformation, img_shape_per_cam,
        cam, frame_data) for tr in tracks]
    scores = []
    for inst in instances:
        score = getattr(inst.detection_2d, 'score', None)
        scores.append(float(score) if score is not None else float('nan'))
    result = match_tiers(boxes, projected, scores, cfg, associate_boxes_2d)
    STATS['camera_calls'] += 1
    STATS.update(result[3])
    return result[:3]

def save_stats():
    destination = os.getenv('REL_BYTE_STATS', '').strip()
    if destination:
        output = Path(destination)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps({'config': CONFIG, 'counts': dict(STATS),
            'note': 'camera matches precede inherited multicamera arbitration'}, indent=2))
        print('[byte_stage2] statistics saved to', destination)

atexit.register(save_stats)
