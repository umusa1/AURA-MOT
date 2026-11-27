"""Generate isolated KITTI 0000--0015 camera inputs after reference checks.

Run with the verified base Python/Ultralytics environment. Existing tracker
inputs are read only. Output must be a new directory. No detector training.
"""
import os as _os
_SCRIPT_DIR = _os.path.dirname(_os.path.abspath(__file__))
_RELEASE_ROOT = _os.path.abspath(_os.path.join(_SCRIPT_DIR, "..", ".."))
_TRACKER_ROOT = _os.path.join(_RELEASE_ROOT, "code", "portable", "AURA-MOT")
_OUTPUT_ROOT = _os.path.join(_RELEASE_ROOT, "outputs")

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

EXPECTED = (154, 447, 233, 144, 314, 297, 270, 800,
            390, 803, 294, 373, 78, 340, 106, 376)
CHECKPOINT_SHA = "a3c09713721c8976d85d0e49d96e8031b3625061635ffab6211587989a303303"
LEGACY_DIMS = {"0016": (1224, 370), "0017": (1224, 370),
               "0018": (1238, 376), "0019": (1238, 376),
               "0020": (1241, 376)}


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            digest.update(block)
    return digest.hexdigest()


def save(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write("\n")


def rows(result):
    return [[int(box.cls.item())] + box.xyxy[0].cpu().tolist()
            + [float(box.conf.item())] for box in result.boxes]


def reference_matches(old, new, scale, np):
    available = set(range(len(new)))
    for record in old:
        candidates = [i for i in available if new[i][0] == record[0]
                      and abs(new[i][5] - record[5]) <= 0.00002
                      and np.max(np.abs(np.array(new[i][1:5]) * scale
                                           - record[1:5])) <= 0.03]
        if not candidates:
            return False
        best = min(candidates, key=lambda i: np.max(np.abs(
            np.array(new[i][1:5]) * scale - record[1:5])))
        available.remove(best)
    return not available


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", type=int, default=1)
    args = parser.parse_args()
    output = Path(args.output).resolve()
    if output.exists():
        parser.error("Output exists; use a new run ID")

    import numpy as np
    import torch
    import ultralytics
    from PIL import Image
    from ultralytics import YOLO

    if ultralytics.__version__ != "8.3.96" or torch.__version__.split("+")[0] != "2.4.0":
        raise RuntimeError("Environment differs from the compatibility probe")
    if not 0 <= args.device < torch.cuda.device_count():
        raise RuntimeError("Requested GPU unavailable")
    checkpoint = Path(_os.environ["AURA_MOT_KITTI_YOLO_CHECKPOINT"])
    if sha(checkpoint) != CHECKPOINT_SHA:
        raise RuntimeError("Checkpoint changed")
    image_root = Path(_os.environ["AURA_MOT_KITTI_DATA_DIR"]) / "training" / "image_02"
    reference = Path(_os.getenv("AURA_MOT_KITTI_2D_REFERENCE", _os.path.join(_os.path.join(_RELEASE_ROOT, "detector_outputs", "AURA_MOT_detector_inputs_release", "KITTI"), "calibration_0000_0015", "yolo", "detections_2d")))
    inputs = {}
    for number, count in enumerate(EXPECTED):
        sequence = "{:04d}".format(number)
        files = sorted((image_root / sequence).glob("*.png"))
        if len(files) != count or any(not p.stem.isdigit() or len(p.stem) != 6 for p in files):
            raise RuntimeError("Unexpected image inventory: " + sequence)
        inputs[sequence] = files

    model = YOLO(str(checkpoint))
    if {int(k): str(v).lower() for k, v in model.names.items()} != {0: "car", 1: "pedestrian"}:
        raise RuntimeError("Class mapping changed")
    settings = dict(device=args.device, imgsz=640, conf=0.05, iou=0.7,
                    max_det=300, half=False, augment=False,
                    save=False, verbose=False)
    checks = []
    for sequence, (legacy_w, legacy_h) in LEGACY_DIMS.items():
        files = sorted(p for p in (reference / sequence).glob("*.txt")
                       if p.read_text().strip())
        if not files:
            raise RuntimeError("No references: " + sequence)
        for index in sorted(set((0, len(files)//2, len(files)-1))):
            old_path = files[index]
            image = image_root / sequence / (old_path.stem + ".png")
            with Image.open(image) as im:
                width, height = im.size
            old = [[float(v) for v in line.split()] for line in
                   old_path.read_text().splitlines() if line.strip()]
            new = rows(model.predict(source=str(image), **settings)[0])
            scale = np.array([legacy_w/width, legacy_h/height,
                              legacy_w/width, legacy_h/height])
            if not reference_matches(old, new, scale, np):
                raise RuntimeError("Reference mismatch: " + str(old_path))
            checks.append({"sequence": sequence, "frame": old_path.stem,
                           "reference_sha256": sha(old_path),
                           "image_sha256": sha(image),
                           "image_size": [width, height],
                           "legacy_converter_size": [legacy_w, legacy_h]})
            print("[K3 YOLO REFERENCE PASS]", sequence, old_path.stem, flush=True)

    output.mkdir(parents=True, exist_ok=False)
    save(output / "manifest.json", {
        "version": "AURA-MOT KITTI-YOLO", "checkpoint": str(checkpoint),
        "checkpoint_sha256": CHECKPOINT_SHA, "settings": settings,
        "python": sys.version, "ultralytics": ultralytics.__version__,
        "torch": torch.__version__, "numpy": np.__version__,
        "script_sha256": sha(Path(__file__).resolve()),
        "coordinate_policy": "native image pixels for new sequences; existing evaluation files unchanged",
        "legacy_discrepancy": "0018/0019 references use height376 for actual height374",
        "reference_checks": checks, "expected_frames": dict(
            ("{:04d}".format(i), count) for i, count in enumerate(EXPECTED))})
    summaries = []
    for sequence, files in inputs.items():
        started = time.perf_counter()
        destination = output / "detections_2d" / sequence
        destination.mkdir(parents=True, exist_ok=False)
        expected = {str(p.resolve()) for p in files}
        seen = set()
        fingerprint = hashlib.sha256()
        total = 0
        for result in model.predict(source=str(image_root / sequence),
                                    stream=True, **settings):
            source = Path(result.path).resolve()
            if str(source) not in expected or str(source) in seen:
                raise RuntimeError("Unexpected/repeated image: " + str(source))
            seen.add(str(source))
            fingerprint.update((source.name + "\0" + sha(source) + "\n").encode())
            detections = rows(result)
            if any(row[0] not in (0, 1) or not np.isfinite(row).all() for row in detections):
                raise RuntimeError("Invalid detection")
            path = destination / (source.stem + ".txt")
            with path.open("x") as stream:
                for c, x1, y1, x2, y2, confidence in detections:
                    stream.write("{} {:.2f} {:.2f} {:.2f} {:.2f} {:.6f}\n".format(
                        c, x1, y1, x2, y2, confidence))
            total += len(detections)
        if seen != expected:
            raise RuntimeError("Incomplete sequence: " + sequence)
        summary = dict(sequence=sequence, frames=len(seen), detections=total,
                       input_images_sha256=fingerprint.hexdigest(),
                       seconds=time.perf_counter()-started)
        save(output / (sequence + "_complete.json"), summary)
        summaries.append(summary)
        print("[K3 YOLO SEQUENCE COMPLETE] " + json.dumps(summary), flush=True)
    if sha(checkpoint) != CHECKPOINT_SHA:
        raise RuntimeError("Checkpoint changed during inference")
    save(output / "complete.json", {"sequences": summaries,
                                    "total_frames": sum(r["frames"] for r in summaries)})
    print("[K3 YOLO COMPLETE]", output, flush=True)


if __name__ == "__main__":
    main()
