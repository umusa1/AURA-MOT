
import os as _os
_SCRIPT_DIR = _os.path.dirname(_os.path.abspath(__file__))
_RELEASE_ROOT = _os.path.abspath(_os.path.join(_SCRIPT_DIR, "..", ".."))
_TRACKER_ROOT = _os.path.join(_RELEASE_ROOT, "code", "portable", "AURA-MOT")
_OUTPUT_ROOT = _os.path.join(_RELEASE_ROOT, "outputs")
#!/usr/bin/env python3
"""Regenerate isolated Cascade X101 NuScenes inputs for the AURA-MOT nuScenes study.

The script uses the checkpoint's official config with runtime compatibility
aliases needed by the installed MMDetection 2.28.2 environment. It writes
scene-token-prefixed JSON files in the format consumed by AURA-MOT's
load_detections_2d_mmdetection_nuscenes loader. It never writes to the
previous Cascade export directory.
"""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import mmcv
import mmdet
import torch
from mmcv import Config
from mmdet.apis import inference_detector, init_detector
from nuscenes.nuscenes import NuScenes
from nuscenes.utils.splits import create_splits_scenes


TRAIN_SCENES = [
    "scene-0001", "scene-0002", "scene-0004", "scene-0005",
    "scene-0006", "scene-0007", "scene-0008", "scene-0009",
    "scene-0010", "scene-0011", "scene-0019", "scene-0020",
    "scene-0021", "scene-0022", "scene-0023", "scene-0024",
]
VAL_SCENES = [
    "scene-0092", "scene-0093", "scene-0094", "scene-0095", "scene-0096",
    "scene-0097", "scene-0098", "scene-0099", "scene-0100", "scene-0101",
]
CAMERAS = [
    "CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_FRONT_LEFT",
    "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT",
]

DEFAULT_DATA_ROOT = _os.getenv("AURA_MOT_NUSCENES_DATA_DIR", "")
DEFAULT_CONFIG = _os.getenv("AURA_MOT_CASCADE_CONFIG", "")
DEFAULT_CHECKPOINT = _os.getenv("AURA_MOT_CASCADE_CHECKPOINT", "")
DEFAULT_OUTPUT = _os.getenv("AURA_MOT_CASCADE_OUTPUT")


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json_write(path, value):
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w") as stream:
        json.dump(value, stream, separators=(",", ":"))
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(str(tmp_path), str(path))


def scene_output_path(output_root, scene_token):
    return output_root / (
        scene_token + "_trainval_cascade_mask_rcnn_x101.json"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default=DEFAULT_DATA_ROOT)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output", default=DEFAULT_OUTPUT, required=DEFAULT_OUTPUT is None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--scenes", nargs="+", default=None,
        help="Optional scene-name subset for an export smoke check.",
    )
    args = parser.parse_args()

    data_root = Path(args.data_root)
    config_path = Path(args.config)
    checkpoint_path = Path(args.checkpoint)
    output_root = Path(args.output)
    output_root.mkdir(parents=True, exist_ok=True)

    if not data_root.is_dir():
        raise FileNotFoundError("NuScenes data root missing: {}".format(data_root))
    if not config_path.is_file():
        raise FileNotFoundError("Cascade config missing: {}".format(config_path))
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            "Cascade checkpoint missing: {}".format(checkpoint_path)
        )

    scene_groups = {"train": TRAIN_SCENES, "val": VAL_SCENES}
    all_names = TRAIN_SCENES + VAL_SCENES
    requested_names = args.scenes or all_names
    unknown_names = sorted(set(requested_names) - set(all_names))
    if unknown_names:
        raise RuntimeError("Unknown requested scenes: {}".format(unknown_names))
    split_scenes = create_splits_scenes()
    missing_train = sorted(set(TRAIN_SCENES) - set(split_scenes["train"]))
    missing_val = sorted(set(VAL_SCENES) - set(split_scenes["val"]))
    if missing_train or missing_val:
        raise RuntimeError(
            "Scene split mismatch: train={}, val={}".format(
                missing_train, missing_val
            )
        )

    checkpoint_hash = sha256_file(checkpoint_path)
    config_hash = sha256_file(config_path)
    manifest_path = output_root / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        expected_identity = {
            "checkpoint_sha256": checkpoint_hash,
            "config_sha256": config_hash,
            "mmdet_version": mmdet.__version__,
            "mmcv_version": mmcv.__version__,
            "torch_version": torch.__version__,
            "scene_names": all_names,
        }
        for key, value in expected_identity.items():
            if manifest.get(key) != value:
                raise RuntimeError(
                    "Existing manifest differs at {}. Choose a new output root."
                    .format(key)
                )
    else:
        unexpected = [p.name for p in output_root.glob("*.json")]
        if unexpected:
            raise RuntimeError(
                "Output folder contains JSON files without a manifest: {}"
                .format(unexpected[:5])
            )
        manifest = {
            "experiment": "AURA-MOT nuScenes Cascade X101 regenerated inputs",
            "data_root": str(data_root),
            "config": str(config_path),
            "checkpoint": str(checkpoint_path),
            "checkpoint_sha256": checkpoint_hash,
            "config_sha256": config_hash,
            "mmdet_version": mmdet.__version__,
            "mmcv_version": mmcv.__version__,
            "torch_version": torch.__version__,
            "runtime_compatibility": {
                "rpn_nms": "mapped from legacy nms_thr without changing its value",
                "rpn_max_per_img": "mapped from legacy max_num without changing its value",
            },
            "scene_names": all_names,
            "scenes": {},
        }
        atomic_json_write(manifest_path, manifest)

    print("[N3-CASCADE] output={}".format(output_root), flush=True)
    print("[N3-CASCADE] checkpoint_sha256={}".format(checkpoint_hash), flush=True)
    print(
        "[N3-CASCADE] versions torch={} mmcv={} mmdet={}".format(
            torch.__version__, mmcv.__version__, mmdet.__version__
        ),
        flush=True,
    )

    nusc = NuScenes(
        version="v1.0-trainval", dataroot=str(data_root), verbose=False
    )
    scenes_by_name = {scene["name"]: scene for scene in nusc.scene}
    for name in all_names:
        if name not in scenes_by_name:
            raise RuntimeError("Scene not found in NuScenes tables: {}".format(name))

    cfg = Config.fromfile(str(config_path))
    rpn_cfg = cfg.model.test_cfg.rpn
    rpn_cfg.nms = dict(
        type="nms", iou_threshold=float(rpn_cfg.nms_thr)
    )
    rpn_cfg.max_per_img = int(rpn_cfg.max_num)

    print("[N3-CASCADE] loading Cascade model", flush=True)
    model = init_detector(cfg, str(checkpoint_path), device=args.device)
    class_count = len(model.CLASSES)
    if class_count != 10:
        raise RuntimeError(
            "Expected 10 NuImages classes, got {}".format(class_count)
        )
    print("[N3-CASCADE] classes={}".format(model.CLASSES), flush=True)

    for group, scene_names in scene_groups.items():
        scene_names = [name for name in scene_names if name in requested_names]
        for scene_name in scene_names:
            scene = scenes_by_name[scene_name]
            destination = scene_output_path(output_root, scene["token"])
            existing_record = manifest.get("scenes", {}).get(scene_name)
            if destination.exists():
                if not existing_record:
                    raise RuntimeError(
                        "Existing scene file has no manifest record: {}"
                        .format(destination)
                    )
                actual_hash = sha256_file(destination)
                if actual_hash != existing_record.get("sha256"):
                    raise RuntimeError(
                        "Scene file hash mismatch; refusing to skip {}"
                        .format(destination)
                    )
                print(
                    "[N3-CASCADE SKIP] split={} scene={} verified_existing=true"
                    .format(group, scene_name),
                    flush=True,
                )
                continue

            started = time.time()
            scene_data = {}
            frame_token = scene["first_sample_token"]
            sample_count = 0
            image_count = 0
            detection_count = 0

            while frame_token:
                sample = nusc.get("sample", frame_token)
                if sample["scene_token"] != scene["token"]:
                    raise RuntimeError(
                        "Sample belongs to the wrong scene: {}".format(frame_token)
                    )
                frame_output = {}
                for camera_name in CAMERAS:
                    if camera_name not in sample["data"]:
                        continue
                    camera_token = sample["data"][camera_name]
                    camera_data = nusc.get("sample_data", camera_token)
                    image_path = data_root / camera_data["filename"]
                    if not image_path.is_file():
                        raise FileNotFoundError(str(image_path))

                    result = inference_detector(model, str(image_path))
                    bbox_by_class = result[0] if isinstance(result, tuple) else result
                    if len(bbox_by_class) != class_count:
                        raise RuntimeError(
                            "Unexpected class output count for {}: {}".format(
                                image_path, len(bbox_by_class)
                            )
                        )

                    camera_output = {}
                    for class_id, rows in enumerate(bbox_by_class):
                        class_rows = []
                        for row in rows:
                            values = [float(value) for value in row[:5]]
                            if len(values) != 5:
                                raise RuntimeError("Malformed bbox row")
                            class_rows.append(values)
                        if class_rows:
                            camera_output[str(class_id)] = class_rows
                            detection_count += len(class_rows)
                    frame_output[camera_token] = camera_output
                    image_count += 1

                scene_data[frame_token] = frame_output
                sample_count += 1
                frame_token = sample["next"] or None

            if sample_count != int(scene["nbr_samples"]):
                raise RuntimeError(
                    "Scene {} sample count {} != expected {}".format(
                        scene_name, sample_count, scene["nbr_samples"]
                    )
                )
            if image_count != sample_count * len(CAMERAS):
                raise RuntimeError(
                    "Scene {} camera-image count {} != expected {}".format(
                        scene_name, image_count, sample_count * len(CAMERAS)
                    )
                )

            atomic_json_write(destination, scene_data)
            file_hash = sha256_file(destination)
            record = {
                "split": group,
                "scene_token": scene["token"],
                "frames": sample_count,
                "camera_images": image_count,
                "detections": detection_count,
                "seconds": round(time.time() - started, 3),
                "file": str(destination),
                "sha256": file_hash,
            }
            manifest.setdefault("scenes", {})[scene_name] = record
            atomic_json_write(manifest_path, manifest)
            print("[N3-CASCADE SCENE] {}".format(json.dumps(record, sort_keys=True)), flush=True)

    full_run = set(requested_names) == set(all_names)
    if full_run and set(manifest.get("scenes", {})) != set(all_names):
        missing = sorted(set(all_names) - set(manifest.get("scenes", {})))
        raise RuntimeError("Incomplete scene export: {}".format(missing))
    status = "COMPLETE" if full_run else "SUBSET COMPLETE"
    print("[N3-CASCADE {}] {}".format(status, output_root), flush=True)


if __name__ == "__main__":
    main()
