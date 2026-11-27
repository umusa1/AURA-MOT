"""amgs-K3 v2: audited legacy-format CenterPoint input generation.

No detector training, original file mutation, annotation loading or AP evaluation.
Audit the saved first probe without GPU inference, then generate separately.
"""
import os as _os
_SCRIPT_DIR = _os.path.dirname(_os.path.abspath(__file__))
_RELEASE_ROOT = _os.path.abspath(_os.path.join(_SCRIPT_DIR, "..", ".."))
_TRACKER_ROOT = _os.path.join(_RELEASE_ROOT, "code", "portable", "AURA-MOT")
_OUTPUT_ROOT = _os.path.join(_RELEASE_ROOT, "outputs")

import argparse
import contextlib
import copy
import hashlib
import json
import os
from pathlib import Path
import pickle
import sys
import time

CONFIG = "output/cfgs/kitti_models/centerpoint/centerpoint3d/centerpoint.yaml"
CHECKPOINT = "output/cfgs/kitti_models/centerpoint/centerpoint3d/ckpt/checkpoint_epoch_80.pth"
HASHES = {
    CONFIG: "a5053efdfe38a3b48803cd30b3aaa1ecbab24a0d4fe24bd4060dd5f226ed9dae",
    "pcdet/config.py": "86af5ecfb200a52a1c6b1ec55cbbc1a8d5da09f1b2ade5a7cd50dcf49350092d",
    "pcdet/datasets/__init__.py": "922512a07fb3f14e0f8d09637efb79fbd794bdebc3d02cf0d02f02185a06e89a",
    "pcdet/datasets/dataset.py": "9191c9d3a8bf8ac4e8e552054dce8cd4d8ebd1194df9d2dbfbc5a98c2559a642",
    "pcdet/datasets/kitti/kitti_dataset.py": "79215a9af6d640164a6cc0ce6eb493d3a9f99a9df07d645f5bd01f32b21eb127",
    "pcdet/utils/box_utils.py": "99645f583ffa43aa18438e8e40d6d613e7469f58824a67e9d3a17168ef5a57f4",
    "tools/cfgs/dataset_configs/kitti_dataset.yaml": "c238d29cc671b230b2c6dfbc030532dbf501111e3810a7ad1895feb6fb322f3d",
    "tools/eval_utils/eval_utils.py": "3c09185247654c681f11148107caaa0ae40d5d34801d89e7b28914425018b7d3",
    "tools/test.py": "c4026fdaecb233f3d387d8d57895c41585005ee87a0751fe8bc9eaf2738c9dc2",
}
EXPECTED = (154, 447, 233, 144, 314, 297, 270, 800,
            390, 803, 294, 373, 78, 340, 106, 376)
MISSING = {"0001000177", "0001000178", "0001000179", "0001000180"}
SCORE_TOLERANCE = 0.0005
PROBES = {"0016": ("000000", "000104", "000208"),
          "0017": ("000000", "000072", "000144"),
          "0018": ("000025", "000188", "000338"),
          "0019": ("000000", "000521", "001058"),
          "0020": ("000000", "000418", "000836")}


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            digest.update(block)
    return digest.hexdigest()


def save(path, value):
    with Path(path).open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def prediction_rows(prediction, representation, np):
    names = list(prediction["name"])
    count = len(names)
    if representation == "lidar_lwh":
        boxes = np.asarray(prediction["boxes_lidar"]).reshape(count, 7)
        coordinates, yaw, dimensions = boxes[:, :3], boxes[:, 6], boxes[:, 3:6]
    else:
        coordinates = np.asarray(prediction["location"]).reshape(count, 3)
        yaw = np.asarray(prediction["rotation_y"])
        dimensions = np.asarray(prediction["dimensions"]).reshape(count, 3)
        # PCDet camera dimensions are l,h,w; export physically named l,w,h.
        if representation == "camera_lwh":
            dimensions = dimensions[:, [0, 2, 1]]
        elif representation not in ("camera_lhw_passthrough", "legacy_class_selective"):
            raise ValueError("Unknown representation")
    rows = []
    for i, name in enumerate(names):
        if name not in ("Car", "Pedestrian"):
            raise RuntimeError("Unexpected class: " + str(name))
        dims = dimensions[i]
        if representation == "legacy_class_selective" and name == "Pedestrian":
            dims = dims[[0, 2, 1]]
        rows.append([0 if name == "Car" else 1] + coordinates[i].tolist()
                    + [float(yaw[i])] + dims.tolist()
                    + [float(prediction["score"][i])])
    if rows and (not np.isfinite(rows).all() or np.any(np.array(rows)[:, 5:8] <= 0)):
        raise RuntimeError("Invalid prediction geometry")
    return rows


def matches(old, new, np):
    if len(old) != len(new):
        return False
    remaining = set(range(len(new)))
    for row in old:
        choices = [i for i in remaining if new[i][0] == row[0]
                   and np.max(np.abs(np.array(new[i][1:8])-row[1:8])) <= 0.002
                   and abs(new[i][8]-row[8]) <= SCORE_TOLERANCE]
        if not choices:
            return False
        best = min(choices, key=lambda i: np.max(np.abs(np.array(new[i][1:8])-row[1:8])))
        remaining.remove(best)
    return not remaining


def inventory(canonical):
    records = []
    for number, expected in enumerate(EXPECTED):
        sequence = "{:04d}".format(number)
        images = sorted((canonical / "image_02" / sequence).glob("*.png"))
        if len(images) != expected:
            raise RuntimeError("Image count changed: " + sequence)
        for image in images:
            frame = image.stem
            if not frame.isdigit() or len(frame) != 6:
                raise RuntimeError("Invalid image ID")
            lidar = canonical / "velodyne" / sequence / (frame + ".bin")
            records.append(dict(sample_id=sequence+frame, image=str(image),
                                lidar=str(lidar), lidar_available=lidar.is_file(),
                                calibration=str(canonical / "calib" / (sequence + ".txt"))))
    missing = {r["sample_id"] for r in records if not r["lidar_available"]}
    if missing != MISSING:
        raise RuntimeError("LiDAR availability differs from audited four-frame gap: " + str(missing))
    return records


def audit_saved_probe(args, root, output, checkpoint_sha):
    """Recheck original raw predictions and file identities; no network rerun."""
    import numpy as np
    prior = Path(args.probe).resolve()
    with (prior / "manifest.json").open() as stream:
        manifest = json.load(stream)
    if (manifest["mode"] != "probe" or manifest["source_hashes"] != HASHES
            or manifest["checkpoint_sha256"] != checkpoint_sha):
        raise RuntimeError("Saved probe provenance differs")
    for record in manifest["input_records"]:
        for key, digest in record["input_sha256"].items():
            if sha(record[key]) != digest:
                raise RuntimeError("Original probe input changed: " + record[key])
    with (prior / "result.pkl").open("rb") as stream:
        predictions = pickle.load(stream)
    expected = {sequence+frame for sequence, frames in PROBES.items() for frame in frames}
    ids = [str(p["frame_id"]) for p in predictions]
    if len(ids) != len(expected) or set(ids) != expected:
        raise RuntimeError("Saved probe frame coverage differs")
    comparisons = []
    for prediction in predictions:
        sample = str(prediction["frame_id"])
        reference = manifest["references"][sample]
        if sha(reference["path"]) != reference["sha256"]:
            raise RuntimeError("Stored reference changed")
        old = [[float(v) for v in line.split()] for line in
               Path(reference["path"]).read_text().splitlines() if line.strip()]
        new = prediction_rows(prediction, "legacy_class_selective", np)
        ok = matches(old, new, np)
        comparison = dict(sample_id=sample, passed=ok,
            stored_count=len(old), reproduced_count=len(new))
        comparisons.append(comparison)
        print("[K3 CENTERPOINT V2 AUDIT] " + json.dumps(comparison), flush=True)
    summary = dict(checkpoint_sha256=checkpoint_sha, source_hashes=HASHES,
        all_legacy_class_selective_pass=all(r["passed"] for r in comparisons),
        source_probe=str(prior), source_prediction_sha256=sha(prior / "result.pkl"),
        score_tolerance=SCORE_TOLERANCE, geometry_tolerance=0.002,
        representation="legacy_class_selective", comparisons=comparisons,
        script_sha256=sha(Path(__file__).resolve()))
    output.mkdir(parents=True, exist_ok=False)
    save(output / "probe_summary.json", summary)
    save(output / "source_manifest.json", manifest)
    print("[K3 CENTERPOINT V2 AUDIT COMPLETE] passed={}/{}".format(
        sum(r["passed"] for r in comparisons), len(comparisons)), flush=True)
    if not summary["all_legacy_class_selective_pass"]:
        raise RuntimeError("Unresolved compatibility mismatch; generation remains blocked")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("audit-probe", "probe", "generate"), required=True)
    parser.add_argument("--root", default=_os.getenv("AURA_MOT_CENTERPOINT_ROOT", ""))
    parser.add_argument("--canonical", default=_os.getenv("AURA_MOT_KITTI_DATA_DIR", ""))
    parser.add_argument("--output", required=True)
    parser.add_argument("--probe", help="Successful probe directory required for generate")
    parser.add_argument("--device", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()
    root, canonical, output = map(lambda p: Path(p).resolve(),
                                  (args.root, args.canonical, args.output))
    if output.exists():
        parser.error("Output exists; use a new run ID")
    if args.batch_size <= 0 or args.workers < 0:
        parser.error("Invalid loader settings")
    if args.mode in ("generate", "audit-probe") and not args.probe:
        parser.error("This mode requires --probe")
    for name, digest in HASHES.items():
        if sha(root / name) != digest:
            raise RuntimeError("Source/config changed: " + name)
    checkpoint_sha = sha(root / CHECKPOINT)
    if args.mode == "audit-probe":
        audit_saved_probe(args, root, output, checkpoint_sha)
        return
    all_frames = inventory(canonical)
    if args.mode == "probe":
        selected = []
        for sequence, frames in PROBES.items():
            for frame in frames:
                selected.append(dict(sample_id=sequence+frame,
                    image=str(canonical / "image_02" / sequence / (frame+".png")),
                    lidar=str(canonical / "velodyne" / sequence / (frame+".bin")),
                    calibration=str(canonical / "calib" / (sequence+".txt"))))
    else:
        selected = [r for r in all_frames if r["lidar_available"]]
        with (Path(args.probe) / "probe_summary.json").open() as stream:
            prior = json.load(stream)
        if not prior["all_legacy_class_selective_pass"] or prior["checkpoint_sha256"] != checkpoint_sha:
            raise RuntimeError("Probe not validated for this checkpoint/native-image pipeline")
        if prior["source_hashes"] != HASHES:
            raise RuntimeError("Probe source identity changed")
        if prior["script_sha256"] != sha(Path(__file__).resolve()):
            raise RuntimeError("Use the exact v2 script that audited the probe")
        original_probe = Path(prior["source_probe"])
        if sha(original_probe / "result.pkl") != prior["source_prediction_sha256"]:
            raise RuntimeError("Original raw probe predictions changed")

    for record in selected:
        for key in ("image", "lidar", "calibration"):
            path = Path(record[key])
            if not path.is_file():
                raise RuntimeError("Missing input: " + str(path))
        size = Path(record["lidar"]).stat().st_size
        if size == 0 or size % 16:
            raise RuntimeError("Invalid four-feature LiDAR binary")

    os.chdir(root)
    sys.path.insert(0, str(root))
    import numpy as np
    import torch
    from pcdet.config import cfg, cfg_from_yaml_file
    from pcdet.datasets.kitti.kitti_dataset import KittiDataset
    from pcdet.models import build_network, load_data_to_gpu
    from pcdet.utils import common_utils
    from torch.utils.data import DataLoader
    if torch.__version__ != "2.1.2+cu121" or not torch.cuda.is_available():
        raise RuntimeError("Use the audited centerpoint_pcdet environment")
    if not 0 <= args.device < torch.cuda.device_count():
        raise RuntimeError("Requested GPU unavailable")
    torch.cuda.set_device(args.device)
    np.random.seed(1024)  # Same NumPy setting as original tools/test.py.
    cfg_from_yaml_file(str(root / CONFIG), cfg)
    if list(cfg.CLASS_NAMES) != ["Car", "Pedestrian"]:
        raise RuntimeError("Unexpected model class mapping")
    output.mkdir(parents=True, exist_ok=False)
    data_root = output / "dataset"
    for name in ("velodyne", "image_2", "calib"):
        (data_root / "training" / name).mkdir(parents=True)
    (data_root / "ImageSets").mkdir()
    for record in selected:
        sample = record["sample_id"]
        for key, directory, extension in (("image", "image_2", ".png"),
                                          ("lidar", "velodyne", ".bin"),
                                          ("calibration", "calib", ".txt")):
            (data_root / "training" / directory / (sample+extension)).symlink_to(record[key])
    split = "amgs_k3"
    (data_root / "ImageSets" / (split+".txt")).write_text(
        "".join(r["sample_id"]+"\n" for r in selected))
    data_cfg = copy.deepcopy(cfg.DATA_CONFIG)
    data_cfg.DATA_PATH = str(data_root)
    data_cfg.DATA_SPLIT.test = split
    data_cfg.INFO_PATH.test = ["kitti_infos_amgs_k3.pkl"]
    logger = common_utils.create_logger(output / "inference.log", rank=0)
    dataset = KittiDataset(data_cfg, cfg.CLASS_NAMES, training=False,
                           root_path=data_root, logger=logger)
    with (output / "metadata_generation.log").open("w") as stream:
        with contextlib.redirect_stdout(stream):
            infos = dataset.get_infos(num_workers=4, has_label=False,
                count_inside_pts=False, sample_id_list=[r["sample_id"] for r in selected])
    if [r["point_cloud"]["lidar_idx"] for r in infos] != [r["sample_id"] for r in selected]:
        raise RuntimeError("Metadata dropped/reordered frames")
    if any("annos" in row for row in infos):
        raise RuntimeError("Annotation-dependent metadata forbidden")
    with (data_root / "kitti_infos_amgs_k3.pkl").open("xb") as stream:
        pickle.dump(infos, stream)
    dataset.kitti_infos = infos
    if dataset.training or dataset.data_augmentor is not None:
        raise RuntimeError("Training/augmentation unexpectedly enabled")
    reference_root = Path(_os.getenv(
        "AURA_MOT_KITTI_3D_REFERENCE",
        _os.path.join(_RELEASE_ROOT, "detector_outputs", "AURA_MOT_detector_inputs_release",
                      "KITTI", "calibration_0000_0015", "centerpoint", "detections_3d")))
    references = {}
    if args.mode == "probe":
        for record in selected:
            sample = record["sample_id"]
            path = reference_root / sample[:4] / (sample[4:]+".txt")
            lines = [line.split() for line in path.read_text().splitlines() if line.strip()]
            if any(len(row) != 9 for row in lines):
                raise RuntimeError("Reference format is not nine columns: " + str(path))
            references[sample] = dict(path=str(path), sha256=sha(path),
                                      rows=[[float(v) for v in row] for row in lines])
    for record in selected:
        record["input_sha256"] = {key: sha(record[key]) for key in ("image", "lidar", "calibration")}
    save(output / "frame_availability.json", all_frames)
    save(output / "manifest.json", dict(mode=args.mode, source_hashes=HASHES,
        checkpoint=str(root / CHECKPOINT), checkpoint_sha256=checkpoint_sha,
        python=sys.version, torch=torch.__version__, numpy=np.__version__,
        device=args.device, batch_size=args.batch_size, workers=args.workers,
        script_sha256=sha(__file__), input_records=selected,
        references=references, resolved_config=json.loads(json.dumps(cfg, default=str)),
        image_shape_policy="native image dimensions; no default-shape fallback",
        dimension_policy="Legacy class-selective compatibility: Car l,h,w; Pedestrian l,w,h; camera XYZ",
        compatibility_probe=str(Path(args.probe).resolve()) if args.probe else None,
        missing_lidar=sorted(MISSING), annotations_used=False))
    print("[K3 CENTERPOINT PREFLIGHT] frames={} missing_lidar={} mode={}".format(
        len(selected), len(MISSING), args.mode), flush=True)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.workers, pin_memory=True, drop_last=False,
        collate_fn=dataset.collate_batch)
    model = build_network(model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=dataset)
    model.load_params_from_file(filename=str(root / CHECKPOINT), logger=logger,
                                to_cpu=True, pre_trained_path=None)
    model.cuda(args.device)
    model.eval()
    predictions, comparisons, seen = [], [], set()
    selected_ids = {r["sample_id"] for r in selected}
    started = time.perf_counter()
    for batch in loader:
        load_data_to_gpu(batch)
        with torch.no_grad():
            predicted, _ = model(batch)
        annos = dataset.generate_prediction_dicts(batch, predicted, cfg.CLASS_NAMES, output_path=None)
        for prediction in annos:
            sample = str(prediction["frame_id"])
            if sample in seen or sample not in selected_ids:
                raise RuntimeError("Unexpected/repeated prediction ID")
            seen.add(sample)
            predictions.append(prediction)
            if args.mode == "probe":
                old = references[sample]["rows"]
                checks = {rep: matches(old, prediction_rows(prediction, rep, np), np)
                    for rep in ("camera_lwh", "camera_lhw_passthrough", "lidar_lwh", "legacy_class_selective")}
                comparison = dict(sample_id=sample, stored_count=len(old),
                    reproduced_count=len(prediction["name"]), matches=checks,
                    stored_first=old[:1], camera_lwh_first=prediction_rows(prediction, "camera_lwh", np)[:1],
                    camera_lhw_first=prediction_rows(prediction, "camera_lhw_passthrough", np)[:1],
                    lidar_first=prediction_rows(prediction, "lidar_lwh", np)[:1])
                comparisons.append(comparison)
                print("[K3 CENTERPOINT PROBE] " + json.dumps(comparison), flush=True)
            else:
                destination = output / "detections_3d" / sample[:4]
                destination.mkdir(parents=True, exist_ok=True)
                with (destination / (sample[4:]+".txt")).open("x") as stream:
                    for row in prediction_rows(prediction, "legacy_class_selective", np):
                        stream.write(str(int(row[0])) + " " + " ".join("{:.4f}".format(v) for v in row[1:]) + "\n")
        if args.mode == "generate" and len(seen) % 100 < args.batch_size:
            print("[K3 CENTERPOINT PROGRESS] {}/{}".format(len(seen), len(selected)), flush=True)
    torch.cuda.synchronize(args.device)
    elapsed = time.perf_counter()-started
    if seen != selected_ids:
        raise RuntimeError("Incomplete prediction coverage")
    with (output / "result.pkl").open("xb") as stream:
        pickle.dump(predictions, stream)
    for name, digest in HASHES.items():
        if sha(root / name) != digest:
            raise RuntimeError("Source changed during inference")
    if sha(root / CHECKPOINT) != checkpoint_sha:
        raise RuntimeError("Checkpoint changed during inference")
    if args.mode == "probe":
        summary = dict(checkpoint_sha256=checkpoint_sha, source_hashes=HASHES,
            all_camera_lwh_pass=all(r["matches"]["camera_lwh"] for r in comparisons),
            comparisons=comparisons, seconds=elapsed)
        save(output / "probe_summary.json", summary)
        print("[K3 CENTERPOINT PROBE COMPLETE] camera_lwh_pass={}".format(
            summary["all_camera_lwh_pass"]), flush=True)
    else:
        # Empty files represent unavailable LiDAR, distinct from available scans
        # producing no detections. frame_availability.json preserves the distinction.
        for sample in sorted(MISSING):
            destination = output / "detections_3d" / sample[:4]
            destination.mkdir(parents=True, exist_ok=True)
            (destination / (sample[4:]+".txt")).touch(exist_ok=False)
        save(output / "complete.json", dict(inferred_frames=len(predictions),
            unavailable_lidar_frames=sorted(MISSING), timeline_frames=len(all_frames),
            seconds=elapsed, detector_objects=sum(len(r["name"]) for r in predictions)))
        print("[K3 CENTERPOINT COMPLETE] " + str(output), flush=True)


if __name__ == "__main__":
    main()
