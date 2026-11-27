"""Isolated nuScenes baseline and evaluator audit for amgs-B1 preparation.

Python 3.7 compatible. Does not edit threshold/config files or open old result
folders for writing. Existing tracker input-cache behavior is unchanged.
This script runs no TPE and does not claim cross-sequence optimization results.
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
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import sys
import time
import types


SCENES = tuple("scene-{:04d}".format(i) for i in range(92, 102))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def plain(value):
    """Normalize NumPy scalars/arrays and undefined devkit metrics for JSON."""
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if hasattr(value, "tolist"):
        return plain(value.tolist())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def save(path, value):
    with Path(path).open("w") as stream:
        json.dump(plain(value), stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def load_helper(path):
    spec = importlib.util.spec_from_file_location("amgs_nusc_eval", str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def redirect_results(sequence, destination):
    def folder(self, params, identifier, suffix):
        if suffix not in ("3d", "2d_projected_3d"):
            raise ValueError("Unexpected output suffix: " + str(suffix))
        path = destination / "markers" / suffix
        path.mkdir(parents=True, exist_ok=True)
        return str(path)
    sequence.get_results_folder_name = types.MethodType(folder, sequence)


def audit_scene(helper, result_file, scene, destination):
    """Use the installed scene evaluator and capture its returned raw metrics."""
    original = helper.TrackingEval
    captured = []

    class Capture(original):
        def evaluate(self, *args, **kwargs):
            result = super().evaluate(*args, **kwargs)
            captured.append(plain(result[0].serialize()))
            return result

    helper.TrackingEval = Capture
    try:
        with (destination / "evaluation.log").open("w") as stream:
            with contextlib.redirect_stdout(stream), contextlib.redirect_stderr(stream):
                returned = helper.evaluate_scene(str(result_file), scene,
                                                  str(destination / "devkit"))
    finally:
        helper.TrackingEval = original
    if len(captured) != 1:
        raise RuntimeError("Expected one serialized devkit result")
    raw = captured[0]
    save(destination / "devkit_metrics_serialized.json", raw)
    labels = raw.get("label_metrics", {})
    classes = {}
    for cls, alias in (("car", "car"), ("pedestrian", "ped")):
        def metric(name):
            return labels.get(name, {}).get(cls)
        gt = metric("gt")
        mota = returned.get("mota_" + alias)
        classes[cls] = {
            "gt_effective": gt, "fn": metric("fn"), "fp": metric("fp"),
            "ids": returned.get("ids_" + alias),
            "mota_fraction": mota,
            "mota_percent": float(mota) * 100.0 if mota is not None else None,
            "amota_fraction": returned.get("amota_" + alias),
        }
    record = {"scene": scene, "classes": classes,
              "helper_metrics": returned, "prediction_sha256": sha(result_file),
              "available_label_metrics": sorted(labels),
              "scope": "Existing official-devkit-based helper restricted to one scene"}
    save(destination / "metrics.json", record)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=_TRACKER_ROOT)
    parser.add_argument("--scenes", default=",".join(SCENES))
    parser.add_argument("--output", required=True, help="New directory only")
    args = parser.parse_args()
    scenes = args.scenes.split(",")
    if not scenes or len(set(scenes)) != len(scenes) or any(s not in SCENES for s in scenes):
        parser.error("Use distinct scenes from " + ",".join(SCENES))
    root = Path(args.root).resolve()
    output = Path(args.output).resolve()
    if output.exists():
        parser.error("Output already exists; choose a new output directory")
    if os.environ.get("SPLIT_NAME") != "val":
        parser.error("Run with SPLIT_NAME=val")
    sys.path.insert(0, str(root))
    os.chdir(str(root))
    import numpy as np
    from configs.params import NUSCENES_BEST_PARAMS
    from configs.local_variables import NUSCENES_WORK_DIR, NUSCENES_DATA_DIR, SPLIT
    from dataset_classes.nuscenes.dataset import MOTDatasetNuScenes
    from inputs import utils as input_utils
    input_utils.DETECTIONS_MMDETECTION_CASCADE_NUIMAGES_NUSCENES = (
        _os.getenv("AURA_MOT_NUSCENES_CASCADE_2D_DIR", _os.path.join(_os.path.join(_RELEASE_ROOT, "detector_outputs", "AURA_MOT_detector_inputs_release", "nuScenes"), "cascade_2d")))
    input_utils.DETECTIONS_CENTER_POINT_NUSCENES = (
        _os.getenv("AURA_MOT_NUSCENES_CENTERPOINT_3D_DIR", _os.path.join(_os.path.join(_RELEASE_ROOT, "detector_outputs", "AURA_MOT_detector_inputs_release", "nuScenes"), "centerpoint_3d")))
    from tracking.tracks import Track
    if SPLIT != "val":
        raise RuntimeError("Imported split is not val")
    params = copy.deepcopy(NUSCENES_BEST_PARAMS)
    if params.get("first_matching_method") != "maha_hybrid":
        raise RuntimeError("Expected nuScenes maha_hybrid baseline")
    if params.get("chi2_gate") != 7.815:
        raise RuntimeError("Current baseline gate changed; inspect before proceeding")
    for key in ("coverage_shadow", "innovation_log", "first_stage_decision_log",
                "byte_stage2", "visual_stage2", "chi2_gate_per_class"):
        if params.get(key):
            raise RuntimeError("Unexpected experimental configuration: " + key)
    sources = ("run_tracking.py", "eval_nuscenes_single_scene.py", "configs/params.py",
               "configs/local_variables.py", "tracking/tracking_manager.py",
               "tracking/data_association.py", "tracking/utils_association.py",
               "tracking/tracks.py", "tracking/utils_tracks.py", "dataset_classes/mot_sequence.py",
               "dataset_classes/mot_frame.py", "dataset_classes/nuscenes/dataset.py",
               "dataset_classes/nuscenes/sequence.py", "dataset_classes/nuscenes/reporting.py",
               "inputs/utils.py", "inputs/loading.py")
    hashes = {name: sha(root / name) for name in sources}
    helper = load_helper(root / "eval_nuscenes_single_scene.py")
    if Path(helper.DATAROOT).resolve() != Path(NUSCENES_DATA_DIR).resolve():
        raise RuntimeError("Tracking/evaluation nuScenes dataroots differ")
    output.mkdir(parents=True, exist_ok=False)
    manifest = {"version": "amgs-N0-EXT10", "gate": 7.815, "scenes": scenes,
                "params": params, "seed": 42, "source_hashes": hashes,
                "script_sha256": sha(Path(__file__).resolve()), "python": sys.version,
                "work_dir": NUSCENES_WORK_DIR, "dataroot": NUSCENES_DATA_DIR,
                "det_source": input_utils.CENTER_POINT,
                "seg_source": input_utils.MMDETECTION_CASCADE_NUIMAGES,
                "timing_scope": "Includes sequence construction, lazy detection loading, fusion/tracking/reporting; excludes dataset initialization, detectors and evaluation",
                "evidence_scope": "Ten predeclared official validation development scenes; not an untouched official test"}
    save(output / "manifest.json", manifest)
    dataset = MOTDatasetNuScenes(work_dir=NUSCENES_WORK_DIR,
                                det_source=input_utils.CENTER_POINT,
                                seg_source=input_utils.MMDETECTION_CASCADE_NUIMAGES,
                                version="v1.0-trainval")
    helper._NUSC = dataset.nusc  # Reuse identical metadata, not a second full load.
    expected = set(dataset.sequence_names(SPLIT))
    if not set(scenes).issubset(expected):
        raise RuntimeError("Requested scenes are not in the configured val split")
    records = []
    combined = {"meta": copy.deepcopy(dataset.submission["meta"]), "results": {}}
    for scene in scenes:
        destination = output / scene
        destination.mkdir()
        random.seed(42)
        np.random.seed(42)
        Track.count = 0
        dataset.submission = {"meta": copy.deepcopy(combined["meta"]), "results": {}}
        print("[amgs-N0 START] " + scene, flush=True)
        started = time.perf_counter()
        sequence = dataset.get_sequence(SPLIT, scene)
        sequence.mot.set_track_manager_params(copy.deepcopy(params))
        redirect_results(sequence, destination)
        with (destination / "tracking.log").open("w") as stream:
            with contextlib.redirect_stdout(stream), contextlib.redirect_stderr(stream):
                info = sequence.perform_tracking_for_eval(copy.deepcopy(params))
        elapsed = time.perf_counter() - started
        if "total_time_mot" not in info:
            raise RuntimeError("Sequence skipped; see tracking.log")
        results = dataset.submission["results"]
        if set(results) != set(sequence.frame_names):
            raise RuntimeError("Prediction sample coverage differs from input scene")
        path = destination / "v1.0-trainval_tracking.json"
        save(path, dataset.submission)
        combined["results"].update(copy.deepcopy(results))
        det3 = sequence.dets_3d_per_frame
        det2 = sequence.dets_2d_multicam_per_frame
        n3 = sum(len(det3.get(token, [])) for token in sequence.frame_names)
        n2 = sum(len(values) for token in sequence.frame_names
                 for values in det2.get(token, {}).values())
        record = {"scene": scene, "frames": len(sequence.frame_names),
                  "gate": 7.815, "tracking_seconds": elapsed,
                  "tracking_fps": len(sequence.frame_names) / elapsed,
                  "parsed_3d": n3, "parsed_2d": n2,
                  "matched_stage1": info.get("matched_tracks_first_total", 0),
                  "matched_stage2": info.get("matched_tracks_second_total", 0),
                  "prediction_sha256": sha(path)}
        save(destination / "tracking_summary.json", record)
        print("[amgs-N0 TRACKED] " + json.dumps(plain(record), sort_keys=True), flush=True)
        if n3 == 0 or n2 == 0:
            raise RuntimeError("Entire scene has empty 3D or 2D input; verify detector loading before optimization")
        eval_start = time.perf_counter()
        evaluated = audit_scene(helper, path, scene, destination)
        record.update(evaluated)
        record["evaluation_seconds"] = time.perf_counter() - eval_start
        save(destination / "metrics.json", record)
        records.append(record)
        save(output / "baseline_metrics.json", records)
        print("[amgs-N0 METRICS] " + json.dumps(plain(record), sort_keys=True), flush=True)
    save(output / "v1.0-trainval_tracking.json", combined)
    if hashes != {name: sha(root / name) for name in sources}:
        raise RuntimeError("Source files changed during the run")
    print("[amgs-N0 COMPLETE] " + str(output), flush=True)


if __name__ == "__main__":
    main()
