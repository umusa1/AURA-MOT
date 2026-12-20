"""AURA-MOT nuScenes rolling-history AMGS.

Runs isolated from N0/N2. By default the first validation target uses the
fixed 16-scene training history; each later target shifts that history forward
by one scene. ``--history-length`` can select a shorter ordered history.
Training-scene calibration uses the official train annotations; validation
targets are evaluated only after their threshold has been selected.

Python 3.7 compatible. Start with --mode smoke to verify official train-split
evaluation before launching the full, long-running optimization.
"""
import os as _os
_SCRIPT_DIR = _os.path.dirname(_os.path.abspath(__file__))
_RELEASE_ROOT = _os.path.abspath(_os.path.join(_SCRIPT_DIR, ".."))
_TRACKER_ROOT = _os.path.join(_RELEASE_ROOT, "src", "aura_mot")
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
import tempfile


VERSION = "AURA-MOT nuScenes rolling AMGS"
TRAIN_SCENES = (
    "scene-0001", "scene-0002", "scene-0004", "scene-0005",
    "scene-0006", "scene-0007", "scene-0008", "scene-0009",
    "scene-0010", "scene-0011", "scene-0019", "scene-0020",
    "scene-0021", "scene-0022", "scene-0023", "scene-0024",
)
VAL_SCENES = tuple("scene-{:04d}".format(i) for i in range(92, 102))
ORDERED_SCENES = TRAIN_SCENES + VAL_SCENES
SPLIT = dict((s, "train") for s in TRAIN_SCENES)
SPLIT.update(dict((s, "val") for s in VAL_SCENES))
TRIALS = 15
STARTUP_TRIALS = 3
SEED = 42
ALPHA = 0.05
BETA = 0.05
FPS_REF = 25.0
TAU0 = 7.815
TAU_MIN, TAU_MAX = 0.352, 11.345


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            digest.update(block)
    return digest.hexdigest()


def plain(value):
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
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w") as stream:
        json.dump(plain(value), stream, indent=2, sort_keys=True,
                  allow_nan=False)
        stream.write("\n")
    temporary.replace(path)


def load(path):
    with Path(path).open() as stream:
        return json.load(stream)


def import_file(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def rolling_history(target, history_length=16):
    index = ORDERED_SCENES.index(target)
    if index < len(TRAIN_SCENES) or history_length < 1 or index < history_length:
        raise ValueError("Target must be a validation scene")
    return list(ORDERED_SCENES[index - history_length:index])


def install_split_aware_evaluator(helper):
    """Adapt the existing scene helper to train or val for this scene only."""
    def evaluate_scene(results_file, scene_name, output_dir):
        split = SPLIT[scene_name]
        tokens = set(helper.scene_sample_tokens(scene_name))
        with Path(results_file).open() as stream:
            full = json.load(stream)
        subset = {key: value for key, value in full["results"].items()
                  if key in tokens}
        missing = tokens - set(subset)
        if missing:
            raise RuntimeError("{} has {} missing prediction samples".format(
                scene_name, len(missing)))
        handle = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False)
        try:
            json.dump({"results": subset, "meta": full["meta"]}, handle)
            handle.close()
            original = helper._loaders.create_splits_scenes
            helper._loaders.create_splits_scenes = lambda: {split: [scene_name]}
            try:
                evaluator = helper.TrackingEval(
                    config=helper.config_factory("tracking_nips_2019"),
                    result_path=handle.name, eval_set=split,
                    output_dir=str(output_dir), nusc_version=helper.VERSION,
                    nusc_dataroot=helper.DATAROOT, verbose=False)
                metrics, _ = evaluator.evaluate()
            finally:
                helper._loaders.create_splits_scenes = original
        finally:
            try:
                os.unlink(handle.name)
            except OSError:
                pass
        serialized = metrics.serialize()
        labels = serialized.get("label_metrics", {})

        def metric(name, cls):
            value = labels.get(name, {}).get(cls)
            return None if value is None or not math.isfinite(float(value)) else float(value)

        return {
            "scene": scene_name,
            "mota_car": metric("mota", "car"),
            "mota_ped": metric("mota", "pedestrian"),
            "ids_car": int(metric("ids", "car") or 0),
            "ids_ped": int(metric("ids", "pedestrian") or 0),
            "amota_car": metric("amota", "car"),
            "amota_ped": metric("amota", "pedestrian"),
            "amota_all": serialized.get("amota"),
        }
    helper.evaluate_scene = evaluate_scene


def get_raw_counts(helper, nusc, scene_name):
    from nuscenes.eval.tracking.data_classes import TrackingBox

    split = SPLIT[scene_name]
    original = helper._loaders.create_splits_scenes
    helper._loaders.create_splits_scenes = lambda: {split: [scene_name]}
    try:
        boxes = helper._loaders.load_gt(
            nusc, split, TrackingBox, verbose=False)
    finally:
        helper._loaders.create_splits_scenes = original
    counts = {"car": 0, "pedestrian": 0}
    for sample_token in helper.scene_sample_tokens(scene_name):
        sample_boxes = boxes[sample_token]
        for box in sample_boxes:
            if box.tracking_name in counts:
                counts[box.tracking_name] += 1
    return counts


def objective(compute_f, record, raw_counts, fps):
    classes = record["classes"]
    motas = []
    for cls in ("car", "pedestrian"):
        value = classes[cls]["mota_percent"]
        if classes[cls]["gt_effective"] > 0:
            if value is None or not math.isfinite(float(value)):
                raise RuntimeError("Missing MOTA for positive-GT {}".format(cls))
            motas.append(float(value))
        else:
            motas.append(None)
    return float(compute_f(
        motas[0], motas[1], classes["car"]["ids"],
        classes["pedestrian"]["ids"], alpha=ALPHA, fps=fps,
        beta=BETA, fps_ref=FPS_REF,
        gt_count=raw_counts["car"] + raw_counts["pedestrian"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("smoke", "all"), required=True)
    parser.add_argument("--root", default=_TRACKER_ROOT)
    parser.add_argument("--baseline-helper", default=_os.path.join(_SCRIPT_DIR, "run_nuscenes_fixed_gate_baseline.py"))
    parser.add_argument("--objective-helper", default=_os.path.join(_SCRIPT_DIR, "evaluate_nuscenes_amgs_objective.py"))
    parser.add_argument("--baseline", default=_os.getenv("AURA_MOT_NUSCENES_FIXED_BASELINE_DIR", _os.path.join(_OUTPUT_ROOT, "nuscenes_fixed_baseline")))
    parser.add_argument("--targets", default="scene-0097,scene-0098,scene-0099,scene-0100,scene-0101")
    parser.add_argument("--history-length", type=int, default=16,
                        help="number of preceding ordered scenes used for each target (default: 16)")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.history_length < 1 or args.history_length > len(TRAIN_SCENES):
        parser.error("--history-length must be between 1 and {}".format(len(TRAIN_SCENES)))
    if os.environ.get("SPLIT_NAME") != "val" or os.environ.get("NUSC_PROFILE") != "baseline":
        parser.error("Run with SPLIT_NAME=val NUSC_PROFILE=baseline")
    root, output, baseline = (Path(p).resolve() for p in
                              (args.root, args.output, args.baseline))
    if output.exists():
        parser.error("Output already exists; choose a new run ID")

    sys.path.insert(0, str(root))
    os.chdir(str(root))
    import numpy as np
    import optuna
    from configs.params import NUSCENES_BEST_PARAMS
    from configs.local_variables import NUSCENES_WORK_DIR, NUSCENES_DATA_DIR, SPLIT as CONFIG_SPLIT
    from dataset_classes.nuscenes.dataset import MOTDatasetNuScenes
    from inputs import utils as input_utils
    from tracking.tracks import Track

    if CONFIG_SPLIT != "val":
        raise RuntimeError("Expected configured validation split")
    if optuna.__version__ != "4.0.0":
        raise RuntimeError("Expected Optuna 4.0.0, found " + optuna.__version__)
    input_utils.DETECTIONS_MMDETECTION_CASCADE_NUIMAGES_NUSCENES = (
        _os.getenv("AURA_MOT_NUSCENES_CASCADE_2D_DIR", _os.path.join(_os.path.join(_RELEASE_ROOT, "detector_outputs", "AURA_MOT_detector_inputs_release", "nuScenes"), "cascade_2d")))
    input_utils.DETECTIONS_CENTER_POINT_NUSCENES = (
        _os.getenv("AURA_MOT_NUSCENES_CENTERPOINT_3D_DIR", _os.path.join(_os.path.join(_RELEASE_ROOT, "detector_outputs", "AURA_MOT_detector_inputs_release", "nuScenes"), "centerpoint_3d")))

    base = import_file("n3_n0_tools", args.baseline_helper)
    original = import_file("n3_n2_objective", args.objective_helper)
    helper = base.load_helper(root / "eval_nuscenes_single_scene.py")
    if Path(helper.DATAROOT).resolve() != Path(NUSCENES_DATA_DIR).resolve():
        raise RuntimeError("Evaluation and tracking NuScenes roots differ")
    install_split_aware_evaluator(helper)

    params = copy.deepcopy(NUSCENES_BEST_PARAMS)
    if params.get("chi2_gate") != TAU0:
        raise RuntimeError("Baseline gate changed from 7.815")
    compute_f = original.original_compute(root / "adaptive_tuning_nuscenes.py")
    fixed = load(baseline / "manifest.json")
    if fixed.get("gate") != TAU0 or fixed.get("scenes") != list(VAL_SCENES):
        raise RuntimeError("Fixed N3 baseline cohort/gate does not match protocol")
    if sha(args.baseline_helper) != fixed.get("script_sha256"):
        raise RuntimeError("Fixed-baseline helper differs from the completed run")
    source_hashes = fixed.get("source_hashes", {})
    changed_sources = [name for name, digest in source_hashes.items()
                       if sha(root / name) != digest]
    if changed_sources:
        raise RuntimeError("Tracker/evaluator source changed: " + ", ".join(changed_sources))
    if fixed.get("params") != base.plain(params):
        raise RuntimeError("Fixed N3 baseline tracker parameters differ")

    dataset = MOTDatasetNuScenes(
        work_dir=NUSCENES_WORK_DIR, det_source=input_utils.CENTER_POINT,
        seg_source=input_utils.MMDETECTION_CASCADE_NUIMAGES,
        version="v1.0-trainval")
    helper._NUSC = dataset.nusc
    if not set(TRAIN_SCENES).issubset(dataset.sequence_names("train")):
        raise RuntimeError("Calibration scene list is not in official train split")
    if not set(VAL_SCENES).issubset(dataset.sequence_names("val")):
        raise RuntimeError("Target scene list is not in official val split")

    requested_targets = tuple(VAL_SCENES if args.targets == "all" else args.targets.split(","))
    if (not requested_targets or len(set(requested_targets)) != len(requested_targets)
            or not set(requested_targets).issubset(set(VAL_SCENES))):
        parser.error("--targets must be distinct official validation scenes in VAL_SCENES")
    active_targets = (requested_targets if args.mode == "all" else
                      (TRAIN_SCENES[0], VAL_SCENES[0]))
    if args.mode == "smoke":
        active_scenes = (TRAIN_SCENES[0], VAL_SCENES[0])
    else:
        active_scenes = ORDERED_SCENES
    raw_cache = {scene: get_raw_counts(helper, dataset.nusc, scene)
                 for scene in active_scenes}

    output.mkdir(parents=True, exist_ok=False)
    cascade_manifest = Path(input_utils.DETECTIONS_MMDETECTION_CASCADE_NUIMAGES_NUSCENES) / "manifest.json"
    centerpoint_json = Path(input_utils.DETECTIONS_CENTER_POINT_NUSCENES) / "val.json"
    run_manifest = {
        "version": VERSION, "mode": args.mode,
        "train_scenes": list(TRAIN_SCENES),
        "available_validation_scenes": list(VAL_SCENES),
        "validation_targets": [s for s in active_targets if s in VAL_SCENES],
        "history_length": args.history_length,
        "rolling_rule": "ordered {}-scene window over the declared training scenes followed by preceding validation scenes".format(args.history_length),
        "trials": TRIALS, "startup_trials": STARTUP_TRIALS, "seed": SEED,
        "objective_weights": {"alpha": ALPHA, "beta": BETA, "fps_ref": FPS_REF},
        "gate": {"warm_start": TAU0, "bounds": [TAU_MIN, TAU_MAX]},
        "detector_inputs": {"cascade_manifest_sha256": sha(cascade_manifest),
                            "centerpoint_combined_sha256": sha(centerpoint_json)},
        "fixed_baseline_manifest_sha256": sha(baseline / "manifest.json"),
        "baseline_source_hashes": source_hashes,
        "runner_sha256": sha(Path(__file__).resolve()),
        "fixed_params": base.plain(params), "python": sys.version,
        "optuna": optuna.__version__, "numpy": np.__version__,
        "raw_gt_counts": raw_cache,
        "evidence_scope": "supervised rolling-history development evaluation; prior completed scenes provide annotated calibration data",
    }
    save(output / "manifest.json", run_manifest)
    print("[AURA-MOT nuScenes PREFLIGHT PASS] " + json.dumps({
        "mode": args.mode, "train_scenes": list(TRAIN_SCENES),
        "targets": list(active_targets), "raw_gt": raw_cache,
        "optuna": optuna.__version__}, sort_keys=True), flush=True)

    def track_scenes(scenes, gate, destination):
        dataset.reset()
        random.seed(SEED)
        np.random.seed(SEED)
        Track.count = 0
        destination.mkdir(parents=True, exist_ok=False)
        local_params = copy.deepcopy(params)
        local_params["chi2_gate"] = float(gate)
        tracked, tracking_info = {}, {}
        elapsed_total, frame_total = 0.0, 0
        for scene_name in scenes:
            scene_dir = destination / scene_name
            scene_dir.mkdir(parents=True, exist_ok=False)
            started = time.perf_counter()
            sequence = dataset.get_sequence(SPLIT[scene_name], scene_name)
            sequence.mot.set_track_manager_params(copy.deepcopy(local_params))
            base.redirect_results(sequence, scene_dir)
            with (scene_dir / "tracking.log").open("w") as stream:
                with contextlib.redirect_stdout(stream), contextlib.redirect_stderr(stream):
                    info = sequence.perform_tracking_for_eval(copy.deepcopy(local_params))
            elapsed = time.perf_counter() - started
            if "total_time_mot" not in info:
                raise RuntimeError("Tracking skipped scene " + scene_name)
            frame_names = list(sequence.frame_names)
            if set(dataset.submission["results"]).issuperset(set(frame_names)) is False:
                raise RuntimeError("Missing submission frames for " + scene_name)
            n3 = sum(len(sequence.dets_3d_per_frame.get(token, []))
                     for token in frame_names)
            n2 = sum(len(values) for token in frame_names
                     for values in sequence.dets_2d_multicam_per_frame.get(token, {}).values())
            if n3 == 0 or n2 == 0:
                raise RuntimeError("Empty modality input for " + scene_name)
            pred = scene_dir / "v1.0-trainval_tracking.json"
            base.save(pred, {"meta": dataset.submission["meta"],
                      "results": {token: dataset.submission["results"][token]
                                  for token in frame_names}})
            tracked[scene_name] = (sequence, pred, scene_dir)
            tracking_info[scene_name] = {
                "frames": len(frame_names), "tracking_seconds": elapsed,
                "parsed_2d": n2, "parsed_3d": n3,
                "matched_stage1": info.get("matched_tracks_first_total", 0),
                "matched_stage2": info.get("matched_tracks_second_total", 0),
                "prediction_sha256": sha(pred), "gate": float(gate),
            }
            elapsed_total += elapsed
            frame_total += len(frame_names)
            print("[AURA-MOT nuScenes TRACKED] scene={} split={} gate={:.4f} frames={} seconds={:.2f}".format(
                scene_name, SPLIT[scene_name], gate, len(frame_names), elapsed), flush=True)
        fps = frame_total / elapsed_total if elapsed_total else 0.0
        return tracked, tracking_info, fps

    def evaluate_scenes(scenes, tracked, tracking_info, fps, destination):
        records = []
        for scene_name in scenes:
            sequence, prediction, scene_dir = tracked[scene_name]
            started = time.perf_counter()
            row = base.audit_scene(helper, prediction, scene_name, scene_dir)
            eval_seconds = time.perf_counter() - started
            row.update(tracking_info[scene_name])
            row.update(scene=scene_name, split=SPLIT[scene_name],
                       tracking_fps=fps, combined_calibration_fps=fps,
                       evaluation_seconds=eval_seconds,
                       raw_gt_counts=raw_cache[scene_name],
                       raw_gt_objective_denominator=sum(raw_cache[scene_name].values()))
            if SPLIT[scene_name] == "val":
                fixed_row = load(baseline / scene_name / "metrics.json")
                for cls in ("car", "pedestrian"):
                    if row["classes"][cls]["gt_effective"] != fixed_row["classes"][cls]["gt_effective"]:
                        raise RuntimeError("Validation evaluator GT changed for " + scene_name)
            base.save(scene_dir / "metrics.json", row)
            records.append(row)
            print("[AURA-MOT nuScenes METRICS] " + json.dumps(plain(row), sort_keys=True), flush=True)
        save(destination / "metrics.json", records)
        return records

    if args.mode == "smoke":
        smoke_dir = output / "smoke"
        tracked, tracking_info, fps = track_scenes(active_scenes, TAU0, smoke_dir)
        rows = evaluate_scenes(active_scenes, tracked, tracking_info, fps, smoke_dir)
        if len(rows) != 2:
            raise RuntimeError("Train/val split-aware smoke did not evaluate two scenes")
        print("[AURA-MOT nuScenes SMOKE COMPLETE] " + str(output), flush=True)
        return

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    all_selections, all_evaluations = [], []
    for target in active_targets:
        history = rolling_history(target, args.history_length)
        fold_dir = output / target
        fold_dir.mkdir(parents=True, exist_ok=False)
        trials = []
        study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=SEED,
                                               n_startup_trials=STARTUP_TRIALS))
        study.enqueue_trial({"tau_chi2": TAU0})
        print("[AURA-MOT nuScenes WINDOW] optimize={} evaluate={}".format(
            ",".join(history), target), flush=True)

        def trial_objective(trial):
            raw_gate = trial.suggest_float("tau_chi2", TAU_MIN, TAU_MAX)
            gate = round(float(raw_gate), 4)
            trial_dir = fold_dir / ("trial{:02d}".format(trial.number))
            started = time.perf_counter()
            tracked, tracking_info, fps = track_scenes(history, gate, trial_dir)
            records = evaluate_scenes(history, tracked, tracking_info, fps, trial_dir)
            values = [objective(compute_f, row, raw_cache[row["scene"]], fps)
                      for row in records]
            score = sum(values) / len(values)
            entry = {"trial": trial.number, "gate": gate,
                     "gate_raw": raw_gate, "objective": score,
                     "per_scene_objectives": dict((r["scene"], v)
                                                   for r, v in zip(records, values)),
                     "calibration_scenes": history, "calibration_fps": fps,
                     "seconds": time.perf_counter() - started,
                     "phase": "warm_start" if trial.number == 0 else
                              "startup" if trial.number < STARTUP_TRIALS else "tpe"}
            trials.append(entry)
            save(fold_dir / "calibration_trials.json", trials)
            print("[AURA-MOT nuScenes TRIAL] target={} trial={} phase={} gate={:.4f} f={:.9f} FPS={:.2f} seconds={:.1f}".format(
                target, trial.number, entry["phase"], gate, score, fps,
                entry["seconds"]), flush=True)
            return score

        started = time.perf_counter()
        study.optimize(trial_objective, n_trials=TRIALS, n_jobs=1)
        best = next(row for row in trials if row["trial"] == study.best_trial.number)
        selection = {"target": target, "history": history,
                     "gate": best["gate"], "best_trial": best["trial"],
                     "calibration_objective": best["objective"],
                     "calibration_seconds": time.perf_counter() - started}
        save(fold_dir / "selected_threshold.json", selection)
        print("[AURA-MOT nuScenes SELECTED] " + json.dumps(selection, sort_keys=True), flush=True)

        eval_dir = fold_dir / "evaluation"
        tracked, tracking_info, fps = track_scenes([target], selection["gate"], eval_dir)
        rows = evaluate_scenes([target], tracked, tracking_info, fps, eval_dir)
        evaluation = rows[0]
        evaluation["selected_threshold"] = selection["gate"]
        evaluation["calibration_objective"] = selection["calibration_objective"]
        save(eval_dir / "metrics.json", evaluation)
        all_selections.append(selection)
        all_evaluations.append(evaluation)
        save(output / "selections.json", all_selections)
        save(output / "evaluation_metrics.json", all_evaluations)

    print("[AURA-MOT nuScenes COMPLETE] " + str(output), flush=True)


if __name__ == "__main__":
    main()
