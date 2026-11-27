"""amgs-N2: original nuScenes objective and batch timing, excluded-scene folds.

Original configs/results are preserved. Reuses the existing N0 evaluator helper
and K2 output-isolation adapter. Python 3.7 compatible. Metadata is reused;
submission and detection caches are reset before each candidate, outside FPS.
"""
import os as _os
_SCRIPT_DIR = _os.path.dirname(_os.path.abspath(__file__))
_RELEASE_ROOT = _os.path.abspath(_os.path.join(_SCRIPT_DIR, "..", ".."))
_TRACKER_ROOT = _os.path.join(_RELEASE_ROOT, "code", "portable", "AURA-MOT")
_OUTPUT_ROOT = _os.path.join(_RELEASE_ROOT, "outputs")

import argparse
import ast
import contextlib
import copy
import hashlib
import importlib.util
import inspect
import json
import math
import os
from pathlib import Path
import random
import re
import sys
import time

SCENES = ("scene-0092", "scene-0093", "scene-0094", "scene-0095", "scene-0096")
RAW_COUNTS = {"scene-0092": {"car": 385, "pedestrian": 183},
              "scene-0093": {"car": 1049, "pedestrian": 82},
              "scene-0094": {"car": 469, "pedestrian": 68},
              "scene-0095": {"car": 692, "pedestrian": 240},
              "scene-0096": {"car": 502, "pedestrian": 241}}
RAW_GT = {s: sum(v.values()) for s, v in RAW_COUNTS.items()}
K2_SHA = "a0fd839116d0e64d322a6ecaf7a2ef9a2849c55315dc2c61a92f292b5af7c38f"
BASE_SHA = "e173d58c327dd326566ac8b1f9c2f933c90902c5e1b2dfed6b5ec3437b0687d5"
ORIGINAL_SHA = "79329dd5d3c6861dd2485cba671b6de3836de0810ec9c6c87d6becf85d50f144"
PROTOCOL = {
    "version": "amgs-N2", "trials": 15, "startup_trials": 3, "seed": 42,
    "alpha": 0.05, "beta": 0.05, "fps_ref": 25.0,
    "warm_start": 7.815, "bounds": [0.352, 11.345], "gate_decimals": 4,
    "raw_gt": RAW_GT, "raw_counts": RAW_COUNTS,
    "objective": "mean original compute_f across four calibration scenes using one combined calibration Total framerate",
    "fps_scope": "existing run_tracking.perform_tracking_full Total framerate; includes lazy input loading and sequence preparation/fusion/tracking/reporting; excludes dataset metadata initialization, evaluation, detector inference and final batch JSON serialization",
    "cost_scope": "calibration wall cost includes TPE, tracking, evaluation and result logging; immutable dataset metadata initialized once before studies",
}


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            digest.update(block)
    return digest.hexdigest()


def load(path):
    with Path(path).open() as stream:
        return json.load(stream)


def import_file(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def original_compute(path):
    tree = ast.parse(Path(path).read_text())
    cfg = next(n.value for n in tree.body if isinstance(n, ast.Assign)
               and any(isinstance(t, ast.Name) and t.id == "CFG" for t in n.targets))
    if ast.literal_eval(cfg)["gt_counts"] != RAW_GT:
        raise RuntimeError("Original GT normalization constants changed")
    per_seq = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "run_per_seq")
    startups = [ast.literal_eval(k.value) for n in ast.walk(per_seq)
                if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "TPESampler"
                for k in n.keywords if k.arg == "n_startup_trials"]
    if startups != [3]:
        raise RuntimeError("Original startup count changed")
    tree.body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "compute_f"]
    if len(tree.body) != 1:
        raise RuntimeError("Original compute_f missing/duplicated")
    namespace = {}
    exec(compile(tree, str(path), "exec"), namespace)
    return namespace["compute_f"]


def total_fps(log):
    # Same expression used by the active nuScenes run_trial override.
    match = re.search(r'Total framerate\D+([\d.]+)', log)
    value = float(match.group(1)) if match else None
    if value is None or not math.isfinite(value) or value <= 0:
        raise RuntimeError("Original Total framerate missing/invalid")
    return value


def calibration_scenes(held_out):
    if held_out not in SCENES:
        raise ValueError("Unknown excluded scene")
    return [s for s in SCENES if s != held_out]


def score_records(records, fps, compute):
    if not records or not math.isfinite(fps) or fps <= 0:
        raise ValueError("Invalid records/FPS")
    scores = []
    for record in records:
        scene = record["scene"]
        cls = record["classes"]
        motas = []
        for name in ("car", "pedestrian"):
            row = cls[name]
            if row["gt_raw_exact_class"] != RAW_COUNTS[scene][name]:
                raise RuntimeError("Raw GT normalization changed")
            value = row["mota_percent"]
            if row["gt_effective"] > 0 and (value is None or not math.isfinite(value)):
                raise ValueError("Missing positive-GT MOTA")
            motas.append(value)
        score = compute(motas[0], motas[1], cls["car"]["ids"], cls["pedestrian"]["ids"],
                        alpha=.05, fps=fps, beta=.05, fps_ref=25., gt_count=RAW_GT[scene])
        if not math.isfinite(score):
            raise ValueError("Nonfinite objective")
        scores.append(score)
    return sum(scores)/len(scores), scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("preflight", "calibrate", "evaluate", "all"), required=True)
    parser.add_argument("--root", default=_TRACKER_ROOT)
    parser.add_argument("--baseline-helper", default=_os.path.join(_SCRIPT_DIR, "run_nuscenes_fixed_gate_baseline.py"))
    parser.add_argument("--kitti-helper", default=_os.path.join(_SCRIPT_DIR, "evaluate_kitti_amgs_objective.py"))
    parser.add_argument("--baseline-root", default=_os.getenv("AURA_MOT_NUSCENES_FIXED_BASELINE_DIR", _os.path.join(_OUTPUT_ROOT, "nuscenes_fixed_baseline")))
    parser.add_argument("--held-out", choices=SCENES, default="scene-0096")
    parser.add_argument("--selection")
    parser.add_argument("--output", required=True, help="New directory only")
    args = parser.parse_args()
    if os.environ.get("SPLIT_NAME") != "val" or os.environ.get("NUSC_PROFILE") != "baseline":
        parser.error("Use SPLIT_NAME=val NUSC_PROFILE=baseline")
    if args.mode == "evaluate" and not args.selection:
        parser.error("evaluate requires --selection")
    root, baseline_root, output = (Path(p).resolve() for p in
                                   (args.root, args.baseline_root, args.output))
    if output.exists():
        parser.error("Output exists; choose a new run ID")
    if sha(args.baseline_helper) != BASE_SHA or sha(args.kitti_helper) != K2_SHA:
        raise RuntimeError("An existing helper changed")
    original_path = root / "adaptive_tuning_nuscenes.py"
    if sha(original_path) != ORIGINAL_SHA:
        raise RuntimeError("Original nuScenes optimizer differs from inspected source")
    compute = original_compute(original_path)
    base = import_file("amgs_n2_base", args.baseline_helper)
    tools = import_file("amgs_n2_isolation", args.kitti_helper)
    reference = load(baseline_root / "manifest.json")
    if reference["gate"] != 7.815 or reference["scenes"] != list(SCENES):
        raise RuntimeError("Wrong fixed-threshold baseline cohort")
    if reference["script_sha256"] != BASE_SHA:
        raise RuntimeError("Baseline helper identity mismatch")
    source_hashes = {name: sha(root / name) for name in reference["source_hashes"]}
    if source_hashes != reference["source_hashes"]:
        raise RuntimeError("Sources differ from the verified N0 baseline")
    sys.path.insert(0, str(root))
    os.chdir(str(root))
    import numpy as np
    import optuna
    import run_tracking as runner
    from configs.params import NUSCENES_BEST_PARAMS
    from configs.local_variables import NUSCENES_WORK_DIR, NUSCENES_DATA_DIR, SPLIT
    from dataset_classes.nuscenes.dataset import MOTDatasetNuScenes
    from inputs import utils as input_utils
    from nuscenes.eval.tracking.data_classes import TrackingBox
    params = copy.deepcopy(NUSCENES_BEST_PARAMS)
    if base.plain(params) != reference["params"] or SPLIT != "val":
        raise RuntimeError("Non-gate configuration/split changed")
    if optuna.__version__ != "4.0.0":
        raise RuntimeError("Optuna differs from the completed K2/N1 environment")
    helper = base.load_helper(root / "eval_nuscenes_single_scene.py")
    if Path(helper.DATAROOT).resolve() != Path(NUSCENES_DATA_DIR).resolve():
        raise RuntimeError("Tracking/evaluation metadata roots differ")
    output.mkdir(parents=True, exist_ok=False)
    dataset_init = time.perf_counter()
    dataset = MOTDatasetNuScenes(work_dir=NUSCENES_WORK_DIR,
                                det_source=input_utils.CENTER_POINT,
                                seg_source=input_utils.MMDETECTION_CASCADE_NUIMAGES,
                                version="v1.0-trainval")
    dataset_initialization_seconds = time.perf_counter()-dataset_init
    helper._NUSC = dataset.nusc
    if not set(SCENES).issubset(dataset.sequence_names(SPLIT)):
        raise RuntimeError("Requested scenes outside configured val split")
    if args.mode == "all":
        active = list(SCENES)
    elif args.mode == "evaluate":
        active = [args.held_out]
    else:
        active = calibration_scenes(args.held_out)
    tokens = {scene: set(helper.scene_sample_tokens(scene)) for scene in active}
    # Audit unfiltered annotations using the same official loader as the prior
    # GT verification. This does not execute the evaluator or compute a metric.
    original_splits = helper._loaders.create_splits_scenes
    helper._loaders.create_splits_scenes = lambda: {"val": list(active)}
    try:
        raw_boxes = helper._loaders.load_gt(dataset.nusc, "val", TrackingBox, verbose=False)
    finally:
        helper._loaders.create_splits_scenes = original_splits
    baseline_metrics, baseline_predictions = {}, {}
    for scene in active:
        counts = {c: sum(box.tracking_name == c for token in tokens[scene] for box in raw_boxes[token])
                  for c in ("car", "pedestrian")}
        if counts != RAW_COUNTS[scene]:
            raise RuntimeError("Original raw GT counts not reproduced: " + scene)
        row = load(baseline_root / scene / "metrics.json")
        prediction = baseline_root / scene / "v1.0-trainval_tracking.json"
        if sha(prediction) != row["prediction_sha256"]:
            raise RuntimeError("Saved baseline prediction changed: " + scene)
        baseline_metrics[scene], baseline_predictions[scene] = row, sha(prediction)
    del raw_boxes
    sdk_paths = {
        "evaluation": Path(inspect.getfile(helper.TrackingEval)),
        "common_loaders": Path(helper._loaders.__file__),
    }
    sdk_hashes = {name: sha(path) for name, path in sdk_paths.items()}
    script_hash = sha(Path(__file__).resolve())
    identity = {
        "protocol": PROTOCOL, "source_hashes": source_hashes,
        "baseline_manifest_sha256": sha(baseline_root / "manifest.json"),
        "baseline_prediction_hashes": baseline_predictions,
        "fixed_params": base.plain(params), "original_optimizer_sha256": ORIGINAL_SHA,
        "script_sha256": script_hash, "sdk_hashes": sdk_hashes,
        "baseline_helper_sha256": BASE_SHA, "kitti_isolation_helper_sha256": K2_SHA,
        "optuna": optuna.__version__, "numpy": np.__version__,
    }
    base.save(output / "manifest.json", dict(identity, mode=args.mode, python=sys.version,
              dataset_initialization_seconds=dataset_initialization_seconds,
              evidence_scope="five-scene development cross-validation; not full official validation or untouched testing"))
    print("[amgs-N2 PREFLIGHT PASS] " + json.dumps({"scenes_checked": active,
          "raw_gt": {s: RAW_GT[s] for s in active}, "startup_trials": 3, "trials": 15}), flush=True)
    if args.mode == "preflight":
        return

    def guard_sources():
        if (source_hashes != {name: sha(root / name) for name in source_hashes}
                or sha(original_path) != ORIGINAL_SHA
                or sha(args.baseline_helper) != BASE_SHA
                or sha(args.kitti_helper) != K2_SHA
                or sha(Path(__file__).resolve()) != script_hash
                or sdk_hashes != {name: sha(path) for name, path in sdk_paths.items()}):
            raise RuntimeError("Source/helper/SDK changed during run")

    def track_batch(scenes, gate, destination, nominal=False):
        dataset.reset()
        random.seed(42)
        np.random.seed(42)
        destination.mkdir(parents=True, exist_ok=False)
        class BatchDataset(tools.IsolatedDataset):
            def save_all_mot_results(self, folder_name):
                # MOTSequence derives this folder by splitting on scene.name;
                # an excluded-fold directory may also contain that name. Keep
                # the original serializer but route it to this new batch only.
                return self.dataset.save_all_mot_results(str(self.destination))
        proxy = BatchDataset(dataset, base, SPLIT, scenes, gate, destination)
        local = copy.deepcopy(params)
        local["chi2_gate"] = gate
        log = destination / "tracking_batch.log"
        with log.open("w") as stream:
            with contextlib.redirect_stdout(stream), contextlib.redirect_stderr(stream):
                runner.perform_tracking_full(proxy, local, target_sequences=list(scenes))
        if list(proxy.sequences) != list(scenes) or set(proxy.info) != set(scenes):
            raise RuntimeError("Incomplete/unexpected tracking batch")
        fps = total_fps(log.read_text())
        wanted = set().union(*(set(proxy.sequences[s].frame_names) for s in scenes))
        if set(dataset.submission["results"]) != wanted:
            raise RuntimeError("Submission sample coverage mismatch")
        records = []
        for scene in scenes:
            sequence = proxy.sequences[scene]
            scene_tokens = set(sequence.frame_names)
            n3 = sum(len(sequence.dets_3d_per_frame.get(t, [])) for t in scene_tokens)
            n2 = sum(len(v) for t in scene_tokens
                     for v in sequence.dets_2d_multicam_per_frame.get(t, {}).values())
            if n3 == 0 or n2 == 0:
                raise RuntimeError("Entire detector modality empty: " + scene)
            dest = destination / scene
            prediction = dest / "v1.0-trainval_tracking.json"
            base.save(prediction, {"meta": dataset.submission["meta"],
                      "results": {t: dataset.submission["results"][t] for t in scene_tokens}})
            if nominal and sha(prediction) != baseline_predictions[scene]:
                raise RuntimeError("Nominal baseline prediction parity failed: " + scene)
            if nominal:
                print("[amgs-N2 NOMINAL PARITY] " + scene + ": PASS", flush=True)
            started = time.perf_counter()
            row = base.audit_scene(helper, prediction, scene, dest)
            for cls in ("car", "pedestrian"):
                baseline_cls = baseline_metrics[scene]["classes"][cls]
                if row["classes"][cls]["gt_effective"] != baseline_cls["gt_effective"]:
                    raise RuntimeError("Effective evaluation GT changed: " + scene)
                if nominal and row["classes"][cls] != baseline_cls:
                    raise RuntimeError("Nominal evaluator metrics changed: " + scene)
                row["classes"][cls]["gt_raw_exact_class"] = RAW_COUNTS[scene][cls]
            row.update(gate=gate, frames=len(scene_tokens),
                       raw_gt_objective_denominator=RAW_GT[scene],
                       batch_total_fps_for_reward=fps, evaluation_seconds=time.perf_counter()-started,
                       parsed_3d=n3, parsed_2d=n2,
                       matched_stage1=proxy.info[scene].get("matched_tracks_first_total", 0),
                       matched_stage2=proxy.info[scene].get("matched_tracks_second_total", 0))
            if len(scenes) == 1:
                row["tracking_fps"] = fps
            base.save(dest / "metrics.json", row)
            records.append(row)
        guard_sources()
        # Release the wrapper closure's reference to the batch and large
        # detection cache. This occurs after timing/evaluation, not per frame.
        for sequence in proxy.sequences.values():
            del sequence.perform_tracking_for_eval
        return records, fps

    def fold_identity(held_out):
        return dict(identity, held_out=held_out, calibration_scenes=calibration_scenes(held_out))

    def calibrate(held_out, destination):
        destination.mkdir(parents=True, exist_ok=False)
        cal = calibration_scenes(held_out)
        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42, n_startup_trials=3))
        study.enqueue_trial({"tau_chi2": 7.815})
        trials = []
        base.save(destination / "manifest.json", fold_identity(held_out))

        def objective(trial):
            raw_gate = trial.suggest_float("tau_chi2", .352, 11.345)
            gate = round(float(raw_gate), 4)
            start = time.perf_counter()
            print("[amgs-N2 TRACKING] exclude={} trial={} gate={:.4f}".format(held_out, trial.number, gate), flush=True)
            rows, fps = track_batch(cal, gate, destination / ("trial{:03d}".format(trial.number)), nominal=trial.number == 0)
            if held_out in [r["scene"] for r in rows]:
                raise RuntimeError("Excluded scene entered optimization")
            value, scores = score_records(rows, fps, compute)
            entry = {"trial": trial.number, "gate": gate, "gate_raw": raw_gate,
                     "objective": value, "per_scene_objectives": scores,
                     "combined_calibration_fps": fps, "metrics": rows,
                     "seconds": time.perf_counter()-start,
                     "phase": "warm_start" if trial.number == 0 else "startup" if trial.number < 3 else "tpe"}
            trials.append(entry)
            base.save(destination / "calibration_trials.json", trials)
            print("[amgs-N2 TRIAL] exclude={} trial={} gate={:.4f} f={:.9f} FPS={:.2f} seconds={:.2f}".format(
                  held_out, trial.number, gate, value, fps, entry["seconds"]), flush=True)
            return value

        started = time.perf_counter()
        study.optimize(objective, n_trials=15, n_jobs=1)
        best = next(t for t in trials if t["trial"] == study.best_trial.number)
        selection = dict(fold_identity(held_out), gate=best["gate"], best_trial=best["trial"],
                         calibration_objective=best["objective"], calibration_seconds=time.perf_counter()-started)
        base.save(destination / "selected_threshold.json", selection)
        print("[amgs-N2 SELECTED] " + json.dumps({k: selection[k] for k in
              ("held_out", "gate", "best_trial", "calibration_objective", "calibration_seconds")}), flush=True)
        return selection

    def evaluate(selection, destination):
        held_out = selection["held_out"]
        expected = fold_identity(held_out)
        for key in identity:
            if key != "baseline_prediction_hashes" and selection[key] != expected[key]:
                raise RuntimeError("Selection provenance changed: " + key)
        if selection["calibration_scenes"] != calibration_scenes(held_out):
            raise RuntimeError("Wrong calibration fold")
        rows, _ = track_batch([held_out], selection["gate"], destination)
        base.save(destination / "selection_used.json", selection)
        base.save(destination / "excluded_scene_metrics.json", rows[0])
        print("[amgs-N2 EXCLUDED] " + json.dumps(rows[0], sort_keys=True), flush=True)
        return rows[0]

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    if args.mode == "calibrate":
        calibrate(args.held_out, output / "calibration")
    elif args.mode == "evaluate":
        selection = load(args.selection)
        if selection["held_out"] != args.held_out:
            raise RuntimeError("Selection excluded scene differs")
        evaluate(selection, output / "evaluation")
    else:
        results, selections = [], []
        for held_out in ("scene-0096", "scene-0092", "scene-0093", "scene-0094", "scene-0095"):
            folder = output / ("exclude" + held_out)
            selection = calibrate(held_out, folder / "calibration")
            result = evaluate(selection, folder / "evaluation")
            selections.append(selection)
            results.append(result)
            base.save(output / "selections.json", selections)
            base.save(output / "excluded_scene_metrics.json", results)
        summary = {cls: {"mean_scene_mota_percent": sum(r["classes"][cls]["mota_percent"] for r in results)/len(results),
                         "summed_ids": sum(r["classes"][cls]["ids"] for r in results)}
                   for cls in ("car", "pedestrian")}
        base.save(output / "mean_scene_summary.json", summary)
        print("[amgs-N2 SCENE MEANS] " + json.dumps(summary, sort_keys=True), flush=True)
    guard_sources()
    print("[amgs-N2 COMPLETE] " + str(output), flush=True)


if __name__ == "__main__":
    main()
