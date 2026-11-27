"""amgs-B1: supervised full-sequence TPE, with disjoint gate-selection folds.

Uses the existing amgs_b0_baseline.py helper and existing evaluator. Original
tracking/evaluator source files are never edited. Python 3.7 compatible.
"""
import os as _os
_SCRIPT_DIR = _os.path.dirname(_os.path.abspath(__file__))
_RELEASE_ROOT = _os.path.abspath(_os.path.join(_SCRIPT_DIR, "..", ".."))
_TRACKER_ROOT = _os.path.join(_RELEASE_ROOT, "code", "portable", "AURA-MOT")
_OUTPUT_ROOT = _os.path.join(_RELEASE_ROOT, "outputs")


import argparse
import contextlib
import copy
import csv
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import shutil
import sys
import time
import uuid


CLASSES = ("car", "pedestrian")
SOURCES = ("run_tracking_debug.py", "configs/params.py", "configs/local_variables.py",
           "tracking/data_association.py", "tracking/utils_association.py",
           "tracking/tracking_manager.py", "tracking/tracks.py",
           "dataset_classes/kitti/mot_kitti.py", "dataset_classes/mot_sequence.py",
           "AB3DMOT/eval_single_seq.py", "AB3DMOT/scripts/KITTI/evaluate.py")


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            digest.update(block)
    return digest.hexdigest()


def save(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True,
                                    default=str, allow_nan=False) + "\n")


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@contextlib.contextmanager
def working_directory(path):
    previous = os.getcwd()
    try:
        os.chdir(str(path))
        yield
    finally:
        os.chdir(previous)


def objective(metrics, alpha=0.05, beta=0.05, fps_ref=25.0):
    """Original per-sequence objective, with explicit evaluator GT support."""
    scores, switches, denominator = [], 0, 0
    for cls in CLASSES:
        row = metrics["classes"][cls]
        if row["gt_effective"] > 0:
            if row["mota"] is None or not math.isfinite(row["mota"]):
                raise ValueError("Class with GT has no finite MOTA")
            scores.append(row["mota"])
            switches += row["ids"]
            denominator += row["gt_effective"]
    if not scores or denominator <= 0:
        raise ValueError("No evaluable car/pedestrian GT support")
    return (sum(scores) / len(scores)
            - alpha * switches / denominator * 100.0
            + beta * metrics["tracking_fps"] / fps_ref)


def audit_evaluation(helper, ab_root, run_name, sequence, log_path):
    """Preserve helper settings, but capture GT counts and reject silent skips."""
    original = helper.trackingEvaluation
    instances = []

    class CapturedEvaluation(original):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.amgs_class = kwargs.get("cls")
            self.amgs_metrics_called = False
            instances.append(self)

        def compute3rdPartyMetrics(self, *args, **kwargs):
            result = super().compute3rdPartyMetrics(*args, **kwargs)
            self.amgs_metrics_called = True
            return result

    helper.trackingEvaluation = CapturedEvaluation
    try:
        with working_directory(ab_root), Path(log_path).open("w") as stream:
            with contextlib.redirect_stdout(stream), contextlib.redirect_stderr(stream):
                result = helper.eval_one_seq(run_name, sequence)
        if result is None:
            raise RuntimeError("Evaluator failed; see " + str(log_path))
        classes = {}
        for evaluator in instances:
            cls = evaluator.amgs_class
            label_file = Path(evaluator.gt_path)
            if not label_file.is_absolute():
                label_file = ab_root / label_file
            label_file = label_file / (sequence + ".txt")
            if not label_file.is_file():
                raise RuntimeError("Cannot audit evaluator label path: " + str(label_file))
            raw_count = 0
            with label_file.open() as stream:
                for line in stream:
                    fields = line.split()
                    if len(fields) >= 3 and fields[2].lower() == cls:
                        raw_count += 1
            called = evaluator.amgs_metrics_called
            if not called and raw_count:
                # The existing helper conflates missing tracker output with an
                # absent GT class. Do not silently reward dropping an entire class.
                raise RuntimeError("Helper skipped {} on {} despite GT; candidate invalid".format(cls, sequence))
            n_gt = int(evaluator.n_gt) if called else 0
            metric_key = "mota_car" if cls == "car" else "mota_ped"
            ids_key = "ids_car" if cls == "car" else "ids_ped"
            mota = result.get(metric_key)
            if n_gt > 0 and (mota is None or not math.isfinite(float(mota))):
                raise RuntimeError("Nonfinite MOTA despite positive evaluator GT")
            classes[cls] = {
                "mota": float(mota) if n_gt > 0 else None,
                "ids": int(result.get(ids_key, 0)),
                "gt_effective": n_gt, "gt_raw_exact_class": raw_count,
                "fp": int(evaluator.fp) if called else 0,
                "fn": int(evaluator.fn) if called else raw_count,
                "metrics_called": called, "label_sha256": sha(label_file),
            }
        if set(classes) != set(CLASSES):
            raise RuntimeError("Expected evaluator records for both classes")
        return classes
    finally:
        helper.trackingEvaluation = original


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("audit-baseline", "calibrate", "evaluate"), required=True)
    parser.add_argument("--root", default=_TRACKER_ROOT)
    parser.add_argument("--baseline-helper", default=_os.path.join(_SCRIPT_DIR, "run_kitti_fixed_gate_baseline.py"))
    parser.add_argument("--baseline-root", default=_os.getenv("AURA_MOT_KITTI_FIXED_BASELINE_DIR", _os.path.join(_OUTPUT_ROOT, "kitti_fixed_baseline")))
    parser.add_argument("--baseline-eval-run", default="amgs_B0_five_seq_run1")
    parser.add_argument("--work-dir", default=_os.getenv("AURA_MOT_KITTI_RUN_WORK_DIR", _os.path.join(_OUTPUT_ROOT, "workspace", "kitti")))
    parser.add_argument("--sequences", default="0016,0017,0018,0019,0020")
    parser.add_argument("--held-out", default="0020")
    parser.add_argument("--selection", help="frozen_gate.json from a completed calibration")
    parser.add_argument("--output", required=True, help="New directory, never an existing run")
    parser.add_argument("--trials", type=int, default=15)
    parser.add_argument("--startup-trials", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--beta", type=float, default=0.05)
    parser.add_argument("--fps-ref", type=float, default=25.0)
    args = parser.parse_args()
    sequences = args.sequences.split(",")
    if (len(set(sequences)) != len(sequences)
            or any(len(s) != 4 or not s.isdigit() for s in sequences)
            or args.held_out not in sequences):
        parser.error("Use distinct numeric sequence IDs including held-out ID")
    if args.trials <= args.startup_trials or args.startup_trials < 1 or args.fps_ref <= 0:
        parser.error("Require trials > startup-trials >= 1 and positive fps-ref")
    if args.mode == "evaluate" and not args.selection:
        parser.error("evaluate requires --selection")
    root = Path(args.root).resolve()
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    ab_root = root / "AB3DMOT"
    sys.path.insert(0, str(root))
    helper = load_module("amgs_existing_eval", ab_root / "eval_single_seq.py")
    hashes = {name: sha(root / name) for name in SOURCES}
    calibration_sequences = [s for s in sequences if s != args.held_out]
    manifest = dict(vars(args), version="amgs-B1" if args.mode != "audit-baseline" else "amgs-B0",
                    calibration_sequences=calibration_sequences, source_hashes=hashes,
                    python=sys.version, script_sha256=sha(Path(__file__).resolve()),
                    gt_normalization="sum of evaluator-effective car and pedestrian GT per sequence",
                    aggregation="arithmetic mean of original f_s over calibration sequences",
                    confidence_threshold=0.25, evaluator_iou_threshold=0.25,
                    evidence_scope="development cross-sequence validation; not untouched testing")
    save(output / "manifest.json", manifest)
    if args.mode == "audit-baseline":
        records = []
        for sequence in sequences:
            path = ab_root / "results/KITTI" / args.baseline_eval_run / "data_0" / (sequence + ".txt")
            original = Path(args.baseline_root) / "results/3d" / (sequence + ".txt")
            if sha(path) != sha(original):
                raise RuntimeError("Copied baseline differs: " + sequence)
            classes = audit_evaluation(helper, ab_root, args.baseline_eval_run,
                                       sequence, output / (sequence + "_eval.log"))
            record = {"sequence": sequence, "classes": classes, "result_sha256": sha(path)}
            records.append(record)
            print("[amgs-B0 AUDIT] " + json.dumps(record, sort_keys=True), flush=True)
        save(output / "baseline_metrics.json", records)
        return

    import numpy as np
    random.seed(args.seed)
    np.random.seed(args.seed)
    baseline = load_module("amgs_baseline_helper", Path(args.baseline_helper))
    # The evaluator helper prepends its own script directories to sys.path.
    # Give the tracker root precedence again before importing tracker modules.
    sys.path.insert(0, str(root))
    with working_directory(root):
        import run_tracking_debug as runner
        params = baseline.baseline_params(runner.get_active_params())
        if runner.SPLIT != "training":
            raise RuntimeError("Expected training split")
        dataset = runner.mot_kitti.MOTDatasetKITTI(
            work_dir=args.work_dir, det_source="centerpoint_yolo12", seg_source="yolo12_val")
    manifest["fixed_params"] = params
    manifest["baseline_helper_sha256"] = sha(args.baseline_helper)
    save(output / "manifest.json", manifest)
    token = uuid.uuid4().hex[:10]

    def track_and_score(tau, sequence, stage):
        destination = output / stage / sequence
        destination.mkdir(parents=True, exist_ok=False)
        with working_directory(root):
            seq = dataset.get_sequence(runner.SPLIT, sequence)
            layout = baseline.input_layout(seq)
            if any(v["layout"] == "MISSING" for v in layout["modalities"].values()):
                raise RuntimeError("Missing detector source for " + sequence)
            d3, d2 = seq.load_detections_3d(), seq.load_detections_2d()
            if not any(d3.values()) or not any(v for cams in d2.values() for v in cams.values()):
                raise RuntimeError("Unexpected empty detector sequence " + sequence)
            seq.dets_3d_per_frame, seq.dets_2d_multicam_per_frame = d3, d2
            local = copy.deepcopy(params)
            local["chi2_gate"] = float(tau)
            seq.mot.set_track_manager_params(local)
            baseline.redirect_results(seq, destination)
            started = time.perf_counter()
            with (destination / "tracking.log").open("w") as stream:
                with contextlib.redirect_stdout(stream), contextlib.redirect_stderr(stream):
                    info = seq.perform_tracking_for_eval(local)
            tracking_seconds = time.perf_counter() - started
        if "total_time_mot" not in info:
            raise RuntimeError("Unexpected skipped sequence " + sequence)
        run_name = "amgs_b1_{}_{}_{}".format(token, stage, sequence)
        evaluator_dir = ab_root / "results/KITTI" / run_name
        evaluator_dir.mkdir(exist_ok=False)
        data_dir = evaluator_dir / "data_0"
        data_dir.mkdir()
        file_path = destination / "results/3d" / (sequence + ".txt")
        shutil.copy2(str(file_path), str(data_dir / file_path.name))
        started = time.perf_counter()
        classes = audit_evaluation(helper, ab_root, run_name, sequence, destination / "evaluation.log")
        record = {"sequence": sequence, "gate": tau, "classes": classes,
                  "frames": len(seq.frame_names), "tracking_seconds": tracking_seconds,
                  "tracking_fps": len(seq.frame_names) / tracking_seconds,
                  "evaluation_seconds": time.perf_counter() - started,
                  "result_sha256": sha(file_path), "evaluator_run": run_name}
        save(destination / "metrics.json", record)
        return record

    if args.mode == "evaluate":
        selection_path = Path(args.selection).resolve()
        selection = json.loads(selection_path.read_text())
        if selection["held_out"] != args.held_out or selection["calibration_sequences"] != calibration_sequences:
            raise RuntimeError("Selection fold does not match evaluation fold")
        if selection["source_hashes"] != hashes:
            raise RuntimeError("Server source changed since gate selection")
        normalized_params = json.loads(json.dumps(params, default=str))
        if selection["fixed_params"] != normalized_params:
            raise RuntimeError("Tracker params changed since gate selection")
        save(output / "selection_used.json", dict(selection, selection_file_sha256=sha(selection_path)))
        record = track_and_score(selection["gate"], args.held_out, "evaluation")
        print("[amgs-B1 HELD-OUT] " + json.dumps(record, sort_keys=True), flush=True)
        return

    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    sampler = optuna.samplers.TPESampler(seed=args.seed, n_startup_trials=args.startup_trials)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.enqueue_trial({"tau_chi2": 7.815})
    manifest["optuna"] = optuna.__version__
    save(output / "manifest.json", manifest)
    all_trials = []

    def evaluate_trial(trial):
        raw_tau = trial.suggest_float("tau_chi2", 0.352, 11.345)
        # Preserve the original CLI's four-decimal gate precision explicitly.
        tau = round(float(raw_tau), 4)
        rows = []
        started = time.perf_counter()
        for sequence in calibration_sequences:
            record = track_and_score(tau, sequence, "trial{:03d}".format(trial.number))
            record["objective"] = objective(record, args.alpha, args.beta, args.fps_ref)
            rows.append(record)
        value = sum(row["objective"] for row in rows) / len(rows)
        entry = {"trial": trial.number, "gate_raw": raw_tau, "gate": tau,
                 "phase": "warm_start" if trial.number == 0 else
                          "startup" if trial.number < args.startup_trials else "tpe",
                 "calibration_sequences": calibration_sequences,
                 "objective": value, "trial_seconds": time.perf_counter() - started,
                 "metrics": rows}
        all_trials.append(entry)
        save(output / "calibration_trials.json", all_trials)
        print("[amgs-B1 CALIBRATION] trial={} phase={} gate={:.4f} objective={:.6f} seconds={:.2f}".format(
            trial.number, entry["phase"], tau, value, entry["trial_seconds"]), flush=True)
        return value

    started = time.perf_counter()
    # Fail visibly on evaluator or source problems instead of silently changing
    # class support or choosing a threshold from incomplete comparisons.
    study.optimize(evaluate_trial, n_trials=args.trials, n_jobs=1)
    best = next(row for row in all_trials if row["trial"] == study.best_trial.number)
    selection = {"version": "amgs-B1", "held_out": args.held_out,
                 "calibration_sequences": calibration_sequences, "gate": best["gate"],
                 "best_trial": best["trial"], "calibration_objective": best["objective"],
                 "source_hashes": hashes, "fixed_params": params,
                 "calibration_seconds": time.perf_counter() - started,
                 "seed": args.seed, "trials": args.trials,
                 "startup_trials": args.startup_trials, "alpha": args.alpha,
                 "beta": args.beta, "fps_ref": args.fps_ref,
                 "aggregation": manifest["aggregation"],
                 "gt_normalization": manifest["gt_normalization"]}
    save(output / "frozen_gate.json", selection)
    print("[amgs-B1 FROZEN] " + json.dumps(selection, sort_keys=True), flush=True)
    print("Excluded sequence {} was not tracked or scored by this calibration command.".format(args.held_out))


if __name__ == "__main__":
    main()
