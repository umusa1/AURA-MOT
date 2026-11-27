"""amgs-K2: original KITTI TPE objective with disjoint calibration folds.

Uses the original tracking batch driver and FPS parser, original raw GT totals,
and original startup=3. Only calibration sequences enter a search. Output is
isolated. Python 3.7 compatible; no source/config edits or old-result deletion.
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
import json
import math
import os
from pathlib import Path
import random
import shutil
import sys
import time
import types
import uuid

VERSION = "amgs-K2"
SEQUENCES = ("0016", "0017", "0018", "0019", "0020")
RAW_GT = {"0016": 2863, "0017": 782, "0018": 1354,
          "0019": 7015, "0020": 5497}
CLASSES = ("car", "pedestrian")
OLD_HELPER_SHA = "cca2f87efe3fbd2f9e25a85089811a404cf742a6c7138f32331e694a06152f5d"
BASE_HELPER_SHA = "0590506850a18df967cb0b880f47f8d7cc7b6e96744099ef94e984e54cf7d44b"
ORIGINAL_SHA = "35eecbea1942a3a2bcfb608ce946efa6d0d08e3989fb48882818afaf2e7a46b1"
PROTOCOL = {
    "version": VERSION, "trials": 15, "startup_trials": 3, "seed": 42,
    "alpha": 0.05, "beta": 0.05, "fps_ref": 25.0,
    "warm_start": 7.815, "bounds": [0.352, 11.345],
    "gate_decimals": 4, "raw_gt": RAW_GT,
    "objective": "mean original compute_f across calibration sequences, using one combined calibration Total framerate",
    "timing": "unmodified perform_tracking_full Total framerate; includes original sequence preparation and sanity loading; excludes evaluators, metadata initialization and final batch serialization",
}


def load(path):
    with Path(path).open() as stream:
        return json.load(stream)


def normalized(value):
    return json.loads(json.dumps(value, default=str, allow_nan=False))


def save(path, value):
    with Path(path).open("w") as stream:
        json.dump(normalized(value), stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            digest.update(block)
    return digest.hexdigest()


def module_from_file(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def original_functions(path):
    """Compile only pure scoring/parser functions; NEVER execute old main/imports."""
    tree = ast.parse(Path(path).read_text())
    namespace = {}
    for name in ("compute_f", "parse_fps_from_output"):
        nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name]
        if len(nodes) != 1:
            raise RuntimeError("Original function missing/duplicated: " + name)
        isolated = copy.deepcopy(tree)
        isolated.body = nodes
        exec(compile(isolated, str(path), "exec"), namespace)
    cfg = next(n.value for n in tree.body if isinstance(n, ast.Assign)
               and any(isinstance(t, ast.Name) and t.id == "CFG" for t in n.targets))
    if ast.literal_eval(cfg)["gt_counts"] != RAW_GT:
        raise RuntimeError("Original raw GT constants differ from registered protocol")
    per_seq = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                   and n.name == "run_per_seq")
    counts = [ast.literal_eval(k.value) for n in ast.walk(per_seq)
              if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
              and n.func.id == "TPESampler" for k in n.keywords
              if k.arg == "n_startup_trials"]
    if counts != [3]:
        raise RuntimeError("Original per-sequence startup setting changed")
    return namespace["compute_f"], namespace["parse_fps_from_output"]


def score_records(records, batch_fps, original_compute):
    if not records or not math.isfinite(batch_fps) or batch_fps <= 0:
        raise ValueError("Missing records or invalid batch FPS")
    scores = []
    for row in records:
        classes = row["classes"]
        raw = sum(c["gt_raw_exact_class"] for c in classes.values())
        if raw != RAW_GT[row["sequence"]]:
            raise RuntimeError("Raw GT normalization mismatch: " + row["sequence"])
        motas = []
        for cls in CLASSES:
            c = classes[cls]
            value = c["mota"]
            if c["gt_effective"] > 0:
                if value is None or not math.isfinite(value):
                    raise ValueError("Positive-GT class lacks finite MOTA")
            elif value is not None:
                raise ValueError("Zero-effective-GT class has unexpected MOTA")
            if c["ids"] < 0:
                raise ValueError("Negative IDS")
            motas.append(value)
        result = original_compute(
            motas[0], motas[1], classes["car"]["ids"],
            classes["pedestrian"]["ids"], alpha=0.05,
            fps=batch_fps, beta=0.05, fps_ref=25.0, gt_count=raw)
        if not math.isfinite(result):
            raise ValueError("Nonfinite calibration objective")
        scores.append(result)
    return sum(scores) / len(scores), scores


def parity(candidate, reference):
    for suffix in ("3d", "2d_projected_3d"):
        if sha(candidate / "results" / suffix / reference["sequence"]) != reference[suffix]:
            raise RuntimeError("Nominal baseline parity failed: " + suffix)


class IsolatedDataset:
    """Delegate to original dataset; redirect only output and observe run results."""
    def __init__(self, dataset, baseline, split, allowed, gate, destination):
        self.dataset, self.baseline, self.split = dataset, baseline, split
        self.allowed, self.gate, self.destination = list(allowed), gate, destination
        self.sequences, self.info = {}, {}

    def __getattr__(self, name):
        return getattr(self.dataset, name)

    def get_sequence(self, split, name):
        if split != self.split or name not in self.allowed or name in self.sequences:
            raise RuntimeError("Unexpected/repeated tracking sequence: " + name)
        sequence = self.dataset.get_sequence(split, name)
        self.baseline.redirect_results(sequence, self.destination / name)
        original = sequence.perform_tracking_for_eval
        owner = self

        def perform(instance, params):
            if float(params["chi2_gate"]) != owner.gate:
                raise RuntimeError("Applied gate differs from candidate")
            if params.get("first_matching_method") != "maha_hybrid":
                raise RuntimeError("Association method changed")
            result = original(params)
            if "total_time_mot" not in result:
                raise RuntimeError("Sequence was skipped: " + name)
            owner.info[name] = dict(result)
            return result
        sequence.perform_tracking_for_eval = types.MethodType(perform, sequence)
        self.sequences[name] = sequence
        return sequence


def fingerprint_layout(layout):
    result = {}
    for modality, item in layout["modalities"].items():
        source = Path(item["path"])
        if source.is_file():
            files = [source]
        elif source.is_dir():
            files = sorted(p for p in source.rglob("*") if p.is_file())
        else:
            raise RuntimeError("Detector input path missing: " + str(source))
        if not files:
            raise RuntimeError("Detector input directory empty: " + str(source))
        digest = hashlib.sha256()
        for path in files:
            label = str(path.relative_to(source)) if source.is_dir() else path.name
            digest.update(label.encode("utf8") + b"\0" + sha(path).encode("ascii") + b"\n")
        result[modality] = {"path": str(source), "files": len(files),
                            "sha256": digest.hexdigest()}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("preflight", "calibrate", "evaluate", "all"), required=True)
    parser.add_argument("--root", default=_TRACKER_ROOT)
    parser.add_argument("--baseline-helper", default=_os.path.join(_SCRIPT_DIR, "run_kitti_fixed_gate_baseline.py"))
    parser.add_argument("--audit-helper", default=_os.path.join(_SCRIPT_DIR, "audit_kitti_cross_sequence_calibration.py"))
    parser.add_argument("--baseline-root", default=_os.getenv("AURA_MOT_KITTI_FIXED_BASELINE_DIR", _os.path.join(_OUTPUT_ROOT, "kitti_fixed_baseline")))
    parser.add_argument("--baseline-audit", default=_os.getenv("AURA_MOT_KITTI_BASELINE_AUDIT", _os.path.join(_OUTPUT_ROOT, "kitti_baseline_audit", "baseline_metrics.json")))
    parser.add_argument("--reference-manifest", default=_os.getenv("AURA_MOT_KITTI_REFERENCE_MANIFEST", ""))
    parser.add_argument("--held-out", choices=SEQUENCES, default="0020")
    parser.add_argument("--selection")
    parser.add_argument("--output", required=True, help="New directory only")
    args = parser.parse_args()
    if os.environ.get("AURA_MOT_PROFILE") != "BASELINE":
        parser.error("Use AURA_MOT_PROFILE=BASELINE")
    if args.mode == "evaluate" and not args.selection:
        parser.error("evaluate requires --selection")
    root, baseline_root, output = (Path(p).resolve() for p in
                                   (args.root, args.baseline_root, args.output))
    if output.exists():
        parser.error("Output exists; choose a new ID, never overwrite a run")
    if sha(args.baseline_helper) != BASE_HELPER_SHA or sha(args.audit_helper) != OLD_HELPER_SHA:
        raise RuntimeError("An existing helper changed; inspect before running")
    base = module_from_file("amgs_k2_base", args.baseline_helper)
    audit = module_from_file("amgs_k2_audit", args.audit_helper)
    reference = load(args.reference_manifest)
    source_hashes = {name: sha(root / name) for name in reference["source_hashes"]}
    if source_hashes != reference["source_hashes"]:
        raise RuntimeError("Tracker/evaluator source differs from the archived B1 reference")
    original_path = root / "adaptive_tuning.py"
    if sha(original_path) != ORIGINAL_SHA:
        raise RuntimeError("Original optimizer differs from the inspected source; inspect before running")
    compute_f, fps_parser = original_functions(original_path)
    original_hash = sha(original_path)
    baseline_manifest = load(baseline_root / "manifest.json")
    if (baseline_manifest["sequences"] != list(SEQUENCES)
            or normalized(baseline_manifest["params"]) != reference["fixed_params"]):
        raise RuntimeError("Baseline and reference configurations differ")
    reference_metrics = {r["sequence"]: r for r in load(args.baseline_audit)}
    if set(reference_metrics) != set(SEQUENCES):
        raise RuntimeError("Baseline metrics do not cover the five sequences")
    if args.mode == "all":
        active = list(SEQUENCES)
    elif args.mode == "evaluate":
        active = [args.held_out]
    else:
        active = [s for s in SEQUENCES if s != args.held_out]
    sys.path.insert(0, str(root))
    os.chdir(str(root))
    helper = audit.load_module("amgs_k2_eval", root / "AB3DMOT/eval_single_seq.py")
    sys.path.insert(0, str(root))
    import numpy as np
    import run_tracking_debug as runner
    if baseline_manifest.get("numpy", np.__version__) != np.__version__:
        raise RuntimeError("NumPy version differs from the baseline")
    params = base.baseline_params(runner.get_active_params())
    if runner.SPLIT != "training" or normalized(params) != reference["fixed_params"]:
        raise RuntimeError("Active split or non-gate configuration changed")
    inputs, baseline_predictions, raw_counts = {}, {}, {}
    label_dir = root / "AB3DMOT/data/KITTI/tracking/training/label_02"
    for sequence in active:
        row = reference_metrics[sequence]
        label = label_dir / (sequence + ".txt")
        counts = {c: 0 for c in CLASSES}
        with label.open() as stream:
            for line in stream:
                fields = line.split()
                if len(fields) >= 3 and fields[2].lower() in counts:
                    counts[fields[2].lower()] += 1
        if sum(counts.values()) != RAW_GT[sequence]:
            raise RuntimeError("Original raw GT total not reproduced: " + sequence)
        for cls in CLASSES:
            if (sha(label) != row["classes"][cls]["label_sha256"]
                    or counts[cls] != row["classes"][cls]["gt_raw_exact_class"]):
                raise RuntimeError("Ground-truth labels/counts changed: " + sequence)
        raw_counts[sequence] = counts
        baseline_predictions[sequence] = {
            suffix: sha(baseline_root / "results" / suffix / (sequence + ".txt"))
            for suffix in ("3d", "2d_projected_3d")}
        if baseline_predictions[sequence]["3d"] != row["result_sha256"]:
            raise RuntimeError("Saved baseline prediction changed: " + sequence)
        layout = load(baseline_root / (sequence + "_inputs.json"))
        expected_dir = Path(reference["work_dir"]) / runner.SPLIT / "centerpoint_yolo12_yolo12_val"
        if Path(layout["work_split_input_dir"]).resolve() != expected_dir.resolve():
            raise RuntimeError("Detector work directory differs from baseline: " + sequence)
        inputs[sequence] = fingerprint_layout(layout)
    output.mkdir(parents=True, exist_ok=False)
    identity = {
        "protocol": PROTOCOL, "source_hashes": source_hashes,
        "original_optimizer_sha256": original_hash,
        "baseline_manifest_sha256": sha(baseline_root / "manifest.json"),
        "baseline_audit_sha256": sha(args.baseline_audit),
        "baseline_predictions": baseline_predictions, "inputs": inputs,
        "raw_counts": raw_counts, "fixed_params": normalized(params),
        "script_sha256": sha(Path(__file__).resolve()),
    }
    import optuna
    if optuna.__version__ != reference["optuna"]:
        raise RuntimeError("Optuna version differs from reference")
    manifest = dict(identity, mode=args.mode, python=sys.version,
                    numpy=np.__version__, optuna=optuna.__version__,
                    evidence_scope="development cross-sequence validation, not untouched final test")
    save(output / "manifest.json", manifest)
    print("[amgs-K2 PREFLIGHT PASS] " + json.dumps({
        "sequences_checked": active, "raw_gt": {s: RAW_GT[s] for s in active},
        "startup_trials": 3, "trials": 15, "optuna": optuna.__version__}), flush=True)
    if args.mode == "preflight":
        return

    def guard_sources():
        if (source_hashes != {name: sha(root / name) for name in source_hashes}
                or original_hash != sha(original_path)
                or sha(args.baseline_helper) != BASE_HELPER_SHA
                or sha(args.audit_helper) != OLD_HELPER_SHA
                or sha(Path(__file__).resolve()) != identity["script_sha256"]):
            raise RuntimeError("Source changed during run")

    def track_batch(sequences, gate, destination, nominal=False):
        if len(sequences) != len(set(sequences)):
            raise ValueError("Repeated batch sequences")
        random.seed(42)
        np.random.seed(42)
        dataset = runner.mot_kitti.MOTDatasetKITTI(
            work_dir=reference["work_dir"], det_source="centerpoint_yolo12", seg_source="yolo12_val")
        destination.mkdir(parents=True, exist_ok=False)
        proxy = IsolatedDataset(dataset, base, runner.SPLIT, sequences, gate, destination)
        local = copy.deepcopy(params)
        local["chi2_gate"] = gate
        log = destination / "tracking_batch.log"
        with log.open("w") as stream:
            with contextlib.redirect_stdout(stream), contextlib.redirect_stderr(stream):
                runner.perform_tracking_full(proxy, local, target_sequences=list(sequences))
        if list(proxy.sequences) != list(sequences) or set(proxy.info) != set(sequences):
            raise RuntimeError("Incomplete/unexpected tracking batch")
        fps = fps_parser(log.read_text())
        if fps is None or not math.isfinite(fps) or fps <= 0:
            raise RuntimeError("Original Total framerate missing/invalid")
        records = []
        for name in sequences:
            seq = proxy.sequences[name]
            n3 = sum(len(v) for v in seq.dets_3d_per_frame.values())
            n2 = sum(len(v) for cams in seq.dets_2d_multicam_per_frame.values() for v in cams.values())
            if n3 == 0 or n2 == 0:
                raise RuntimeError("Empty parsed detector modality: " + name)
            dest = destination / name
            prediction = dest / "results/3d" / (name + ".txt")
            projected = dest / "results/2d_projected_3d" / (name + ".txt")
            if nominal:
                parity(dest, dict(baseline_predictions[name], sequence=name + ".txt"))
                print("[amgs-K2 NOMINAL PARITY] " + name + ": 3D and projected-2D PASS", flush=True)
            run_name = "amgs_k2_" + uuid.uuid4().hex[:12] + "_" + name
            eval_root = root / "AB3DMOT/results/KITTI" / run_name / "data_0"
            eval_root.mkdir(parents=True, exist_ok=False)
            shutil.copy2(str(prediction), str(eval_root / prediction.name))
            evaluation_start = time.perf_counter()
            classes = audit.audit_evaluation(helper, root / "AB3DMOT", run_name,
                                             name, dest / "evaluation.log")
            if classes != reference_metrics[name]["classes"] and nominal:
                raise RuntimeError("Nominal evaluator results changed: " + name)
            for cls in CLASSES:
                ref_cls = reference_metrics[name]["classes"][cls]
                for key in ("gt_effective", "gt_raw_exact_class", "label_sha256"):
                    if classes[cls][key] != ref_cls[key]:
                        raise RuntimeError("Evaluator GT definition changed: " + name)
            record = {
                "sequence": name, "gate": gate, "frames": len(seq.frame_names),
                "classes": classes, "raw_gt_objective_denominator": RAW_GT[name],
                "batch_total_fps_for_reward": fps, "parsed_3d": n3, "parsed_2d": n2,
                "result_sha256": sha(prediction), "projected_2d_sha256": sha(projected),
                "evaluator_run": run_name, "evaluation_seconds": time.perf_counter()-evaluation_start,
                "matched_stage1": proxy.info[name].get("matched_tracks_first_total", 0),
                "matched_stage2": proxy.info[name].get("matched_tracks_second_total", 0),
            }
            if len(sequences) == 1:
                record["tracking_fps"] = fps
            save(dest / "metrics.json", record)
            records.append(record)
        guard_sources()
        return records, fps

    def fold_identity(held_out):
        cal = [s for s in SEQUENCES if s != held_out]
        return dict(identity, held_out=held_out, calibration_sequences=cal)

    def calibrate(held_out, destination):
        destination.mkdir(parents=True, exist_ok=False)
        cal = [s for s in SEQUENCES if s != held_out]
        sampler = optuna.samplers.TPESampler(seed=42, n_startup_trials=3)
        study = optuna.create_study(direction="maximize", sampler=sampler)
        study.enqueue_trial({"tau_chi2": 7.815})
        trials = []
        save(destination / "manifest.json", dict(fold_identity(held_out), optuna=optuna.__version__))

        def objective(trial):
            raw_gate = trial.suggest_float("tau_chi2", 0.352, 11.345)
            gate = round(float(raw_gate), 4)
            start = time.perf_counter()
            rows, fps = track_batch(cal, gate, destination / ("trial{:03d}".format(trial.number)),
                                    nominal=trial.number == 0)
            if any(row["sequence"] == held_out for row in rows):
                raise RuntimeError("Excluded sequence entered calibration")
            value, scores = score_records(rows, fps, compute_f)
            entry = {"trial": trial.number, "gate": gate, "gate_raw": raw_gate,
                     "objective": value, "per_sequence_objectives": scores,
                     "combined_calibration_fps": fps, "metrics": rows,
                     "seconds": time.perf_counter()-start,
                     "phase": "warm_start" if trial.number == 0 else
                              "startup" if trial.number < 3 else "tpe"}
            trials.append(entry)
            save(destination / "calibration_trials.json", trials)
            print("[amgs-K2 TRIAL] exclude={} trial={} gate={:.4f} f={:.9f} FPS={:.2f} seconds={:.2f}".format(
                held_out, trial.number, gate, value, fps, entry["seconds"]), flush=True)
            return value

        started = time.perf_counter()
        study.optimize(objective, n_trials=15, n_jobs=1)
        best = next(t for t in trials if t["trial"] == study.best_trial.number)
        selection = dict(fold_identity(held_out), gate=best["gate"],
                         best_trial=best["trial"], calibration_objective=best["objective"],
                         calibration_seconds=time.perf_counter()-started,
                         optuna=optuna.__version__)
        save(destination / "selected_threshold.json", selection)
        print("[amgs-K2 SELECTED] " + json.dumps({k: selection[k] for k in
              ("held_out", "gate", "best_trial", "calibration_objective", "calibration_seconds")}), flush=True)
        return selection

    def evaluate(selection, destination):
        held_out = selection["held_out"]
        expected = fold_identity(held_out)
        # An all-fold selection contains extra provenance for other folds.
        # Only the applicable calibration/evaluation input identities are compared.
        for key in ("protocol", "source_hashes", "original_optimizer_sha256",
                    "baseline_manifest_sha256", "baseline_audit_sha256", "fixed_params", "script_sha256"):
            if selection[key] != expected[key]:
                raise RuntimeError("Selection provenance changed: " + key)
        if selection["calibration_sequences"] != expected["calibration_sequences"]:
            raise RuntimeError("Selection fold mismatch")
        for name, selected_input in selection["inputs"].items():
            current_input = identity["inputs"].get(name)
            if current_input is None:
                current_input = fingerprint_layout(load(baseline_root / (name + "_inputs.json")))
            if selected_input != current_input:
                raise RuntimeError("Detector inputs changed since selection: " + name)
        rows, _ = track_batch([held_out], selection["gate"], destination)
        save(destination / "selection_used.json", selection)
        save(destination / "excluded_sequence_metrics.json", rows[0])
        print("[amgs-K2 EXCLUDED] " + json.dumps(rows[0], sort_keys=True), flush=True)
        return rows[0]

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    if args.mode == "calibrate":
        calibrate(args.held_out, output / "calibration")
    elif args.mode == "evaluate":
        selection = load(args.selection)
        if selection["held_out"] != args.held_out:
            raise RuntimeError("Selection excluded sequence differs")
        evaluate(selection, output / "evaluation")
    else:
        results, selections = [], []
        for held_out in ("0020", "0016", "0017", "0018", "0019"):
            fold = output / ("exclude" + held_out)
            selection = calibrate(held_out, fold / "calibration")
            result = evaluate(selection, fold / "evaluation")
            selections.append(selection)
            results.append(result)
            save(output / "excluded_sequence_metrics.json", results)
            save(output / "selections.json", selections)
        pooled = {}
        for cls in CLASSES:
            counts = {key: sum(r["classes"][cls][key] for r in results)
                      for key in ("gt_effective", "fp", "fn", "ids")}
            counts["mota"] = 100.0 * (1.0-(counts["fp"]+counts["fn"]+counts["ids"])/counts["gt_effective"])
            pooled[cls] = counts
        save(output / "pooled_metrics.json", pooled)
        print("[amgs-K2 POOLED] " + json.dumps(pooled, sort_keys=True), flush=True)
    for name in active:
        if fingerprint_layout(load(baseline_root / (name + "_inputs.json"))) != inputs[name]:
            raise RuntimeError("Detector inputs changed during run: " + name)
    guard_sources()
    print("[amgs-K2 COMPLETE] " + str(output), flush=True)


if __name__ == "__main__":
    main()
