"""AURA-MOT: original supervised TPE objective on rolling 16-sequence history.

Python3.7 compatible. Isolated input links/results; original tracker/evaluator
sources and K2/N2 outputs stay unchanged. Not label-free online calibration.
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
import shutil
import sys
import time
import uuid

VERSION = "amgs-K3"
TARGETS = tuple("{:04d}".format(i) for i in range(16, 21))
SEQUENCES = tuple("{:04d}".format(i) for i in range(21))
FRAME_COUNTS = (154, 447, 233, 144, 314, 297, 270, 800, 390, 803, 294,
                373, 78, 340, 106, 376, 209, 145, 339, 1059, 837)
RAW_COUNTS = dict(zip(SEQUENCES, (
    (243,22), (2681,112), (1032,180), (363,0), (818,65), (1275,0),
    (550,0), (2258,67), (1046,0), (2859,29), (603,30), (3405,201),
    (144,64), (55,929), (455,122), (899,752), (836,2027), (0,782),
    (1354,0), (927,6088), (5497,0))))
CLASSES = ("car", "pedestrian")
K2_SHA = "a0fd839116d0e64d322a6ecaf7a2ef9a2849c55315dc2c61a92f292b5af7c38f"
MISSING_LIDAR = {"0001000177", "0001000178", "0001000179", "0001000180"}
PROTOCOL = dict(version=VERSION, history_sequences=16, trials=15, startup_trials=3,
    seed=42, alpha=0.05, beta=0.05, fps_ref=25., warm_start=7.815,
    bounds=[0.352,11.345], gate_decimals=4,
    objective="mean original compute_f over preceding16 sequences; raw GT normalization; shared original Total framerate",
    order="declared sequence-ID arrival order, not continuous benchmark chronology",
    label_assumption="Completed previous sequences have annotations available for subsequent optimization",
    evidence_scope="supervised development rolling-history evaluation; other parameters previously validation-tuned")


def sha(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            value.update(block)
    return value.hexdigest()


def load(path):
    with Path(path).open() as stream:
        return json.load(stream)


def save(path, value):
    # Incremental trial summaries are intentionally updated within this NEW run.
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    temporary.replace(path)


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def window(target):
    if target not in TARGETS:
        raise ValueError("Unsupported evaluation target")
    end = int(target)
    return ["{:04d}".format(i) for i in range(end-16, end)]


def score(records, fps, compute):
    if not records or not math.isfinite(fps) or fps <= 0:
        raise ValueError("Invalid records/FPS")
    scores = []
    for record in records:
        name, classes = record["sequence"], record["classes"]
        motas = []
        for cls, expected in zip(CLASSES, RAW_COUNTS[name]):
            row = classes[cls]
            if row["gt_raw_exact_class"] != expected:
                raise RuntimeError("Raw GT normalizer changed: " + name)
            mota = row["mota"]
            if row["gt_effective"] > 0:
                if mota is None or not math.isfinite(mota):
                    raise ValueError("Missing positive-GT metric")
            elif mota is not None:
                raise ValueError("Unexpected MOTA for absent effective-GT class")
            motas.append(mota)
        value = compute(motas[0], motas[1], classes["car"]["ids"],
            classes["pedestrian"]["ids"], alpha=.05, fps=fps,
            beta=.05, fps_ref=25., gt_count=sum(RAW_COUNTS[name]))
        if not math.isfinite(value):
            raise ValueError("No finite calibration objective for " + name)
        scores.append(value)
    return sum(scores)/len(scores), scores


def detector_inventory(folder, frames, columns):
    files = sorted(folder.glob("*.txt"))
    if any(p.stem not in frames for p in files):
        raise RuntimeError("Unexpected detector frame: " + str(folder))
    digest, objects = hashlib.sha256(), 0
    for path in files:
        digest.update((path.name+"\0"+sha(path)+"\n").encode())
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            fields = line.split()
            if len(fields) != columns:
                raise RuntimeError("Malformed detector row: " + str(path))
            values = list(map(float, fields))
            if (values[0] not in (0.,1.) or not all(math.isfinite(v) for v in values)
                    or not 0 <= values[-1] <= 1):
                raise RuntimeError("Invalid detection: " + str(path))
            objects += 1
    return dict(path=str(folder.resolve()), files=len(files), objects=objects,
        sha256=digest.hexdigest(), missing_frames=sorted(set(frames)-{p.stem for p in files}))


@contextlib.contextmanager
def evaluator_scope(helper, name, frame_count, raw_counts):
    """Original metric engine, with a one-sequence map in memory only.

    Original helper silently skips a positive-GT class if no predictions exist.
    Its loader still constructs an empty tracker; retain that valid empty input
    so the ORIGINAL metric engine counts the false negatives rather than omitting
    the class from the objective. No fabricated tracker boxes are introduced.
    """
    original = helper.trackingEvaluation

    class ScopedEvaluation(original):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            if name in self.sequence_name:
                existing = self.n_frames[self.sequence_name.index(name)]
                if existing != frame_count:
                    raise RuntimeError("Existing evaluator frame map differs: " + name)
            self.sequence_name, self.n_frames, self.n_sequences = [name], [frame_count], 1
            self.gt_trajectories, self.ign_trajectories = [[]], [[]]

        def loadTracker(self):
            result = super().loadTracker()
            if result:
                return result
            # Only accept a successfully parsed but empty tracker for a class
            # with annotations. Missing/corrupt tracker files still stop the run.
            prediction = Path(self.t_path) / (name+".txt")
            return bool(raw_counts.get(self.cls, 0) > 0
                and prediction.is_file() and hasattr(self, "tracker")
                and self.n_tr_trajectories == 0)

    helper.trackingEvaluation = ScopedEvaluation
    try:
        yield
    finally:
        helper.trackingEvaluation = original


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("preflight", "smoke", "all"), required=True)
    parser.add_argument("--root", default=_TRACKER_ROOT)
    parser.add_argument("--k2-helper", default=_os.path.join(_SCRIPT_DIR, "evaluate_kitti_amgs_objective.py"))
    parser.add_argument("--baseline-helper", default=_os.path.join(_SCRIPT_DIR, "run_kitti_fixed_gate_baseline.py"))
    parser.add_argument("--audit-helper", default=_os.path.join(_SCRIPT_DIR, "audit_kitti_cross_sequence_calibration.py"))
    parser.add_argument("--baseline-root", default=_os.getenv("AURA_MOT_KITTI_FIXED_BASELINE_DIR", _os.path.join(_OUTPUT_ROOT, "kitti_fixed_baseline")))
    parser.add_argument("--baseline-audit", default=_os.getenv("AURA_MOT_KITTI_BASELINE_AUDIT", _os.path.join(_OUTPUT_ROOT, "kitti_baseline_audit", "baseline_metrics.json")))
    parser.add_argument("--reference-manifest", default=_os.getenv("AURA_MOT_KITTI_REFERENCE_MANIFEST", ""))
    parser.add_argument("--camera-inputs", default=_os.getenv("AURA_MOT_KITTI_YOLO_CALIBRATION_DIR", _os.path.join(_os.path.join(_RELEASE_ROOT, "detector_outputs", "AURA_MOT_detector_inputs_release", "KITTI"), "calibration_0000_0015", "yolo")))
    parser.add_argument("--lidar-inputs", default=_os.getenv("AURA_MOT_KITTI_CENTERPOINT_CALIBRATION_DIR", _os.path.join(_os.path.join(_RELEASE_ROOT, "detector_outputs", "AURA_MOT_detector_inputs_release", "KITTI"), "calibration_0000_0015", "centerpoint")))
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if os.environ.get("AURA_MOT_PROFILE") != "BASELINE":
        parser.error("Use AURA_MOT_PROFILE=BASELINE")
    script = Path(__file__).resolve()
    root, baseline, output = (Path(p).resolve() for p in (args.root, args.baseline_root, args.output))
    if output.exists():
        parser.error("Output exists; use a new run ID")
    if sha(args.k2_helper) != K2_SHA:
        raise RuntimeError("Existing K2 helper differs from the preserved version")
    k2 = module("k3_preserved_k2", args.k2_helper)
    for name, expected in ((args.baseline_helper, k2.BASE_HELPER_SHA),
                            (args.audit_helper, k2.OLD_HELPER_SHA)):
        if sha(name) != expected:
            raise RuntimeError("Existing helper changed: " + name)
    base = module("k3_base", args.baseline_helper)
    audit = module("k3_audit", args.audit_helper)
    reference = load(args.reference_manifest)
    baseline_manifest = load(baseline / "manifest.json")
    baseline_metrics = {r["sequence"]: r for r in load(args.baseline_audit)}
    sources = {name: sha(root/name) for name in reference["source_hashes"]}
    if sources != reference["source_hashes"] or sha(root/"adaptive_tuning.py") != k2.ORIGINAL_SHA:
        raise RuntimeError("Original tracker/optimizer/evaluator changed")
    compute, parse_fps = k2.original_functions(root / "adaptive_tuning.py")
    sys.path.insert(0, str(root))
    os.chdir(str(root))
    import numpy as np
    import optuna
    import run_tracking_debug as runner
    if optuna.__version__ != reference["optuna"]:
        raise RuntimeError("Optuna version changed")
    if np.__version__ != baseline_manifest.get("numpy", np.__version__):
        raise RuntimeError("NumPy version changed")
    params = base.baseline_params(runner.get_active_params())
    if runner.SPLIT != "training" or k2.normalized(params) != reference["fixed_params"]:
        raise RuntimeError("Tracker split/non-gating parameters changed")
    if baseline_manifest["params"] != reference["fixed_params"]:
        raise RuntimeError("Archived baseline configuration differs")
    camera, lidar = Path(args.camera_inputs).resolve(), Path(args.lidar_inputs).resolve()
    camera_complete, lidar_complete = load(camera/"complete.json"), load(lidar/"complete.json")
    if (camera_complete["total_frames"] != 5419 or lidar_complete["inferred_frames"] != 5415
            or lidar_complete["timeline_frames"] != 5419
            or set(lidar_complete["unavailable_lidar_frames"]) != MISSING_LIDAR):
        raise RuntimeError("Detector completion evidence differs")
    original_inputs = Path(reference["work_dir"]) / "training/centerpoint_yolo12_yolo12_val"
    # KITTI_DATA_DIR points to the AURA-MOT input view. The sequence class
    # loads ego motion from MOUNT_PATH, which is the canonical dataset root.
    from configs.local_variables import MOUNT_PATH
    canonical = Path(MOUNT_PATH) / "training"
    inputs, poses, labels, raw = {}, {}, {}, {}
    for name, expected_frames in zip(SEQUENCES, FRAME_COUNTS):
        images = sorted((canonical/"image_02"/name).glob("*.png"))
        frames = [p.stem for p in images]
        if frames != ["{:06d}".format(i) for i in range(expected_frames)]:
            raise RuntimeError("Timeline changed: " + name)
        inputs[name] = {}
        for kind, new_root, columns in (("detections_2d",camera,6), ("detections_3d",lidar,9)):
            folder = (new_root/kind/name) if int(name) < 16 else (original_inputs/kind/name)
            item = detector_inventory(folder, frames, columns)
            if int(name) < 16 and item["missing_frames"]:
                raise RuntimeError("New inputs lack timeline positions: " + name)
            if int(name) >= 16:
                archived = load(baseline/(name+"_inputs.json"))["modalities"][kind]
                if Path(archived["path"]).resolve() != folder.resolve():
                    raise RuntimeError("Existing evaluation detector location changed")
                if item["files"] != archived["present_frame_files"]:
                    raise RuntimeError("Existing evaluation file count changed")
            inputs[name][kind] = item
        pose = canonical/"ego_motion"/(name+".npy")
        array = np.load(str(pose), allow_pickle=False)
        if array.ndim != 3 or array.shape[1:] != (4,4) or len(array) < expected_frames or not np.isfinite(array).all():
            raise RuntimeError("Invalid ego-motion coverage: " + name)
        poses[name] = dict(path=str(pose), sha256=sha(pose), shape=list(array.shape))
        label = root/"AB3DMOT/data/KITTI/tracking/training/label_02"/(name+".txt")
        counts = dict(car=0, pedestrian=0)
        for line in label.read_text().splitlines():
            parts = line.split()
            if len(parts) >= 3 and parts[2].lower() in counts:
                counts[parts[2].lower()] += 1
        if tuple(counts[c] for c in CLASSES) != RAW_COUNTS[name]:
            raise RuntimeError("Audited raw GT count changed: " + name)
        labels[name], raw[name] = dict(path=str(label), sha256=sha(label)), counts
    for sample in MISSING_LIDAR:
        if (lidar/"detections_3d"/sample[:4]/(sample[4:]+".txt")).stat().st_size:
            raise RuntimeError("Unavailable LiDAR placeholder contains predictions")
    output.mkdir(parents=True, exist_ok=False)
    workspace = output/"inputs_workspace"
    combined = workspace/"training/centerpoint_yolo12_yolo12_val"
    for kind in ("detections_2d", "detections_3d"):
        (combined/kind).mkdir(parents=True)
        for name in SEQUENCES:
            (combined/kind/name).symlink_to(inputs[name][kind]["path"], target_is_directory=True)
    helper = audit.load_module("k3_eval", root/"AB3DMOT/eval_single_seq.py")
    identity = dict(protocol=PROTOCOL, script_sha256=sha(script), source_hashes=sources,
        fixed_params=k2.normalized(params), original_optimizer_sha256=k2.ORIGINAL_SHA,
        helper_hashes={str(p): sha(p) for p in (args.k2_helper,args.baseline_helper,args.audit_helper)},
        detector_completion_hashes={str(p):sha(p) for p in (camera/"complete.json",lidar/"complete.json")},
        inputs=inputs, ego_motion=poses, labels=labels, raw_gt=raw,
        python=sys.version, numpy=np.__version__, optuna=optuna.__version__,
        workspace=str(workspace),
        note="Original0018/0019 camera height scaling and class-selective3D export retained; see K3 protocol record")
    save(output/"manifest.json", identity)
    print("[K3 PREFLIGHT PASS] all21 sequences; both modalities/GT/poses verified", flush=True)

    def guard():
        if sha(script) != identity["script_sha256"]:
            raise RuntimeError("Runner changed during execution")
        for name, digest in sources.items():
            if sha(root/name) != digest:
                raise RuntimeError("Original source changed")
        if sha(root/"adaptive_tuning.py") != k2.ORIGINAL_SHA:
            raise RuntimeError("Original optimizer changed")
        for path, digest in identity["helper_hashes"].items():
            if sha(path) != digest:
                raise RuntimeError("Helper changed")

    def guard_inputs(names):
        for name in names:
            for kind, columns in (("detections_2d",6),("detections_3d",9)):
                frames = ["{:06d}".format(i) for i in range(FRAME_COUNTS[int(name)])]
                if detector_inventory(Path(inputs[name][kind]["path"]), frames, columns) != inputs[name][kind]:
                    raise RuntimeError("Detector inputs changed: " + name)
            for record in (poses[name],labels[name]):
                if sha(record["path"]) != record["sha256"]:
                    raise RuntimeError("GT/ego-motion changed")

    def track(names, gate, destination, nominal=False):
        guard()
        random.seed(42)
        np.random.seed(42)
        dataset = runner.mot_kitti.MOTDatasetKITTI(work_dir=str(workspace),
            det_source="centerpoint_yolo12", seg_source="yolo12_val")
        destination.mkdir(parents=True, exist_ok=False)
        proxy = k2.IsolatedDataset(dataset, base, "training", names, gate, destination)
        local = copy.deepcopy(params)
        local["chi2_gate"] = gate
        log = destination/"tracking_batch.log"
        with log.open("w") as stream:
            with contextlib.redirect_stdout(stream), contextlib.redirect_stderr(stream):
                runner.perform_tracking_full(proxy, local, target_sequences=list(names))
        if list(proxy.sequences) != list(names) or set(proxy.info) != set(names):
            raise RuntimeError("Incomplete tracking batch")
        fps = parse_fps(log.read_text())
        if fps is None or not math.isfinite(fps) or fps <= 0:
            raise RuntimeError("Missing original Total framerate")
        records = []
        for name in names:
            sequence = proxy.sequences[name]
            if Path(sequence.work_split_input_dir).resolve() != combined.resolve():
                raise RuntimeError("Tracker routed to an unexpected input workspace")
            folder = destination/name
            prediction = folder/"results/3d"/(name+".txt")
            if nominal and name in TARGETS:
                k2.parity(folder, dict(sequence=name+".txt", **{
                    suffix:sha(baseline/"results"/suffix/(name+".txt"))
                    for suffix in ("3d","2d_projected_3d")}))
                print("[K3 BASELINE PARITY] " + name + ": 3D and projected2D PASS", flush=True)
            run = "amgs_k3_"+uuid.uuid4().hex[:12]+"_"+name
            eval_folder = root/"AB3DMOT/results/KITTI"/run/"data_0"
            eval_folder.mkdir(parents=True, exist_ok=False)
            shutil.copy2(str(prediction), str(eval_folder/prediction.name))
            started = time.perf_counter()
            with evaluator_scope(helper, name, len(sequence.frame_names), raw[name]):
                classes = audit.audit_evaluation(helper, root/"AB3DMOT", run, name, folder/"evaluation.log")
            for cls in CLASSES:
                if (classes[cls]["gt_raw_exact_class"] != raw[name][cls]
                        or classes[cls]["label_sha256"] != labels[name]["sha256"]):
                    raise RuntimeError("Evaluator used unexpected GT")
            if nominal and name in TARGETS and classes != baseline_metrics[name]["classes"]:
                raise RuntimeError("Baseline evaluator parity failed: " + name)
            n3 = sum(len(v) for v in sequence.dets_3d_per_frame.values())
            n2 = sum(len(v) for cameras in sequence.dets_2d_multicam_per_frame.values() for v in cameras.values())
            if n3 != inputs[name]["detections_3d"]["objects"] or n2 != inputs[name]["detections_2d"]["objects"]:
                raise RuntimeError("Parsed detector count differs from validated input rows")
            row = dict(sequence=name, gate=gate, frames=len(sequence.frame_names), classes=classes,
                batch_total_fps_for_reward=fps, parsed_3d=n3, parsed_2d=n2,
                result_sha256=sha(prediction), evaluator_run=run,
                evaluation_seconds=time.perf_counter()-started,
                matched_stage1=proxy.info[name].get("matched_tracks_first_total",0),
                matched_stage2=proxy.info[name].get("matched_tracks_second_total",0))
            if len(names) == 1:
                row["tracking_fps"] = fps
            save(folder/"metrics.json", row)
            records.append(row)
        guard()
        return records, fps

    if args.mode == "preflight":
        print("[K3 PREFLIGHT COMPLETE] " + str(output), flush=True)
        return
    # Technical parity only; no smoke-test metric enters a threshold objective.
    track(["0016"],7.815,output/"baseline_parity_0016",nominal=True)
    track(["0000"],7.815,output/"new_sequence_smoke_0000")
    guard_inputs(SEQUENCES)
    if args.mode == "smoke":
        print("[K3 SMOKE COMPLETE] " + str(output), flush=True)
        return

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    results, selections = [], []
    for target in TARGETS:
        calibration = window(target)
        if len(calibration) != 16 or any(int(s) >= int(target) for s in calibration):
            raise RuntimeError("Noncausal window")
        print("[K3 WINDOW] optimize={}..{} evaluate={}".format(
            calibration[0],calibration[-1],target),flush=True)
        fold = output/("evaluate"+target)
        cal = fold/"calibration"
        cal.mkdir(parents=True)
        trials = []
        study = optuna.create_study(direction="maximize", sampler=
            optuna.samplers.TPESampler(seed=42,n_startup_trials=3))
        study.enqueue_trial({"tau_chi2":7.815})

        def objective(trial):
            raw_gate = trial.suggest_float("tau_chi2",.352,11.345)
            gate = round(float(raw_gate),4)
            started = time.perf_counter()
            rows, fps = track(calibration,gate,cal/("trial{:03d}".format(trial.number)),
                              nominal=trial.number==0)
            if [r["sequence"] for r in rows] != calibration:
                raise RuntimeError("Unexpected sequence entered objective")
            value, values = score(rows,fps,compute)
            row = dict(trial=trial.number,gate=gate,gate_raw=float(raw_gate),objective=value,
                per_sequence_objectives=values,combined_calibration_fps=fps,metrics=rows,
                seconds=time.perf_counter()-started,phase="warm_start" if trial.number==0
                else "startup" if trial.number<3 else "tpe")
            trials.append(row)
            save(cal/"calibration_trials.json",trials)
            print("[K3 TRIAL] target={} trial={} gate={:.4f} f={:.9f} FPS={:.2f} seconds={:.2f}".format(
                target,trial.number,gate,value,fps,row["seconds"]),flush=True)
            return value

        started = time.perf_counter()
        study.optimize(objective,n_trials=15,n_jobs=1)
        best = next(row for row in trials if row["trial"]==study.best_trial.number)
        selection = dict(target=target,calibration_sequences=calibration,gate=best["gate"],
            best_trial=best["trial"],calibration_objective=best["objective"],
            calibration_seconds=time.perf_counter()-started,protocol=PROTOCOL,
            script_sha256=identity["script_sha256"],source_hashes=sources)
        save(cal/"selected_threshold.json",selection)
        guard_inputs(calibration+[target])
        print("[K3 SELECTED] " + json.dumps(selection,sort_keys=True),flush=True)
        rows,_ = track([target],selection["gate"],fold/"evaluation")
        save(fold/"evaluation/selection_used.json",selection)
        save(fold/"evaluation/excluded_sequence_metrics.json",rows[0])
        results.append(rows[0])
        selections.append(selection)
        save(output/"excluded_sequence_metrics.json",results)
        save(output/"selections.json",selections)
        print("[K3 EVALUATED] " + json.dumps(rows[0],sort_keys=True),flush=True)
    pooled = {}
    for cls in CLASSES:
        counts = {key:sum(r["classes"][cls][key] for r in results)
                  for key in ("gt_effective","fp","fn","ids")}
        counts["mota"] = 100*(1-(counts["fp"]+counts["fn"]+counts["ids"])/counts["gt_effective"])
        pooled[cls] = counts
    save(output/"pooled_metrics.json",pooled)
    guard_inputs(SEQUENCES)
    guard()
    print("[K3 COMPLETE] " + str(output),flush=True)


if __name__ == "__main__":
    main()
