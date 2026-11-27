
import os as _os
_SCRIPT_DIR = _os.path.dirname(_os.path.abspath(__file__))
_RELEASE_ROOT = _os.path.abspath(_os.path.join(_SCRIPT_DIR, "..", ".."))
_TRACKER_ROOT = _os.path.join(_RELEASE_ROOT, "code", "portable", "AURA-MOT")
_OUTPUT_ROOT = _os.path.join(_RELEASE_ROOT, "outputs")
#!/usr/bin/env python3
"""Re-evaluate the KITTI camera-drop grid with manuscript scoring and pooled MOTA."""

import argparse
import csv
import hashlib
import json
import math
import os
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path


SEQUENCES = ("0016", "0017", "0018", "0019", "0020")
METHODS = ("fixed_global", "amgs_target_gate")
DROP_TAGS = ("000", "025", "050", "075", "100")
SEEDS_BY_DROP = {
    "000": (42,),
    "025": (42, 43, 44),
    "050": (42, 43, 44),
    "075": (42, 43, 44),
    "100": (42,),
}


def expected_names():
    return {
        "{}_s{}_drop{}_seed{}".format(method, sequence, drop, seed)
        for method in METHODS
        for sequence in SEQUENCES
        for drop in DROP_TAGS
        for seed in SEEDS_BY_DROP[drop]
    }


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_and_validate_grid(tracking_root):
    expected = expected_names()
    folders = {
        path.name: path for path in tracking_root.iterdir()
        if path.is_dir() and any(path.name.startswith(m + "_") for m in METHODS)
    }
    missing = sorted(expected - set(folders))
    extra = sorted(set(folders) - expected)
    if missing or extra:
        raise RuntimeError("Grid folder mismatch; missing={}, extra={}".format(
            missing[:10], extra[:10]))

    records = {}
    pattern = re.compile(
        r"^(fixed_global|amgs_target_gate)_s(\d{4})_drop(\d{3})_seed(\d+)$")
    pair_audit = defaultdict(dict)
    for name in sorted(expected):
        folder = folders[name]
        match = pattern.match(name)
        if not match:
            raise RuntimeError("Unexpected run folder name: " + name)
        method, sequence, drop_tag, seed_text = match.groups()
        seed = int(seed_text)
        if sequence not in SEQUENCES or drop_tag not in DROP_TAGS:
            raise RuntimeError("Unexpected grid key: " + name)
        manifest_path = folder / "camera_dropout_manifest.json"
        prediction_path = folder / "results" / "3d" / (sequence + ".txt")
        if not manifest_path.is_file() or not prediction_path.is_file():
            raise RuntimeError("Missing manifest or 3D output in " + str(folder))
        manifest = json.loads(manifest_path.read_text())
        audit_rows = manifest.get("detection_audit", [])
        if len(audit_rows) != 1:
            raise RuntimeError("Expected one sequence audit in " + str(manifest_path))
        audit = audit_rows[0]
        drop_fraction = int(drop_tag) / 100.0
        if (manifest.get("sequence") != sequence
                or manifest.get("method_label") != method
                or int(manifest.get("mask_seed")) != seed
                or abs(float(manifest.get("drop_fraction")) - drop_fraction) > 1e-12
                or audit.get("sequence") != sequence
                or int(audit.get("camera_detections_before", -1))
                   != int(audit.get("camera_detections_after", -1))
                      + int(audit.get("camera_detections_dropped", -1))):
            raise RuntimeError("Manifest does not match folder or counts: " + name)
        pair_audit[(sequence, drop_tag, seed)][method] = audit
        runtime_path = folder / "runtime.csv"
        runtime = {}
        if runtime_path.is_file():
            with runtime_path.open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            if rows:
                runtime = rows[0]
        records[name] = {
            "folder": folder,
            "method": method,
            "sequence": sequence,
            "drop_tag": drop_tag,
            "drop_fraction": drop_fraction,
            "seed": seed,
            "manifest": manifest,
            "audit": audit,
            "prediction": prediction_path,
            "prediction_sha256": sha256_file(prediction_path),
            "runtime": runtime,
        }

    source_by_sequence = {}
    for key, methods in pair_audit.items():
        if set(methods) != set(METHODS):
            raise RuntimeError("Missing paired method for {}".format(key))
        left, right = methods[METHODS[0]], methods[METHODS[1]]
        for field in ("source_detection_sha256", "camera_detections_before",
                      "camera_detections_after", "camera_detections_dropped"):
            if left.get(field) != right.get(field):
                raise RuntimeError("Paired masks differ for {}: {}".format(key, field))
    for item in records.values():
        sequence = item["sequence"]
        audit = item["audit"]
        identity = (audit.get("source_detection_sha256"),
                    int(audit.get("camera_detections_before", -1)),
                    int(audit.get("source_detection_files", -1)))
        if sequence in source_by_sequence and source_by_sequence[sequence] != identity:
            raise RuntimeError("Source camera detections changed across conditions for "
                               + sequence)
        source_by_sequence[sequence] = identity
    return records


def parse_metrics(output):
    for line in reversed(output.splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            try:
                value = json.loads(line)
            except ValueError:
                continue
            if all(key in value for key in
                   ("mota_car", "ids_car", "mota_ped", "ids_ped")):
                return value
    raise RuntimeError("Could not find evaluator metric JSON in output")


def to_float(value):
    if value in (None, "", "null", "None"):
        return None
    return float(value)


def mean_sd(values):
    clean = [float(value) for value in values if value is not None
             and math.isfinite(float(value))]
    if not clean:
        return None, None, 0
    mean = sum(clean) / len(clean)
    if len(clean) < 2:
        return mean, None, len(clean)
    variance = sum((value - mean) ** 2 for value in clean) / (len(clean) - 1)
    return mean, math.sqrt(variance), len(clean)


def write_csv(path, rows, fields):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tracking-root", required=True, default=
        _os.getenv("AURA_MOT_CAMERA_DROPOUT_TRACKING_ROOT", ""))
    parser.add_argument("--evaluator-root", default=_os.path.join(_TRACKER_ROOT, "AB3DMOT"))
    parser.add_argument("--evaluation-output", default=_os.getenv(
        "AURA_MOT_CAMERA_DROPOUT_EVAL_OUTPUT", _os.path.join(_OUTPUT_ROOT, "camera_dropout_pooled")))
    parser.add_argument("--score-cutoff", type=float, default=0.25)
    args = parser.parse_args()

    tracking_root = Path(args.tracking_root).resolve()
    evaluator_root = Path(args.evaluator_root).resolve()
    evaluation_output = Path(args.evaluation_output).resolve()
    eval_script = evaluation_output / "eval_single_seq_protocol.py"
    base_eval_script = evaluator_root / "eval_single_seq.py"
    if not tracking_root.is_dir() or not base_eval_script.is_file():
        raise FileNotFoundError("Tracking root or evaluator script is missing")
    if evaluation_output.exists():
        raise FileExistsError("Refusing to overwrite " + str(evaluation_output))

    records = load_and_validate_grid(tracking_root)
    # Reuse the already-created, hash-verified evaluator inputs from the
    # original 0.25-filtered evaluation. Do not alter/copy any result files.
    run_names = {
        name: "amgs_CD_grid_" + name for name in records
    }
    results_root = evaluator_root / "results" / "KITTI"
    for folder_name, item in records.items():
        result_path = (results_root / run_names[folder_name] / "data_0" /
                       (item["sequence"] + ".txt"))
        if not result_path.is_file():
            raise FileNotFoundError("Existing evaluator input missing: " + str(result_path))
        if sha256_file(result_path) != item["prediction_sha256"]:
            raise RuntimeError("Evaluator input hash differs from tracking output: "
                               + str(result_path))

    evaluation_output.mkdir(parents=True)
    (evaluation_output / "logs").mkdir()
    eval_script.write_text('''#!/usr/bin/env python3
import json, os, sys
_root = os.path.dirname(os.path.abspath(__file__))
_eval_root = os.environ["AURA_KITTI_EVALUATOR_ROOT"]
sys.path.insert(0, _eval_root)
sys.path.insert(0, os.path.join(_eval_root, "scripts", "KITTI"))
from scripts.KITTI.evaluate import trackingEvaluation
import mailpy

def eval_one_seq(result_sha, seq_id):
    out = {}
    for cls in ("car", "pedestrian"):
        e = trackingEvaluation(t_sha=result_sha, mail=mailpy.Mail(""), cls=cls,
            eval_3diou=True, eval_2diou=False, num_hypo=1, thres=0.25,
            gt_path=os.path.join(_eval_root, "scripts", "KITTI"))
        if seq_id not in e.sequence_name:
            raise RuntimeError("Sequence missing from evaluator seqmap: " + seq_id)
        idx = e.sequence_name.index(seq_id)
        e.sequence_name = [seq_id]
        e.n_frames = [e.n_frames[idx]]
        e.n_sequences = 1
        e.gt_trajectories = [[]]
        e.ign_trajectories = [[]]
        loaded = e.loadTracker()
        if not loaded and not hasattr(e, "tracker"):
            raise RuntimeError("Tracker data failed to load for " + result_sha)
        if not e.loadGroundtruth():
            raise RuntimeError("Failed to load ground truth for " + result_sha)
        # Match the manuscript protocol: 3D IoU threshold 0.25 (constructor)
        # and per-track mean-confidence cutoff supplied to the metric routine.
        e.compute3rdPartyMetrics(float(sys.argv[3]))
        if e.n_gt == 0:
            out["mota_" + cls] = None
            out["ids_" + cls] = 0
            out["tp_" + cls] = 0
            out["fp_" + cls] = 0
            out["fn_" + cls] = 0
            out["gt_" + cls] = 0
        else:
            out["mota_" + cls] = round(e.MOTA * 100.0, 2)
            out["ids_" + cls] = int(e.id_switches)
            out["tp_" + cls] = int(e.tp)
            out["fp_" + cls] = int(e.fp)
            out["fn_" + cls] = int(e.fn)
            out["gt_" + cls] = int(e.n_gt)
    return {"mota_car": out["mota_car"], "ids_car": out["ids_car"],
            "mota_ped": out["mota_pedestrian"], "ids_ped": out["ids_pedestrian"],
            "tp_car": out["tp_car"], "fp_car": out["fp_car"],
            "fn_car": out["fn_car"], "gt_car": out["gt_car"],
            "tp_ped": out["tp_pedestrian"], "fp_ped": out["fp_pedestrian"],
            "fn_ped": out["fn_pedestrian"], "gt_ped": out["gt_pedestrian"]}

if __name__ == "__main__":
    print(json.dumps(eval_one_seq(sys.argv[1], sys.argv[2])))
''')
    eval_script.chmod(0o755)
    (evaluation_output / "protocol.json").write_text(json.dumps({
        "tracking_root": str(tracking_root),
        "evaluator_script": str(eval_script),
        "score_filter_cutoff": args.score_cutoff,
        "3d_iou_match_threshold": 0.25,
        "python": sys.executable,
        "condition_count": len(records),
        "methods": list(METHODS),
        "sequences": list(SEQUENCES),
        "drop_fractions": [0.0, 0.25, 0.5, 0.75, 1.0],
        "intermediate_mask_seeds": [42, 43, 44],
        "metrics": "KITTI 3D IoU 0.25 and manuscript per-track mean-score cutoff; pooled MOTA",
    }, indent=2) + "\n")

    raw_rows = []
    for index, (folder_name, item) in enumerate(sorted(records.items()), start=1):
        run_name = run_names[folder_name]
        completed = subprocess.run(
            [sys.executable, str(eval_script), run_name, item["sequence"],
             str(args.score_cutoff)],
            cwd=str(evaluator_root),
            env=dict(os.environ, AURA_KITTI_EVALUATOR_ROOT=str(evaluator_root)),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, universal_newlines=True)
        log_path = evaluation_output / "logs" / (folder_name + ".log")
        log_path.write_text(completed.stdout)
        if completed.returncode != 0:
            raise RuntimeError("Evaluator failed for {}; see {}".format(
                folder_name, log_path))
        metrics = parse_metrics(completed.stdout)
        audit = item["audit"]
        row = {
            "method": item["method"],
            "sequence": item["sequence"],
            "drop_fraction": item["drop_fraction"],
            "drop_tag": item["drop_tag"],
            "mask_seed": item["seed"],
            "gate": item["manifest"]["gate_applied"],
            "track_score_filter_cutoff": args.score_cutoff,
            "camera_detections_before": audit["camera_detections_before"],
            "camera_detections_after": audit["camera_detections_after"],
            "camera_detections_dropped": audit["camera_detections_dropped"],
            "frames_with_camera_detections_after": audit[
                "frames_with_camera_detections_after"],
            "mota_car": to_float(metrics["mota_car"]),
            "ids_car": to_float(metrics["ids_car"]),
            "mota_ped": to_float(metrics["mota_ped"]),
            "ids_ped": to_float(metrics["ids_ped"]),
            "tp_car": int(metrics["tp_car"]), "fp_car": int(metrics["fp_car"]),
            "fn_car": int(metrics["fn_car"]), "gt_car": int(metrics["gt_car"]),
            "tp_ped": int(metrics["tp_ped"]), "fp_ped": int(metrics["fp_ped"]),
            "fn_ped": int(metrics["fn_ped"]), "gt_ped": int(metrics["gt_ped"]),
            "tracking_fps": to_float(item["runtime"].get(
                "fps_excluding_detectors_including_adaptation")),
            "prediction_sha256": item["prediction_sha256"],
            "evaluator_run": run_name,
            "evaluator_log": str(log_path),
        }
        raw_rows.append(row)
        with (evaluation_output / "metrics_progress.jsonl").open("a") as stream:
            stream.write(json.dumps(row, sort_keys=True) + "\n")
        print("[EVALUATED {}/{}] {} {} drop={} seed={} carMOTA={} pedMOTA={}".format(
            index, len(records), item["method"], item["sequence"],
            item["drop_fraction"], item["seed"], row["mota_car"],
            row["mota_ped"]), flush=True)

    fields = list(raw_rows[0].keys())
    write_csv(evaluation_output / "metrics_all_runs.csv", raw_rows, fields)

    # Pool TP/FP/FN/IDS and GT counts across supported sequences for each
    # matching mask seed, then average the resulting pooled MOTA over seeds.
    pooled_by_seed = []
    for method, drop in sorted(set((r["method"], r["drop_fraction"])
                                   for r in raw_rows)):
        subset = [r for r in raw_rows if r["method"] == method
                  and r["drop_fraction"] == drop]
        for seed in sorted(set(r["mask_seed"] for r in subset)):
            seed_rows = [r for r in subset if r["mask_seed"] == seed]
            row = {"method": method, "drop_fraction": drop, "mask_seed": seed}
            for cls, suffix in (("car", "car"), ("pedestrian", "ped")):
                gt = sum(r["gt_" + suffix] for r in seed_rows)
                fp = sum(r["fp_" + suffix] for r in seed_rows)
                fn = sum(r["fn_" + suffix] for r in seed_rows)
                ids = sum(r["ids_" + suffix] for r in seed_rows)
                tp = sum(r["tp_" + suffix] for r in seed_rows)
                row.update({"gt_" + suffix: gt, "tp_" + suffix: tp,
                            "fp_" + suffix: fp, "fn_" + suffix: fn,
                            "ids_" + suffix: ids,
                            "mota_" + suffix: (100.0 * (1.0 - (fp + fn + ids) / gt)
                                               if gt else None)})
            pooled_by_seed.append(row)
    write_csv(evaluation_output / "metrics_pooled_by_seed.csv", pooled_by_seed,
              list(pooled_by_seed[0].keys()))

    pooled_by_drop = []
    for method, drop in sorted(set((r["method"], r["drop_fraction"])
                                   for r in pooled_by_seed)):
        subset = [r for r in pooled_by_seed if r["method"] == method
                  and r["drop_fraction"] == drop]
        row = {"method": method, "drop_fraction": drop,
               "mask_seeds": len(subset)}
        for metric in ("mota_car", "mota_ped"):
            mean, sd, count = mean_sd([r[metric] for r in subset])
            row[metric + "_mean"] = mean
            row[metric + "_sd"] = sd
            row[metric + "_n"] = count
        pooled_by_drop.append(row)
    write_csv(evaluation_output / "metrics_pooled_by_drop.csv", pooled_by_drop,
              list(pooled_by_drop[0].keys()))

    per_sequence = []
    keys = sorted(set((r["method"], r["drop_fraction"], r["sequence"])
                      for r in raw_rows))
    for method, drop, sequence in keys:
        subset = [r for r in raw_rows if r["method"] == method
                  and r["drop_fraction"] == drop and r["sequence"] == sequence]
        summary = {"method": method, "drop_fraction": drop, "sequence": sequence,
                   "runs": len(subset)}
        for metric in ("mota_car", "ids_car", "mota_ped", "ids_ped"):
            mean, sd, count = mean_sd([r[metric] for r in subset])
            summary[metric + "_mean"] = mean
            summary[metric + "_sd"] = sd
            summary[metric + "_n"] = count
        per_sequence.append(summary)
    write_csv(evaluation_output / "metrics_by_sequence.csv", per_sequence,
              list(per_sequence[0].keys()))

    across_sequences = []
    aggregate_keys = sorted(set((r["method"], r["drop_fraction"])
                                for r in per_sequence))
    for method, drop in aggregate_keys:
        subset = [r for r in per_sequence if r["method"] == method
                  and r["drop_fraction"] == drop]
        summary = {"method": method, "drop_fraction": drop,
                   "sequences": len(subset)}
        for metric in ("mota_car", "ids_car", "mota_ped", "ids_ped"):
            mean, sd, count = mean_sd([r[metric + "_mean"] for r in subset])
            summary[metric + "_macro_mean"] = mean
            summary[metric + "_between_sequence_sd"] = sd
            summary[metric + "_sequences_with_metric"] = count
        across_sequences.append(summary)
    write_csv(evaluation_output / "metrics_macro_by_drop.csv", across_sequences,
              list(across_sequences[0].keys()))

    print("[CAMERA DROPOUT EVALUATION COMPLETE] {}".format(evaluation_output),
          flush=True)


if __name__ == "__main__":
    main()
