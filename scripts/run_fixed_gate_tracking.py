"""Run KITTI forward tracking once with a fixed Mahalanobis gate.

Used by the controlled camera-detection dropout experiment. This runner does
not perform threshold search or read target annotations for gate selection.
"""
import argparse
import copy
import hashlib
import json
import os
import platform
import random
import sys
import time
import types
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tracker-root", required=True)
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--sequences", required=True)
    parser.add_argument("--gate", type=float, default=7.815)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.gate <= 0:
        parser.error("gate must be positive")

    root = Path(args.tracker_root).resolve()
    work_dir = Path(args.work_dir).resolve()
    output = Path(args.output).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    sequences = [value.strip() for value in args.sequences.split(",") if value.strip()]
    if not sequences or any(not value.isdigit() for value in sequences):
        parser.error("sequences must be comma-separated numeric KITTI IDs")

    random.seed(args.seed)
    np.random.seed(args.seed)
    record = {
        "experiment": "fixed-gate KITTI tracking",
        "gate": args.gate,
        "sequences": sequences,
        "seed": args.seed,
        "python": sys.version,
        "platform": platform.platform(),
        "profile": os.environ.get("AURA_MOT_PROFILE", ""),
        "tracker_root": str(root),
        "work_dir": str(work_dir),
        "source_sha256": {},
    }
    for name in (
        "run_tracking_debug.py",
        "tracking/data_association.py",
        "tracking/utils_association.py",
        "tracking/tracking_manager.py",
    ):
        record["source_sha256"][name] = hashlib.sha256((root / name).read_bytes()).hexdigest()

    sys.path.insert(0, str(root))
    os.chdir(str(root))
    with (output / "config.json").open("w") as stream:
        json.dump(record, stream, indent=2)

    runner = __import__("run_tracking_debug")
    params = runner.get_active_params()
    if params.get("first_matching_method") != "maha_hybrid":
        raise RuntimeError("Use the recorded baseline tracker profile")
    if not params.get("maha_use_bev_iou", True):
        raise RuntimeError("This configuration expects BEV IoU")
    if (params.get("visual_stage2") or {}).get("enabled", False):
        raise RuntimeError("This runner is configured for the recorded baseline profile")
    for key in ("coverage_shadow", "first_stage_decision_log", "innovation_log", "codesign"):
        params.pop(key, None)
    params["chi2_gate"] = args.gate
    params["maha_lambda_per_class"] = {0: 0.6, 1: 0.75}
    dataset = runner.mot_kitti.MOTDatasetKITTI(
        work_dir=str(work_dir), det_source="centerpoint_yolo12", seg_source="yolo12_val")
    rows = []
    for sequence in sequences:
        seq = dataset.get_sequence(runner.SPLIT, sequence)
        local = copy.deepcopy(params)
        seq.mot.set_track_manager_params(local)

        def result_folder(self, settings, identifier, suffix):
            folder = output / "results" / suffix
            folder.mkdir(parents=True, exist_ok=True)
            return str(folder)

        seq.get_results_folder_name = types.MethodType(result_folder, seq)
        started = time.perf_counter()
        info = seq.perform_tracking_for_eval(local)
        elapsed = time.perf_counter() - started
        if "total_time_mot" not in info:
            raise RuntimeError("Sequence was skipped; select a fresh output directory")
        count = len(seq.frame_names)
        rows.append({
            "sequence": sequence,
            "frames": count,
            "tracking_seconds": elapsed,
            "tracking_fps": count / elapsed,
            "matched_stage1": info.get("matched_tracks_first_total", 0),
            "matched_stage2": info.get("matched_tracks_second_total", 0),
        })
        for suffix in ("3d", "2d_projected_3d"):
            result = output / "results" / suffix / (sequence + ".txt")
            if not result.is_file():
                raise RuntimeError("Missing tracker output: " + str(result))
            with (output / "sha256.txt").open("a") as stream:
                stream.write(hashlib.sha256(result.read_bytes()).hexdigest()
                             + "  " + str(result.relative_to(output)) + "\n")
        print("[TRACKED] sequence={} frames={} seconds={:.3f} fps={:.2f}".format(
            sequence, count, elapsed, count / elapsed), flush=True)
    with (output / "tracking_metrics.json").open("w") as stream:
        json.dump(rows, stream, indent=2)


if __name__ == "__main__":
    main()
