import time
from itertools import product
from typing import List, Iterable, Mapping
import os
import argparse
import sys
import json
from pathlib import Path

import numpy as np
from typing import Dict, List

from dataset_classes.kitti import mot_kitti
from dataset_classes.nuscenes.dataset import MOTDatasetNuScenes
from utils import io
from configs.params import (
    TRAIN_SEQ, VAL_SEQ, TRACK_VAL_SEQ,
    build_params_dict,
    get_active_params,
    variant_name_from_params
)
from configs.local_variables import KITTI_WORK_DIR, SPLIT, NUSCENES_WORK_DIR, MOUNT_PATH
import inputs.utils as input_utils


def perform_tracking_full(dataset, params, target_sequences=[], sequences_to_exclude=[], print_debug_info=True):
    """
    Executes tracking across sequences and prints / aggregates timing and association stats.
    """

    if len(target_sequences) == 0:
        target_sequences = dataset.sequence_names(SPLIT)

    total_frame_count = 0
    total_time_all = 0.0
    total_time_tracking = 0.0
    total_time_fusion = 0.0
    total_time_reporting = 0.0

    run_info_last = {}

    for sequence_name in target_sequences:
        if len(sequences_to_exclude) > 0 and sequence_name in sequences_to_exclude:
            print(f'Skipped sequence {sequence_name}')
            continue

        print(f'Starting sequence: {sequence_name}')

        if (params.get("innovation_log") or {}).get("enabled", False):
            params["innovation_log"]["sequence"] = sequence_name

        if (params.get("first_stage_decision_log") or {}).get("enabled", False):
            params["first_stage_decision_log"]["sequence"] = sequence_name

        if (params.get("coverage_shadow") or {}).get("enabled", False):
            params["coverage_shadow"]["sequence"] = sequence_name

        if params.get("codesign") is not None:
            params["codesign"]["sequence"] = sequence_name

        start_time = time.time()
        sequence = dataset.get_sequence(SPLIT, sequence_name)

        # ===== SANITY CHECK =====
        if print_debug_info:
            try:
                f0 = sequence.frame_names[0]
            except IndexError:
                print("[Sanity] No frames in this sequence.")
                f0 = None

            if f0 is not None:
                d3 = sequence.load_detections_3d()
                d2 = sequence.load_detections_2d()
                n3 = len(d3.get(f0, []))
                n2 = sum(len(v) for v in d2.get(f0, {}).values())
                print(f"[Sanity] Frame {f0}: {n3} 3D dets, {n2} 2D dets")

                if n3 and n2:
                    first3d = d3[f0][0]
                    cams = d2[f0]
                    first2d = next(iter(cams.values()))[0]
                    print("3D seg_class_id:", first3d.seg_class_id)
                    print("2D seg_class_id:", first2d.seg_class_id)

                    trans = sequence.mot.transformation
                    uv = trans.img_from_tracking(first3d.kf_coordinates[:3].reshape(1, 3))[0]
                    print("Projected 3D centre (u,v):", uv, "2D bbox:", first2d.bbox)
        # ===== END SANITY CHECK =====

        sequence.mot.set_track_manager_params(params)
        variant = variant_name_from_params(params)

        # BUG FIX: removed duplicate call to perform_tracking_for_eval.
        # Previously the sequence was tracked twice per loop — once inside
        # the try/except and once again unconditionally after it.
        try:
            run_info = sequence.perform_tracking_for_eval(params)
        except Exception as e:
            import traceback
            print(f"\n[CRITICAL ERROR] Crash in sequence {sequence_name}")
            print(f"Error Message: {e}")
            print("Full Traceback:")
            traceback.print_exc()
            sys.exit(1)

        run_info_last = run_info
        if "total_time_mot" not in run_info:
            continue

        seq_time = time.time() - start_time
        if print_debug_info:
            print(f'Sequence {sequence_name} took {seq_time:.2f} sec, {seq_time / 60.0 :.2f} min')
            print(f'Matching took {run_info["total_time_matching"]:.2f} sec, '
                  f'{100 * run_info["total_time_matching"] / max(seq_time,1e-9):.2f}%')
            print(f'Creating took {run_info["total_time_creating"]:.2f} sec, '
                  f'{100 * run_info["total_time_creating"] / max(seq_time,1e-9):.2f}%')
            print(f'Fusion   took {run_info["total_time_fusion"]:.2f} sec, '
                  f'{100 * run_info["total_time_fusion"] / max(seq_time,1e-9):.2f}%')
            print(f'Tracking took {run_info["total_time_mot"]:.2f} sec, '
                  f'{100 * run_info["total_time_mot"] / max(seq_time,1e-9):.2f}%')
            print(f'{run_info["matched_tracks_first_total"]} 1st stage and '
                  f'{run_info["matched_tracks_second_total"]} 2nd stage matches')

        total_time_all += seq_time
        total_time_fusion += run_info["total_time_fusion"]
        total_time_tracking += run_info["total_time_mot"]
        total_time_reporting += run_info["total_time_reporting"]
        total_frame_count += len(sequence.frame_names)

    if total_frame_count == 0:
        return variant, run_info_last

    dataset.save_all_mot_results(run_info_last["mot_3d_file"])

    if not print_debug_info:
        return variant, run_info_last

    print("\n")
    print(f'Fusion    {total_time_fusion: .2f} sec, {(100 * total_time_fusion / max(total_time_all,1e-9)):.2f}%')
    print(f'Tracking  {total_time_tracking: .2f} sec, {(100 * total_time_tracking / max(total_time_all,1e-9)):.2f}%')
    print(f'Reporting {total_time_reporting: .2f} sec, {(100 * total_time_reporting / max(total_time_all,1e-9)):.2f}%')
    print(f'Tracking-fusion framerate: {total_frame_count / max((total_time_fusion + total_time_tracking),1e-9):.2f} fps')
    print(f'Tracking-only framerate:  {total_frame_count / max(total_time_tracking,1e-9):.2f} fps')
    print(f'Total framerate:          {total_frame_count / max(total_time_all,1e-9):.2f} fps')
    print()

    total_instances = run_info_last['instances_both'] + run_info_last['instances_3d'] + run_info_last['instances_2d']
    if total_instances > 0:
        print(f"Total instances 3D and 2D: {run_info_last['instances_both']} "
              f"-> {100.0 * run_info_last['instances_both'] / total_instances:.2f}%")
        print(f"Total instances 3D only  : {run_info_last['instances_3d']} "
              f"-> {100.0 * run_info_last['instances_3d'] / total_instances:.2f}%")
        print(f"Total instances 2D only  : {run_info_last['instances_2d']} "
              f"-> {100.0 * run_info_last['instances_2d'] / total_instances:.2f}%")
        print()

    print(f"matched_tracks_first_total {run_info_last['matched_tracks_first_total']}")
    print(f"unmatched_tracks_first_total {run_info_last['unmatched_tracks_first_total']}")
    print(f"matched_tracks_second_total {run_info_last['matched_tracks_second_total']}")
    print(f"unmatched_tracks_second_total {run_info_last['unmatched_tracks_second_total']}")
    print(f"unmatched_dets2d_second_total {run_info_last['unmatched_dets2d_second_total']}")

    if (run_info_last['matched_tracks_first_total'] + run_info_last['unmatched_tracks_first_total']) > 0:
        first_matched_percentage = (
            run_info_last['matched_tracks_first_total'] /
            (run_info_last['matched_tracks_first_total'] + run_info_last['unmatched_tracks_first_total'])
        )
        print(f"percentage of all tracks matched in 1st stage {100.0 * first_matched_percentage:.2f}%")
    else:
        print("No tracks were processed in the 1st stage.")

    if run_info_last['unmatched_tracks_first_total'] > 0:
        second_matched_percentage = (
            run_info_last['matched_tracks_second_total'] / run_info_last['unmatched_tracks_first_total']
        )
        print(f"percentage of leftover tracks matched in 2nd stage {100.0 * second_matched_percentage:.2f}%")
    else:
        print("No leftover tracks for 2nd stage matching.")

    denom = (run_info_last['unmatched_dets2d_second_total'] + run_info_last['matched_tracks_second_total'])
    if denom > 0:
        second_matched_dets2d_second_percentage = (
            run_info_last['matched_tracks_second_total'] / denom
        )
        print(f"percentage dets 2D matched in 2nd stage {100.0 * second_matched_dets2d_second_percentage:.2f}%")
    else:
        print("No 2D detections considered in 2nd stage.")

    denom_final = (run_info_last['matched_tracks_first_total'] + run_info_last['unmatched_tracks_first_total'])
    if denom_final > 0:
        final_unmatched_percentage = (
            run_info_last['unmatched_tracks_second_total'] / denom_final
        )
        print(f"percentage tracks unmatched after both stages {100.0 * final_unmatched_percentage:.2f}%")

    print(f"\n3D MOT saved in {run_info_last['mot_3d_file']}", end="\n\n")

    if params.get("codesign") is not None:
        tot1 = run_info_last['matched_tracks_first_total']
        un1  = run_info_last['unmatched_tracks_first_total']
        tot2 = run_info_last['matched_tracks_second_total']
        un2  = run_info_last['unmatched_tracks_second_total']
        un2d = run_info_last['unmatched_dets2d_second_total']

        def safe(n, d): return float(n)/d if d > 0 else 0.0
        summary = {
            "chi2_gate": float(params.get("chi2_gate", -1)),
            "lam_car": float(params.get("maha_lambda_per_class", {}).get(0, -1)),
            "lam_ped": float(params.get("maha_lambda_per_class", {}).get(1, -1)),
            "matched_stage1": tot1,
            "unmatched_tracks_after_stage1": un1,
            "matched_stage2": tot2,
            "unmatched_tracks_after_stage2": un2,
            "unmatched_2d_dets_stage2": un2d,
            "track_maintain_ratio": safe(tot1 + tot2, (tot1 + tot2) + un2),
            "match_ratio_over_dets2d": safe(tot2, tot2 + un2d)
        }
        out_json = Path(params["codesign"]["csv_path"]).with_suffix(".json")
        with open(out_json, "w") as f:
            json.dump(summary, f, indent=2)
        print("[CODESIGN SUMMARY]", json.dumps(summary, indent=2))

    return variant, run_info_last


def perform_tracking_with_params(dataset, params,
                                 target_sequences: Iterable[str] = [],
                                 sequences_to_exclude: Iterable[str] = []):
    start_time = time.time()
    variant, run_info = perform_tracking_full(dataset, params,
                                              target_sequences=target_sequences,
                                              sequences_to_exclude=sequences_to_exclude)
    print(f'Variant {variant} took {(time.time() - start_time) / 60.0:.2f} mins')
    return run_info


def run_on_kitti():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method_2d", type=str, default="tracking_best",
                        help="2D detection method")
    parser.add_argument("--method_3d", type=str, default="pointgnn_t3",
                        help="3D detection method")
    parser.add_argument("--work_dir",  type=str, default=None,
                        help="Parent folder with detections_2d/ and detections_3d/")
    parser.add_argument("--chi2",      type=float, default=None,
                        help="Chi-square gate threshold (e.g., 7.815)")
    parser.add_argument("--log_dir",   type=str, default=None,
                        help="Where to save run logs. Default: <work_dir>/logs/chi2_<val>/")
    parser.add_argument("--tag",       type=str, default="kitti_val",
                        help="Short label for this run (used in filenames).")
    parser.add_argument("--lam_car",   type=float, default=None,
                        help="Mahalanobis blend weight for cars (0=pure BEV IoU, 1=pure Maha). "
                             "Overrides the value in params.py. Use for lambda sensitivity sweep.")
    parser.add_argument("--lam_ped",   type=float, default=None,
                        help="Mahalanobis blend weight for pedestrians (0=pure BEV IoU, 1=pure Maha). "
                             "Overrides the value in params.py. Use for lambda sensitivity sweep.")
    # ---- NEW: per-sequence selection for AMGS per-sequence BO ----
    parser.add_argument("--sequences", type=str, default=None,
                        help="Comma-separated sequence IDs to run, e.g. '0016,0017'. "
                             "Default: all TRACK_VAL_SEQ sequences.")
    parser.add_argument("--innovation_log", type=str, default=None,
                        help="Optional CSV path for legacy projected-covariance residual diagnostics. "
                             "Disabled by default and does not alter association decisions.")
    parser.add_argument("--first_stage_decision_log", type=str, default=None,
                        help="Optional CSV containing every first-stage candidate pair and its final "
                             "assignment decision. Disabled by default and diagnostics-only.")
    parser.add_argument("--coverage_shadow_log", type=str, default=None,
                        help="Optional CSV for the causal detection-coverage gate monitor. "
                             "The proposed gate is logged but never used for association.")
    parser.add_argument("--coverage_active_log", type=str, default=None,
                        help="Experimental CSV path that explicitly enables the causal coverage gate. "
                             "Fixed and shadow modes remain unchanged.")
    parser.add_argument("--coverage_car_active_log", type=str, default=None,
                        help="Experimental Candidate B CSV path. Learn and apply the causal gate only "
                             "for cars (class 0); pedestrians retain the configured fixed gate.")
    args = parser.parse_args()
    coverage_options = [
        args.coverage_shadow_log,
        args.coverage_active_log,
        args.coverage_car_active_log,
    ]
    if sum(value is not None for value in coverage_options) > 1:
        parser.error("choose only one coverage mode")

    print(f"dets_3d_source received: {args.method_3d}")
    print(f"dets_2d_source received: {args.method_2d}")

    # Retrieve active params (respects EAGER_PROFILE env var)
    active_params = get_active_params()

    if args.innovation_log is not None:
        active_params["innovation_log"] = {
            "enabled": True,
            "csv_path": args.innovation_log,
            "sequence": "",
        }

    if args.first_stage_decision_log is not None:
        active_params["first_stage_decision_log"] = {
            "enabled": True,
            "csv_path": args.first_stage_decision_log,
            "sequence": "",
            "frame": "",
        }

    coverage_log = (
        args.coverage_car_active_log
        or args.coverage_active_log
        or args.coverage_shadow_log
    )
    if coverage_log is not None:
        baseline_gate = float(args.chi2 if args.chi2 is not None else active_params.get("chi2_gate", 7.815))
        if args.coverage_car_active_log is not None:
            coverage_mode = "car_active"
        elif args.coverage_active_log is not None:
            coverage_mode = "active"
        else:
            coverage_mode = "shadow"
        active_params["coverage_shadow"] = {
            "enabled": True,
            "mode": coverage_mode,
            "csv_path": coverage_log,
            "sequence": "",
            "frame": "",
            "quantile": 0.95,
            "window_frames": 200,
            "warmup_frames": 50,
            "min_samples": 200,
            "update_interval": 10,
            "eta": 0.05,
            "lower_gate": baseline_gate / 4.0,
            "upper_gate": baseline_gate * 2.0,
        }

    # Apply method labels
    active_params["det_source"] = args.method_3d
    active_params["seg_source"] = args.method_2d

    # Apply work_dir override
    if args.work_dir is not None:
        from configs import local_variables
        local_variables.KITTI_WORK_DIR = args.work_dir

    from configs import local_variables

    # Build log directory name that encodes chi2, lambda, and sequences
    chi_str     = (str(args.chi2) if args.chi2 is not None else "default").replace('.', '_')
    lam_car_str = (str(args.lam_car) if args.lam_car is not None else "default").replace('.', '_')
    lam_ped_str = (str(args.lam_ped) if args.lam_ped is not None else "default").replace('.', '_')
    seq_str     = (args.sequences.replace(',', '_') if args.sequences is not None else "all")
    run_label   = f"chi2_{chi_str}__lcar_{lam_car_str}__lped_{lam_ped_str}__seq_{seq_str}"

    base_log_dir = Path(args.log_dir or Path(local_variables.KITTI_WORK_DIR) / "logs" / run_label)
    base_log_dir.mkdir(parents=True, exist_ok=True)

    # Mirror stdout to log file
    txt_log = base_log_dir / f"stdout_{args.tag}.txt"
    class Tee:
        def __init__(self, *files): self.files = files
        def write(self, s):
            for f in self.files:
                f.write(s)
                f.flush()
        def flush(self):
            for f in self.files:
                f.flush()
    _log_fp = open(txt_log, "w")
    # TEMP: disabled Tee for debugging
    # sys.stdout = Tee(sys.stdout, _log_fp)
    # sys.stderr = sys.stdout

    # Apply chi2 override
    if args.chi2 is not None:
        for k in ["chi2", "chi2_gate", "chi2_thresh", "chi2_threshold"]:
            if k in active_params:
                active_params[k] = args.chi2
        active_params["chi2_gate"] = float(args.chi2)

    # Apply lambda overrides
    if args.lam_car is not None:
        active_params["maha_lambda_per_class"][0] = float(args.lam_car)
        print(f"[Lambda override] lam_car set to {args.lam_car}")
    if args.lam_ped is not None:
        active_params["maha_lambda_per_class"][1] = float(args.lam_ped)
        print(f"[Lambda override] lam_ped set to {args.lam_ped}")

    # Print active params so every run's log is self-documenting
    lam_pc = active_params.get("maha_lambda_per_class", {})
    print(f"[Active params] chi2_gate={active_params.get('chi2_gate')}  "
          f"lam_car={lam_pc.get(0,'N/A')}  lam_ped={lam_pc.get(1,'N/A')}")

    # Seed co-design logging
    active_params["codesign"] = {
        "sequence": "",
        "csv_path": str(base_log_dir / f"codesign_{args.tag}.csv")
    }

    mot_dataset = mot_kitti.MOTDatasetKITTI(
        work_dir=local_variables.KITTI_WORK_DIR,
        det_source=args.method_3d,
        seg_source=args.method_2d
    )

    # ---- NEW: honour --sequences flag if provided ----
    if args.sequences is not None:
        target_sequences = [s.strip() for s in args.sequences.split(",")]
        print(f"[Sequence override] Running on: {target_sequences}")
    else:
        target_sequences: List[str] = TRACK_VAL_SEQ

    sequences_to_exclude: List[str] = []

    try:
        perform_tracking_with_params(mot_dataset, active_params, target_sequences, sequences_to_exclude)
    finally:
        try:
            _log_fp.close()
        except Exception:
            pass


if __name__ == "__main__":
    run_on_kitti()
