
import os as _os
_SCRIPT_DIR = _os.path.dirname(_os.path.abspath(__file__))
_RELEASE_ROOT = _os.path.abspath(_os.path.join(_SCRIPT_DIR, "..", ".."))
_TRACKER_ROOT = _os.path.join(_RELEASE_ROOT, "code", "portable", "AURA-MOT")
_OUTPUT_ROOT = _os.path.join(_RELEASE_ROOT, "outputs")
#!/usr/bin/env python3
"""Run one isolated KITTI camera-detection dropout condition.

The original 2D detector files are read through MOTSequenceKITTI's active
loader and filtered in memory. No detection files or repository sources are
modified. The existing TPE experiment runner is invoked in fixed mode, so the
caller supplies either the manuscript's global fixed gate or a previously
selected target-specific AMGS gate.
"""

import argparse
import hashlib
import json
import runpy
import sys
from pathlib import Path


def digest_detection(seed, sequence, frame, camera, index, detection):
    """Stable per-detection uniform value, shared by nested dropout levels."""
    class_id = getattr(detection, "seg_class_id", "")
    key = "\x1f".join((str(seed), str(sequence), str(frame), str(camera),
                       str(index), str(class_id))).encode("utf-8")
    value = int.from_bytes(hashlib.sha256(key).digest()[:8], "big")
    return value / float(1 << 64)


def hash_detection_files(directory):
    digest = hashlib.sha256()
    files = sorted(directory.glob("*.txt"))
    if not files:
        raise RuntimeError("No source 2D detection files found in {}".format(directory))
    for path in files:
        digest.update(path.name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return len(files), digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tracker-root", required=True)
    parser.add_argument("--runner", required=True,
                        help="Tracking entry point that runs one fixed-gate target pass")
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--sequence", required=True)
    parser.add_argument("--gate", required=True, type=float)
    parser.add_argument("--drop-fraction", required=True, type=float)
    parser.add_argument("--mask-seed", required=True, type=int)
    parser.add_argument("--method-label", required=True,
                        choices=("fixed_global", "amgs_target_gate"))
    args = parser.parse_args()

    if not (0.0 <= args.drop_fraction <= 1.0):
        parser.error("drop-fraction must be between 0 and 1")
    if not args.sequence.isdigit():
        parser.error("sequence must be a numeric KITTI sequence ID")

    root = Path(args.tracker_root).resolve()
    runner_path = Path(args.runner).resolve()
    output = Path(args.output).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError("AURA-MOT root not found: {}".format(root))
    if not runner_path.is_file():
        raise FileNotFoundError("Existing runner not found: {}".format(runner_path))
    if output.exists():
        raise FileExistsError("Refusing to reuse output directory: {}".format(output))

    sys.path.insert(0, str(root))
    sys.path.insert(0, str(runner_path.parent))
    import dataset_classes.kitti.mot_kitti as kitti

    original_loader = kitti.MOTSequenceKITTI.load_detections_2d
    audit = []

    def load_with_camera_dropout(sequence):
        detections_by_frame = original_loader(sequence)
        source_dir = (Path(sequence.work_split_input_dir) / "detections_2d"
                      / str(sequence.name))
        source_file_count, source_sha256 = hash_detection_files(source_dir)

        before = 0
        after = 0
        frames_before = 0
        frames_after = 0
        masked = {}
        for frame, cameras in detections_by_frame.items():
            masked[frame] = {}
            frame_kept = 0
            frame_total = 0
            for camera, rows in cameras.items():
                kept = []
                for index, detection in enumerate(rows):
                    frame_total += 1
                    if digest_detection(args.mask_seed, sequence.name, frame,
                                        camera, index, detection) >= args.drop_fraction:
                        kept.append(detection)
                masked[frame][camera] = kept
                frame_kept += len(kept)
            before += frame_total
            after += frame_kept
            frames_before += int(frame_total > 0)
            frames_after += int(frame_kept > 0)

        record = {
            "sequence": str(sequence.name),
            "camera_source_directory": str(source_dir),
            "source_detection_files": source_file_count,
            "source_detection_sha256": source_sha256,
            "frames_with_camera_detections_before": frames_before,
            "frames_with_camera_detections_after": frames_after,
            "camera_detections_before": before,
            "camera_detections_after": after,
            "camera_detections_dropped": before - after,
        }
        audit.append(record)
        print("[CAMERA DROPOUT] {}".format(json.dumps(record, sort_keys=True)),
              flush=True)
        return masked

    # This is the method used by the active KITTI sequence loader. The legacy
    # inputs/loading.py YOLO route is intentionally not patched or called.
    kitti.MOTSequenceKITTI.load_detections_2d = load_with_camera_dropout

    sys.argv = [
        str(runner_path),
        "--tracker-root", str(root),
        "--work-dir", str(Path(args.work_dir).resolve()),
        "--output", str(output),
        "--mode", "fixed",
        "--sequences", args.sequence,
        "--nominal", str(args.gate),
    ]
    runpy.run_path(str(runner_path), run_name="__main__")

    manifest = {
        "experiment": "KITTI camera-detection dropout",
        "method_label": args.method_label,
        "sequence": args.sequence,
        "gate_applied": args.gate,
        "drop_fraction": args.drop_fraction,
        "mask_seed": args.mask_seed,
        "mask_rule": "drop when SHA256-derived u(seed,sequence,frame,camera,index,class) < drop_fraction",
        "nested_mask_design": "same per-detection u is reused across dropout fractions and methods",
        "source_runner": str(runner_path),
        "source_runner_sha256": hashlib.sha256(runner_path.read_bytes()).hexdigest(),
        "aura_mot_root": str(root),
        "work_dir": str(Path(args.work_dir).resolve()),
        "detection_audit": audit,
    }
    (output / "camera_dropout_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print("[CAMERA DROPOUT COMPLETE] {}".format(output), flush=True)


if __name__ == "__main__":
    main()
