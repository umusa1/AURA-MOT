"""
eval_single_seq.py
==================
Evaluates a single KITTI sequence directly using the AB3DMOT
trackingEvaluation class, bypassing the full seqmap.

Usage (run from AB3DMOT dir):
    python eval_single_seq.py <result_sha> <sequence_id>

Example:
    python eval_single_seq.py amgs_seq0016_chi2_4.4693 0016

Returns JSON to stdout:
    {"mota_car": 88.03, "mota_ped": 79.87, "ids_car": 10, "ids_ped": 48}
"""

import sys
import os
import json
import math
import copy
import numpy as np
from collections import defaultdict

# AB3DMOT root and scripts/KITTI both needed for local mailpy/munkres
_ab3d_root = os.path.dirname(os.path.abspath(__file__))
_kitti_dir = os.path.join(_ab3d_root, "scripts", "KITTI")
sys.path.insert(0, _ab3d_root)
sys.path.insert(0, _kitti_dir)   # local mailpy.py and munkres.py live here

from scripts.KITTI.evaluate import trackingEvaluation
import mailpy

def eval_one_seq(result_sha, seq_id, gt_path="./scripts/KITTI",
                 eval_3diou=True, num_hypo=1, thres=0.25):
    """
    Evaluate a single sequence by temporarily patching the evaluator's
    sequence list to contain only seq_id.
    """
    results = {}

    for cls in ("car", "pedestrian"):
        e = trackingEvaluation(
            t_sha=result_sha,
            mail=mailpy.Mail(""),
            cls=cls,
            eval_3diou=eval_3diou,
            eval_2diou=not eval_3diou,
            num_hypo=num_hypo,
            thres=thres,
            gt_path=gt_path,
        )

        # ── Patch: restrict to only this sequence ──────────────────────
        if seq_id not in e.sequence_name:
            print(f"[eval_single_seq] seq {seq_id} not in seqmap", file=sys.stderr)
            return None

        idx = e.sequence_name.index(seq_id)
        e.sequence_name = [seq_id]
        e.n_frames      = [e.n_frames[idx]]
        e.n_sequences   = 1
        e.gt_trajectories  = [[]]
        e.ign_trajectories = [[]]
        # ───────────────────────────────────────────────────────────────

        if not e.loadTracker():
            # No tracker data for this class in this sequence — skip gracefully
            # e.g. seq 0017 is pedestrian-only, so Car class returns False
            if cls == "car":
                results["mota_car"] = None
                results["ids_car"]  = 0
            else:
                results["mota_ped"] = None
                results["ids_ped"]  = 0
            continue

        if not e.loadGroundtruth():
            print(f"[eval_single_seq] Could not load GT for seq {seq_id}", file=sys.stderr)
            return None

        # Fixed-threshold MOTA (standard KITTI 3D MOT protocol, thres=0.25)
        e.compute3rdPartyMetrics(0.25)

        mota = round(e.MOTA * 100.0, 2)
        ids  = int(e.id_switches)

        if cls == "car":
            results["mota_car"] = mota
            results["ids_car"]  = ids
        else:
            results["mota_ped"] = mota
            results["ids_ped"]  = ids

    return results


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python eval_single_seq.py <result_sha> <seq_id>")
        sys.exit(1)

    result_sha = sys.argv[1]
    seq_id     = sys.argv[2]

    out = eval_one_seq(result_sha, seq_id)
    if out is None:
        print(json.dumps({"error": "evaluation failed"}))
        sys.exit(1)

    print(json.dumps(out))