"""
adaptive_tuning.py  —  Adaptive Mahalanobis Gate Selection (AMGS) for AURA-MOT
===============================================================================
Two modes:

  MODE 1 — Aggregate (--mode aggregate):
    Finds τ*_{χ²} that maximises joint Car+Ped MOTA over ALL val sequences.
    Uses warm-start from existing sweep data.
    Result: one optimal threshold for deployment.

  MODE 2 — Per-sequence (--mode per_seq):
    Finds τ*_{χ²} independently for each val sequence.
    Demonstrates that different scene conditions require different thresholds.
    Result: table of per-sequence optima — key evidence for "Adaptive" claim.

Usage:
    # Dry run (verify BO logic, no tracker):
    python adaptive_tuning.py --dry_run

    # Aggregate mode (30 BO trials over all sequences):
    python adaptive_tuning.py --mode aggregate --n_trials 30 --alpha 0.05

    # Per-sequence mode (15 trials per sequence × 5 sequences):
    python adaptive_tuning.py --mode per_seq --n_trials 15 --alpha 0.05

    # Resume interrupted run:
    python adaptive_tuning.py --mode aggregate --n_trials 30 --resume

Outputs (in amgs_results/):
    aggregate/
        study.db, best_threshold.txt, trial_history.csv, convergence.png
    per_seq/
        seq_0016/study.db, best_threshold.txt, trial_history.csv
        seq_0017/...
        ...
        per_seq_summary.csv    ← key table for paper
        per_seq_comparison.png ← figure for paper
"""

import os
import sys
import csv
import shutil
import argparse
import subprocess
import logging
from pathlib import Path
from datetime import datetime

import numpy as np
import optuna
from optuna.samplers import TPESampler
import optuna.distributions as dist_mod

from configs.params import get_active_params, variant_name_from_params
from dataset_classes.kitti import mot_kitti
from configs.local_variables import KITTI_WORK_DIR, SPLIT

# ── Logging ──────────────────────────────────────────────────────────────────
optuna.logging.set_verbosity(optuna.logging.WARNING)
_handler = logging.StreamHandler(sys.stdout)
_handler.setLevel(logging.INFO)
_handler.setFormatter(logging.Formatter(
    "%(asctime)s  %(levelname)s  %(message)s", datefmt="%H:%M:%S"
))
log = logging.getLogger("AMGS")
log.setLevel(logging.INFO)
log.addHandler(_handler)

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────
CFG = {
    "eagermot_root": "/home/umusa/JMODT/EagerMOT",
    "work_dir": (
        "/home/umusa/JMODT/EagerMOT/workspace/training/"
        "centerpoint_yolo12_yolo12_val"
    ),
    "evaluator_dir": "/home/umusa/JMODT/EagerMOT/AB3DMOT",
    "output_dir":    "/home/umusa/JMODT/EagerMOT/amgs_results_nuscenes_blockA",
    "python_bin":    "/home/umusa/anaconda3/envs/eagermot_envs/bin/python",

    # Validation sequences — order easy→hard for effective pruning
    "val_sequences": ["scene-0092","scene-0093","scene-0094",
                      "scene-0095","scene-0096"],

    # Single-sequence evaluator script (must be in AB3DMOT dir)
    "single_seq_eval": "/home/umusa/JMODT/EagerMOT/AB3DMOT/eval_single_seq.py",

    # FPS reward weight and reference (total framerate at fixed baseline tau=7.815)
    "beta":    0.05,
    "fps_ref": 25.0,
    "gt_counts": {"scene-0092": 568, "scene-0093": 1131,
                  "scene-0094": 537, "scene-0095": 932,
                  "scene-0096": 743},   # real-time threshold (25 FPS standard for autonomous driving)
}

# ─────────────────────────────────────────────────────────────────────────────
# SEARCH SPACE  (25th–99th percentile of χ²(3))
# ─────────────────────────────────────────────────────────────────────────────
CHI2_LOW  = 0.352
CHI2_HIGH = 11.345
CHI2_DIST = dist_mod.FloatDistribution(CHI2_LOW, CHI2_HIGH)

# ─────────────────────────────────────────────────────────────────────────────
# WARM-START DATA — existing KITTI sweep
# (tau_chi2, mota_car%, mota_ped%, ids_car, ids_ped)
# ─────────────────────────────────────────────────────────────────────────────
WARMSTART_KITTI = [
    (0.352,  86.83, 79.50, 72, 37),
    (0.584,  87.49, 79.67, 35, 26),
    (1.213,  87.86, 79.54, 18, 26),
    (2.366,  87.94, 79.35, 11, 29),
    (4.108,  87.97, 79.35,  6, 40),
    (6.251,  87.94, 79.32,  4, 37),
    (7.815,  88.03, 79.87, 10, 48),
    (11.345, 88.03, 79.32, 15, 52),
]

# ─────────────────────────────────────────────────────────────────────────────
# OBJECTIVE  f = 0.5*MOTA_car + 0.5*MOTA_ped − α*(IDS_car+IDS_ped)/|GT|*100
# MOTA in [0,100]; IDS term scaled to same range
# ─────────────────────────────────────────────────────────────────────────────
def compute_f(mota_car, mota_ped, ids_car, ids_ped, alpha,
              fps=None, beta=0.0, fps_ref=76.02, gt_count=10000):
    """Objective function (soft FPS reward version):
      f = 0.5*MOTA_car + 0.5*MOTA_ped
          - alpha * IDS/|GT| * 100      (IDS penalty)
          + beta  * FPS/FPS_ref         (FPS soft reward)

    mota_car or mota_ped may be None if no GT for that class in the sequence.
    fps=None disables the FPS term (backward compatible).
    """
    valid = [(m, ids) for m, ids in
             [(mota_car, ids_car), (mota_ped, ids_ped)] if m is not None]
    if not valid:
        return -float("inf")
    mota_term = sum(m for m, _ in valid) / len(valid)
    ids_total = ids_car + ids_ped
    ids_term  = alpha * ids_total / gt_count * 100.0
    fps_term  = beta * (fps / fps_ref) if (fps is not None and fps_ref > 0) else 0.0
    return mota_term - ids_term + fps_term


# ─────────────────────────────────────────────────────────────────────────────
# WARM-START
# ─────────────────────────────────────────────────────────────────────────────
def warmstart_study(study, data, alpha):
    log.info(f"Warm-starting TPE with {len(data)} existing observations:")
    for tau, mc, mp, ic, ip in data:
        f = compute_f(mc, mp, ic, ip, alpha)
        frozen = optuna.trial.create_trial(
            params={"tau_chi2": tau},
            distributions={"tau_chi2": CHI2_DIST},
            value=f,
        )
        study.add_trial(frozen)
        log.info(f"  τ={tau:6.3f}  MOTA_car={mc:.2f}  MOTA_ped={mp:.2f}"
                 f"  IDS={ic+ip:3d}  f={f:.4f}")


# ─────────────────────────────────────────────────────────────────────────────
# SHELL COMMAND RUNNER
# ─────────────────────────────────────────────────────────────────────────────
def run_cmd(cmd, timeout=900, cwd=None):
    import shlex
    r = subprocess.run(
        shlex.split(cmd),
        capture_output=True,
        text=True,
        timeout=timeout,
        cwd=cwd or None,
    )
    return r.returncode, r.stdout, r.stderr


# ─────────────────────────────────────────────────────────────────────────────
# FPS PARSER
# ─────────────────────────────────────────────────────────────────────────────
def parse_fps_from_output(stdout, stderr=""):
    """Extract total framerate from tracker output (stdout + stderr).
    Looks for: 'Total framerate:          76.02 fps'
    The tracker prints timing lines to stderr, so we search both.
    Returns float or None if not found.
    """
    import re
    combined = stdout + "\n" + stderr
    for line in combined.splitlines():
        m = re.search(r"Total framerate:\s+([\d.]+)\s+fps", line, re.IGNORECASE)
        if m:
            return float(m.group(1))
    return None


# ─────────────────────────────────────────────────────────────────────────────
# CLEAR CACHED RESULTS (forces fresh tracker run so FPS gets printed)
# ─────────────────────────────────────────────────────────────────────────────
_CACHE_DATASET = None

def _get_cache_dataset():
    """Lazily create one MOTDatasetKITTI instance, reused across calls.
    Must use the SAME work_dir the tracker subprocess uses (CFG["work_dir"],
    not the shorter KITTI_WORK_DIR constant) — the tracker appends
    "{split}/{det_source}_{seg_source}" onto work_dir to build its real
    results path, so a mismatched base silently points at a folder that
    never matches what run_tracking_debug.py actually reads/writes."""
    global _CACHE_DATASET
    if _CACHE_DATASET is None:
        _CACHE_DATASET = mot_kitti.MOTDatasetKITTI(
            work_dir=CFG["work_dir"],
            det_source="centerpoint_yolo12",
            seg_source="yolo12_val",
        )
    return _CACHE_DATASET


def clear_cached_results_for_chi2(tau):
    """
    Delete cached tracking-result files for this chi2 value so the tracker
    performs a fresh full run instead of skipping sequences whose results
    already exist from a previous trial at the same (or warm-start-seeded)
    tau. A skipped sequence never reaches the 'Total framerate' summary
    block, which is why FPS silently disappears on repeated tau values.
    """
    params = get_active_params()
    # Round to match the precision actually sent to the tracker via
    # --chi2 {tau:.4f} in make_tracker_cmd(). Without this, Optuna's raw
    # full-precision float (e.g. 4.469319526489056) produces a different
    # folder name than the tracker's rounded value (chi2_4.4693), so the
    # delete silently targets a folder that never existed.
    params["chi2_gate"] = round(float(tau), 4)
    dataset = _get_cache_dataset()
    seq = dataset.get_sequence(SPLIT, "0000")
    cleared = []
    for suffix in ["3d", "2d_projected_3d"]:
        folder = seq.get_results_folder_name(params, "cleaning_0", suffix)
        if os.path.isdir(folder):
            shutil.rmtree(folder)
            cleared.append(folder)
    if cleared:
        log.info(f"  Cleared {len(cleared)} cached result folder(s) for chi2={tau:.4f}")


# ─────────────────────────────────────────────────────────────────────────────
# TRACKER COMMAND
# ─────────────────────────────────────────────────────────────────────────────
def make_tracker_cmd(tau, cfg, sequences=None):
    """
    Build tracker command. If sequences is a list, pass --sequences flag.
    Otherwise runs all TRACK_VAL_SEQ sequences.
    """
    cmd = (
        f"{cfg['python_bin']} run_tracking_debug.py "
        f"--method_2d yolo12_val "
        f"--method_3d centerpoint_yolo12 "
        f"--work_dir {cfg['work_dir']} "
        f"--chi2 {tau:.4f}"
    )
    if sequences is not None:
        cmd += f" --sequences {','.join(sequences)}"
    return cmd


# ─────────────────────────────────────────────────────────────────────────────
# RESULT FOLDER FINDER
# ─────────────────────────────────────────────────────────────────────────────
def find_result_path(work_dir, tau=None):
    """
    Find the _3d result folder for a given tau value.

    Computes the EXACT folder name the tracker would have created, using
    the same authoritative path-construction logic as
    clear_cached_results_for_chi2() (get_active_params() +
    variant_name_from_params()), rather than guessing via substring
    matching. Substring matching is unsafe: e.g. "chi2_10.33" is a
    substring of an unrelated stale folder "chi2_10.3304", causing the
    wrong (stale) folder to be silently picked up.
    Falls back to most-recently-modified only if tau is None.
    """
    base          = Path(work_dir)
    work_dir_name = base.name
    subdir        = base / "training" / work_dir_name
    search_root   = subdir if subdir.exists() else base

    if tau is not None:
        params = get_active_params()
        params["chi2_gate"] = round(float(tau), 4)
        variant = variant_name_from_params(params)
        exact_path = search_root / f"tracking_{variant}_cleaning_0_3d"
        if exact_path.is_dir():
            return exact_path
        return None

    candidates = [
        p for p in search_root.iterdir()
        if p.is_dir()
        and p.name.endswith("_3d")
        and "projected" not in p.name
    ]
    if not candidates:
        return None
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0]


# ─────────────────────────────────────────────────────────────────────────────
# EVALUATOR
# ─────────────────────────────────────────────────────────────────────────────
def make_eval_cmd(run_name, cfg):
    return (
        f"{cfg['python_bin']} scripts/KITTI/evaluate.py "
        f"{run_name} 1 3D 0.25"
    )


def copy_results_to_ab3dmot(result_path, run_name, cfg):
    """Copy tracker .txt files into AB3DMOT results directory."""
    ab3d_dst = Path(cfg["evaluator_dir"]) / "results" / "KITTI" / run_name / "data_0"
    ab3d_dst.mkdir(parents=True, exist_ok=True)

    txt_files = list(result_path.glob("*.txt"))
    if not txt_files:
        return False, 0
    for txt in txt_files:
        shutil.copy2(txt, ab3d_dst / txt.name)
    return True, len(txt_files)


# ─────────────────────────────────────────────────────────────────────────────
# SUMMARY FILE PARSER
# ─────────────────────────────────────────────────────────────────────────────
def make_single_seq_eval_cmd(result_sha, seq_id, cfg):
    """
    Call the single-sequence evaluator wrapper.
    Returns JSON: {"mota_car": X, "mota_ped": Y, "ids_car": Z, "ids_ped": W}
    """
    return (
        f"{cfg['python_bin']} {cfg['single_seq_eval']} "
        f"{result_sha} {seq_id}"
    )


def parse_single_seq_eval(stdout):
    """Parse JSON output from eval_single_seq.py.
    Handles -Infinity MOTA when a class has no GT in the sequence.
    e.g. seq 0020 has no pedestrians -> mota_ped=-Infinity is valid."""
    import json
    try:
        # json.loads cannot handle -Infinity — sanitise first
        cleaned = stdout.strip()
        cleaned = cleaned.replace("-Infinity", '"-inf"').replace("Infinity", '"-inf"')
        d = json.loads(cleaned)
        if "error" in d:
            return None
        def safe_mota(val):
            try:
                v = float(val)
                return round(v, 2) if v > -900 else None  # None = no GT
            except:
                return None
        return {
            "mota_car": safe_mota(d.get("mota_car", -999)),
            "mota_ped": safe_mota(d.get("mota_ped", -999)),
            "ids_car":  int(d.get("ids_car", 0)),
            "ids_ped":  int(d.get("ids_ped", 0)),
        }
    except Exception as e:
        return None


def parse_summary_file(fpath):
    """
    Parse MOTA (decimal→%) and IDS from AB3DMOT summary_*_average_eval3D.txt.
    Reads the "best results with single threshold" block.
    """
    in_best = False
    mota    = None
    ids     = None

    with open(fpath) as f:
        for line in f:
            ll = line.lower().strip()
            if "best results with single threshold" in ll:
                in_best = True
                continue
            if not in_best:
                continue
            if ll.startswith("===") and "best" not in ll:
                break
            if "multiple object tracking accuracy (mota)" in ll:
                mota = float(line.split()[-1]) * 100.0
            if ll.startswith("id-switches"):
                ids = int(float(line.split()[-1]))

    if mota is None or ids is None:
        raise ValueError(f"Could not parse MOTA/IDS from {fpath}")
    return mota, ids


def parse_eval_output(run_name, cfg):
    """Read AB3DMOT summary files. Returns dict or None."""
    results_dir = Path(cfg["evaluator_dir"]) / "results" / "KITTI" / run_name
    car_f = results_dir / "summary_car_average_eval3D.txt"
    ped_f = results_dir / "summary_pedestrian_average_eval3D.txt"

    for p in [car_f, ped_f]:
        if not p.exists():
            log.warning(f"  Summary file not found: {p}")
            return None
    try:
        mota_car, ids_car = parse_summary_file(car_f)
        mota_ped, ids_ped = parse_summary_file(ped_f)
    except Exception as e:
        log.warning(f"  Summary parse error: {e}")
        return None

    return {
        "mota_car": round(mota_car, 2),
        "mota_ped": round(mota_ped, 2),
        "ids_car":  ids_car,
        "ids_ped":  ids_ped,
    }


# ─────────────────────────────────────────────────────────────────────────────
# SINGLE TRIAL RUNNER
# ─────────────────────────────────────────────────────────────────────────────
def run_trial(tau, alpha, cfg, sequences=None, eval_seq=None, run_tag="amgs"):
    """
    Run tracker + evaluator for one τ value.
    sequences: list passed to --sequences flag (None=all TRACK_VAL_SEQ)
    eval_seq:  if set, use single-seq evaluator for this sequence ID only.
               sequences should still be None so ALL seqs are tracked and
               all txt files are written to the result folder.
    Returns (f, pruned, metrics_dict).
    """
    seq_label = "_".join(sequences) if sequences else "all"
    log.info(f"  τ_χ²={tau:.4f}  seqs={seq_label}")

    # Clear any cached results for this chi2 value so the tracker does a
    # genuinely fresh run (needed to get the FPS summary line printed)
    clear_cached_results_for_chi2(tau)

    # 1. Run tracker
    cmd = make_tracker_cmd(tau, cfg, sequences)
    rc, out, err = run_cmd(cmd, cwd=cfg["eagermot_root"])
    if rc != 0:
        log.warning(f"  Tracker failed:\n{(out+err)[:400]}")
        return -float("inf"), True, {}

    # Parse FPS from tracker output (stdout + stderr)
    fps = parse_fps_from_output(out, err)
    if fps is not None:
        log.info(f"  FPS={fps:.2f}")
    else:
        log.warning("  FPS not found in tracker output — FPS term disabled for this trial")

    # 2. Find result folder — match by tau value to avoid stale folders
    result_path = find_result_path(cfg["work_dir"], tau=tau)
    if result_path is None:
        log.warning(f"  No _3d result folder found")
        return -float("inf"), True, {}

    log.info(f"  Result: {result_path.name}")

    # 3. Copy to AB3DMOT
    run_name = f"{run_tag}_chi2_{tau:.4f}"
    ok, n = copy_results_to_ab3dmot(result_path, run_name, cfg)
    if not ok:
        log.warning(f"  No .txt files in {result_path}")
        return -float("inf"), True, {}
    log.info(f"  Copied {n} files → {run_name}")

    # 4. Evaluate
    # Per-sequence: use single-seq evaluator wrapper (eval_seq is set)
    # Aggregate: use full AB3DMOT evaluator (eval_seq is None)
    if eval_seq is not None:
        rc, out, err = run_cmd(
            make_single_seq_eval_cmd(run_name, eval_seq, cfg),
            cwd=cfg["evaluator_dir"]
        )
        if rc != 0:
            log.warning(f"  Single-seq eval failed:\n{(out+err)[:400]}")
            return -float("inf"), True, {}
        m = parse_single_seq_eval(out)
        if m is None:
            log.warning(f"  Single-seq parse failed. stdout:\n{out[:400]}")
            return -float("inf"), True, {}
    else:
        rc, out, err = run_cmd(
            make_eval_cmd(run_name, cfg),
            cwd=cfg["evaluator_dir"]
        )
        if rc != 0:
            log.warning(f"  Evaluator failed:\n{(out+err)[:400]}")
            return -float("inf"), True, {}

        # 5. Parse
        m = parse_eval_output(run_name, cfg)
        if m is None:
            log.warning(f"  Parse failed for {run_name}")
            return -float("inf"), True, {}

    f = compute_f(
        m["mota_car"], m["mota_ped"], m["ids_car"], m["ids_ped"],
        alpha=alpha,
        fps=fps,
        beta=cfg.get("beta", 0.0),
        fps_ref=cfg.get("fps_ref", 76.02),
        gt_count=cfg.get("gt_counts", {}).get(eval_seq, 10000),
    )
    mc_str  = f"{m['mota_car']:.2f}" if m["mota_car"] is not None else "N/A"
    mp_str  = f"{m['mota_ped']:.2f}" if m["mota_ped"] is not None else "N/A"
    fps_str = f"{fps:.2f}" if fps is not None else "N/A"
    log.info(
        f"  MOTA_car={mc_str}  MOTA_ped={mp_str}  "
        f"IDS_car={m['ids_car']}  IDS_ped={m['ids_ped']}  "
        f"FPS={fps_str}  f={f:.4f}"
    )
    return f, False, {**m, "f": f, "fps": fps}


# ─────────────────────────────────────────────────────────────────────────────
# CSV LOGGER
# ─────────────────────────────────────────────────────────────────────────────
def open_csv(path):
    new = not path.exists()
    fh  = open(path, "a", newline="")
    w   = csv.DictWriter(fh, fieldnames=[
        "trial_n", "tau_chi2", "mota_car", "mota_ped",
        "ids_car", "ids_ped", "fps", "f", "pruned", "timestamp",
    ])
    if new:
        w.writeheader()
    return fh, w


# ─────────────────────────────────────────────────────────────────────────────
# CONVERGENCE PLOT
# ─────────────────────────────────────────────────────────────────────────────
def plot_convergence(study, out_dir, title="AMGS Convergence"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    complete = [
        t for t in study.trials
        if t.state == optuna.trial.TrialState.COMPLETE
    ]
    if len(complete) < 2:
        return

    xs   = [t.number for t in complete]
    fs   = [t.value  for t in complete]
    taus = [t.params["tau_chi2"] for t in complete]

    best_curve, cur = [], -float("inf")
    for f in fs:
        cur = max(cur, f)
        best_curve.append(cur)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    fig.suptitle(title, fontsize=11)

    ax1.scatter(xs, fs, s=20, alpha=0.6, color="#378ADD", label="Trial f")
    ax1.plot(xs, best_curve, color="#D85A30", lw=1.5, label="Best so far")
    ax1.set_ylabel("Objective f")
    ax1.legend(fontsize=9); ax1.grid(True, alpha=0.3)

    ax2.scatter(xs, taus, s=20, alpha=0.6, color="#1D9E75")
    best_tau = study.best_trial.params["tau_chi2"]
    ax2.axhline(best_tau, color="#D85A30", lw=1, ls="--",
                label=f"τ*={best_tau:.3f}")
    ax2.scatter([study.best_trial.number], [best_tau],
                s=80, color="#D85A30", zorder=5)
    ax2.set_ylabel("τ_χ² sampled")
    ax2.set_xlabel("Trial number")
    ax2.legend(fontsize=9); ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    path = Path(out_dir) / "convergence.png"
    plt.savefig(path, dpi=150)
    plt.close()
    log.info(f"  Plot → {path}")


# ─────────────────────────────────────────────────────────────────────────────
# MODE 1 — AGGREGATE BO
# ─────────────────────────────────────────────────────────────────────────────
def run_aggregate(args):
    out_dir = Path(CFG["output_dir"]) / "aggregate"
    out_dir.mkdir(parents=True, exist_ok=True)

    storage = f"sqlite:///{out_dir / 'study.db'}"
    sampler = TPESampler(seed=42, n_startup_trials=5)
    study   = optuna.create_study(
        study_name="AMGS_aggregate",
        storage=storage,
        sampler=sampler,
        direction="maximize",
        load_if_exists=True,
    )

    if len(study.trials) == 0 and not args.no_warmstart:
        warmstart_study(study, WARMSTART_KITTI, args.alpha)

    csvf, writer = open_csv(out_dir / "trial_history.csv")

    log.info(f"\nAMGS AGGREGATE — N={args.n_trials}  α={args.alpha}  "
             f"output={out_dir}")

    for n in range(1, args.n_trials + 1):
        trial = study.ask()
        tau   = trial.suggest_float("tau_chi2", CHI2_LOW, CHI2_HIGH)
        log.info(f"\n{'─'*56}")
        log.info(f"Trial {n}/{args.n_trials}  τ_χ²={tau:.4f}")

        f, pruned, metrics = run_trial(
            tau=tau, alpha=args.alpha, cfg=CFG,
            sequences=None, run_tag="amgs_agg"
        )

        if pruned:
            study.tell(trial, state=optuna.trial.TrialState.PRUNED)
        else:
            study.tell(trial, f)

        writer.writerow({
            "trial_n":  trial.number,
            "tau_chi2": round(tau, 4),
            "mota_car": metrics.get("mota_car", ""),
            "mota_ped": metrics.get("mota_ped", ""),
            "ids_car":  metrics.get("ids_car",  ""),
            "ids_ped":  metrics.get("ids_ped",  ""),
            "fps":      metrics.get("fps", ""),
            "f":        round(f, 6) if not pruned else "",
            "pruned":   pruned,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
        })
        csvf.flush()

        if not pruned:
            best = study.best_trial
            log.info(f"Best: τ*={best.params['tau_chi2']:.4f}  f={best.value:.4f}")

    csvf.close()

    completed = [t for t in study.trials
                 if t.state == optuna.trial.TrialState.COMPLETE]
    if not completed:
        log.warning("No completed trials.")
        return None, None

    best     = study.best_trial
    tau_star = best.params["tau_chi2"]
    f_star   = best.value

    log.info(f"\n{'═'*56}")
    log.info(f"AGGREGATE RESULT:  τ*_χ² = {tau_star:.4f}   f* = {f_star:.4f}")
    log.info(f"{'═'*56}")

    with open(out_dir / "best_threshold.txt", "w") as fh:
        fh.write(f"tau_chi2_star = {tau_star:.4f}\n")
        fh.write(f"best_f        = {f_star:.6f}\n")
        fh.write(f"alpha         = {args.alpha}\n")
        fh.write(f"timestamp     = {datetime.now().isoformat()}\n")

    try:
        plot_convergence(study, out_dir,
                         title="AMGS Aggregate — All Val Sequences")
    except Exception as e:
        log.warning(f"Plot error: {e}")

    return tau_star, f_star


# ─────────────────────────────────────────────────────────────────────────────
# MODE 2 — PER-SEQUENCE BO
# ─────────────────────────────────────────────────────────────────────────────
def run_per_seq(args):
    base_out = Path(CFG["output_dir"]) / "per_seq"
    base_out.mkdir(parents=True, exist_ok=True)

    sequences  = CFG["val_sequences"]
    seq_results = {}   # seq_id → {tau_star, f_star, mota_car, mota_ped, ids}

    log.info(f"\nAMGS PER-SEQUENCE — N={args.n_trials} per seq  α={args.alpha}")
    log.info(f"Sequences: {sequences}")

    for seq in sequences:
        log.info(f"\n{'═'*56}")
        log.info(f"SEQUENCE {seq}")
        log.info(f"{'═'*56}")

        out_dir = base_out / f"seq_{seq}"
        out_dir.mkdir(parents=True, exist_ok=True)

        storage = f"sqlite:///{out_dir / 'study.db'}"
        sampler = TPESampler(seed=42, n_startup_trials=3)
        study   = optuna.create_study(
            study_name=f"AMGS_seq_{seq}",
            storage=storage,
            sampler=sampler,
            direction="maximize",
            load_if_exists=True,
        )

        # Warm-start each sequence's study by forcing Trial 1 to evaluate
        # at tau0=7.815 (the best static operating point from the offline
        # sensitivity sweep). This is a REAL evaluation on this sequence,
        # not injected aggregate data — TPE then searches intelligently
        # around this sequence-specific observed point for the remaining
        # trials, rather than starting from blind random search.
        study.enqueue_trial({"tau_chi2": 7.815})

        csvf, writer = open_csv(out_dir / "trial_history.csv")

        for n in range(1, args.n_trials + 1):
            trial = study.ask()
            tau   = trial.suggest_float("tau_chi2", CHI2_LOW, CHI2_HIGH)
            log.info(f"\n  Trial {n}/{args.n_trials}  seq={seq}  τ_χ²={tau:.4f}")

            f, pruned, metrics = run_trial(
                tau=tau, alpha=args.alpha, cfg=CFG,
                # Restrict to the 5 sequences with real detections so FPS
                # isn't inflated by 16 detection-free sequences padding the
                # frame-count denominator with near-zero compute time.
                sequences=CFG["val_sequences"],
                eval_seq=seq,      # evaluate only this sequence
                run_tag=f"amgs_seq{seq}"
            )

            if pruned:
                study.tell(trial, state=optuna.trial.TrialState.PRUNED)
            else:
                study.tell(trial, f)

            writer.writerow({
                "trial_n":  trial.number,
                "tau_chi2": round(tau, 4),
                "mota_car": metrics.get("mota_car", ""),
                "mota_ped": metrics.get("mota_ped", ""),
                "ids_car":  metrics.get("ids_car",  ""),
                "ids_ped":  metrics.get("ids_ped",  ""),
                "fps":      metrics.get("fps", ""),
                "f":        round(f, 6) if not pruned else "",
                "pruned":   pruned,
                "timestamp": datetime.now().isoformat(timespec="seconds"),
            })
            csvf.flush()

            if not pruned:
                try:
                    best = study.best_trial
                    log.info(f"  Best seq {seq}: τ*={best.params['tau_chi2']:.4f}"
                             f"  f={best.value:.4f}")
                except Exception:
                    pass

        csvf.close()

        completed = [t for t in study.trials
                     if t.state == optuna.trial.TrialState.COMPLETE]
        if not completed:
            log.warning(f"  No completed trials for seq {seq}")
            seq_results[seq] = None
            continue

        best     = study.best_trial
        tau_star = best.params["tau_chi2"]
        f_star   = best.value

        # Get metrics for the best tau by reading the last completed trial
        # that matches tau_star
        best_metrics = {}
        for t in sorted(completed, key=lambda x: x.value, reverse=True):
            if abs(t.params["tau_chi2"] - tau_star) < 1e-6:
                # Read from CSV
                break

        with open(out_dir / "best_threshold.txt", "w") as fh:
            fh.write(f"sequence      = {seq}\n")
            fh.write(f"tau_chi2_star = {tau_star:.4f}\n")
            fh.write(f"best_f        = {f_star:.6f}\n")
            fh.write(f"alpha         = {args.alpha}\n")
            fh.write(f"timestamp     = {datetime.now().isoformat()}\n")

        seq_results[seq] = {"tau_star": tau_star, "f_star": f_star}
        log.info(f"  Seq {seq} DONE: τ*={tau_star:.4f}  f*={f_star:.4f}")

        try:
            plot_convergence(study, out_dir,
                             title=f"AMGS Seq {seq} — Per-Sequence Optimisation")
        except Exception as e:
            log.warning(f"  Plot error: {e}")

    # ── Summary table ────────────────────────────────────────────────────────
    log.info(f"\n{'═'*56}")
    log.info("PER-SEQUENCE SUMMARY")
    log.info(f"{'═'*56}")
    log.info(f"  {'Seq':<8} {'τ*_χ²':>10} {'f*':>10}")
    log.info(f"  {'─'*30}")

    summary_path = base_out / "per_seq_summary.csv"
    with open(summary_path, "w", newline="") as sf:
        sw = csv.DictWriter(sf, fieldnames=["sequence", "tau_star", "f_star"])
        sw.writeheader()
        for seq in sequences:
            r = seq_results.get(seq)
            if r:
                log.info(f"  {seq:<8} {r['tau_star']:>10.4f} {r['f_star']:>10.4f}")
                sw.writerow({
                    "sequence": seq,
                    "tau_star": round(r["tau_star"], 4),
                    "f_star":   round(r["f_star"], 6),
                })
            else:
                log.info(f"  {seq:<8} {'FAILED':>10}")

    log.info(f"\nSummary → {summary_path}")

    # ── Comparison plot ──────────────────────────────────────────────────────
    try:
        plot_per_seq_comparison(seq_results, sequences, base_out)
    except Exception as e:
        log.warning(f"Comparison plot error: {e}")

    return seq_results


def plot_per_seq_comparison(seq_results, sequences, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    valid_seqs = [s for s in sequences if seq_results.get(s)]
    taus = [seq_results[s]["tau_star"] for s in valid_seqs]

    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.bar(valid_seqs, taus, color="#378ADD", alpha=0.8, width=0.5)
    ax.axhline(7.815, color="#D85A30", lw=1.5, ls="--",
               label="Fixed baseline τ=7.815")
    ax.axhline(np.mean(taus), color="#1D9E75", lw=1.5, ls=":",
               label=f"Mean τ*={np.mean(taus):.3f}")

    for bar, tau in zip(bars, taus):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                f"{tau:.3f}", ha="center", va="bottom", fontsize=9)

    ax.set_xlabel("KITTI Validation Sequence")
    ax.set_ylabel("Optimal τ*_χ²")
    ax.set_title("Per-Sequence Optimal χ² Gate — AURA-MOT AMGS\n"
                 "Different scenes require different thresholds")
    ax.set_ylim(0, CHI2_HIGH + 1)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    path = Path(out_dir) / "per_seq_comparison.png"
    plt.savefig(path, dpi=150)
    plt.close()
    log.info(f"  Comparison plot → {path}")


# ─────────────────────────────────────────────────────────────────────────────
# DRY RUN
# ─────────────────────────────────────────────────────────────────────────────
def dry_run(args):
    print("=== AMGS DRY RUN ===", flush=True)
    log.info("Verifying BO logic on warm-start data only — no tracker executed\n")

    sampler = TPESampler(seed=42, n_startup_trials=3)
    study   = optuna.create_study(
        study_name="AMGS_DRYRUN",
        sampler=sampler,
        direction="maximize",
    )

    log.info("Injecting warm-start observations:")
    for tau, mc, mp, ic, ip in WARMSTART_KITTI:
        f = compute_f(mc, mp, ic, ip, args.alpha)
        frozen = optuna.trial.create_trial(
            params={"tau_chi2": tau},
            distributions={"tau_chi2": CHI2_DIST},
            value=f,
        )
        study.add_trial(frozen)
        log.info(f"  τ={tau:6.3f}  MOTA_car={mc:.2f}  MOTA_ped={mp:.2f}"
                 f"  IDS={ic+ip:3d}  f={f:.4f}")

    best = study.best_trial
    log.info(f"\nWarm-start best: τ={best.params['tau_chi2']:.4f}  "
             f"f={best.value:.4f}")

    log.info("\nBO recommendations from surrogate:")
    taus_ws = [r[0] for r in WARMSTART_KITTI]
    fs_ws   = [compute_f(r[1],r[2],r[3],r[4],args.alpha)
               for r in WARMSTART_KITTI]
    for i in range(5):
        t    = study.ask()
        tau  = t.suggest_float("tau_chi2", CHI2_LOW, CHI2_HIGH)
        fest = float(np.interp(tau, taus_ws, fs_ws))
        study.tell(t, fest)
        log.info(f"  Rec {i+1}: τ={tau:.4f}  est.f={fest:.4f}")

    best = study.best_trial
    log.info(f"\nDry-run τ* = {best.params['tau_chi2']:.4f}  "
             f"f* = {best.value:.4f}")
    log.info("\n✓ Dry run complete — BO logic verified")

    out_dir = Path(CFG["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        plot_convergence(study, out_dir, "AMGS Dry Run")
    except Exception as e:
        log.warning(f"Plot error: {e}")


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser(
        description="AMGS: Adaptive Mahalanobis Gate Selection for AURA-MOT"
    )
    p.add_argument("--mode", choices=["aggregate","per_seq"], default="aggregate",
                   help="aggregate: one τ* over all sequences (default). "
                        "per_seq: independent τ* per sequence.")
    p.add_argument("--n_trials",     type=int,   default=30,
                   help="BO trials per study (default: 30 aggregate, 15 per_seq)")
    p.add_argument("--alpha",        type=float, default=0.05,
                   help="IDS penalty weight α (default: 0.05)")
    p.add_argument("--beta",         type=float, default=None,
                   help="FPS reward weight β. None = use CFG value (0.05). "
                        "Set 0.05 for soft/minimal effect, 1.0 for hard/major effect.")
    p.add_argument("--fps_ref",      type=float, default=None,
                   help="FPS reference value. None = use CFG value (25.0). "
                        "25.0 = real-time threshold standard.")
    p.add_argument("--no_warmstart", action="store_true", default=False,
                   help="Disable warm-start (aggregate mode only)")
    p.add_argument("--resume",       action="store_true", default=False,
                   help="Resume from existing study.db")
    p.add_argument("--dry_run",      action="store_true", default=False,
                   help="Verify BO logic without running tracker")
    return p.parse_args()


# ═══════════════════════════════════════════════════════════════════════
# nuScenes overrides. Defined after the KITTI versions so they win.
# ═══════════════════════════════════════════════════════════════════════
import subprocess as _sp
import time
import re
import os
from eval_nuscenes_single_scene import evaluate_scene as _eval_scene

_NUSC_RESULTS_DIR = ('/home/umusa/JMODT/EagerMOT/workspace/nuscenes/val/'
                     'center_point_mmdetection_cascade_nuimages')


def _nusc_clear_workspace():
    import shutil, glob as _g
    n = 0
    for d in _g.glob(os.path.join(_NUSC_RESULTS_DIR, '*')):
        if os.path.isdir(d):
            shutil.rmtree(d); n += 1
    log.info(f"    Cleared {n} cached result folder(s)")
    return n


def _nusc_find_results_json():
    import glob as _g
    c = _g.glob(os.path.join(_NUSC_RESULTS_DIR, '*', 'v1.0-trainval_tracking.json'))
    if len(c) != 1:
        log.warning(f"    Expected 1 results file, found {len(c)}")
        return None
    return c[0]


def run_trial(tau, alpha, cfg, sequences=None, eval_seq=None, run_tag="amgs"):
    """nuScenes trial: set tau, track all 5 scenes, score eval_seq only."""
    log.info(f"  tau_chi2={tau:.4f}  eval_scene={eval_seq}")

    _nusc_clear_workspace()

    rc = _sp.call([cfg['python_bin'], 'update_thresholds.py', 'chi2',
                   f'{tau:.4f}'], cwd=cfg['eagermot_root'])
    if rc != 0:
        log.warning("    update_thresholds failed")
        return -float("inf"), True, {}

    t0 = time.time()
    pr = _sp.run([cfg['python_bin'], 'run_tracking.py'],
                 cwd=cfg['eagermot_root'], stdout=_sp.PIPE,
                 stderr=_sp.STDOUT, universal_newlines=True)
    out = pr.stdout
    if 'Frames tracked' not in out:
        log.warning(f"    Tracking failed:\n{out[-600:]}")
        return -float("inf"), True, {}
    track_s = time.time() - t0

    m_fps = re.search(r'Total framerate\D+([\d.]+)', out)
    fps = float(m_fps.group(1)) if m_fps else None
    log.info(f"    tracked in {track_s:.0f}s  FPS={fps}")

    rj = _nusc_find_results_json()
    if rj is None:
        return -float("inf"), True, {}

    try:
        m = _eval_scene(rj, eval_seq, os.path.join(cfg['output_dir'], '_evaltmp'))
    except Exception as e:
        log.warning(f"    Eval failed: {e}")
        return -float("inf"), True, {}

    mc = m['mota_car'] * 100 if m['mota_car'] is not None else None
    mp = m['mota_ped'] * 100 if m['mota_ped'] is not None else None

    f = compute_f(mc, mp, m['ids_car'], m['ids_ped'], alpha=alpha,
                  fps=fps, beta=cfg.get('beta', 0.0),
                  fps_ref=cfg.get('fps_ref', 25.0),
                  gt_count=cfg.get('gt_counts', {}).get(eval_seq, 10000))

    log.info(f"    MOTA_car={mc}  MOTA_ped={mp}  "
             f"IDS={m['ids_car']}/{m['ids_ped']}  f={f:.4f}")
    return f, False, {'mota_car': mc, 'mota_ped': mp,
                      'ids_car': m['ids_car'], 'ids_ped': m['ids_ped'],
                      'amota_car': m['amota_car'],
                      'amota_ped': m['amota_ped'], 'fps': fps}


if __name__ == "__main__":
    args = parse_args()

    # Apply CLI overrides to CFG
    if args.beta is not None:
        CFG["beta"] = args.beta
    if args.fps_ref is not None:
        CFG["fps_ref"] = args.fps_ref

    log.info(f"Objective: f = 0.5*MOTA_car + 0.5*MOTA_ped"
             f" - {args.alpha:.4f}*IDS/|GT|*100"
             f" + {CFG.get('beta',0.05):.4f}*FPS/{CFG.get('fps_ref',25.0):.1f}")

    if args.dry_run:
        dry_run(args)
    elif args.mode == "aggregate":
        tau_star, f_star = run_aggregate(args)
        if tau_star is not None:
            print(f"\nτ*_χ² = {tau_star:.4f}   f* = {f_star:.4f}")
    elif args.mode == "per_seq":
        results = run_per_seq(args)
        print("\nPer-sequence results:")
        for seq, r in results.items():
            if r:
                print(f"  Seq {seq}: τ*={r['tau_star']:.4f}  f*={r['f_star']:.4f}")

