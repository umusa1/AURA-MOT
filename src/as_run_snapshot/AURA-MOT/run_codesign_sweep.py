#!/usr/bin/env python3
import os, re, csv, datetime, subprocess, shlex
from pathlib import Path
from configs.params import CHI2_GATE_VALUES, TRACK_VAL_SEQ

# --- Adjust these if paths differ on your machine ---
EAGER_PY  = "/home/umusa/anaconda3/envs/eagermot_envs/bin/python"   # for EagerMOT run
PROJ_ROOT = Path("/home/umusa/JMODT/EagerMOT")
TRACKEVAL = "python"  # if your TrackEval env is already active; else absolute python path

# Fixed args (from your examples)
RUN_TRACK_CMD = (
    f'{EAGER_PY} run_tracking_debug.py '
    f'--method_2d yolo12_val --method_3d centerpoint_yolo12'
)
# TrackEval (2D) command template
TRACKEVAL_CMD = (
    "python scripts/run_kitti.py "
    "--GT_FOLDER data/gt/kitti_tracking/training "
    "--TRACKERS_FOLDER data/trackers/kitti_tracking/training "
    "--TRACKERS_TO_EVAL MOTrack "
    "--TRACKER_SUB_FOLDER data "
    "--SPLIT_TO_EVAL training "
    "--CLASSES_TO_EVAL car pedestrian "
    "--METRICS HOTA CLEAR Identity "
    "--PLOT_CURVES True "
    "--PRINT_RESULTS True "
    "--OUTPUT_SUB_FOLDER plots"
)
# AB3DMOT (3D) evaluation command template
AB3D_CMD = "python scripts/KITTI/evaluate.py MOTrack_3D 1 3D 0.25"

# ----------------- utilities -----------------
def run(cmd: str, cwd: Path, env: dict = None) -> str:
    """Run shell command and return stdout as text; echo output on failure."""
    print(f"[RUN] {cmd}")
    try:
        proc = subprocess.run(
            shlex.split(cmd),
            cwd=str(cwd),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            check=True,
            text=True,
            env=env  # <-- forward env
        )
        return proc.stdout
    except subprocess.CalledProcessError as e:
        # Show the captured output so we can see why it failed
        print("\n[ERROR] Command failed with exit code", e.returncode)
        if e.output:
            print("[OUTPUT]\n" + e.output)
        raise

FLOAT = r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?"

def parse_trackeval(stdout: str):
    """
    Try to extract 2D metrics from TrackEval stdout.
    We look for overall/class lines; adjust regex if needed based on your printout.
    """
    # Common prints include lines like 'HOTA: 59.96', 'MOTA: 68.47', 'IDF1: 68.7' etc.
    def grab(metric, cls):
        # try class section first, fall back to overall
        # Example patterns to tweak: 'car HOTA: 59.96' or 'HOTA-car: 59.96'
        pat_variants = [
            rf"{cls}\s+{metric}\s*[:=]\s*({FLOAT})",
            rf"{metric}\s*[- ]\s*{cls}\s*[:=]\s*({FLOAT})",
            rf"{metric}\s*[:=]\s*({FLOAT}).*{cls}",
        ]
        for pat in pat_variants:
            m = re.search(pat, stdout, flags=re.IGNORECASE)
            if m: return float(m.group(1))
        return None

    out = {
        "car": {"HOTA": None, "MOTA": None, "IDF1": None, "IDSW": None, "FRAG": None},
        "ped": {"HOTA": None, "MOTA": None, "IDF1": None, "IDSW": None, "FRAG": None},
    }
    for metric in ["HOTA", "MOTA", "IDF1", "IDSW", "FRAG"]:
        out["car"][metric] = grab(metric, "car")
        out["ped"][metric] = grab(metric, "pedestrian")

    # Fall back: global numbers if class-specific not found
    def grab_global(metric):
        m = re.search(rf"{metric}\s*[:=]\s*({FLOAT})", stdout, flags=re.IGNORECASE)
        return float(m.group(1)) if m else None
    for metric in ["HOTA","MOTA","IDF1"]:
        if out["car"][metric] is None: out["car"][metric] = grab_global(metric)
        if out["ped"][metric] is None: out["ped"][metric] = grab_global(metric)

    return out

def parse_ab3dmot(stdout: str):
    """
    Extract 3D metrics from AB3DMOT evaluator output.
    Typical keys: sAMOTA, AMOTA, AMOTP, MOTA, MOTP, IDSW, FRAG, etc.
    """
    def grab(key):
        m = re.search(rf"{key}\s*[:=]\s*({FLOAT})", stdout, flags=re.IGNORECASE)
        return float(m.group(1)) if m else None

    # AB3DMOT reports per class; if yours prints a single overall, we set for both.
    # If your print includes 'Car AMOTA:' or similar, add class-aware patterns.
    metrics = {
        "AMOTA": grab("AMOTA"),
        "AMOTP": grab("AMOTP"),
        "MOTA":  grab("MOTA"),
        "MOTP":  grab("MOTP"),
        "IDSW":  grab("IDSW"),
        "FRAG":  grab("FRAG"),
    }
    return {"car": metrics.copy(), "ped": metrics.copy()}

# ----------------- main sweep -----------------
def main():
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_csv = Path(f"codesign_summary_{timestamp}.csv")
    fields = [
        "chi2_gate",
        # 2D (TrackEval)
        "car_HOTA","car_MOTA","car_IDF1","car_IDSW_2D","car_FRAG_2D",
        "ped_HOTA","ped_MOTA","ped_IDF1","ped_IDSW_2D","ped_FRAG_2D",
        # 3D (AB3DMOT)
        "car_AMOTA","car_AMOTP","car_MOTA_3D","car_MOTP_3D","car_IDSW_3D","car_FRAG_3D",
        "ped_AMOTA","ped_AMOTP","ped_MOTA_3D","ped_MOTP_3D","ped_IDSW_3D","ped_FRAG_3D",
        # path to per-frame CSV produced during tracking
        "per_frame_csv"
    ]
    with out_csv.open("w", newline="") as f:
        csv.DictWriter(f, fieldnames=fields).writeheader()

    seq_tag = ",".join(TRACK_VAL_SEQ)
    for chi in CHI2_GATE_VALUES:
        # One per-run per-frame CSV
        per_frame_csv = f"codesign_frames_chi2_{str(chi).replace('.','p')}.csv"

        # 1) Run tracking with env overrides (picked up by configs/params.py)
        env = os.environ.copy()
        env["EAGER_CHI2_GATE"]  = str(chi)
        env["EAGER_CODESIGN_CSV"] = per_frame_csv
        env["EAGER_CODESIGN_SEQ"] = seq_tag

        # Run your tracker (EagerMOT)
        stdout_track = run(RUN_TRACK_CMD, cwd=PROJ_ROOT, env=env)

        # 2) Run 2D evaluation (TrackEval)
        stdout_2d = run(TRACKEVAL_CMD, cwd=PROJ_ROOT, env=env)
        res2d = parse_trackeval(stdout_2d)

        # 3) Run 3D evaluation (AB3DMOT)
        stdout_3d = run(AB3D_CMD, cwd=PROJ_ROOT, env=env)
        res3d = parse_ab3dmot(stdout_3d)

        row = {
            "chi2_gate": chi,
            # 2D
            "car_HOTA": res2d["car"]["HOTA"], "car_MOTA": res2d["car"]["MOTA"],
            "car_IDF1": res2d["car"]["IDF1"], "car_IDSW_2D": res2d["car"]["IDSW"],
            "car_FRAG_2D": res2d["car"]["FRAG"],
            "ped_HOTA": res2d["ped"]["HOTA"], "ped_MOTA": res2d["ped"]["MOTA"],
            "ped_IDF1": res2d["ped"]["IDF1"], "ped_IDSW_2D": res2d["ped"]["IDSW"],
            "ped_FRAG_2D": res2d["ped"]["FRAG"],
            # 3D
            "car_AMOTA": res3d["car"]["AMOTA"], "car_AMOTP": res3d["car"]["AMOTP"],
            "car_MOTA_3D": res3d["car"]["MOTA"], "car_MOTP_3D": res3d["car"]["MOTP"],
            "car_IDSW_3D": res3d["car"]["IDSW"], "car_FRAG_3D": res3d["car"]["FRAG"],
            "ped_AMOTA": res3d["ped"]["AMOTA"], "ped_AMOTP": res3d["ped"]["AMOTP"],
            "ped_MOTA_3D": res3d["ped"]["MOTA"], "ped_MOTP_3D": res3d["ped"]["MOTP"],
            "ped_IDSW_3D": res3d["ped"]["IDSW"], "ped_FRAG_3D": res3d["ped"]["FRAG"],
            "per_frame_csv": per_frame_csv,
        }
        with out_csv.open("a", newline="") as f:
            csv.DictWriter(f, fieldnames=fields).writerow(row)

        print(f"[OK] chi2={chi}  => per-frame: {per_frame_csv}")

    print(f"\n[OK] Sweep summary saved to: {out_csv}\n")

if __name__ == "__main__":
    main()
