"""
recover_seq0017.py
==================
Recovers per-sequence AMGS results for sequence 0017 using
already-existing result folders on disk.

Run from: /home/umusa/JMODT/EagerMOT/AB3DMOT

Usage:
    python recover_seq0017.py
"""

import os
import sys
import json
import subprocess
from pathlib import Path

PYTHON_BIN  = "/home/umusa/anaconda3/envs/eagermot_envs/bin/python"
AB3D_DIR    = "/home/umusa/JMODT/EagerMOT/AB3DMOT"
RESULTS_DIR = Path(AB3D_DIR) / "results" / "KITTI"
ALPHA       = 0.05
GT_COUNT    = 10000
SEQ_ID      = "0017"

def compute_f(mota_car, mota_ped, ids_car, ids_ped, alpha=ALPHA):
    valid = [(m, ids) for m, ids in
             [(mota_car, ids_car), (mota_ped, ids_ped)] if m is not None]
    if not valid:
        return -float("inf")
    mota_term = sum(m for m, _ in valid) / len(valid)
    ids_total = (ids_car or 0) + (ids_ped or 0)
    ids_term  = alpha * ids_total / GT_COUNT * 100.0
    return mota_term - ids_term

def parse_output(stdout):
    try:
        cleaned = stdout.strip().replace("-Infinity", '"-inf"').replace("Infinity", '"-inf"')
        # find last line that looks like JSON
        for line in reversed(cleaned.splitlines()):
            line = line.strip()
            if line.startswith("{"):
                d = json.loads(line)
                def safe(v):
                    try:
                        f = float(v)
                        return round(f, 2) if f > -900 else None
                    except:
                        return None
                return {
                    "mota_car": safe(d.get("mota_car")),
                    "mota_ped": safe(d.get("mota_ped")),
                    "ids_car":  int(d.get("ids_car", 0)),
                    "ids_ped":  int(d.get("ids_ped", 0)),
                }
    except Exception as e:
        return None
    return None

# Find all result folders for seq 0017
folders = sorted([
    p for p in RESULTS_DIR.iterdir()
    if p.is_dir() and f"amgs_seq{SEQ_ID}_chi2_" in p.name
])

print(f"Found {len(folders)} result folders for seq {SEQ_ID}")
print(f"{'Run name':<45} {'τ_χ²':>8} {'MOTA_ped':>10} {'IDS_ped':>8} {'f':>10}")
print("-" * 85)

results = []
for folder in folders:
    run_name = folder.name
    # Extract tau from folder name
    try:
        tau = float(run_name.split("chi2_")[-1])
    except:
        continue

    # Check data_0/0017.txt exists
    txt = folder / "data_0" / f"{SEQ_ID}.txt"
    if not txt.exists():
        print(f"{run_name:<45} {'NO DATA':>8}")
        continue

    # Run evaluator
    cmd = [PYTHON_BIN, "eval_single_seq.py", run_name, SEQ_ID]
    proc = subprocess.run(cmd, capture_output=True, text=True, cwd=AB3D_DIR)
    m = parse_output(proc.stdout)

    if m is None:
        print(f"{run_name:<45} {tau:>8.4f} {'PARSE FAIL':>10}")
        continue

    f = compute_f(m["mota_car"], m["mota_ped"], m["ids_car"], m["ids_ped"])
    results.append((tau, f, m))
    print(f"{run_name:<45} {tau:>8.4f} {str(m['mota_ped']):>10} {m['ids_ped']:>8} {f:>10.4f}")

if results:
    best = max(results, key=lambda x: x[1])
    tau_star, f_star, m_star = best
    print(f"\n{'='*85}")
    print(f"SEQ {SEQ_ID} RESULT: τ*_χ²={tau_star:.4f}  f*={f_star:.4f}")
    print(f"  MOTA_ped={m_star['mota_ped']}  IDS_ped={m_star['ids_ped']}")
    print(f"  (Car class not present in sequence {SEQ_ID})")
else:
    print("No valid results found.")