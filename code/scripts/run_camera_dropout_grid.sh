#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RELEASE_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
TRACKER_ROOT="${AURA_MOT_TRACKER_ROOT:-$RELEASE_ROOT/code/portable/AURA-MOT}"
FIXED_RUNNER="$SCRIPT_DIR/run_fixed_gate_tracking.py"
DROPOUT_RUNNER="$SCRIPT_DIR/run_camera_dropout_cell.py"
WORK_DIR="${AURA_MOT_KITTI_RUN_WORK_DIR:-$RELEASE_ROOT/outputs/workspace/kitti}"
PYTHON="${AURA_MOT_PYTHON:-python}"
OUT_ROOT="${AURA_MOT_CAMERA_DROPOUT_OUTPUT:-$RELEASE_ROOT/outputs/camera_dropout}"

if [[ -e "$OUT_ROOT" ]]; then
    echo "Refusing to reuse output root: $OUT_ROOT" >&2
    exit 1
fi
mkdir -p "$OUT_ROOT/logs"

sequences=(0016 0017 0018 0019 0020)
drops=(0.00 0.25 0.50 0.75 1.00)
seeds_mid=(42 43 44)

amgs_gate() {
    case "$1" in
        0016|0017|0018|0020) echo 8.8010 ;;
        0019) echo 9.1888 ;;
        *) echo "Unknown sequence: $1" >&2; return 1 ;;
    esac
}

run_one() {
    local method="$1" sequence="$2" drop="$3" seed="$4" gate="$5"
    local label out_dir log_file
    label=$(awk -v d="$drop" 'BEGIN { printf "%03d", d * 100 }')
    out_dir="$OUT_ROOT/${method}_s${sequence}_drop${label}_seed${seed}"
    log_file="$OUT_ROOT/logs/${method}_s${sequence}_drop${label}_seed${seed}.log"
    echo "[GRID CELL] method=$method sequence=$sequence drop=$drop seed=$seed gate=$gate"
    AURA_MOT_PROFILE=BASELINE "$PYTHON" "$DROPOUT_RUNNER" \
        --tracker-root "$TRACKER_ROOT" \
        --runner "$FIXED_RUNNER" \
        --work-dir "$WORK_DIR" \
        --output "$out_dir" \
        --sequence "$sequence" \
        --gate "$gate" \
        --drop-fraction "$drop" \
        --mask-seed "$seed" \
        --method-label "$method" \
        2>&1 | tee "$log_file"
}

for drop in "${drops[@]}"; do
    case "$drop" in
        0.25|0.50|0.75) seeds=("${seeds_mid[@]}") ;;
        *) seeds=(42) ;;
    esac
    for seed in "${seeds[@]}"; do
        for sequence in "${sequences[@]}"; do
            run_one fixed_global "$sequence" "$drop" "$seed" 7.8150
            run_one amgs_target_gate "$sequence" "$drop" "$seed" "$(amgs_gate "$sequence")"
        done
    done
done

echo "[GRID COMPLETE] $OUT_ROOT"
