# AURA-MOT

AURA-MOT is a camera–LiDAR multi-object tracking method with detection-level fusion, uncertainty-aware 3D association, and a second-stage 2D rescue mechanism. This repository contains the source code, experiment scripts, detector inputs, and configuration records used for the paper.

AURA-MOT builds on the EagerMOT tracker. Upstream attribution and license notices are included with the source.

## Repository contents

- `src/aura_mot/`: tracker source with local paths configurable through environment variables.
- `src/as_run_snapshot/AURA-MOT/`: source snapshot used to record the reported runs.
- `scripts/`: tracking, AMGS, detector-generation, evaluation, and audit scripts.
- `detector_outputs/`: precomputed KITTI and nuScenes detector inputs.
- `manifests/`: dataset splits, AMGS histories, and parameter records.
- `environment/`: package and hardware records for the experiment environments.
- `verification/`: file checksums and source-hash records.
- `setup.py`: tracker runtime dependencies.

The repository does not include experiment-result tables. Runs write predictions, selected thresholds, and evaluation metrics to their output directories.

## Requirements and setup

The tracking and AMGS runs used Python 3.7.16, PyTorch 1.13.1, NumPy 1.21.6, and Optuna 4.0.0. The recorded GPU environment used CUDA 11.7. Detector generation used separate environments; versions are listed in `environment/AURA_MOT_environment_snapshot_20261126.json`.

Create the tracking environment and install the project from the repository root:

```bash
conda create -n aura-mot python=3.7.16
conda activate aura-mot
# Install a PyTorch 1.13.1 build suitable for your system.
python -m pip install torch==1.13.1
python -m pip install -e .
```

`setup.py` installs dependencies for tracking with the supplied detections. It does not install the separate detector toolchains.

## Data and paths

The detector inputs are in `detector_outputs/AURA_MOT_detector_inputs_release/`:

- KITTI YOLO 2D and CenterPoint 3D detections for calibration sequences 0000–0015 and targets 0016–0020.
- nuScenes Cascade 2D and CenterPoint 3D detections for 16 calibration scenes and validation scenes 0092–0101.

The raw KITTI and nuScenes datasets, detector checkpoints, and learned-association checkpoint are not included. Obtain those separately under their applicable terms. The supplied detections let you run the tracker without detector inference.

Set paths for your local datasets and the released detections before running the scripts. For example:

```bash
export REPO_ROOT="$(pwd)"
export AURA_MOT_PROFILE=BASELINE

# KITTI
export AURA_MOT_MOUNT_PATH="/path/to/KITTI"
export AURA_MOT_KITTI_DATA_DIR="$AURA_MOT_MOUNT_PATH"
export AURA_MOT_KITTI_WORK_DIR="$REPO_ROOT/outputs/workspace/kitti"
export AURA_MOT_KITTI_2D_DIR="$REPO_ROOT/detector_outputs/AURA_MOT_detector_inputs_release/KITTI/targets_0016_0020/yolo/detections_2d"
export AURA_MOT_KITTI_3D_DIR="$REPO_ROOT/detector_outputs/AURA_MOT_detector_inputs_release/KITTI/targets_0016_0020/centerpoint/detections_3d"

# nuScenes
export NUSC_PROFILE=baseline
export AURA_MOT_NUSCENES_DATA_DIR="/path/to/nuScenes"
export AURA_MOT_NUSCENES_WORK_DIR="$REPO_ROOT/outputs/workspace/nuscenes"
export AURA_MOT_NUSCENES_CASCADE_2D_DIR="$REPO_ROOT/detector_outputs/AURA_MOT_detector_inputs_release/nuScenes/cascade_2d"
export AURA_MOT_NUSCENES_CENTERPOINT_3D_DIR="$REPO_ROOT/detector_outputs/AURA_MOT_detector_inputs_release/nuScenes/centerpoint_3d"
```

For KITTI calibration runs, point the corresponding detection variables to the `calibration_0000_0015` directories. Keep `SPLIT_NAME=training` for KITTI and use `SPLIT_NAME=val` for nuScenes.

## Running the experiments

Run commands from the repository root and use a new output directory for each run. The scripts provide `--help` for their options.

### KITTI

Run the fixed-gate baseline on targets 0016–0020:

```bash
SPLIT_NAME=training python scripts/run_kitti_fixed_gate_baseline.py \
  --mode baseline --output outputs/kitti_fixed_baseline
```

The rolling AMGS protocol uses a 16-sequence history and 15 trials per target. Its history windows are listed in `manifests/kitti_rolling_protocol.csv`. The rolling runner also requires the baseline audit and reference manifest from the KITTI baseline workflow; see its `--help` options and the records in `verification/`.

### nuScenes

Run the fixed-gate baseline, then the rolling AMGS evaluation for scenes 0092–0101:

```bash
SPLIT_NAME=val NUSC_PROFILE=baseline \
python scripts/run_nuscenes_fixed_gate_baseline.py \
  --output outputs/nuscenes_fixed_baseline

SPLIT_NAME=val NUSC_PROFILE=baseline \
python scripts/run_nuscenes_rolling_amgs.py \
  --mode smoke --baseline outputs/nuscenes_fixed_baseline \
  --output outputs/nuscenes_smoke

SPLIT_NAME=val NUSC_PROFILE=baseline \
python scripts/run_nuscenes_rolling_amgs.py \
  --mode all --targets all --baseline outputs/nuscenes_fixed_baseline \
  --output outputs/nuscenes_amgs
```

AMGS uses 15 trials per target, seed 42, a warm start of 7.815, and a search interval of [0.352, 11.345]. Ordered histories are listed in `manifests/nuscenes_rolling_protocol.csv`.

For a shorter rolling run, pass a smaller `--history-length` and an explicit target list. For example, `--history-length 5 --targets scene-0092,scene-0093` uses scenes 0020–0024 for target 0092, then scenes 0021–0024 and 0092 for target 0093. The default history length remains 16.

### Camera-detection dropout

The KITTI dropout scripts are `scripts/run_camera_dropout_grid.sh` and `scripts/evaluate_camera_dropout_pooled.py`. Use the score cutoff of 0.00 for the manuscript evaluation. Check the scripts’ `--help` output for required run paths.

## Verification

`verification/SHA256SUMS.csv` lists checksums for the release files. These can be used to check that files downloaded correctly. The recorded source hashes are in `verification/as_run_source_hashes.json`.

## License and citation

License notices are provided at the repository root and alongside the source files they cover. Please cite the AURA-MOT paper when using this code; the citation details are in the manuscript.
