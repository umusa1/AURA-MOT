# AURA-MOT

AURA-MOT is a camera–LiDAR multi-object tracking framework that combines detection-level fusion with uncertainty-aware 3D association and a second-stage 2D rescue mechanism. This release contains the source code, precomputed detector inputs, experiment scripts, sequence manifests, parameter records, and environment snapshots used for the reported experiments.

AURA-MOT builds on the EagerMOT tracker; the applicable upstream license is retained with the source distribution.

## Repository contents

| Path | Contents |
| --- | --- |
| `code/portable/AURA-MOT/` | Path-configurable tracker source for reuse on another machine. |
| `code/AURA-MOT_as_run_source/AURA-MOT/` | Historical source snapshot associated with the reported runs. Its active files were checked against the recorded source hashes. |
| `code/scripts/` | Descriptively named experiment, detector-generation, and evaluation scripts. |
| `detector_outputs/AURA_MOT_detector_inputs_release/` | Precomputed KITTI and nuScenes detector outputs used by the experiments. |
| `manifests/` | Dataset splits, ordered AMGS histories, and tracker parameter configuration. |
| `environment/AURA_MOT_environment_snapshot_20261126.json` | Captured package, Python, CUDA, and hardware records for the distinct run environments. |
| `verification/` | File checksums and historical source-hash records. |
| `setup.py` | One-step Python package setup for the tracker runtime with precomputed detector inputs. |

## Detector outputs

Download or clone the complete contents of `detector_outputs/AURA_MOT_detector_inputs_release/`. The package includes:

- KITTI YOLO 2D and CenterPoint 3D detections for calibration sequences 0000–0015 and evaluation targets 0016–0020.
- nuScenes Cascade 2D detections and CenterPoint 3D detections for the 16 calibration scenes and validation scenes 0092–0101.
- `SHA256SUMS.txt`, containing checksums for each packaged detector file.

The dataset split and per-target calibration histories are listed in `manifests/sequence_splits.csv`, `manifests/kitti_rolling_protocol.csv`, and `manifests/nuscenes_rolling_protocol.csv`. Raw KITTI and nuScenes data, detector checkpoints, and the external learned-association checkpoint are not included; users must obtain them under their applicable terms. The detector outputs are sufficient to run tracking without rerunning detector inference.

## Environment setup

The supplied `setup.py` installs the Python dependencies recorded for the tracker runtime. The recorded tracking environment used Python 3.7.16 and PyTorch 1.13.1 with CUDA 11.7. Create and activate an environment, install a PyTorch build compatible with the available GPU/driver, then install AURA-MOT from the repository root:

```bash
conda create -n aura-mot python=3.7.16
conda activate aura-mot
python -m pip install torch==1.13.1
python -m pip install -e .
```

The exact recorded package lists and hardware details are in `environment/AURA_MOT_environment_snapshot_20261126.json`. Detector inference used separate Python/CUDA environments (KITTI YOLO, CenterPoint, and nuScenes Cascade); `setup.py` is for tracking with the supplied detector outputs and does not install those detector toolchains. Reproducing detector inference also requires the original datasets, checkpoints, and their corresponding software stacks.

## Running the tracker

Use `code/portable/AURA-MOT/` when adapting paths for a new machine. Configure the data, workspace, and detector locations with these environment variables before running the tracker:

| Variable | Purpose |
| --- | --- |
| `AURA_MOT_KITTI_DATA_DIR` | KITTI data root, including the selected split and its labels, images, and point clouds. |
| `AURA_MOT_KITTI_WORK_DIR` | KITTI tracking workspace. |
| `AURA_MOT_KITTI_2D_DIR` | KITTI YOLO detection folders. |
| `AURA_MOT_KITTI_3D_DIR` | KITTI CenterPoint detection folders. |
| `AURA_MOT_NUSCENES_DATA_DIR` | nuScenes root, including `v1.0-trainval` and sensor data. |
| `AURA_MOT_NUSCENES_WORK_DIR` | nuScenes tracking workspace. |
| `AURA_MOT_NUSCENES_CASCADE_2D_DIR` | Cascade scene-level JSON detections. |
| `AURA_MOT_NUSCENES_CENTERPOINT_3D_DIR` | CenterPoint prediction JSON (`val.json`). |
| `AURA_MOT_EDGE_AURA_ROOT` | Optional external learned-association source checkout. |
| `AURA_MOT_EDGE_AURA_CHECKPOINT` | Optional external learned-association checkpoint. |
| `AURA_MOT_PROFILE` | Tracker profile; the recorded KITTI scripts use `BASELINE`. |
| `SPLIT_NAME` | KITTI split name; defaults to `training`. |

For KITTI, point the detector variables to the matching calibration or target folders under `detector_outputs/AURA_MOT_detector_inputs_release/KITTI/`. For nuScenes, use the corresponding `nuScenes/cascade_2d/` and `nuScenes/centerpoint_3d/` folders. The tracker still needs the original dataset files at the configured data root.

Experiment scripts are in `code/scripts/`. The rolling AMGS runners are `run_kitti_rolling_amgs.py` and `run_nuscenes_rolling_amgs.py`; fixed-gate baselines and objective evaluation helpers are provided alongside them. The camera-detection perturbation scripts are `run_camera_dropout_grid.sh`, `run_camera_dropout_cell.py`, and `run_fixed_gate_tracking.py`. Detector-generation scripts are included for users who need to regenerate inputs and have the corresponding detector environments and checkpoints. Check each script's command-line options before running; edit or supply local paths as required.

## AMGS protocol

AMGS selects a gate offline for each target using the preceding 16 annotated sequences/scenes. The target is excluded from its own calibration objective, and its selected gate remains fixed during forward tracking. The recorded configuration uses 15 trials per target, three startup trials including the warm start, initial gate `7.815`, search interval `[0.352, 11.345]`, TPE seed `42`, objective weights `alpha = beta = 0.05`, and throughput reference `25 FPS`. The ordered history for every target is provided in the two rolling-protocol CSV files under `manifests/`; the full tracker settings are in `manifests/active_tracker_parameters.json`.

## Verification and licenses

`verification/SHA256SUMS.csv` indexes the files in this release. Detector files also have the internal checksums in their package. `verification/as_run_source_hashes.json` records the original source hashes for the historical run snapshot; those hashes do not describe the separately path-configurable source. Verify the checksums after download or extraction. License notices are included with the source distributions; retain them when redistributing the code.
