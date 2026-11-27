
import os as _os
_SCRIPT_DIR = _os.path.dirname(_os.path.abspath(__file__))
_RELEASE_ROOT = _os.path.abspath(_os.path.join(_SCRIPT_DIR, "..", ".."))
_TRACKER_ROOT = _os.path.join(_RELEASE_ROOT, "code", "portable", "AURA-MOT")
_OUTPUT_ROOT = _os.path.join(_RELEASE_ROOT, "outputs")
import os
import runpy
import sys

repo = _os.environ["AURA_MOT_CENTERPOINT_ROOT"]
test_script = os.path.join(repo, "tools", "test.py")

os.chdir(os.path.join(repo, "tools"))
sys.path[:0] = [repo, os.path.join(repo, "tools")]

from pcdet.datasets.nuscenes.nuscenes_dataset import NuScenesDataset

def export_predictions_only(self, det_annos, class_names, **kwargs):
    import json
    from pathlib import Path
    from nuscenes.nuscenes import NuScenes
    from pcdet.datasets.nuscenes import nuscenes_utils

    nusc = NuScenes(
        version=self.dataset_cfg.VERSION,
        dataroot=str(self.root_path),
        verbose=False,
    )
    output = nuscenes_utils.transform_det_annos_to_nusc_annos(det_annos, nusc)
    output["meta"] = {
        "use_camera": False,
        "use_lidar": True,
        "use_radar": False,
        "use_map": False,
        "use_external": False,
    }

    output_dir = Path(kwargs["output_path"])
    output_dir.mkdir(parents=True, exist_ok=True)
    result_path = output_dir / "results_nusc.json"
    with result_path.open("w") as f:
        json.dump(output, f)

    print("[AURA-MOT nuScenes CENTERPOINT EXPORT]", result_path, flush=True)
    return "Inference-only prediction export; evaluation skipped.", {}

NuScenesDataset.evaluation = export_predictions_only
sys.argv = [test_script] + sys.argv[1:]
runpy.run_path(test_script, run_name="__main__")
