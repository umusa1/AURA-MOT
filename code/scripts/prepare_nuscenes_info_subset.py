"""Build the frozen 16-train + 10-validation NuScenes CenterPoint info subset."""
import os as _os
_SCRIPT_DIR = _os.path.dirname(_os.path.abspath(__file__))
_RELEASE_ROOT = _os.path.abspath(_os.path.join(_SCRIPT_DIR, "..", ".."))
_TRACKER_ROOT = _os.path.join(_RELEASE_ROOT, "code", "portable", "AURA-MOT")
_OUTPUT_ROOT = _os.path.join(_RELEASE_ROOT, "outputs")

import argparse
import json
import pickle
from collections import Counter
from pathlib import Path

from nuscenes.utils.splits import create_splits_scenes

DATASET_ROOT = Path(_os.getenv("AURA_MOT_NUSCENES_DATA_DIR", ""))
INFO_ROOT = DATASET_ROOT / "v1.0-trainval"
TRAIN_INFO = INFO_ROOT / "nuscenes_infos_10sweeps_train.pkl"
VAL_INFO = INFO_ROOT / "nuscenes_infos_10sweeps_val.pkl"
TRAIN_SCENES = (
    "scene-0001", "scene-0002", "scene-0004", "scene-0005",
    "scene-0006", "scene-0007", "scene-0008", "scene-0009",
    "scene-0010", "scene-0011", "scene-0019", "scene-0020",
    "scene-0021", "scene-0022", "scene-0023", "scene-0024",
)
VAL_SCENES = tuple("scene-{:04d}".format(i) for i in range(92, 102))
WANTED = TRAIN_SCENES + VAL_SCENES


def read_pickle(path):
    with path.open("rb") as stream:
        value = pickle.load(stream)
    return value.get("infos", value) if isinstance(value, dict) else value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists():
        parser.error("Refusing to overwrite " + str(output))

    with (INFO_ROOT / "sample.json").open() as stream:
        sample_to_scene = {row["token"]: row["scene_token"]
                           for row in json.load(stream)}
    with (INFO_ROOT / "scene.json").open() as stream:
        scene_name_by_token = {row["token"]: row["name"]
                               for row in json.load(stream)}
    official = create_splits_scenes()
    if not set(TRAIN_SCENES).issubset(set(official["train"])):
        raise RuntimeError("Calibration scenes are not in the official train split")
    if not set(VAL_SCENES).issubset(set(official["val"])):
        raise RuntimeError("Targets are not in the official validation split")

    selected = []
    for info_path in (TRAIN_INFO, VAL_INFO):
        infos = read_pickle(info_path)
        for row in infos:
            scene_token = sample_to_scene.get(row.get("token"))
            scene_name = scene_name_by_token.get(scene_token)
            if scene_name in WANTED:
                selected.append(row)

    counts = Counter(
        scene_name_by_token[sample_to_scene[row["token"]]] for row in selected
    )
    if set(counts) != set(WANTED) or len({row["token"] for row in selected}) != len(selected):
        raise RuntimeError("Info subset has missing scenes or duplicate sample tokens")
    if len(selected) != sum(counts.values()):
        raise RuntimeError("Info sample count check failed")

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as stream:
        pickle.dump(selected, stream, protocol=pickle.HIGHEST_PROTOCOL)
    print("Wrote:", output)
    print("Scenes:", len(counts), "samples:", len(selected))
    for scene in WANTED:
        print(scene, counts[scene])


if __name__ == "__main__":
    main()
