import time
from itertools import product
from typing import List, Iterable, Mapping
import os

# for NuScenes eval
#from nuscenes.eval.common.config import config_factory
#from nuscenes.eval.tracking.evaluate import TrackingEval

import dataset_classes.kitti.mot_kitti_backup as mot_kitti_backup
from dataset_classes.nuscenes.dataset import MOTDatasetNuScenes
from utils import io
from configs.params import TRAIN_SEQ, VAL_SEQ, TRACK_VAL_SEQ, build_params_dict, KITTI_BEST_PARAMS, NUSCENES_BEST_PARAMS, variant_name_from_params
from configs.local_variables import KITTI_WORK_DIR, SPLIT, NUSCENES_WORK_DIR, MOUNT_PATH
import inputs.utils as input_utils


def perform_tracking_full(dataset, params, target_sequences=[], sequences_to_exclude=[], print_debug_info=True):

    if len(target_sequences) == 0:
        target_sequences = dataset.sequence_names(SPLIT)

    total_frame_count = 0
    total_time = 0
    total_time_tracking = 0
    total_time_fusion = 0
    total_time_reporting = 0

    for sequence_name in target_sequences:
        if len(sequences_to_exclude) > 0:
            if sequence_name in sequences_to_exclude:
                print(f'Skipped sequence {sequence_name}')
                continue

        print(f'Starting sequence: {sequence_name}')
        start_time = time.time()
        sequence = dataset.get_sequence(SPLIT, sequence_name)
        
        
        sequence.mot.set_track_manager_params(params)
        variant = variant_name_from_params(params)
        run_info = sequence.perform_tracking_for_eval(params)
        if "total_time_mot" not in run_info:
            continue

        seq_time = time.time() - start_time
        if print_debug_info:
            print(f'Sequence {sequence_name} took {seq_time:.2f} sec, {seq_time / 60.0 :.2f} min')
            print(
                f'Matching took {run_info["total_time_matching"]:.2f} sec, {100 * run_info["total_time_matching"] / seq_time:.2f}%')
            print(
                f'Creating took {run_info["total_time_creating"]:.2f} sec, {100 * run_info["total_time_creating"] / seq_time:.2f}%')
            print(
                f'Fusion   took {run_info["total_time_fusion"]:.2f} sec, {100 * run_info["total_time_fusion"] / seq_time:.2f}%')
            print(
                f'Tracking took {run_info["total_time_mot"]:.2f} sec, {100 * run_info["total_time_mot"] / seq_time:.2f}%')

            print(
                f'{run_info["matched_tracks_first_total"]} 1st stage and {run_info["matched_tracks_second_total"]} 2nd stage matches')

        total_time += seq_time
        total_time_fusion += run_info["total_time_fusion"]
        total_time_tracking += run_info["total_time_mot"]
        total_time_reporting += run_info["total_time_reporting"]
        total_frame_count += len(sequence.frame_names)

    if total_frame_count == 0:
        return variant, run_info

    dataset.save_all_mot_results(run_info["mot_3d_file"])

    if not print_debug_info:
        return variant, run_info

    # Overall variant stats
    # Timing
    print("\n")
    print(
        f'Fusion    {total_time_fusion: .2f} sec, {(100 * total_time_fusion / total_time):.2f}%')
    print(f'Tracking  {total_time_tracking: .2f} sec, {(100 * total_time_tracking / total_time):.2f}%')
    print(f'Reporting {total_time_reporting: .2f} sec, {(100 * total_time_reporting / total_time):.2f}%')
    print(
        f'Tracking-fusion framerate: {total_frame_count / (total_time_fusion + total_time_tracking):.2f} fps')
    print(f'Tracking-only framerate: {total_frame_count / total_time_tracking:.2f} fps')
    print(f'Total framerate: {total_frame_count / total_time:.2f} fps')
    print()

    # Fused instances stats
    total_instances = run_info['instances_both'] + run_info['instances_3d'] + run_info['instances_2d']
    if total_instances > 0:
        print(f"Total instances 3D and 2D: {run_info['instances_both']} " +
              f"-> {100.0 * run_info['instances_both'] / total_instances:.2f}%")
        print(f"Total instances 3D only  : {run_info['instances_3d']} " +
              f"-> {100.0 * run_info['instances_3d'] / total_instances:.2f}%")
        print(f"Total instances 2D only  : {run_info['instances_2d']} " +
              f"-> {100.0 * run_info['instances_2d'] / total_instances:.2f}%")
        print()

    # Matching stats
    print(f"matched_tracks_first_total {run_info['matched_tracks_first_total']}")
    print(f"unmatched_tracks_first_total {run_info['unmatched_tracks_first_total']}")

    print(f"matched_tracks_second_total {run_info['matched_tracks_second_total']}")
    print(f"unmatched_tracks_second_total {run_info['unmatched_tracks_second_total']}")
    print(f"unmatched_dets2d_second_total {run_info['unmatched_dets2d_second_total']}")

    # first_matched_percentage = (run_info['matched_tracks_first_total'] /
    #                             (run_info['unmatched_tracks_first_total'] + run_info['unmatched_tracks_first_total']))
    #print(f"percentage of all tracks matched in 1st stage {100.0 * first_matched_percentage:.2f}%")
    
    if (run_info['matched_tracks_first_total'] + run_info['unmatched_tracks_first_total']) > 0:
        first_matched_percentage = (run_info['matched_tracks_first_total'] /
                                (run_info['matched_tracks_first_total'] + run_info['unmatched_tracks_first_total']))
        print(f"percentage of all tracks matched in 1st stage {100.0 * first_matched_percentage:.2f}%")
    else:
        print("No tracks were processed in the 1st stage.")


    second_matched_percentage = (
        run_info['matched_tracks_second_total'] / run_info['unmatched_tracks_first_total'])
    print(f"percentage of leftover tracks matched in 2nd stage {100.0 * second_matched_percentage:.2f}%")

    second_matched_dets2d_second_percentage = (run_info['matched_tracks_second_total'] / (
        run_info['unmatched_dets2d_second_total'] + run_info['matched_tracks_second_total']))
    print(f"percentage dets 2D matched in 2nd stage {100.0 * second_matched_dets2d_second_percentage:.2f}%")

    final_unmatched_percentage = (run_info['unmatched_tracks_second_total'] / (
        run_info['matched_tracks_first_total'] + run_info['unmatched_tracks_first_total']))
    print(f"percentage tracks unmatched after both stages {100.0 * final_unmatched_percentage:.2f}%")

    print(f"\n3D MOT saved in {run_info['mot_3d_file']}", end="\n\n")
    return variant, run_info


def perform_tracking_with_params(dataset, params,
                                 target_sequences: Iterable[str] = [],
                                 sequences_to_exclude: Iterable[str] = []):
    start_time = time.time()
    variant, run_info = perform_tracking_full(dataset, params,
                                              target_sequences=target_sequences,
                                              sequences_to_exclude=sequences_to_exclude)
    print(f'Variant {variant} took {(time.time() - start_time) / 60.0:.2f} mins')
    return run_info


def run_on_nuscenes():
    VERSION = "v1.0-trainval"
    mot_dataset = MOTDatasetNuScenes(work_dir=NUSCENES_WORK_DIR,
                                     det_source=input_utils.CENTER_POINT,
                                     seg_source=input_utils.MMDETECTION_CASCADE_NUIMAGES,
                                     version=VERSION)

    # if want to run on specific sequences only, add their str names here
    target_sequences: List[str] = []

    # if want to exclude specific sequences, add their str names here
    sequences_to_exclude: List[str] = []

    import os as _os
    _prof = _os.getenv("NUSC_PROFILE", "baseline").lower()
    if _prof == "relational":
        from configs.params import NUSCENES_RELATIONAL_PARAMS as _params
        from src.association import relational_integration as _ri
        _ri.set_dataset_profile("nuscenes")
        print("[nuScenes] profile: relational_perclass "
              "(learned for car+pedestrian, maha_hybrid for the rest)")
    elif _prof == "relational_byte":
        from configs.params import NUSCENES_RELATIONAL_BYTE_PARAMS as _params
        from src.association import relational_integration as _ri
        _ri.set_dataset_profile("nuscenes")
        print("[nuScenes] profile: relational_byte (A3-GA hybrid plus camera confidence tiers)")
        print("[byte_stage2] config:", _params["byte_stage2"])
    elif _prof == "relational_visual":
        from configs.params import NUSCENES_RELATIONAL_VISUAL_PARAMS as _params
        from src.association import relational_integration as _ri
        _ri.set_dataset_profile("nuscenes")
        print("[nuScenes] profile: relational_visual "
              "(A3-GA hybrid plus Stage-2 frozen-appearance shadow audit)")
    elif _prof == "relational_visual_rescue":
        from configs.params import NUSCENES_RELATIONAL_VISUAL_RESCUE_PARAMS as _params
        from src.association import relational_integration as _ri
        _ri.set_dataset_profile("nuscenes")
        print("[nuScenes] profile: relational_visual_rescue "
              "(A3-GA hybrid plus conservative Stage-2 appearance rescue)")
    elif _prof == "relational_all":
        from configs.params import NUSCENES_RELATIONAL_ALL_PARAMS as _params
        from src.association import relational_integration as _ri
        _ri.set_dataset_profile("nuscenes_all")
        print("[nuScenes] profile: relational_all "
              "(learned association for all seven evaluated classes)")
    else:
        _params = NUSCENES_BEST_PARAMS
        print("[nuScenes] profile: maha_hybrid baseline")
    _target_env = _os.getenv("NUSC_TARGET_SCENES", "").strip()
    if _target_env:
        target_sequences = [x.strip() for x in _target_env.split(",") if x.strip()]
        print(f"[nuScenes] target scenes = {target_sequences}")
    print(f"[nuScenes] first_matching_method = {_params['first_matching_method']}")
    print(f"[nuScenes] split = {SPLIT}")
    run_info = perform_tracking_with_params(
        mot_dataset, _params, target_sequences, sequences_to_exclude)
    mot_dataset.reset()


# def run_on_kitti():
#     # To reproduce our test set results run this on the TEST set

#     # To reproduce "Ours" results in Table II in the paper run this on the VAL set

#     # To reproduce "Ours (dagger)" results in Table II in the paper,
#     # change det_source to input_utils.AB3DMOT and run on the VAL set
#     mot_dataset = mot_kitti.MOTDatasetKITTI(work_dir=KITTI_WORK_DIR,
#                                             det_source=input_utils.POINTGNN_T3,
#                                             seg_source=input_utils.TRACKING_BEST)

#     # if want to run on specific sequences only, add their str names here
#     target_sequences: List[str] = []

#     # if want to exclude specific sequences, add their str names here
#     sequences_to_exclude: List[str] = []

#     perform_tracking_with_params(mot_dataset, KITTI_BEST_PARAMS, target_sequences, sequences_to_exclude)

import argparse

def run_on_kitti():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method_2d", type=str, default="tracking_best", help="2D detection method")
    parser.add_argument("--method_3d", type=str, default="pointgnn_t3", help="3D detection method")
    args = parser.parse_args()

    print(f"dets_3d_source received: {args.method_3d}")
    print(f"dets_2d_source received: {args.method_2d}")

    # Set the correct detection methods in KITTI_BEST_PARAMS
    KITTI_BEST_PARAMS["det_source"] = args.method_3d
    KITTI_BEST_PARAMS["seg_source"] = args.method_2d

    mot_dataset = mot_kitti_backup.MOTDatasetKITTI(
        work_dir=KITTI_WORK_DIR,
        det_source=args.method_3d,
        seg_source=args.method_2d
    )

    #target_sequences: List[str] = []
    target_sequences: List[str] = TRACK_VAL_SEQ
    sequences_to_exclude: List[str] = []

    perform_tracking_with_params(mot_dataset, KITTI_BEST_PARAMS, target_sequences, sequences_to_exclude)



if __name__ == "__main__":
    run_on_nuscenes()
    # run_on_kitti()
