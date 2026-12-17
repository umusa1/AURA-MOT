#!/usr/bin/env python3
"""
Reusable NuScenes tracking evaluator.
Saves full per-class results to JSON so future reads are just `cat`.

Usage:
    python3 eval_nuscenes.py --results_dir workspace/nuscenes/val/center_point_mmdetection_cascade_nuimages/
    python3 eval_nuscenes.py --results_file path/to/v1.0-trainval_tracking.json --tag my_experiment
"""

import argparse
import json
import os
import numpy as np
from pathlib import Path
from nuscenes.eval.tracking.evaluate import TrackingEval
from nuscenes.eval.common.config import config_factory

NUSC_DATAROOT = '/home/umusa/Bi-LRFusion/Bi-LRFusion/data/nuscenes'
NUSC_VERSION  = 'v1.0-trainval'
EVAL_SET      = 'val'
OUTPUT_BASE   = 'experiments/eval_cache'


def find_latest_results(results_dir: str) -> str:
    """Find the most recently modified v1.0-trainval_tracking.json in results_dir."""
    candidates = list(Path(results_dir).rglob('v1.0-trainval_tracking.json'))
    if not candidates:
        raise FileNotFoundError(f"No v1.0-trainval_tracking.json found under {results_dir}")
    latest = max(candidates, key=lambda p: p.stat().st_mtime)
    return str(latest)


def run_eval(results_file: str, tag: str, output_dir: str) -> dict:
    cfg = config_factory('tracking_nips_2019')
    cfg.metric_worst = {k: -1.0 for k in
        ['amota','amotp','recall','motar','gt','mota','motp',
         'mt','ml','faf','tp','fp','fn','ids','frag','tid','lgd']}

    nusc_eval = TrackingEval(
        config=cfg,
        result_path=results_file,
        eval_set=EVAL_SET,
        output_dir=output_dir,
        nusc_version=NUSC_VERSION,
        nusc_dataroot=NUSC_DATAROOT,
        verbose=False
    )
    metrics, metric_data_list = nusc_eval.evaluate()
    s = metrics.serialize()

    # Build per-class summary
    per_class = {}
    for cls_name, md in metric_data_list.md.items():
        mota_vals = np.array(md.mota)
        ids_vals  = np.array(md.ids)
        if np.all(np.isnan(mota_vals)):
            continue
        best_idx  = int(np.nanargmax(mota_vals))
        per_class[cls_name] = {
            'mota': round(float(np.nanmax(mota_vals)) * 100, 2),
            'ids':  int(ids_vals[best_idx])
        }

    result = {
        'tag':    tag,
        'file':   results_file,
        'amota':  round(float(s['amota']), 4),
        'amotp':  round(float(s['amotp']), 4),
        'ids':    int(s['ids']),
        'per_class': per_class
    }

    # Save to JSON
    out_path = Path(output_dir) / 'per_class_results.json'
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, 'w') as f:
        json.dump(result, f, indent=2)
    print(f"Results saved to: {out_path}")

    return result


def print_results(result: dict):
    print(f"\n=== {result['tag']} ===")
    print(f"AMOTA: {result['amota']:.4f}")
    print(f"AMOTP: {result['amotp']:.4f}")
    print(f"IDS:   {result['ids']}")
    print()
    print(f"{'Class':<20} {'MOTA':>8}  {'IDS':>6}")
    print("-" * 38)
    # Sort: car and pedestrian first, then rest alphabetically
    priority = ['car', 'pedestrian']
    classes  = priority + sorted(k for k in result['per_class'] if k not in priority)
    for cls in classes:
        if cls not in result['per_class']:
            continue
        v = result['per_class'][cls]
        print(f"  {cls:<18} {v['mota']:>7.2f}%  {v['ids']:>6}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--results_file', type=str, default=None,
                        help='Direct path to v1.0-trainval_tracking.json')
    parser.add_argument('--results_dir',  type=str, default=None,
                        help='Directory to search for latest tracking results')
    parser.add_argument('--tag',          type=str, default='experiment',
                        help='Label for this experiment')
    parser.add_argument('--output_dir',   type=str, default=None,
                        help='Where to save per_class_results.json')
    args = parser.parse_args()

    if args.results_file:
        results_file = args.results_file
    elif args.results_dir:
        results_file = find_latest_results(args.results_dir)
        print(f"Found: {results_file}")
    else:
        # Default: find latest in standard location
        results_file = find_latest_results(
            'workspace/nuscenes/val/center_point_mmdetection_cascade_nuimages/')

    output_dir = args.output_dir or os.path.join(
        OUTPUT_BASE, args.tag.replace(' ', '_'))

    result = run_eval(results_file, args.tag, output_dir)
    print_results(result)


if __name__ == '__main__':
    import warnings
    warnings.filterwarnings('ignore')
    main()