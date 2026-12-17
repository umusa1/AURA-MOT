#!/usr/bin/env python3
from nuscenes.eval.tracking.evaluate import TrackingEval
from nuscenes.eval.common.config import config_factory
import numpy as np, os, sys

label = sys.argv[1] if len(sys.argv) > 1 else "unknown"
outdir = sys.argv[2] if len(sys.argv) > 2 else "workspace/nuscenes/eval_tmp"

import glob

results_dir = 'workspace/nuscenes/val/center_point_mmdetection_cascade_nuimages/'
candidates = glob.glob(os.path.join(results_dir, '*', 'v1.0-trainval_tracking.json'))

if not candidates:
    print(f"ERROR: No results file found for {label}")
    sys.exit(1)

if len(candidates) > 1:
    print(f"WARNING: {len(candidates)} candidate result files found on disk (stale dirs not cleaned up):")
    for c in sorted(candidates, key=os.path.getmtime):
        print(f"    mtime={os.path.getmtime(c):.0f}  {c}")

results_file = max(candidates, key=os.path.getmtime)
print(f"Using MOST RECENT file (mtime={os.path.getmtime(results_file):.0f}): {results_file}")

cfg = config_factory('tracking_nips_2019')
# DISABLED: this override replaced the official tracking_nips_2019
# worst-case values and produced non-standard (e.g. negative) AMOTP.
# cfg.metric_worst = {'amota':-1.0,'amotp':-1.0,'recall':-1.0,'motar':-1.0,
#     'gt':-1.0,'mota':-1.0,'motp':-1.0,'mt':-1.0,'ml':-1.0,'faf':-1.0,
#     'tp':-1.0,'fp':-1.0,'fn':-1.0,'ids':-1.0,'frag':-1.0,'tid':-1.0,'lgd':-1.0}
# 
nusc_eval = TrackingEval(config=cfg, result_path=results_file, eval_set='val',
    output_dir=outdir,
    nusc_version='v1.0-trainval',
    nusc_dataroot='/home/umusa/Bi-LRFusion/Bi-LRFusion/data/nuscenes', verbose=False)

metrics, metric_data_list = nusc_eval.evaluate()
import json
os.makedirs(outdir, exist_ok=True)
_summary = metrics.serialize()
_summary['_label'] = label
_summary['_results_file'] = results_file
with open(os.path.join(outdir, 'metrics_summary.json'), 'w') as _f:
    json.dump(_summary, _f, indent=2)
print('WROTE', os.path.join(outdir, 'metrics_summary.json'))

print(f'=== {label} ===')
print(f'AMOTA: {metrics.serialize()["amota"]:.4f}')
print(f'AMOTP: {metrics.serialize()["amotp"]:.4f}')
print(f'IDS:   {int(metrics.serialize()["ids"])}')

# Access per-class metrics correctly
class_names = ['bicycle', 'bus', 'car', 'motorcycle', 'pedestrian', 'trailer', 'truck']
for cls in class_names:
    try:
        md = metric_data_list[cls]
        mota = np.array(md.get_metric('mota'))
        if not np.all(np.isnan(mota)):
            best_idx = np.nanargmax(mota)
            ids = md.get_metric('ids')[best_idx]
            print(f'  {cls}: MOTA={np.nanmax(mota):.4f} IDS={int(ids)}')
        else:
            print(f'  {cls}: MOTA=nan IDS=nan')
    except Exception as e:
        print(f'  {cls}: ERROR - {e}')

lm = metrics.serialize()['label_metrics']
print('--- official (max_recall_ind) vs np.nanmax ---')
for cls in ['car', 'pedestrian']:
    md = metric_data_list[cls]
    off = lm['mota'][cls]
    opt = float(np.nanmax(md.get_metric('mota')))
    print(f'{cls}: official={off:.4f}  nanmax={opt:.4f}  '
          f'amota={lm["amota"][cls]:.4f}  amotp={lm["amotp"][cls]:.4f}')
