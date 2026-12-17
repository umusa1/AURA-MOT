#!/usr/bin/env python3
"""Evaluate one nuScenes scene with the official devkit.

Scopes the official val split down to a single scene by patching
create_splits_scenes, and filters the results file to match.
"""
import json, os, sys, tempfile
import nuscenes.eval.common.loaders as _loaders
from nuscenes import NuScenes
from nuscenes.eval.tracking.evaluate import TrackingEval
from nuscenes.eval.common.config import config_factory
from configs.local_variables import NUSCENES_DATA_DIR

DATAROOT = NUSCENES_DATA_DIR
VERSION = 'v1.0-trainval'
_NUSC = None

def _nusc():
    global _NUSC
    if _NUSC is None:
        _NUSC = NuScenes(version=VERSION, dataroot=DATAROOT, verbose=False)
    return _NUSC

def scene_sample_tokens(scene_name):
    n = _nusc()
    sc = next(s for s in n.scene if s['name'] == scene_name)
    toks, t = [], sc['first_sample_token']
    while t:
        toks.append(t)
        t = n.get('sample', t)['next']
    return toks

def evaluate_scene(results_file, scene_name, output_dir):
    toks = set(scene_sample_tokens(scene_name))
    full = json.load(open(results_file))
    sub = {k: v for k, v in full['results'].items() if k in toks}
    missing = toks - set(sub)
    if missing:
        raise RuntimeError(f'{scene_name}: {len(missing)} sample tokens absent from results')

    tmp = tempfile.NamedTemporaryFile('w', suffix='.json', delete=False)
    json.dump({'results': sub, 'meta': full['meta']}, tmp)
    tmp.close()

    orig = _loaders.create_splits_scenes
    _loaders.create_splits_scenes = lambda: {'val': [scene_name]}
    try:
        ev = TrackingEval(config=config_factory('tracking_nips_2019'),
                          result_path=tmp.name, eval_set='val',
                          output_dir=output_dir, nusc_version=VERSION,
                          nusc_dataroot=DATAROOT, verbose=False)
        metrics, _ = ev.evaluate()
    finally:
        _loaders.create_splits_scenes = orig
        os.unlink(tmp.name)

    s = metrics.serialize()
    lm = s['label_metrics']
    g = lambda m, c: lm.get(m, {}).get(c)
    def num(v):
        return None if v is None or v != v else float(v)
    return {
        'scene': scene_name,
        'mota_car': num(g('mota', 'car')),
        'mota_ped': num(g('mota', 'pedestrian')),
        'ids_car': int(num(g('ids', 'car')) or 0),
        'ids_ped': int(num(g('ids', 'pedestrian')) or 0),
        'amota_car': num(g('amota', 'car')),
        'amota_ped': num(g('amota', 'pedestrian')),
        'amota_all': num(s.get('amota')),
    }

if __name__ == '__main__':
    print(json.dumps(evaluate_scene(sys.argv[1], sys.argv[2], sys.argv[3]), indent=2))
