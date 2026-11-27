#!/usr/bin/env python3
"""Evaluate a tagged subset of nuScenes val scenes with the official devkit."""
import json, os, sys, tempfile
import nuscenes.eval.common.loaders as _loaders
from nuscenes import NuScenes
from nuscenes.eval.tracking.evaluate import TrackingEval
from nuscenes.eval.common.config import config_factory
from nuscenes.utils.splits import create_splits_scenes

DATAROOT = '/home/umusa/Bi-LRFusion/Bi-LRFusion/data/nuscenes'
VERSION  = 'v1.0-trainval'
_NUSC = None
def nusc():
    global _NUSC
    if _NUSC is None:
        _NUSC = NuScenes(version=VERSION, dataroot=DATAROOT, verbose=False)
    return _NUSC

def scenes_with_tag(tag):
    val = set(create_splits_scenes()['val'])
    return [s['name'] for s in nusc().scene
            if s['name'] in val and tag.lower() in s['description'].lower()]

def sample_tokens(names):
    n = nusc(); toks = []
    for sc in n.scene:
        if sc['name'] not in names: continue
        t = sc['first_sample_token']
        while t:
            toks.append(t); t = n.get('sample', t)['next']
    return set(toks)

def evaluate_subset(results_file, names, outdir):
    toks = sample_tokens(names)
    full = json.load(open(results_file))
    sub = {k: v for k, v in full['results'].items() if k in toks}
    miss = toks - set(sub)
    if miss:
        raise RuntimeError(f'{len(miss)} sample tokens absent from results')
    tmp = tempfile.NamedTemporaryFile('w', suffix='.json', delete=False)
    json.dump({'results': sub, 'meta': full['meta']}, tmp); tmp.close()
    orig = _loaders.create_splits_scenes
    _loaders.create_splits_scenes = lambda: {'val': list(names)}
    try:
        ev = TrackingEval(config=config_factory('tracking_nips_2019'),
                          result_path=tmp.name, eval_set='val', output_dir=outdir,
                          nusc_version=VERSION, nusc_dataroot=DATAROOT, verbose=False)
        metrics, _ = ev.evaluate()
    finally:
        _loaders.create_splits_scenes = orig; os.unlink(tmp.name)
    s = metrics.serialize(); lm = s['label_metrics']
    g = lambda m, c: lm.get(m, {}).get(c)
    return dict(n_scenes=len(names), n_frames=len(toks),
                amota=s.get('amota'), amotp=s.get('amotp'), ids=s.get('ids'),
                amota_car=g('amota','car'), mota_car=g('mota','car'), ids_car=g('ids','car'),
                amota_ped=g('amota','pedestrian'), mota_ped=g('mota','pedestrian'),
                ids_ped=g('ids','pedestrian'))

if __name__ == '__main__':
    import glob
    rf = sorted(glob.glob('workspace/nuscenes/val/center_point_mmdetection_cascade_nuimages/*/v1.0-trainval_tracking.json'))
    if len(rf) != 1:
        print(f'ERROR: {len(rf)} results files found'); sys.exit(1)
    print('results:', rf[0].split('/')[-2][:70], '\n')
    allv = sorted(create_splits_scenes()['val'])
    hdr = f"{'subset':<14}{'scn':>5}{'AMOTA':>8}{'AMOTP':>8}{'Car MOTA':>10}{'Ped MOTA':>10}{'IDS':>7}"
    print(hdr); print('-'*len(hdr))
    for label, names in [('all val', allv)] + [(t, scenes_with_tag(t))
                          for t in ('rain','night','construction','intersection')]:
        if not names: continue
        try:
            r = evaluate_subset(rf[0], names, f'/tmp/eval_{label.replace(" ","_")}')
            f = lambda v: f'{v:.4f}' if v is not None and v == v else '--'
            print(f"{label:<14}{r['n_scenes']:>5}{f(r['amota']):>8}{f(r['amotp']):>8}"
                  f"{f(r['mota_car']):>10}{f(r['mota_ped']):>10}{int(r['ids'] or 0):>7}")
        except Exception as e:
            print(f'{label:<14}  ERROR: {e}')
