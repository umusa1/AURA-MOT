import sys, glob, os
from pathlib import Path
sys.path.insert(0, '.')
import adaptive_tuning as A

WD = ('workspace/training/centerpoint_yolo12_yolo12_val/training/'
      'centerpoint_yolo12_yolo12_val')

ARMS = [
    ('baseline',   'kf_maha_hybrid_0.1_0.3_a5_12_h2_3_2d_age_5_12_chi2_7.815_bt_ON_mlpc_[0.6_0.75]_cleaning_0_3d'),
    ('maha_only',  'chi2_7.815_bt_ON_mlpc_[1.0_1.0]_cleaning_0_3d'),
    ('bev_only',   'chi2_7.815_bt_ON_mlpc_[0.0_0.0]_cleaning_0_3d'),
    ('bev_nogate', 'chi2_1000000.0_bt_ON_mlpc_[0.0_0.0]_cleaning_0_3d'),
    ('no_rescue',  'chi2_7.815_bt_OFF_mlpc_[0.6_0.75]_cleaning_0_3d'),
]

print(f"{'arm':<14}{'MOTA_car':>10}{'IDS_car':>9}{'MOTA_ped':>10}{'IDS_ped':>9}")
print('-'*52)
for name, suffix in ARMS:
    cands = [d for d in glob.glob(os.path.join(WD, '*_cleaning_0_3d'))
             if os.path.basename(d).endswith(suffix)]
    if len(cands) != 1:
        print(f"{name:<14}  ERROR: {len(cands)} folders matched")
        for c in cands:
            print('      ', os.path.basename(c))
        continue
    run_name = f"abl_{name}"
    ok, n = A.copy_results_to_ab3dmot(Path(cands[0]), run_name, A.CFG)
    if not ok or n != 5:
        print(f"{name:<14}  ERROR: copied {n} files"); continue
    rc, out, err = A.run_cmd(A.make_eval_cmd(run_name, A.CFG),
                             cwd=A.CFG['evaluator_dir'])
    if rc != 0:
        print(f"{name:<14}  EVAL FAILED: {(out+err)[:200]}"); continue
    m = A.parse_eval_output(run_name, A.CFG)
    if m is None:
        print(f"{name:<14}  PARSE FAILED"); continue
    mc = f"{m['mota_car']:.2f}" if m['mota_car'] is not None else '--'
    mp = f"{m['mota_ped']:.2f}" if m['mota_ped'] is not None else '--'
    print(f"{name:<14}{mc:>10}{m['ids_car']:>9}{mp:>10}{m['ids_ped']:>9}")
