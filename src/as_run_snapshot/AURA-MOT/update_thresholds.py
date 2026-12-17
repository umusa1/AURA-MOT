#!/usr/bin/env python3
import sys, re

mode = sys.argv[1]

with open('configs/params.py', 'r') as f:
    c = f.read()

if mode == 'chi2':
    chi2 = sys.argv[2]
    c = re.sub(r'NUSCENES_BEST_PARAMS\["chi2_gate"\] = [\d.]+',
               f'NUSCENES_BEST_PARAMS["chi2_gate"] = {chi2}', c)
    print(f'Updated: chi2={chi2}')
else:
    car = sys.argv[1]
    ped = sys.argv[2]
    c = re.sub(r'thresholds_per_class=\{1: -[\d.]+', f'thresholds_per_class={{1: {car}', c)
    c = re.sub(r'2: -[\d.]+,   # pedestrian', f'2: {ped},   # pedestrian', c)
    print(f'Updated: car={car} ped={ped}')

with open('configs/params.py', 'w') as f:
    f.write(c)
