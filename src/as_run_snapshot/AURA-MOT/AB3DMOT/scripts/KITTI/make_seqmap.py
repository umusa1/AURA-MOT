# save as make_seqmap_0016_0020.py and run: python make_seqmap_0016_0020.py
import os
gt_label_dir = os.path.join('.', 'label')   # ./scripts/KITTI/label
seqs = ['0016','0017','0018','0019','0020']

lines = []
for seq in seqs:
    path = os.path.join(gt_label_dir, f'{seq}.txt')
    if not os.path.isfile(path):
        raise FileNotFoundError(f'GT file missing: {path}')
    last = -1
    with open(path,'r') as f:
        for ln in f:
            ln = ln.strip()
            if not ln: 
                continue
            frame = int(float(ln.split()[0]))  # first column = frame index
            if frame > last: last = frame
    # seqmap format: "<seq> empty <start> <end>", end is inclusive
    lines.append(f'{seq} empty {0:06d} {last:06d}')

out_path = 'evaluate_tracking.seqmap.val'  # overwrite or write a new name if you prefer
with open(out_path, 'w') as f:
    f.write('\n'.join(lines) + '\n')

print('Wrote', out_path)
for L in lines: print('  ', L)
