#!/usr/bin/env python3
import os, glob, argparse, cv2, numpy as np
from collections import defaultdict, deque

# ---------- KITTI calib + 3D->2D ----------
def read_kitti_calib(calib_file):
    mats = {}
    with open(calib_file, "r") as f:
        for ln in f:
            if ":" not in ln: continue
            k, vals = ln.split(":", 1)
            data = np.array([float(x) for x in vals.strip().split()], dtype=np.float32)
            if k.strip().startswith("P"):
                mats[k.strip()] = data.reshape(3, 4)
            else:
                mats[k.strip()] = data
    if "P2" not in mats:
        raise RuntimeError(f"P2 not found in calib: {calib_file}")
    return mats["P2"]

def compute_corners_3d(dim, loc, ry):
    # dim: (h,w,l), loc: (X,Y,Z) bottom center in camera coords, ry: yaw around Y
    h, w, l = dim
    x_c = np.array([ l/2,  l/2, -l/2, -l/2,  l/2,  l/2, -l/2, -l/2 ])
    y_c = np.array([  0,    0,    0,    0,   -h,   -h,   -h,   -h  ])
    z_c = np.array([ w/2, -w/2, -w/2,  w/2,  w/2, -w/2, -w/2,  w/2 ])
    R = np.array([[ np.cos(ry), 0, np.sin(ry)],
                  [          0, 1,          0],
                  [-np.sin(ry), 0, np.cos(ry)]], dtype=np.float32)
    corners = R @ np.vstack((x_c, y_c, z_c))
    corners = corners + np.array(loc, dtype=np.float32).reshape(3,1)
    return corners  # 3x8

def project_to_image(pts_3d, P):
    # pts_3d: 3xN, P: 3x4
    n = pts_3d.shape[1]
    pts_3d_h = np.vstack((pts_3d, np.ones((1, n), dtype=np.float32)))  # 4xN
    uvw = P @ pts_3d_h  # 3xN
    uv = uvw[:2] / np.clip(uvw[2], 1e-6, None)
    return uv.T, uvw[2]  # (N,2), (N,)

def draw_projected_box3d(img, corners_2d, color, thickness=2):
    c = corners_2d.astype(int)
    # 4 bottom: 0-1-2-3-0, 4 top: 4-5-6-7-4, and verticals: 0-4,1-5,2-6,3-7
    edges = [(0,1),(1,2),(2,3),(3,0),(4,5),(5,6),(6,7),(7,4),(0,4),(1,5),(2,6),(3,7)]
    for i,j in edges:
        cv2.line(img, tuple(c[i]), tuple(c[j]), color, thickness, cv2.LINE_AA)

# ---------- Results parsing ----------
def parse_kitti_tracking_result(result_path):
    per_frame = defaultdict(list)
    invalid2d = 0; total = 0
    with open(result_path, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 17:  # need dims+loc+ry at least
                continue
            fr = int(float(parts[0])); tid = int(float(parts[1])); cls = parts[2]
            xl, yt, xr, yb = map(float, parts[6:10])
            h,w,l = map(float, parts[10:13])
            X,Y,Z = map(float, parts[13:16])
            ry = float(parts[16])
            score = float(parts[17]) if len(parts) >= 18 else 1.0

            per_frame[fr].append({
                "track_id": tid, "class": cls, "bbox": (xl, yt, xr, yb),
                "dim": (h,w,l), "loc": (X,Y,Z), "ry": ry, "score": score
            })
            total += 1
            if xr <= xl or yb <= yt: invalid2d += 1
    return per_frame, {"total": total, "invalid2d": invalid2d}

def id_to_color(tid):
    rng = np.random.default_rng(seed=tid + 23)
    return tuple(int(x) for x in rng.integers(64, 255, size=3))

def draw_text_bg(img, text, org, fg=(255,255,255), bg=(0,0,0)):
    font = cv2.FONT_HERSHEY_SIMPLEX; fs=0.5; th=1
    (w,h), _ = cv2.getTextSize(text, font, fs, th)
    x,y = org
    cv2.rectangle(img, (x, y-h-4), (x+w+4, y+2), bg, -1, cv2.LINE_AA)
    cv2.putText(img, text, (x+2, y-2), font, fs, fg, th, cv2.LINE_AA)

def render_sequence(images_dir, result_file, calib_file, out_path,
                    fps=10, min_score=0.0, trail_len=20, class_filter=None,
                    draw_mode="cuboid", start_idx=None, end_idx=None):
    P2 = read_kitti_calib(calib_file)
    per_frame, stats = parse_kitti_tracking_result(result_file)

    frames = sorted(glob.glob(os.path.join(images_dir, "*.png")) or
                    glob.glob(os.path.join(images_dir, "*.jpg")))
    if not frames: raise FileNotFoundError(f"No frames in {images_dir}")
    if start_idx is not None or end_idx is not None:
        s = 0 if start_idx is None else start_idx
        e = len(frames)-1 if end_idx is None else end_idx
        frames = frames[s:e+1]

    H,W = cv2.imread(frames[0]).shape[:2]
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    if not writer.isOpened(): raise RuntimeError("VideoWriter failed")

    trails = defaultdict(lambda: deque(maxlen=trail_len))

    if stats["total"]>0 and stats["invalid2d"]/stats["total"]>0.9:
        print("[INFO] Rendering from 3D via projection (most 2D boxes are invalid).")

    for frame_path in frames:
        img = cv2.imread(frame_path)
        base = os.path.splitext(os.path.basename(frame_path))[0]
        try: fr_id = int(base)
        except: fr_id = None

        items = per_frame.get(fr_id, []) if fr_id is not None else []
        active = 0

        for it in items:
            if it["score"] < min_score: continue
            if class_filter and it["class"] not in class_filter: continue

            color = id_to_color(it["track_id"])
            xl, yt, xr, yb = it["bbox"]
            valid2d = (xr > xl) and (yb > yt)

            if not valid2d:
                # project 3D cuboid + derive a 2D rect
                corners = compute_corners_3d(it["dim"], it["loc"], it["ry"])
                if np.any(corners[2,:] <= 0):   # behind camera -> skip
                    continue
                proj, depths = project_to_image(corners, P2)
                # keep only points with positive depth
                m = depths > 0.1
                if m.sum() < 4: continue
                if draw_mode == "cuboid":
                    draw_projected_box3d(img, proj, color, 2)
                # rect for label placement
                xl = max(0, np.min(proj[:,0])); xr = min(W-1, np.max(proj[:,0]))
                yt = max(0, np.min(proj[:,1])); yb = min(H-1, np.max(proj[:,1]))

            # draw 2D rect (either original or from projection)
            if xr > xl and yb > yt:
                p1 = (int(xl), int(yt)); p2 = (int(xr), int(yb))
                cv2.rectangle(img, p1, p2, color, 2, cv2.LINE_AA)
                label = f"{it['class']}-{it['track_id']}  {it['score']:.2f}"
                draw_text_bg(img, label, (p1[0], max(p1[1]-6, 12)))
                cx, cy = int((p1[0]+p2[0])//2), int((p1[1]+p2[1])//2)
            else:
                # very degenerate; drop
                continue

            trails[it["track_id"]].append((cx, cy))
            pts = list(trails[it["track_id"]])
            for i in range(1, len(pts)):
                cv2.line(img, pts[i-1], pts[i], color, 2, cv2.LINE_AA)
            active += 1

        draw_text_bg(img, f"Frame {fr_id:06d}  Active tracks: {active}", (10, H-12))
        writer.write(img)

    writer.release()
    print(f"[OK] Saved: {out_path}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images_dir", required=True)
    ap.add_argument("--result_file", required=True)
    ap.add_argument("--calib_file", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--min_score", type=float, default=0.0)
    ap.add_argument("--trail_len", type=int, default=20)
    ap.add_argument("--class_filter", type=str, default="")
    ap.add_argument("--draw_mode", choices=["cuboid","rect"], default="cuboid")
    ap.add_argument("--start", type=int, default=None)
    ap.add_argument("--end", type=int, default=None)
    args = ap.parse_args()
    classes = None if not args.class_filter.strip() else [c.strip() for c in args.class_filter.split(",")]

    render_sequence(args.images_dir, args.result_file, args.calib_file, args.out,
                    args.fps, args.min_score, args.trail_len, classes,
                    args.draw_mode, args.start, args.end)

if __name__ == "__main__":
    main()
