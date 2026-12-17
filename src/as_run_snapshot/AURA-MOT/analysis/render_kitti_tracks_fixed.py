#!/usr/bin/env python3
import os, glob, argparse, cv2, numpy as np
from collections import defaultdict, deque

# ---------- KITTI calib + 3D->2D ----------
def read_kitti_calib(calib_file):
    P2 = None
    with open(calib_file, "r") as f:
        for ln in f:
            if ln.startswith("P2:"):
                vals = [float(x) for x in ln.split(":")[1].strip().split()]
                P2 = np.array(vals, dtype=np.float32).reshape(3, 4)
                break
    if P2 is None:
        raise RuntimeError(f"P2 not found in calib: {calib_file}")
    return P2

def compute_corners_3d(dim, loc, ry):
    h, w, l = dim
    x = np.array([ l/2,  l/2, -l/2, -l/2,  l/2,  l/2, -l/2, -l/2 ])
    y = np.array([  0,    0,    0,    0,   -h,   -h,   -h,   -h  ])
    z = np.array([ w/2, -w/2, -w/2,  w/2,  w/2, -w/2, -w/2,  w/2 ])
    R = np.array([[ np.cos(ry), 0, np.sin(ry)],
                  [          0, 1,          0],
                  [-np.sin(ry), 0, np.cos(ry)]], dtype=np.float32)
    corners = (R @ np.vstack((x, y, z))) + np.array(loc, dtype=np.float32).reshape(3,1)
    return corners  # 3x8

def project_to_image(pts_3d, P):
    n = pts_3d.shape[1]
    pts_h = np.vstack((pts_3d, np.ones((1, n), dtype=np.float32)))  # 4xN
    uvw = P @ pts_h
    z = uvw[2]
    uv = uvw[:2] / np.clip(z, 1e-6, None)
    return uv.T, z  # (N,2), (N,)

# ---------- Utils ----------
EDGES = [(0,1),(1,2),(2,3),(3,0),(4,5),(5,6),(6,7),(7,4),(0,4),(1,5),(2,6),(3,7)]

def draw_text_bg(img, text, org, fg=(255,255,255), bg=(0,0,0)):
    font = cv2.FONT_HERSHEY_SIMPLEX; fs=0.5; th=1
    (w,h), _ = cv2.getTextSize(text, font, fs, th)
    x,y = org
    cv2.rectangle(img, (x, y-h-4), (x+w+4, y+2), bg, -1, cv2.LINE_AA)
    cv2.putText(img, text, (x+2, y-2), font, fs, fg, th, cv2.LINE_AA)

def id_to_color(tid):
    rng = np.random.default_rng(seed=tid + 23)
    return tuple(int(x) for x in rng.integers(64, 255, size=3))

# ---------- Results parsing ----------
def parse_kitti_tracking_result(result_path):
    from collections import defaultdict
    per_frame = defaultdict(list)
    with open(result_path, "r") as f:
        for line in f:
            p = line.strip().split()
            if len(p) < 17:
                continue
            fr = int(float(p[0])); tid = int(float(p[1])); cls = p[2]
            xl, yt, xr, yb = map(float, p[6:10])
            h,w,l = map(float, p[10:13])
            X,Y,Z = map(float, p[13:16])
            ry = float(p[16])
            score = float(p[17]) if len(p) >= 18 else 1.0
            per_frame[fr].append({
                "track_id": tid, "class": cls, "bbox": (xl, yt, xr, yb),
                "dim": (h,w,l), "loc": (X,Y,Z), "ry": ry, "score": score
            })
    return per_frame

# ---------- Drawing with robust clipping ----------
def draw_cuboid_clipped(img, corners_2d, depths, color, z_min, max_len_px):
    H, W = img.shape[:2]
    roi = (0, 0, W-1, H-1)

    def finite(pt):
        return np.isfinite(pt[0]) and np.isfinite(pt[1])

    ok = True
    for d in depths:
        if not np.isfinite(d) or d < z_min:
            ok = False; break
    if not ok:
        return False

    pts = corners_2d.astype(np.float32)
    for i, j in EDGES:
        p1 = (float(pts[i,0]), float(pts[i,1]))
        p2 = (float(pts[j,0]), float(pts[j,1]))
        if not (finite(p1) and finite(p2)):
            continue
        ret, q1, q2 = cv2.clipLine(roi, (int(round(p1[0])), int(round(p1[1]))),
                                        (int(round(p2[0])), int(round(p2[1]))))
        if not ret:
            continue
        if (q1[0]-q2[0])**2 + (q1[1]-q2[1])**2 > max_len_px**2:
            continue
        cv2.line(img, q1, q2, color, 2, cv2.LINE_AA)
    return True

# ---------- Main render ----------
def render_sequence(images_dir, result_file, calib_file, out_path,
                    fps=10, min_score=0.0, trail_len=25, class_filter=None,
                    draw_mode="cuboid", z_min=1.0, max_line_len_px=2500,
                    trail_jump_thresh=120, trail_gap=2,  # 🔧 new param
                    start=None, end=None):

    P2 = read_kitti_calib(calib_file)
    per_frame = parse_kitti_tracking_result(result_file)

    frames = sorted(glob.glob(os.path.join(images_dir, "*.png")) or
                    glob.glob(os.path.join(images_dir, "*.jpg")))
    if not frames:
        raise FileNotFoundError(f"No frames in {images_dir}")
    if start is not None or end is not None:
        s = 0 if start is None else start
        e = len(frames)-1 if end is None else end
        frames = frames[s:e+1]

    H, W = cv2.imread(frames[0]).shape[:2]
    vw = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    if not vw.isOpened():
        raise RuntimeError("VideoWriter failed to open")

    # 🔧 trails & last_seen: do not connect if frame gap is large
    trails = defaultdict(lambda: deque(maxlen=max(trail_len, 0)))
    last_seen = {}  # track_id -> last frame index
    draw_trails = trail_len > 0
    jump2 = trail_jump_thresh * trail_jump_thresh

    for frame_path in frames:
        img = cv2.imread(frame_path)
        base = os.path.splitext(os.path.basename(frame_path))[0]
        try: fr_id = int(base)
        except: fr_id = None
        items = per_frame.get(fr_id, []) if fr_id is not None else []
        active = 0
        active_ids = set()

        for it in items:
            if it["score"] < min_score:
                continue
            if class_filter and it["class"] not in class_filter:
                continue

            tid = it["track_id"]
            active_ids.add(tid)
            color = id_to_color(tid)
            xl, yt, xr, yb = it["bbox"]
            valid2d = (xr > xl) and (yb > yt)

            if not valid2d:
                corners3d = compute_corners_3d(it["dim"], it["loc"], it["ry"])
                uv, z = project_to_image(corners3d, P2)
                ok = draw_cuboid_clipped(img, uv, z, color, z_min, max_line_len_px)
                if not ok:
                    continue
                xl = max(0, np.min(uv[:,0])); xr = min(W-1, np.max(uv[:,0]))
                yt = max(0, np.min(uv[:,1])); yb = min(H-1, np.max(uv[:,1]))

            if xr > xl and yb > yt:
                p1 = (int(xl), int(yt)); p2 = (int(xr), int(yb))
                cv2.rectangle(img, p1, p2, color, 2, cv2.LINE_AA)
                label = f"{it['class']}-{tid}  {it['score']:.2f}"
                draw_text_bg(img, label, (p1[0], max(p1[1]-6, 12)))

                cx, cy = int((p1[0]+p2[0])//2), int((p1[1]+p2[1])//2)

                # 🔧 TRAIL logic (skip entirely if disabled)
                if draw_trails:
                    q = trails[tid]

                    # clear if temporal gap too large
                    prev_fr = last_seen.get(tid)
                    if prev_fr is not None and fr_id is not None and (fr_id - prev_fr) > trail_gap:
                        q.clear()

                    # clear if spatial jump too large
                    if len(q) and ((cx - q[-1][0])**2 + (cy - q[-1][1])**2) > jump2:
                        q.clear()

                    q.append((cx, cy))
                    last_seen[tid] = fr_id

                    # draw polyline
                    if len(q) > 1:
                        cv2.polylines(img, [np.array(q, dtype=np.int32)],
                                      isClosed=False, color=color, thickness=2, lineType=cv2.LINE_AA)

                active += 1

        draw_text_bg(img, f"Frame {fr_id:06d}  Active tracks: {active}", (10, H-12))
        vw.write(img)

    vw.release()
    print(f"[OK] Saved: {out_path}")

def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--images_dir", required=True)
    ap.add_argument("--result_file", required=True)
    ap.add_argument("--calib_file", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--min_score", type=float, default=0.0)
    ap.add_argument("--trail_len", type=int, default=25,
                    help="Number of past centers to draw. Use 0 to disable trails.")  # 🔧
    ap.add_argument("--class_filter", type=str, default="")
    ap.add_argument("--draw_mode", choices=["cuboid","rect"], default="cuboid")
    ap.add_argument("--z_min", type=float, default=1.0)
    ap.add_argument("--max_line_len_px", type=int, default=2500)
    ap.add_argument("--trail_jump", type=int, default=120,
                    help="Clear trail if a single-frame jump exceeds this (pixels).")
    ap.add_argument("--trail_gap", type=int, default=2,   # 🔧
                    help="Clear trail if same ID not seen for > this many frames.")
    ap.add_argument("--start", type=int, default=None)
    ap.add_argument("--end", type=int, default=None)
    args = ap.parse_args()
    classes = None if not args.class_filter.strip() else [c.strip() for c in args.class_filter.split(",")]

    render_sequence(args.images_dir, args.result_file, args.calib_file, args.out,
                    args.fps, args.min_score, args.trail_len, classes, args.draw_mode,
                    args.z_min, args.max_line_len_px, args.trail_jump, args.trail_gap,
                    args.start, args.end)

if __name__ == "__main__":
    main()
