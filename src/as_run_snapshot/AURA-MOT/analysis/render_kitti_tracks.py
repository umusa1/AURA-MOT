# #!/usr/bin/env python3
# import os, glob, argparse, cv2, numpy as np
# from collections import defaultdict, deque

# # ---- Helpers --------------------------------------------------------------

# def parse_kitti_tracking_result(result_path):
#     """
#     Parses KITTI tracking result file.
#     Expected columns (standard): 
#       0:frame 1:track_id 2:type 3:trunc 4:occ 5:alpha 
#       6:bb_left 7:bb_top 8:bb_right 9:bb_bottom
#       10:dim_h 11:dim_w 12:dim_l 13:loc_x 14:loc_y 15:loc_z
#       16:rot_y [17:score (optional)]
#     Returns dict[frame] -> list of dicts
#     """
#     per_frame = defaultdict(list)
#     with open(result_path, "r") as f:
#         for line in f:
#             parts = line.strip().split()
#             if len(parts) < 17:
#                 # Some exporters omit dims/3D; we mostly need 2D + ids
#                 # Try to skip lines that don't have 2D bbox
#                 if len(parts) < 10:
#                     continue
#             fr = int(float(parts[0]))
#             tid = int(float(parts[1]))
#             cls = parts[2]
#             # 2D box:
#             xl, yt, xr, yb = map(float, parts[6:10])
#             score = float(parts[17]) if len(parts) >= 18 else 1.0
#             item = {
#                 "track_id": tid,
#                 "class": cls,
#                 "bbox": (xl, yt, xr, yb),
#                 "score": score,
#             }
#             # store optional 3D fields if present
#             if len(parts) >= 17:
#                 item["h"], item["w"], item["l"] = map(float, parts[10:13])
#                 item["X"], item["Y"], item["Z"] = map(float, parts[13:16])
#                 item["ry"] = float(parts[16])
#             per_frame[fr].append(item)
#     return per_frame

# def id_to_color(tid):
#     # deterministic pleasant color from ID
#     rng = np.random.default_rng(seed=tid + 12345)
#     c = rng.integers(64, 255, size=3, dtype=np.uint8)
#     return (int(c[0]), int(c[1]), int(c[2]))

# def draw_text_bg(img, text, org, fg=(255,255,255), bg=(0,0,0)):
#     font = cv2.FONT_HERSHEY_SIMPLEX
#     fs = 0.5; th = 1
#     (w,h), _ = cv2.getTextSize(text, font, fs, th)
#     x,y = org
#     cv2.rectangle(img, (x, y-h-4), (x+w+4, y+2), bg, -1, cv2.LINE_AA)
#     cv2.putText(img, text, (x+2, y-2), font, fs, fg, th, cv2.LINE_AA)

# # ---- Optional: 3D projection stubs ---------------------------------------
# # If later you want 3D wireframes, plug in your existing calib/box-projection
# # utilities here and set DRAW_3D = True.

# DRAW_3D = False

# # ---- Main renderer --------------------------------------------------------

# def render_sequence(
#     images_dir, result_file, out_path, fps=10, min_score=0.0, trail_len=20,
#     class_filter=None, start_idx=None, end_idx=None
# ):
#     per_frame = parse_kitti_tracking_result(result_file)

#     # collect sorted frame images (assumes KITTI naming 000000.png, ...)
#     frames = sorted(glob.glob(os.path.join(images_dir, "*.png")))
#     if not frames:
#         frames = sorted(glob.glob(os.path.join(images_dir, "*.jpg")))
#     if not frames:
#         raise FileNotFoundError(f"No frames in {images_dir}")

#     # subset range
#     if start_idx is not None or end_idx is not None:
#         s = start_idx if start_idx is not None else 0
#         e = end_idx if end_idx is not None else len(frames)-1
#         frames = frames[s:e+1]

#     # open writer
#     sample = cv2.imread(frames[0])
#     H, W = sample.shape[:2]
#     fourcc = cv2.VideoWriter_fourcc(*"mp4v")  # should work widely; use "avc1" if OpenCV built with H264
#     writer = cv2.VideoWriter(out_path, fourcc, fps, (W, H))
#     if not writer.isOpened():
#         raise RuntimeError("VideoWriter failed to open. Try a different fourcc (e.g., 'MJPG') or output extension '.avi'.")

#     # per-track deque of last centers
#     trails = defaultdict(lambda: deque(maxlen=trail_len))

#     for idx, frame_path in enumerate(frames):
#         img = cv2.imread(frame_path)
#         fr_id = idx if start_idx is None else (start_idx + idx)

#         items = per_frame.get(fr_id, [])
#         # draw all items
#         active_tracks = set()
#         for it in items:
#             if it["score"] < min_score:
#                 continue
#             if class_filter and it["class"] not in class_filter:
#                 continue

#             xl, yt, xr, yb = map(int, it["bbox"])
#             tid = it["track_id"]
#             color = id_to_color(tid)
#             active_tracks.add(tid)

#             # bbox
#             cv2.rectangle(img, (xl, yt), (xr, yb), color, 2, cv2.LINE_AA)
#             # label
#             label = f"{it['class']}-{tid}  {it['score']:.2f}"
#             draw_text_bg(img, label, (xl, max(yt-6, 12)), fg=(255,255,255), bg=(0,0,0))

#             # trail
#             cx, cy = int((xl+xr)/2), int((yt+yb)/2)
#             trails[tid].append((cx, cy))
#             pts = list(trails[tid])
#             for i in range(1, len(pts)):
#                 p1, p2 = pts[i-1], pts[i]
#                 cv2.line(img, p1, p2, color, 2, cv2.LINE_AA)

#             # (Optional) 3D projection here if DRAW_3D and 3D fields present

#         # heads-up strip (frame id, count)
#         hud = f"Frame: {fr_id:06d}   Tracks: {len(active_tracks)}"
#         draw_text_bg(img, hud, (10, H-12), fg=(255,255,255), bg=(0,0,0))

#         writer.write(img)

#     writer.release()
#     print(f"[OK] Saved: {out_path}")

# # ---- CLI ------------------------------------------------------------------

# def main():
#     ap = argparse.ArgumentParser(description="Render KITTI tracking overlays.")
#     ap.add_argument("--images_dir", required=True,
#                     help="Folder containing sequence frames, e.g. .../image_02/training/image_02/0019")
#     ap.add_argument("--result_file", required=True,
#                     help="Tracker result txt for that sequence (KITTI format)")
#     ap.add_argument("--out", required=True, help="Output video path, e.g. out.mp4")
#     ap.add_argument("--fps", type=int, default=10)
#     ap.add_argument("--min_score", type=float, default=0.0)
#     ap.add_argument("--trail_len", type=int, default=20)
#     ap.add_argument("--class_filter", type=str, default="",
#                     help="Comma-separated classes to keep (e.g., Car,Pedestrian). Empty = all.")
#     ap.add_argument("--start", type=int, default=None, help="Optional start frame index (0-based)")
#     ap.add_argument("--end", type=int, default=None, help="Optional end frame index (inclusive)")
#     args = ap.parse_args()

#     classes = None
#     if args.class_filter.strip():
#         classes = [c.strip() for c in args.class_filter.split(",")]

#     render_sequence(
#         images_dir=args.images_dir,
#         result_file=args.result_file,
#         out_path=args.out,
#         fps=args.fps,
#         min_score=args.min_score,
#         trail_len=args.trail_len,
#         class_filter=classes,
#         start_idx=args.start,
#         end_idx=args.end
#     )

# if __name__ == "__main__":
#     main()




#!/usr/bin/env python3
import os, glob, argparse, cv2, numpy as np
from collections import defaultdict, deque

def parse_kitti_tracking_result(result_path):
    """
    KITTI tracking result parser.
    Returns:
      per_frame: dict[int -> list[det]]
      stats: dict with counts of invalid 2D boxes
    """
    per_frame = defaultdict(list)
    invalid2d = 0
    total = 0

    with open(result_path, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 10:
                continue
            fr = int(float(parts[0]))
            tid = int(float(parts[1]))
            cls = parts[2]
            # 2D bbox
            try:
                xl, yt, xr, yb = map(float, parts[6:10])
            except Exception:
                continue
            score = float(parts[17]) if len(parts) >= 18 else 1.0

            det = {"track_id": tid, "class": cls, "bbox": (xl, yt, xr, yb), "score": score}
            if len(parts) >= 17:
                det["h"], det["w"], det["l"] = map(float, parts[10:13])
                det["X"], det["Y"], det["Z"] = map(float, parts[13:16])
                det["ry"] = float(parts[16])

            per_frame[fr].append(det)
            total += 1
            if xr <= xl or yb <= yt:
                invalid2d += 1

    stats = {"total": total, "invalid2d": invalid2d}
    return per_frame, stats

def id_to_color(tid):
    rng = np.random.default_rng(seed=tid + 12345)
    c = rng.integers(64, 255, size=3, dtype=np.uint8)
    return (int(c[0]), int(c[1]), int(c[2]))

def draw_text_bg(img, text, org, fg=(255,255,255), bg=(0,0,0)):
    font = cv2.FONT_HERSHEY_SIMPLEX
    fs = 0.5; th = 1
    (w,h), _ = cv2.getTextSize(text, font, fs, th)
    x,y = org
    cv2.rectangle(img, (x, y-h-4), (x+w+4, y+2), bg, -1, cv2.LINE_AA)
    cv2.putText(img, text, (x+2, y-2), font, fs, fg, th, cv2.LINE_AA)

def render_sequence(
    images_dir, result_file, out_path, fps=10, min_score=0.0, trail_len=20,
    class_filter=None, start_idx=None, end_idx=None
):
    per_frame, stats = parse_kitti_tracking_result(result_file)

    frames = sorted(glob.glob(os.path.join(images_dir, "*.png")))
    if not frames:
        frames = sorted(glob.glob(os.path.join(images_dir, "*.jpg")))
    if not frames:
        raise FileNotFoundError(f"No frames in {images_dir}")

    # subset by filename range
    if start_idx is not None or end_idx is not None:
        s = 0 if start_idx is None else start_idx
        e = (len(frames)-1) if end_idx is None else end_idx
        frames = frames[s:e+1]

    sample = cv2.imread(frames[0])
    H, W = sample.shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(out_path, fourcc, fps, (W, H))
    if not writer.isOpened():
        raise RuntimeError("VideoWriter failed to open. Try '.avi' and 'MJPG' codec.")

    trails = defaultdict(lambda: deque(maxlen=trail_len))

    # INFO to help you diagnose missing boxes
    if stats["total"] > 0 and stats["invalid2d"] / stats["total"] > 0.9:
        print("[WARN] >90% of 2D boxes in result file are invalid (likely -1).")
        print("       You're probably using a 3D results file. Use the 2D tracker results instead.")
        print("       (folder like .../MOTrack_2D_... or your ..._2d/... workspace outputs)")

    for frame_path in frames:
        img = cv2.imread(frame_path)
        # Use the frame number encoded in the filename to ALIGN with results
        # e.g., '.../001234.png' -> 1234
        base = os.path.splitext(os.path.basename(frame_path))[0]
        try:
            fr_id = int(base)
        except ValueError:
            # Fallback: enumerate if names aren't numeric
            fr_id = None

        items = per_frame.get(fr_id, []) if fr_id is not None else []
        active_tracks = set()

        for it in items:
            if it["score"] < min_score:
                continue
            if class_filter and it["class"] not in class_filter:
                continue

            xl, yt, xr, yb = it["bbox"]
            tid = it["track_id"]
            color = id_to_color(tid)

            if xr > xl and yb > yt:
                xl_i, yt_i, xr_i, yb_i = map(int, [xl, yt, xr, yb])
                cv2.rectangle(img, (xl_i, yt_i), (xr_i, yb_i), color, 2, cv2.LINE_AA)
                label = f"{it['class']}-{tid}  {it['score']:.2f}"
                draw_text_bg(img, label, (xl_i, max(yt_i-6, 12)))
                cx, cy = int((xl_i+xr_i)/2), int((yt_i+yb_i)/2)
            else:
                # bbox invalid: show a marker at projected or raw center fallback
                # (here, fallback to text in top-left to prove the item exists)
                label = f"{it['class']}-{tid}"
                draw_text_bg(img, label, (10, 20 + 18*(tid % 20)))
                cx, cy = 10 + 6*(tid % 50), 30 + 18*(tid % 20)

            trails[tid].append((cx, cy))
            pts = list(trails[tid])
            for i in range(1, len(pts)):
                cv2.line(img, pts[i-1], pts[i], color, 2, cv2.LINE_AA)

            active_tracks.add(tid)

        hud = f"Frame: {fr_id if fr_id is not None else 0:06d}   Tracks: {len(active_tracks)}"
        draw_text_bg(img, hud, (10, H-12))
        writer.write(img)

    writer.release()
    print(f"[OK] Saved: {out_path}")
    print(f"[INFO] Parsed dets: {stats['total']} (invalid2d: {stats['invalid2d']})")

def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--images_dir", required=True)
    ap.add_argument("--result_file", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--min_score", type=float, default=0.0)
    ap.add_argument("--trail_len", type=int, default=20)
    ap.add_argument("--class_filter", type=str, default="")
    ap.add_argument("--start", type=int, default=None)
    ap.add_argument("--end", type=int, default=None)
    args = ap.parse_args()

    classes = None
    if args.class_filter.strip():
        classes = [c.strip() for c in args.class_filter.split(",")]

    render_sequence(
        images_dir=args.images_dir,
        result_file=args.result_file,
        out_path=args.out,
        fps=args.fps,
        min_score=args.min_score,
        trail_len=args.trail_len,
        class_filter=classes,
        start_idx=args.start,
        end_idx=args.end
    )

if __name__ == "__main__":
    main()
