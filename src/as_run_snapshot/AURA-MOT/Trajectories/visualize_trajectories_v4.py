# import os
# import numpy as np
# import matplotlib.pyplot as plt

# ROOT = "/home/umusa/JMODT/EagerMOT/workspace/training/centerpoint_yolo12_yolo12_val/training/centerpoint_yolo12_yolo12_val"

# # -------- I/O: same parser you used --------
# def load_trajectories_for_threshold(threshold_str, sequence='0019'):
#     """
#     Load tracking results for a specific threshold (original run files).
#     Returns: {track_id: {'type': str, 'frames': [..], 'positions': [(x,z), ...]}}
#     """
#     run_dir = (
#         f"{ROOT}/tracking_det_0_0_seg_0.0_0.0_bbox_0.3_0.2_kf_maha_hybrid_0.0_0.3_a5_12_h2_3_2d_age_5_12_"
#         f"chi2_{threshold_str}_cleaning_0_3d"
#     )
#     file_path = f"{run_dir}/{sequence}.txt"

#     trajectories = {}
#     try:
#         with open(file_path, "r") as f:
#             for line in f:
#                 parts = line.strip().replace(",", " ").split()
#                 if len(parts) < 16:
#                     continue
#                 try:
#                     frame = int(parts[0])
#                     track_id = int(parts[1])
#                     obj_type = parts[2]
#                     x = float(parts[13])  # KITTI-like x
#                     z = float(parts[15])  # KITTI-like z
#                 except Exception:
#                     continue

#                 D = trajectories.setdefault(track_id, {'type': obj_type, 'frames': [], 'positions': []})
#                 D['frames'].append(frame)
#                 D['positions'].append((x, z))
#     except FileNotFoundError:
#         print(f"[warn] File not found for threshold {threshold_str}: {file_path}")

#     return trajectories

# def get_match_ratio(threshold_val):
#     ratios = {3.0:0.678, 5.991:0.686, 7.815:0.689, 9.348:0.686, 12.0:0.691, 15.0:0.697}
#     return ratios.get(threshold_val, np.nan)

# # -------- Selection helpers --------
# def rank_ids_by_quality(tracks, min_len=10):
#     """
#     Rank IDs within one threshold by (longer first, earlier start first).
#     Returns list of IDs.
#     """
#     scored = []
#     for tid, d in tracks.items():
#         L = len(d['positions'])
#         if L < min_len:
#             continue
#         earliest = min(d['frames']) if d['frames'] else 10**9
#         scored.append((tid, L, earliest))
#     scored.sort(key=lambda t: (-t[1], t[2]))
#     return [tid for tid,_,_ in scored]

# def select_ids_across_thresholds(trajs_by_th, top_k=5, min_len_primary=10, min_len_relax=1):
#     """
#     Try to find the SAME 5 IDs across all thresholds when possible.
#     Strategy:
#       1) Intersection of IDs that have length >= min_len_primary in ALL thresholds.
#       2) If not enough, relax to length >= min_len_relax in ALL thresholds.
#       3) If still not enough, fill per-threshold with that threshold's top-ranked IDs.
#     Returns:
#       - common_ids: list of IDs chosen to be shared (may be < top_k)
#       - per_th_ids: dict {th: list of exactly top_k IDs for that threshold}
#     """
#     thresholds = list(trajs_by_th.keys())

#     # Candidates per threshold (strict length)
#     strict_sets = []
#     strict_rankings = {}
#     for th, T in trajs_by_th.items():
#         strict_rankings[th] = rank_ids_by_quality(T, min_len=min_len_primary)
#         strict_sets.append(set(strict_rankings[th]))

#     # 1) strict intersection
#     common_ids = list(set.intersection(*strict_sets)) if strict_sets else []
#     # Score commons by total length across thresholds (to pick best 5)
#     if common_ids:
#         scored = []
#         for tid in common_ids:
#             total_len = sum(len(trajs_by_th[th][tid]['positions']) for th in thresholds)
#             earliest = min(min(trajs_by_th[th][tid]['frames']) for th in thresholds)
#             scored.append((tid, total_len, earliest))
#         scored.sort(key=lambda t: (-t[1], t[2]))
#         common_ids = [tid for tid,_,_ in scored[:top_k]]

#     # 2) if not enough, relax length
#     if len(common_ids) < top_k:
#         relax_sets = []
#         relax_rankings = {}
#         for th, T in trajs_by_th.items():
#             # rank with relaxed min_len
#             relax_rankings[th] = rank_ids_by_quality(T, min_len=min_len_relax)
#             relax_sets.append(set(relax_rankings[th]))
#         relaxed_common = list(set.intersection(*relax_sets)) if relax_sets else []
#         if relaxed_common:
#             scored2 = []
#             for tid in relaxed_common:
#                 total_len = sum(len(trajs_by_th[th][tid]['positions']) for th in thresholds if tid in trajs_by_th[th])
#                 earliest = min(min(trajs_by_th[th][tid]['frames']) for th in thresholds if tid in trajs_by_th[th])
#                 scored2.append((tid, total_len, earliest))
#             scored2.sort(key=lambda t: (-t[1], t[2]))
#             need = top_k - len(common_ids)
#             for tid,_,_ in scored2:
#                 if tid not in common_ids:
#                     common_ids.append(tid)
#                     if len(common_ids) == top_k:
#                         break

#     # 3) build per-threshold lists; fill with threshold-specific picks if needed
#     per_th_ids = {}
#     for th, T in trajs_by_th.items():
#         chosen = []
#         # add shared ones that actually exist at this threshold
#         for tid in common_ids:
#             if tid in T and len(T[tid]['positions']) >= min_len_relax:
#                 chosen.append(tid)
#         # fill with this threshold's own best (exclude duplicates)
#         best_here = rank_ids_by_quality(T, min_len=min_len_primary)
#         for tid in best_here:
#             if len(chosen) >= top_k:
#                 break
#             if tid not in chosen:
#                 chosen.append(tid)
#         # if still short, relax further to any len>=1
#         if len(chosen) < top_k:
#             best_relaxed = rank_ids_by_quality(T, min_len=min_len_relax)
#             for tid in best_relaxed:
#                 if len(chosen) >= top_k:
#                     break
#                 if tid not in chosen:
#                     chosen.append(tid)
#         per_th_ids[th] = chosen[:top_k]

#     return common_ids, per_th_ids

# def compute_shared_limits(trajs_by_th, per_th_ids):
#     xs, zs = [], []
#     for th, T in trajs_by_th.items():
#         for tid in per_th_ids[th]:
#             if tid in T and T[tid]['positions']:
#                 p = np.array(T[tid]['positions'])
#                 xs.extend(p[:,0]); zs.extend(p[:,1])
#     if not xs:
#         return None, None
#     xmin, xmax = min(xs), max(xs)
#     zmin, zmax = min(zs), max(zs)
#     padx = max(0.5, 0.03*(xmax - xmin))
#     padz = max(0.5, 0.03*(zmax - zmin))
#     return (xmin - padx, xmax + padx), (zmin - padz, zmax + padz)

# # -------- Plotting --------
# def plot_trajectory_comparison_same_if_possible(
#     sequence='0019',
#     thresholds_str=('3.0','5.991','7.815','9.348','12.0','15.0'),
#     top_k=5,
#     min_len_primary=10,
#     save_path='trajectory_comparison_5_tracks_dots.png',
#     lock_limits=True
# ):
#     # Load each threshold's original results
#     trajs_by_th = {th: load_trajectories_for_threshold(th, sequence) for th in thresholds_str}

#     # Select IDs: same across thresholds if possible; otherwise fill per-threshold
#     common_ids, per_th_ids = select_ids_across_thresholds(
#         trajs_by_th, top_k=top_k, min_len_primary=min_len_primary, min_len_relax=1
#     )

#     # Global color map per ID (consistent where IDs match across panels)
#     all_selected = sorted(set(tid for th in thresholds_str for tid in per_th_ids[th]))
#     colors = plt.cm.Set2(np.linspace(0, 1, max(1, len(all_selected))))
#     id2color = {tid: colors[i] for i, tid in enumerate(all_selected)}

#     # Shared axis limits (optional)
#     xlim, ylim = (None, None)
#     if lock_limits:
#         xlim, ylim = compute_shared_limits(trajs_by_th, per_th_ids)

#     # Tight grid with small gaps (side-by-side feel)
#     fig, axes = plt.subplots(2, 3, figsize=(16, 8.8), constrained_layout=False)
#     axes = axes.flatten()
#     fig.subplots_adjust(left=0.04, right=0.995, top=0.90, bottom=0.08, wspace=0.02, hspace=0.03)

#     for ax, th_s in zip(axes, thresholds_str):
#         th_v = float(th_s)
#         T = trajs_by_th[th_s]
#         ids_here = per_th_ids[th_s]

#         for tid in ids_here:
#             if tid not in T or not T[tid]['positions']:
#                 continue
#             pos = np.array(T[tid]['positions'])
#             x, z = pos[:,0], pos[:,1]
#             c = id2color.get(tid, 'C0')

#             # dots for path + start/end markers
#             ax.scatter(x, z, s=9, alpha=0.9, color=c)
#             ax.scatter(x[0],  z[0],  s=28, facecolors='none', edgecolors='k')
#             ax.scatter(x[-1], z[-1], s=36, marker='X', edgecolors='k', facecolors=c, linewidths=0.7)
#             ax.text(x[-1], z[-1], f" {tid}", fontsize=8, va='bottom', ha='left')

#         present_common = sum(1 for tid in common_ids if tid in T and T[tid]['positions'])
#         ax.set_title(
#             rf'$\chi^2$ = {th_s} | Match: {get_match_ratio(th_v):.3f} | Common here: {present_common}/{len(common_ids)}',
#             fontsize=11, fontweight='bold'
#         )
#         ax.set_xlabel('X (m)'); ax.set_ylabel('Z (m)')
#         ax.grid(True, alpha=0.25); ax.set_aspect('equal')
#         if xlim[0] is not None and ylim[0] is not None:
#             ax.set_xlim(*xlim); ax.set_ylim(*ylim)

#     # Hide any unused axes if thresholds < 6
#     for ax in axes[len(thresholds_str):]:
#         ax.axis('off')

#     fig.suptitle(
#         f"Sequence {sequence} — 5 tracks per threshold (same across χ² when possible)",
#         fontsize=13, fontweight='bold'
#     )
#     fig.savefig(save_path, dpi=300, bbox_inches='tight')
#     plt.show()

# if __name__ == "__main__":
#     plot_trajectory_comparison_same_if_possible(
#         sequence='0019',
#         thresholds_str=('3.0','5.991','7.815','9.348','12.0','15.0'),
#         top_k=5,
#         min_len_primary=10,
#         save_path='trajectory_comparison_5_tracks_dots.png',
#         lock_limits=True  # set False if you prefer per-panel autoscale
#     )


# import os
# import numpy as np
# import matplotlib.pyplot as plt

# ROOT = "/home/umusa/JMODT/EagerMOT/workspace/training/centerpoint_yolo12_yolo12_val/training/centerpoint_yolo12_yolo12_val"

# # -------- I/O: same parser you used --------
# def load_trajectories_for_threshold(threshold_str, sequence='0019'):
#     """
#     Load tracking results for a specific threshold (original run files).
#     Returns: {track_id: {'type': str, 'frames': [..], 'positions': [(x,z), ...]}}
#     """
#     run_dir = (
#         f"{ROOT}/tracking_det_0_0_seg_0.0_0.0_bbox_0.3_0.2_kf_maha_hybrid_0.0_0.3_a5_12_h2_3_2d_age_5_12_"
#         f"chi2_{threshold_str}_cleaning_0_3d"
#     )
#     file_path = f"{run_dir}/{sequence}.txt"

#     trajectories = {}
#     try:
#         with open(file_path, "r") as f:
#             for line in f:
#                 parts = line.strip().replace(",", " ").split()
#                 if len(parts) < 16:
#                     continue
#                 try:
#                     frame = int(parts[0])
#                     track_id = int(parts[1])
#                     obj_type = parts[2]
#                     x = float(parts[13])  # KITTI-like x
#                     z = float(parts[15])  # KITTI-like z
#                 except Exception:
#                     continue

#                 D = trajectories.setdefault(track_id, {'type': obj_type, 'frames': [], 'positions': []})
#                 D['frames'].append(frame)
#                 D['positions'].append((x, z))
#     except FileNotFoundError:
#         print(f"[warn] File not found for threshold {threshold_str}: {file_path}")

#     return trajectories

# def get_match_ratio(threshold_val):
#     ratios = {3.0:0.678, 5.991:0.686, 7.815:0.689, 9.348:0.686, 12.0:0.691, 15.0:0.697}
#     return ratios.get(threshold_val, np.nan)

# # -------- Selection helpers --------
# def rank_ids_by_quality(tracks, min_len=10):
#     """
#     Rank IDs within one threshold by (longer first, earlier start first).
#     Returns list of IDs.
#     """
#     scored = []
#     for tid, d in tracks.items():
#         L = len(d['positions'])
#         if L < min_len:
#             continue
#         earliest = min(d['frames']) if d['frames'] else 10**9
#         scored.append((tid, L, earliest))
#     scored.sort(key=lambda t: (-t[1], t[2]))
#     return [tid for tid,_,_ in scored]

# def select_ids_across_thresholds(trajs_by_th, top_k=5, min_len_primary=10, min_len_relax=1):
#     """
#     Try to find the SAME 5 IDs across all thresholds when possible.
#     Strategy:
#       1) Intersection of IDs that have length >= min_len_primary in ALL thresholds.
#       2) If not enough, relax to length >= min_len_relax in ALL thresholds.
#       3) If still not enough, fill per-threshold with that threshold's top-ranked IDs.
#     Returns:
#       - common_ids: list of IDs chosen to be shared (may be < top_k)
#       - per_th_ids: dict {th: list of exactly top_k IDs for that threshold}
#     """
#     thresholds = list(trajs_by_th.keys())

#     # Candidates per threshold (strict length)
#     strict_sets = []
#     strict_rankings = {}
#     for th, T in trajs_by_th.items():
#         strict_rankings[th] = rank_ids_by_quality(T, min_len=min_len_primary)
#         strict_sets.append(set(strict_rankings[th]))

#     # 1) strict intersection
#     common_ids = list(set.intersection(*strict_sets)) if strict_sets else []
#     if common_ids:
#         scored = []
#         for tid in common_ids:
#             total_len = sum(len(trajs_by_th[th][tid]['positions']) for th in thresholds)
#             earliest = min(min(trajs_by_th[th][tid]['frames']) for th in thresholds)
#             scored.append((tid, total_len, earliest))
#         scored.sort(key=lambda t: (-t[1], t[2]))
#         common_ids = [tid for tid,_,_ in scored[:top_k]]

#     # 2) relax length if needed
#     if len(common_ids) < top_k:
#         relax_sets = []
#         relax_rankings = {}
#         for th, T in trajs_by_th.items():
#             relax_rankings[th] = rank_ids_by_quality(T, min_len=min_len_relax)
#             relax_sets.append(set(relax_rankings[th]))
#         relaxed_common = list(set.intersection(*relax_sets)) if relax_sets else []
#         if relaxed_common:
#             scored2 = []
#             for tid in relaxed_common:
#                 total_len = sum(len(trajs_by_th[th][tid]['positions']) for th in thresholds if tid in trajs_by_th[th])
#                 earliest = min(min(trajs_by_th[th][tid]['frames']) for th in thresholds if tid in trajs_by_th[th])
#                 scored2.append((tid, total_len, earliest))
#             scored2.sort(key=lambda t: (-t[1], t[2]))
#             need = top_k - len(common_ids)
#             for tid,_,_ in scored2:
#                 if tid not in common_ids:
#                     common_ids.append(tid)
#                     if len(common_ids) == top_k:
#                         break

#     # 3) per-threshold fill
#     per_th_ids = {}
#     for th, T in trajs_by_th.items():
#         chosen = []
#         for tid in common_ids:
#             if tid in T and len(T[tid]['positions']) >= min_len_relax:
#                 chosen.append(tid)
#         best_here = rank_ids_by_quality(T, min_len=min_len_primary)
#         for tid in best_here:
#             if len(chosen) >= top_k:
#                 break
#             if tid not in chosen:
#                 chosen.append(tid)
#         if len(chosen) < top_k:
#             best_relaxed = rank_ids_by_quality(T, min_len=min_len_relax)
#             for tid in best_relaxed:
#                 if len(chosen) >= top_k:
#                     break
#                 if tid not in chosen:
#                     chosen.append(tid)
#         per_th_ids[th] = chosen[:top_k]

#     return common_ids, per_th_ids

# def compute_shared_limits(trajs_by_th, per_th_ids):
#     xs, zs = [], []
#     for th, T in trajs_by_th.items():
#         for tid in per_th_ids[th]:
#             if tid in T and T[tid]['positions']:
#                 p = np.array(T[tid]['positions'])
#                 xs.extend(p[:,0]); zs.extend(p[:,1])
#     if not xs:
#         return None, None
#     xmin, xmax = min(xs), max(xs)
#     zmin, zmax = min(zs), max(zs)
#     padx = max(0.5, 0.03*(xmax - xmin))
#     padz = max(0.5, 0.03*(zmax - zmin))
#     return (xmin - padx, xmax + padx), (zmin - padz, zmax + padz)

# # -------- Plotting --------
# def plot_trajectory_comparison_same_if_possible(
#     sequence='0019',
#     thresholds_str=('3.0','5.991','7.815','9.348','12.0','15.0'),
#     top_k=5,
#     min_len_primary=10,
#     save_path='trajectory_comparison_5_tracks_dots.png',
#     lock_limits=True,
#     # NEW: layout knobs to reduce gaps
#     figsize=(16.2, 8.6),
#     margins=(0.035, 0.995, 0.90, 0.10),   # (left, right, top, bottom)
#     wspace=0.02,
#     hspace=0.04,
#     share_axes=True
# ):
#     # Load each threshold's original results
#     trajs_by_th = {th: load_trajectories_for_threshold(th, sequence) for th in thresholds_str}

#     # Select IDs: same across thresholds if possible; otherwise fill per-threshold
#     common_ids, per_th_ids = select_ids_across_thresholds(
#         trajs_by_th, top_k=top_k, min_len_primary=min_len_primary, min_len_relax=1
#     )

#     # Global color map per ID (consistent where IDs match across panels)
#     all_selected = sorted(set(tid for th in thresholds_str for tid in per_th_ids[th]))
#     colors = plt.cm.Set2(np.linspace(0, 1, max(1, len(all_selected))))
#     id2color = {tid: colors[i] for i, tid in enumerate(all_selected)}

#     # Shared axis limits (optional)
#     xlim, ylim = (None, None)
#     if lock_limits:
#         xlim, ylim = compute_shared_limits(trajs_by_th, per_th_ids)

#     # --- Tighter grid with tiny gaps and slim outer margins ---
#     fig, axes = plt.subplots(
#         2, 3,
#         figsize=figsize,
#         constrained_layout=False,              # keep off to control spacing precisely
#         sharex=share_axes, sharey=share_axes
#     )
#     axes = axes.flatten()
#     left, right, top, bottom = margins
#     fig.subplots_adjust(left=left, right=right, top=top, bottom=bottom,
#                         wspace=wspace, hspace=hspace)

#     for i, (ax, th_s) in enumerate(zip(axes, thresholds_str)):
#         th_v = float(th_s)
#         T = trajs_by_th[th_s]
#         ids_here = per_th_ids[th_s]

#         for tid in ids_here:
#             if tid not in T or not T[tid]['positions']:
#                 continue
#             pos = np.array(T[tid]['positions'])
#             x, z = pos[:,0], pos[:,1]
#             c = id2color.get(tid, 'C0')

#             # dots for path + start/end markers
#             ax.scatter(x, z, s=9, alpha=0.9, color=c)
#             ax.scatter(x[0],  z[0],  s=28, facecolors='none', edgecolors='k')
#             ax.scatter(x[-1], z[-1], s=36, marker='X', edgecolors='k', facecolors=c, linewidths=0.7)
#             ax.text(x[-1], z[-1], f" {tid}", fontsize=8, va='bottom', ha='left')

#         present_common = sum(1 for tid in common_ids if tid in T and T[tid]['positions'])
#         ax.set_title(
#             rf'$\chi^2$ = {th_s} | Match: {get_match_ratio(th_v):.3f} | Common here: {present_common}/{len(common_ids)}',
#             fontsize=11, fontweight='bold', pad=2
#         )
#         ax.set_xlabel('X (m)'); ax.set_ylabel('Z (m)')
#         ax.grid(True, alpha=0.25); ax.set_aspect('equal')
#         ax.margins(x=0.01, y=0.01)
#         ax.tick_params(pad=2)

#         if xlim[0] is not None and ylim[0] is not None:
#             ax.set_xlim(*xlim); ax.set_ylim(*ylim)

#         # Hide redundant labels to keep tight gaps readable
#         row, col = divmod(i, 3)
#         if share_axes:
#             if col > 0:
#                 ax.set_ylabel('')
#             if row == 0:
#                 ax.set_xlabel('')

#     # Hide any unused axes if thresholds < 6
#     for ax in axes[len(thresholds_str):]:
#         ax.axis('off')

#     fig.suptitle(
#         f"Sequence {sequence} — 5 tracks per threshold (same across χ² when possible)",
#         fontsize=13, fontweight='bold'
#     )
#     fig.savefig(save_path, dpi=300)  # tight bbox not needed with manual margins
#     plt.show()

# if __name__ == "__main__":
#     plot_trajectory_comparison_same_if_possible(
#         sequence='0019',
#         thresholds_str=('3.0','5.991','7.815','9.348','12.0','15.0'),
#         top_k=5,
#         min_len_primary=10,
#         save_path='trajectory_comparison_5_tracks_dots.png',
#         lock_limits=True,              # set False if you prefer per-panel autoscale
#         # You can tweak these three to squeeze/loosen spacing:
#         figsize=(16.2, 8.6),
#         margins=(0.035, 0.995, 0.90, 0.10),
#         wspace=0.02, hspace=0.04
#     )




# import os
# import numpy as np
# import matplotlib.pyplot as plt

# ROOT = "/home/umusa/JMODT/EagerMOT/workspace/training/centerpoint_yolo12_yolo12_val/training/centerpoint_yolo12_yolo12_val"

# # -------- I/O --------
# def load_trajectories_for_threshold(threshold_str, sequence='0019'):
#     """
#     Load tracking results for a specific threshold (original run files).
#     Returns: {track_id: {'type': str, 'frames': [..], 'positions': [(x,z), ...]}}
#     """
#     run_dir = (
#         f"{ROOT}/tracking_det_0_0_seg_0.0_0.0_bbox_0.3_0.2_kf_maha_hybrid_0.0_0.3_a5_12_h2_3_2d_age_5_12_"
#         f"chi2_{threshold_str}_cleaning_0_3d"
#     )
#     file_path = f"{run_dir}/{sequence}.txt"

#     trajectories = {}
#     try:
#         with open(file_path, "r") as f:
#             for line in f:
#                 parts = line.strip().replace(",", " ").split()
#                 if len(parts) < 16:
#                     continue
#                 try:
#                     frame = int(parts[0])
#                     track_id = int(parts[1])
#                     obj_type = parts[2]
#                     x = float(parts[13])  # KITTI-like x
#                     z = float(parts[15])  # KITTI-like z
#                 except Exception:
#                     continue

#                 D = trajectories.setdefault(track_id, {'type': obj_type, 'frames': [], 'positions': []})
#                 D['frames'].append(frame)
#                 D['positions'].append((x, z))
#     except FileNotFoundError:
#         print(f"[warn] File not found for threshold {threshold_str}: {file_path}")

#     return trajectories

# def get_match_ratio(threshold_val):
#     ratios = {3.0:0.678, 5.991:0.686, 7.815:0.689, 9.348:0.686, 12.0:0.691, 15.0:0.697}
#     return ratios.get(threshold_val, np.nan)

# # -------- Selection helpers --------
# def rank_ids_by_quality(tracks, min_len=10):
#     """Rank IDs (longer first, earlier start first)."""
#     scored = []
#     for tid, d in tracks.items():
#         L = len(d['positions'])
#         if L < min_len:
#             continue
#         earliest = min(d['frames']) if d['frames'] else 10**9
#         scored.append((tid, L, earliest))
#     scored.sort(key=lambda t: (-t[1], t[2]))
#     return [tid for tid,_,_ in scored]

# def select_ids_across_thresholds(trajs_by_th, top_k=5, min_len_primary=10, min_len_relax=1):
#     """
#     Prefer the SAME IDs across thresholds if possible.
#     Returns:
#       common_ids, per_th_ids (dict {th: list of top_k IDs})
#     """
#     thresholds = list(trajs_by_th.keys())

#     # strict candidates
#     strict_sets, strict_rankings = [], {}
#     for th, T in trajs_by_th.items():
#         strict_rankings[th] = rank_ids_by_quality(T, min_len=min_len_primary)
#         strict_sets.append(set(strict_rankings[th]))

#     common_ids = list(set.intersection(*strict_sets)) if strict_sets else []
#     if common_ids:
#         scored = []
#         for tid in common_ids:
#             total_len = sum(len(trajs_by_th[th][tid]['positions']) for th in thresholds)
#             earliest = min(min(trajs_by_th[th][tid]['frames']) for th in thresholds)
#             scored.append((tid, total_len, earliest))
#         scored.sort(key=lambda t: (-t[1], t[2]))
#         common_ids = [tid for tid,_,_ in scored[:top_k]]

#     # relax if needed
#     if len(common_ids) < top_k:
#         relax_sets, relax_rankings = [], {}
#         for th, T in trajs_by_th.items():
#             relax_rankings[th] = rank_ids_by_quality(T, min_len=min_len_relax)
#             relax_sets.append(set(relax_rankings[th]))
#         relaxed_common = list(set.intersection(*relax_sets)) if relax_sets else []
#         if relaxed_common:
#             scored2 = []
#             for tid in relaxed_common:
#                 total_len = sum(len(trajs_by_th[th][tid]['positions']) for th in thresholds if tid in trajs_by_th[th])
#                 earliest = min(min(trajs_by_th[th][tid]['frames']) for th in thresholds if tid in trajs_by_th[th])
#                 scored2.append((tid, total_len, earliest))
#             scored2.sort(key=lambda t: (-t[1], t[2]))
#             need = top_k - len(common_ids)
#             for tid,_,_ in scored2:
#                 if tid not in common_ids:
#                     common_ids.append(tid)
#                     if len(common_ids) == top_k:
#                         break

#     # per-threshold fill
#     per_th_ids = {}
#     for th, T in trajs_by_th.items():
#         chosen = []
#         for tid in common_ids:
#             if tid in T and len(T[tid]['positions']) >= min_len_relax:
#                 chosen.append(tid)
#         best_here = rank_ids_by_quality(T, min_len=min_len_primary)
#         for tid in best_here:
#             if len(chosen) >= top_k:
#                 break
#             if tid not in chosen:
#                 chosen.append(tid)
#         if len(chosen) < top_k:
#             best_relaxed = rank_ids_by_quality(T, min_len=min_len_relax)
#             for tid in best_relaxed:
#                 if len(chosen) >= top_k:
#                     break
#                 if tid not in chosen:
#                     chosen.append(tid)
#         per_th_ids[th] = chosen[:top_k]

#     return common_ids, per_th_ids

# def compute_shared_limits(trajs_by_th, per_th_ids):
#     xs, zs = [], []
#     for th, T in trajs_by_th.items():
#         for tid in per_th_ids[th]:
#             if tid in T and T[tid]['positions']:
#                 p = np.array(T[tid]['positions'])
#                 xs.extend(p[:,0]); zs.extend(p[:,1])
#     if not xs:
#         return (None, None), (None, None)
#     xmin, xmax = min(xs), max(xs)
#     zmin, zmax = min(zs), max(zs)
#     padx = max(0.5, 0.03*(xmax - xmin))
#     padz = max(0.5, 0.03*(zmax - zmin))
#     return (xmin - padx, xmax + padx), (zmin - padz, zmax + padz)

# # -------- Plotting: 3 figures, each 1x2 (lines only) --------
# def plot_pairs_as_figures(
#     sequence='0019',
#     thresholds_str=('3.0','5.991','7.815','9.348','12.0','15.0'),
#     top_k=5,
#     min_len_primary=10,
#     save_prefix='trajectory_pairs_seq0019',
#     lock_limits=True,
#     share_axes=True
# ):
#     # Load all thresholds once
#     trajs_by_th = {th: load_trajectories_for_threshold(th, sequence) for th in thresholds_str}

#     # Select IDs (try to keep same across thresholds)
#     common_ids, per_th_ids = select_ids_across_thresholds(
#         trajs_by_th, top_k=top_k, min_len_primary=min_len_primary, min_len_relax=1
#     )

#     # Global color mapping so an ID keeps its color across ALL figures
#     all_selected = sorted(set(tid for th in thresholds_str for tid in per_th_ids[th]))
#     colors = plt.cm.Set2(np.linspace(0, 1, max(1, len(all_selected))))
#     id2color = {tid: colors[i] for i, tid in enumerate(all_selected)}

#     # Shared limits across ALL thresholds for fair comparison
#     xlim, ylim = (None, None)
#     if lock_limits:
#         xlim, ylim = compute_shared_limits(trajs_by_th, per_th_ids)

#     # Make 3 figures, each with a pair of thresholds
#     pairs = [(thresholds_str[i], thresholds_str[i+1]) for i in range(0, len(thresholds_str), 2)]

#     for idx, pair in enumerate(pairs, start=1):
#         fig, axes = plt.subplots(
#             1, 2, figsize=(12.5, 5.3),
#             constrained_layout=False,
#             sharex=share_axes, sharey=share_axes
#         )
#         fig.subplots_adjust(left=0.06, right=0.995, top=0.88, bottom=0.12, wspace=0.05, hspace=0.00)

#         for ax, th_s in zip(axes, pair):
#             th_v = float(th_s)
#             T = trajs_by_th[th_s]
#             ids_here = per_th_ids[th_s]

#             # draw LINES ONLY
#             for tid in ids_here:
#                 if tid not in T or not T[tid]['positions']:
#                     continue
#                 pos = np.array(T[tid]['positions'])
#                 x, z = pos[:,0], pos[:,1]
#                 c = id2color.get(tid, 'C0')
#                 ax.plot(x, z, linewidth=2.0, alpha=0.95, color=c)
#                 # label at end
#                 ax.text(x[-1], z[-1], f" {tid}", fontsize=8, va='bottom', ha='left')

#             present_common = sum(1 for tid in common_ids if tid in T and T[tid]['positions'])
#             ax.set_title(
#                 rf'$\chi^2$ = {th_s} | Match: {get_match_ratio(th_v):.3f} | Common here: {present_common}/{len(common_ids)}',
#                 fontsize=11, fontweight='bold', pad=2
#             )
#             ax.set_xlabel('X (m)'); ax.set_ylabel('Z (m)')
#             ax.grid(True, alpha=0.25); ax.set_aspect('equal')
#             if xlim[0] is not None and ylim[0] is not None:
#                 ax.set_xlim(*xlim); ax.set_ylim(*ylim)

#         # tidy labels for the inner right panel (keep y-label only on left)
#         axes[1].set_ylabel('')

#         fig.suptitle(
#             f"Sequence {sequence} — 5 tracks per threshold (same across χ² when possible) • Fig {idx}/{len(pairs)}",
#             fontsize=13, fontweight='bold'
#         )
#         out = f"{save_prefix}_fig{idx}_{pair[0]}_{pair[1]}.png"
#         fig.savefig(out, dpi=300)
#         plt.show()

# if __name__ == "__main__":
#     plot_pairs_as_figures(
#         sequence='0019',
#         thresholds_str=('3.0','5.991','7.815','9.348','12.0','15.0'),
#         top_k=5,
#         min_len_primary=10,
#         save_prefix='trajectory_pairs_seq0019',
#         lock_limits=True,     # keep same limits across all 3 figs
#         share_axes=True
#     )



import os
import numpy as np
import matplotlib.pyplot as plt

# ---------- Paths ----------
ROOT = "/home/umusa/JMODT/EagerMOT/workspace/training/centerpoint_yolo12_yolo12_val/training/centerpoint_yolo12_yolo12_val"

# ---------- I/O ----------
def load_trajectories_for_threshold(threshold_str, sequence='0019'):
    """
    Load tracking results for a specific threshold (original run files).
    Returns: {track_id: {'type': str, 'frames': [..], 'positions': [(x,z), ...]}}
    """
    run_dir = (
        f"{ROOT}/tracking_det_0_0_seg_0.0_0.0_bbox_0.3_0.2_kf_maha_hybrid_0.0_0.3_a5_12_h2_3_2d_age_5_12_"
        f"chi2_{threshold_str}_cleaning_0_3d"
    )
    file_path = f"{run_dir}/{sequence}.txt"

    trajectories = {}
    try:
        with open(file_path, "r") as f:
            for line in f:
                parts = line.strip().replace(",", " ").split()
                if len(parts) < 16:
                    continue
                try:
                    frame = int(parts[0])
                    track_id = int(parts[1])
                    obj_type = parts[2]
                    x = float(parts[13])  # KITTI-like x
                    z = float(parts[15])  # KITTI-like z
                except Exception:
                    continue

                D = trajectories.setdefault(track_id, {'type': obj_type, 'frames': [], 'positions': []})
                D['frames'].append(frame)
                D['positions'].append((x, z))
    except FileNotFoundError:
        print(f"[warn] File not found for threshold {threshold_str}: {file_path}")

    return trajectories

def get_match_ratio(threshold_val):
    ratios = {3.0:0.678, 5.991:0.686, 7.815:0.689, 9.348:0.686, 12.0:0.691, 15.0:0.697}
    return ratios.get(threshold_val, np.nan)

# ---------- Selection helpers ----------
def rank_ids_by_quality(tracks, min_len=10):
    """Rank IDs (longer first, earlier start first)."""
    scored = []
    for tid, d in tracks.items():
        L = len(d['positions'])
        if L < min_len:
            continue
        earliest = min(d['frames']) if d['frames'] else 10**9
        scored.append((tid, L, earliest))
    scored.sort(key=lambda t: (-t[1], t[2]))
    return [tid for tid,_,_ in scored]

def select_ids_across_thresholds(trajs_by_th, top_k=5, min_len_primary=10, min_len_relax=1):
    """
    Prefer the SAME IDs across thresholds if possible.
    Returns:
      common_ids, per_th_ids (dict {th: list of top_k IDs})
    """
    thresholds = list(trajs_by_th.keys())

    # strict candidates
    strict_sets, strict_rankings = [], {}
    for th, T in trajs_by_th.items():
        strict_rankings[th] = rank_ids_by_quality(T, min_len=min_len_primary)
        strict_sets.append(set(strict_rankings[th]))

    common_ids = list(set.intersection(*strict_sets)) if strict_sets else []
    if common_ids:
        scored = []
        for tid in common_ids:
            total_len = sum(len(trajs_by_th[th][tid]['positions']) for th in thresholds)
            earliest = min(min(trajs_by_th[th][tid]['frames']) for th in thresholds)
            scored.append((tid, total_len, earliest))
        scored.sort(key=lambda t: (-t[1], t[2]))
        common_ids = [tid for tid,_,_ in scored[:top_k]]

    # relax if needed
    if len(common_ids) < top_k:
        relax_sets, relax_rankings = [], {}
        for th, T in trajs_by_th.items():
            relax_rankings[th] = rank_ids_by_quality(T, min_len=min_len_relax)
            relax_sets.append(set(relax_rankings[th]))
        relaxed_common = list(set.intersection(*relax_sets)) if relax_sets else []
        if relaxed_common:
            scored2 = []
            for tid in relaxed_common:
                total_len = sum(len(trajs_by_th[th][tid]['positions']) for th in thresholds if tid in trajs_by_th[th])
                earliest = min(min(trajs_by_th[th][tid]['frames']) for th in thresholds if tid in trajs_by_th[th])
                scored2.append((tid, total_len, earliest))
            scored2.sort(key=lambda t: (-t[1], t[2]))
            for tid,_,_ in scored2:
                if tid not in common_ids:
                    common_ids.append(tid)
                if len(common_ids) == top_k:
                    break

    # per-threshold fill
    per_th_ids = {}
    for th, T in trajs_by_th.items():
        chosen = []
        for tid in common_ids:
            if tid in T and len(T[tid]['positions']) >= min_len_relax:
                chosen.append(tid)
        best_here = rank_ids_by_quality(T, min_len=min_len_primary)
        for tid in best_here:
            if len(chosen) >= top_k:
                break
            if tid not in chosen:
                chosen.append(tid)
        if len(chosen) < top_k:
            best_relaxed = rank_ids_by_quality(T, min_len=min_len_relax)
            for tid in best_relaxed:
                if len(chosen) >= top_k:
                    break
                if tid not in chosen:
                    chosen.append(tid)
        per_th_ids[th] = chosen[:top_k]

    return common_ids, per_th_ids

def compute_shared_limits(trajs_by_th, per_th_ids):
    xs, zs = [], []
    for th, T in trajs_by_th.items():
        for tid in per_th_ids[th]:
            if tid in T and T[tid]['positions']:
                p = np.array(T[tid]['positions'])
                xs.extend(p[:,0]); zs.extend(p[:,1])
    if not xs:
        return (None, None), (None, None)
    xmin, xmax = min(xs), max(xs)
    zmin, zmax = min(zs), max(zs)
    padx = max(0.5, 0.03*(xmax - xmin))
    padz = max(0.5, 0.03*(zmax - zmin))
    return (xmin - padx, xmax + padx), (zmin - padz, zmax + padz)

# ---------- Single-image-per-threshold ----------
def plot_per_threshold_images(
    sequence='0019',
    thresholds_str=('3.0','5.991','7.815','9.348','12.0','15.0'),
    top_k=5,
    min_len_primary=10,
    save_dir='.',
    lock_limits=True
):
    # Load all thresholds once
    trajs_by_th = {th: load_trajectories_for_threshold(th, sequence) for th in thresholds_str}

    # Select IDs (try to keep same across thresholds)
    common_ids, per_th_ids = select_ids_across_thresholds(
        trajs_by_th, top_k=top_k, min_len_primary=min_len_primary, min_len_relax=1
    )

    # Global color mapping so an ID keeps its color across files
    all_selected = sorted(set(tid for th in thresholds_str for tid in per_th_ids[th]))
    colors = plt.cm.Set2(np.linspace(0, 1, max(1, len(all_selected))))
    id2color = {tid: colors[i] for i, tid in enumerate(all_selected)}

    # Optional: same axes across all outputs for fair comparison
    xlim, ylim = (None, None)
    if lock_limits:
        xlim, ylim = compute_shared_limits(trajs_by_th, per_th_ids)

    os.makedirs(save_dir, exist_ok=True)

    for th_s in thresholds_str:
        th_v = float(th_s)
        T = trajs_by_th[th_s]
        ids_here = per_th_ids[th_s]

        fig, ax = plt.subplots(1, 1, figsize=(6.8, 6.2))
        fig.subplots_adjust(left=0.12, right=0.98, top=0.88, bottom=0.12)

        # Draw lines, with start/end markers
        for tid in ids_here:
            if tid not in T or not T[tid]['positions']:
                continue

            # sort by frame to ensure temporal line
            order = np.argsort(T[tid]['frames'])
            pos = np.array(T[tid]['positions'])[order]
            x, z = pos[:,0], pos[:,1]
            c = id2color.get(tid, 'C0')

            ax.plot(x, z, linewidth=2.0, alpha=0.95, color=c)                 # trajectory line
            ax.scatter(x[0],  z[0],  s=50, facecolors='none', edgecolors='k')  # start
            ax.scatter(x[-1], z[-1], s=70, marker='X', edgecolors='k',
                       facecolors=c, linewidths=0.8)                             # end
            ax.text(x[-1], z[-1], f" {tid}", fontsize=9, va='bottom', ha='left')

        present_common = sum(1 for tid in common_ids if tid in T and T[tid]['positions'])
        ax.set_title(
            rf'Seq {sequence} — $\chi^2$ = {th_s} | Match: {get_match_ratio(th_v):.3f} | '
            rf'Common here: {present_common}/{len(common_ids)}',
            fontsize=12, fontweight='bold'
        )
        ax.set_xlabel('X (m)'); ax.set_ylabel('Z (m)')
        ax.grid(True, alpha=0.25); ax.set_aspect('equal')
        if xlim[0] is not None and ylim[0] is not None:
            ax.set_xlim(*xlim); ax.set_ylim(*ylim)

        out = os.path.join(save_dir, f"traj_seq{sequence}_chi2_{th_s}.png")
        fig.savefig(out, dpi=300)
        plt.close(fig)
        print(f"[saved] {out}")

if __name__ == "__main__":
    SAVE_DIR = "/home/umusa/JMODT/EagerMOT/Trajectories/figure_v4"
    plot_per_threshold_images(
        sequence='0019',
        thresholds_str=('3.0','5.991','7.815','9.348','12.0','15.0'),
        top_k=5,
        min_len_primary=10,
        save_dir=SAVE_DIR,     # <- save here
        lock_limits=True
    )


