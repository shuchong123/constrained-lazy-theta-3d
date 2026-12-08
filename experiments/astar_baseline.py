# -*- coding: utf-8 -*-
"""
astar_baseline_roi.py
------------------------------------------------------------
A* baseline (3D grid) with ROI fairness vs your coarse planner.

CRITICAL FAIRNESS FIX (matches your quick_check_grid_zero logic):
- ROI grid bounds are defined by (x0..x1, y0..y1, z0..z1)
- BUT terrain points used to build columns are cropped ONLY by XY (NOT by Z)
- Then z-index is CLIPPED into [0, nz-1] (so terrain below z0 still contributes)
This exactly mirrors:
  cropped = pts[(x in [x0,x1]) & (y in [y0,y1])]
  idx = ((cropped - [x0,y0,z0])/cell).astype(int)
  idx[:,2] = clip(idx[:,2], 0, nz-1)

Goal condition:
- index-space ||idx - goal_idx|| < eps_idx, with world->grid = np.round (same as your check)

Progressive ROI scales: 1.0 -> 1.5 -> 2.0 (budget split).
"""

import time
import heapq
import math
import numpy as np


# ===========================================================
# ROI definition (match your helper / planner-like)
# ===========================================================
def compute_planner_like_roi_bounds(start, goal, cell_size=30.0, max_radius=4000.0, scale=1.0):
    start = np.asarray(start, dtype=np.float64)
    goal  = np.asarray(goal, dtype=np.float64)
    cell_size = float(cell_size)
    max_radius = float(max_radius)
    scale = float(scale)

    dist_xy = float(np.linalg.norm(start[:2] - goal[:2]))
    base_radius = max(200.0, 0.5 * dist_xy)
    radius = min(max_radius, base_radius * scale)
    z_margin = 2.0 * cell_size

    x0 = min(start[0], goal[0]) - radius
    x1 = max(start[0], goal[0]) + radius
    y0 = min(start[1], goal[1]) - radius
    y1 = max(start[1], goal[1]) + radius
    z0 = min(start[2], goal[2]) - z_margin
    z1 = max(start[2], goal[2]) + z_margin

    bmin = np.array([x0, y0, z0], dtype=np.float64)
    bmax = np.array([x1, y1, z1], dtype=np.float64)
    return bmin, bmax, float(radius)


def world_to_idx_round(p_xyz, origin_xyz, cell_size):
    p = np.asarray(p_xyz, dtype=np.float64)
    o = np.asarray(origin_xyz, dtype=np.float64)
    return np.round((p - o) / float(cell_size)).astype(int)


def idx_to_world_center(idx, origin_xyz, cell_size):
    idx = np.asarray(idx, dtype=np.float64)
    o = np.asarray(origin_xyz, dtype=np.float64)
    return (o + idx * float(cell_size)).astype(np.float64)


# ===========================================================
# Height-map filled terrain (top_idx per (x,y)) — planner-like
# ===========================================================
def build_topidx_from_points_xy_crop_zclip(points_xyz_xycropped, origin_xyz, grid_shape, cell_size):
    """
    IMPORTANT:
    - points are already cropped ONLY by XY
    - we map to voxel indices using floor, and CLIP z into [0,nz-1]
    - then top_idx(ix,iy) = max z-index among points
    """
    pts = np.asarray(points_xyz_xycropped, dtype=np.float64)
    o = np.asarray(origin_xyz, dtype=np.float64)
    nx, ny, nz = map(int, grid_shape)
    cell = float(cell_size)

    top_idx = np.full((nx, ny), -1, dtype=np.int32)
    if pts.size == 0:
        valid_xy = np.zeros((nx, ny), dtype=bool)
        return top_idx, valid_xy

    idx = np.floor((pts - o) / cell).astype(int)

    # clip to grid bounds (MATCH your quick_check_grid_zero)
    idx[:, 0] = np.clip(idx[:, 0], 0, nx - 1)
    idx[:, 1] = np.clip(idx[:, 1], 0, ny - 1)
    idx[:, 2] = np.clip(idx[:, 2], 0, nz - 1)

    np.maximum.at(top_idx, (idx[:, 0], idx[:, 1]), idx[:, 2])
    valid_xy = top_idx >= 0
    return top_idx, valid_xy


# ===========================================================
# A* on 3D grid
# ===========================================================
def astar_grid_3d(
    start_world, goal_world,
    points_xycropped,         # points cropped only by XY
    origin_xyz,
    grid_shape,
    cell_size=30.0,
    z_clear=2.0,
    eps_idx=2.5,
    max_expand=200000,
    connectivity=26,
):
    t0 = time.time()
    cell = float(cell_size)
    nx, ny, nz = map(int, grid_shape)
    origin = np.asarray(origin_xyz, dtype=np.float64)

    # Build terrain columns
    top_idx, valid_xy = build_topidx_from_points_xy_crop_zclip(points_xycropped, origin, (nx, ny, nz), cell)
    clearance_k = int(math.ceil(float(z_clear) / cell)) if z_clear > 0 else 0
    top_free = top_idx + clearance_k  # occupied for iz <= top_free

    s_idx = world_to_idx_round(start_world, origin, cell)
    g_idx = world_to_idx_round(goal_world, origin, cell)

    def inb(ii):
        return (0 <= ii[0] < nx) and (0 <= ii[1] < ny) and (0 <= ii[2] < nz)

    def is_free(ii):
        ix, iy, iz = int(ii[0]), int(ii[1]), int(ii[2])
        if not (0 <= ix < nx and 0 <= iy < ny and 0 <= iz < nz):
            return False
        if not valid_xy[ix, iy]:
            return False
        return iz > int(top_free[ix, iy])

    if not inb(s_idx) or not inb(g_idx):
        return None, {"reason": "start_or_goal_oob", "time": time.time() - t0, "expanded": 0, "grid_shape": (nx, ny, nz)}
    if not is_free(s_idx):
        return None, {"reason": "start_not_free", "time": time.time() - t0, "expanded": 0, "grid_shape": (nx, ny, nz)}
    if not is_free(g_idx):
        return None, {"reason": "goal_not_free", "time": time.time() - t0, "expanded": 0, "grid_shape": (nx, ny, nz)}

    # neighbors
    deltas = []
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                if dx == 0 and dy == 0 and dz == 0:
                    continue
                man = abs(dx) + abs(dy) + abs(dz)
                if connectivity == 6 and man != 1:
                    continue
                if connectivity == 18 and man == 3:
                    continue
                deltas.append((dx, dy, dz))
    delta_cost = [math.sqrt(dx * dx + dy * dy + dz * dz) for dx, dy, dz in deltas]

    def h(ii_arr):
        d = ii_arr - g_idx
        return float(math.sqrt(float(d[0] * d[0] + d[1] * d[1] + d[2] * d[2])))

    open_heap = []
    gscore = {}
    came = {}

    s_t = (int(s_idx[0]), int(s_idx[1]), int(s_idx[2]))
    gscore[s_t] = 0.0
    heapq.heappush(open_heap, (h(s_idx), 0.0, s_t))

    expanded = 0
    best_goal_d2 = float("inf")
    best_node = s_t
    eps2 = float(eps_idx) * float(eps_idx)

    while open_heap:
        f, gcur, cur = heapq.heappop(open_heap)
        expanded += 1
        if expanded > int(max_expand):
            break

        cur_arr = np.array(cur, dtype=np.int32)
        dg2 = float(np.sum((cur_arr - g_idx) ** 2))
        if dg2 < best_goal_d2:
            best_goal_d2 = dg2
            best_node = cur

        if dg2 <= eps2:
            best_goal_d2 = 0.0
            best_node = cur
            break

        if gcur != gscore.get(cur, float("inf")):
            continue

        for (dx, dy, dz), w in zip(deltas, delta_cost):
            nb = (cur[0] + dx, cur[1] + dy, cur[2] + dz)
            if not is_free(nb):
                continue

            ng = gcur + w
            if ng < gscore.get(nb, float("inf")):
                gscore[nb] = ng
                came[nb] = cur
                nb_arr = np.array(nb, dtype=np.int32)
                heapq.heappush(open_heap, (ng + h(nb_arr), ng, nb))

    if best_goal_d2 != 0.0:
        return None, {
            "reason": "goal_not_reached",
            "time": time.time() - t0,
            "expanded": int(expanded),
            "best_goal_dist_idx": float(math.sqrt(best_goal_d2)) if best_goal_d2 < float("inf") else float("inf"),
            "grid_shape": (nx, ny, nz),
        }

    # backtrack
    path_idx = [best_node]
    cur = best_node
    while cur != s_t:
        cur = came.get(cur, None)
        if cur is None:
            return None, {"reason": "backtrack_failed", "time": time.time() - t0, "expanded": int(expanded)}
        path_idx.append(cur)
    path_idx.reverse()

    path_world = [tuple(map(float, idx_to_world_center(np.array(ii, dtype=np.float64), origin, cell))) for ii in path_idx]
    return path_world, {
        "reason": "ok",
        "time": time.time() - t0,
        "expanded": int(expanded),
        "grid_shape": (nx, ny, nz),
        "eps_idx": float(eps_idx),
        "z_clear": float(z_clear),
        "connectivity": int(connectivity),
    }


# ===========================================================
# Progressive ROI wrapper (fair baseline)
# ===========================================================
def astar_plan_3d_planner_roi(
    start, goal,
    mesh_vertices_all,
    cell_size=30.0,
    max_radius=4000.0,
    scales=(1.0, 1.5, 2.0),
    z_clear=2.0,
    eps_idx=2.5,
    max_expand_total=200000,
    connectivity=26,
):
    """
    Progressive ROI A* with fairness:
    - ROI scales (1.0, 1.5, 2.0)
    - Split total expansion budget into per-stage budget
    - IMPORTANT: points are cropped by XY only (planner-like)
    """
    pts = np.asarray(mesh_vertices_all, dtype=np.float64)
    t0 = time.time()

    scales = list(scales)
    per_stage = max(20000, int(max_expand_total / max(1, len(scales))))

    last_dbg = None
    for sc in scales:
        bmin, bmax, radius = compute_planner_like_roi_bounds(
            start, goal, cell_size=cell_size, max_radius=max_radius, scale=sc
        )
        x0, y0, z0 = bmin
        x1, y1, z1 = bmax

        # ★★★ MATCH YOUR quick_check_grid_zero: crop only XY ★★★
        cropped_xy = pts[
            (pts[:, 0] >= x0) & (pts[:, 0] <= x1) &
            (pts[:, 1] >= y0) & (pts[:, 1] <= y1)
        ]

        nx = int(np.ceil((x1 - x0) / float(cell_size))) + 1
        ny = int(np.ceil((y1 - y0) / float(cell_size))) + 1
        nz = int(np.ceil((z1 - z0) / float(cell_size))) + 1
        if nx <= 2 or ny <= 2 or nz <= 2:
            last_dbg = {"reason": "roi_too_small", "roi_scale": float(sc), "roi_radius": float(radius)}
            continue

        path, dbg = astar_grid_3d(
            start_world=start,
            goal_world=goal,
            points_xycropped=cropped_xy,
            origin_xyz=bmin,
            grid_shape=(nx, ny, nz),
            cell_size=cell_size,
            z_clear=z_clear,
            eps_idx=eps_idx,
            max_expand=per_stage,
            connectivity=connectivity,
        )
        dbg["roi_scale"] = float(sc)
        dbg["roi_radius"] = float(radius)
        dbg["expand_budget_stage"] = int(per_stage)
        last_dbg = dbg

        if path is not None and len(path) > 1:
            dbg["time_total"] = time.time() - t0
            return path, dbg

    last_dbg = last_dbg or {}
    last_dbg["reason"] = "goal_not_reached_all_scales"
    last_dbg["time_total"] = time.time() - t0
    last_dbg["max_expand_total"] = int(max_expand_total)
    return None, last_dbg
