# -*- coding: utf-8 -*-
"""
astar_kc_baseline.py
------------------------------------------------------------
A* with kinematic constraints (A*-KC), ROI-fair baseline.

新增：
- 整体总超时控制 timeout_total_s
- 默认 180s 超时提醒
- 一旦总耗时超过 timeout_total_s，立即停止所有 ROI scale，并返回 timeout 原因
"""

import time
import heapq
import math
import numpy as np


# ===========================================================
# ROI definition (match planner-like)
# ===========================================================
def compute_planner_like_roi_bounds(start, goal, cell_size=30.0, max_radius=4000.0, scale=1.0):
    start = np.asarray(start, dtype=np.float64)
    goal = np.asarray(goal, dtype=np.float64)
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
# Height-map filled terrain (planner-like)
# ===========================================================
def build_topidx_from_points_xy_crop_zclip(points_xyz_xycropped, origin_xyz, grid_shape, cell_size):
    pts = np.asarray(points_xyz_xycropped, dtype=np.float64)
    o = np.asarray(origin_xyz, dtype=np.float64)
    nx, ny, nz = map(int, grid_shape)
    cell = float(cell_size)

    top_idx = np.full((nx, ny), -1, dtype=np.int32)
    if pts.size == 0:
        valid_xy = np.zeros((nx, ny), dtype=bool)
        return top_idx, valid_xy

    idx = np.floor((pts - o) / cell).astype(int)
    idx[:, 0] = np.clip(idx[:, 0], 0, nx - 1)
    idx[:, 1] = np.clip(idx[:, 1], 0, ny - 1)
    idx[:, 2] = np.clip(idx[:, 2], 0, nz - 1)

    np.maximum.at(top_idx, (idx[:, 0], idx[:, 1]), idx[:, 2])
    valid_xy = top_idx >= 0
    return top_idx, valid_xy


# ===========================================================
# direction utils
# ===========================================================
def build_neighbor_deltas():
    deltas = []
    for dx in (-4, -3, -2, -1, 0, 1, 2, 3, 4):
        for dy in (-4, -3, -2, -1, 0, 1, 2, 3, 4):
            for dz in (-4, -3, -2, -1, 0, 1, 2, 3, 4):
                if dx == 0 and dy == 0 and dz == 0:
                    continue
                deltas.append((dx, dy, dz))
    return deltas


ALL_DELTAS = build_neighbor_deltas()
DELTA_TO_DIR = {d: i for i, d in enumerate(ALL_DELTAS)}


def vec_norm(v):
    n = np.linalg.norm(v)
    if n < 1e-12:
        return v
    return v / n


def turn_angle_deg_from_dirs(dir_prev, dir_next):
    v1 = np.array(ALL_DELTAS[dir_prev][:2], dtype=np.float64)
    v2 = np.array(ALL_DELTAS[dir_next][:2], dtype=np.float64)
    n1 = np.linalg.norm(v1)
    n2 = np.linalg.norm(v2)
    if n1 < 1e-12 or n2 < 1e-12:
        return 0.0
    c = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
    return float(np.degrees(np.arccos(c)))


def pitch_angle_deg_from_dir(dir_id):
    dx, dy, dz = ALL_DELTAS[dir_id]
    horiz = math.sqrt(dx * dx + dy * dy)
    if horiz < 1e-12:
        return 90.0 if dz != 0 else 0.0
    return float(abs(np.degrees(np.arctan2(dz, horiz))))


# ===========================================================
# A*-KC on 3D grid
# ===========================================================
def astar_grid_3d_kc(
    start_world,
    goal_world,
    points_xycropped,
    origin_xyz,
    grid_shape,
    cell_size=30.0,
    z_clear=2.0,
    eps_idx=2.5,
    max_expand=200000,
    connectivity=26,
    enable_cone=True,
    enable_pitch=True,
    enable_turn=True,
    cone_deg=75.0,
    max_pitch_deg=30.0,
    max_turn_deg=60.0,
    turn_penalty_weight=0.15,
    timeout_total_s=None,
    global_t0=None,
):
    t0 = time.time()
    cell = float(cell_size)
    nx, ny, nz = map(int, grid_shape)
    origin = np.asarray(origin_xyz, dtype=np.float64)

    top_idx, valid_xy = build_topidx_from_points_xy_crop_zclip(
        points_xycropped, origin, (nx, ny, nz), cell
    )
    clearance_k = int(math.ceil(float(z_clear) / cell)) if z_clear > 0 else 0
    top_free = top_idx + clearance_k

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
        return None, {
            "reason": "start_or_goal_oob",
            "time": time.time() - t0,
            "expanded": 0,
            "grid_shape": (nx, ny, nz),
        }
    if not is_free(s_idx):
        return None, {
            "reason": "start_not_free",
            "time": time.time() - t0,
            "expanded": 0,
            "grid_shape": (nx, ny, nz),
        }
    if not is_free(g_idx):
        return None, {
            "reason": "goal_not_free",
            "time": time.time() - t0,
            "expanded": 0,
            "grid_shape": (nx, ny, nz),
        }

    deltas = []
    for dx, dy, dz in ALL_DELTAS:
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

    s_state = (int(s_idx[0]), int(s_idx[1]), int(s_idx[2]), -1)

    open_heap = []
    gscore = {}
    came = {}

    gscore[s_state] = 0.0
    heapq.heappush(open_heap, (h(s_idx), 0.0, s_state))

    expanded = 0
    best_goal_d2 = float("inf")
    best_state = s_state
    eps2 = float(eps_idx) * float(eps_idx)

    while open_heap:
        # ---------------- 整体总超时检查 ----------------
        if timeout_total_s is not None and global_t0 is not None:
            elapsed_total = time.time() - global_t0
            if elapsed_total >= float(timeout_total_s):
                return None, {
                    "reason": f"timeout_total_{int(timeout_total_s)}s",
                    "time": time.time() - t0,
                    "expanded": int(expanded),
                    "grid_shape": (nx, ny, nz),
                    "best_goal_dist_idx": float(math.sqrt(best_goal_d2)) if best_goal_d2 < float("inf") else float("inf"),
                }

        f, gcur, cur = heapq.heappop(open_heap)
        expanded += 1
        if expanded > int(max_expand):
            break

        cur_xyz = np.array(cur[:3], dtype=np.int32)
        cur_dir = int(cur[3])

        dg2 = float(np.sum((cur_xyz - g_idx) ** 2))
        if dg2 < best_goal_d2:
            best_goal_d2 = dg2
            best_state = cur

        if dg2 <= eps2:
            best_goal_d2 = 0.0
            best_state = cur
            break

        if gcur != gscore.get(cur, float("inf")):
            continue

        goal_vec_xy = np.array([g_idx[0] - cur_xyz[0], g_idx[1] - cur_xyz[1]], dtype=np.float64)
        goal_vec_xy = vec_norm(goal_vec_xy)

        for (dx, dy, dz), w in zip(deltas, delta_cost):
            nb_xyz = (cur[0] + dx, cur[1] + dy, cur[2] + dz)
            if not is_free(nb_xyz):
                continue

            nb_dir = DELTA_TO_DIR[(dx, dy, dz)]

            if enable_cone:
                move_xy = np.array([dx, dy], dtype=np.float64)
                move_xy_n = np.linalg.norm(move_xy)
                goal_xy_n = np.linalg.norm(goal_vec_xy)
                if move_xy_n > 1e-12 and goal_xy_n > 1e-12:
                    c = float(np.dot(move_xy / move_xy_n, goal_vec_xy))
                    if c < math.cos(math.radians(cone_deg)):
                        continue

            if enable_pitch:
                if pitch_angle_deg_from_dir(nb_dir) > float(max_pitch_deg):
                    continue

            turn_deg = 0.0
            if enable_turn and cur_dir >= 0:
                turn_deg = turn_angle_deg_from_dirs(cur_dir, nb_dir)
                if turn_deg > float(max_turn_deg):
                    continue

            turn_penalty = float(turn_penalty_weight) * (turn_deg / 180.0)
            ng = gcur + w + turn_penalty

            nb_state = (nb_xyz[0], nb_xyz[1], nb_xyz[2], nb_dir)
            if ng < gscore.get(nb_state, float("inf")):
                gscore[nb_state] = ng
                came[nb_state] = cur
                nb_arr = np.array(nb_xyz, dtype=np.int32)
                heapq.heappush(open_heap, (ng + h(nb_arr), ng, nb_state))

    if best_goal_d2 != 0.0:
        return None, {
            "reason": "goal_not_reached",
            "time": time.time() - t0,
            "expanded": int(expanded),
            "best_goal_dist_idx": float(math.sqrt(best_goal_d2)) if best_goal_d2 < float("inf") else float("inf"),
            "grid_shape": (nx, ny, nz),
            "eps_idx": float(eps_idx),
            "z_clear": float(z_clear),
            "connectivity": int(connectivity),
        }

    path_states = [best_state]
    cur = best_state
    while cur != s_state:
        cur = came.get(cur, None)
        if cur is None:
            return None, {
                "reason": "backtrack_failed",
                "time": time.time() - t0,
                "expanded": int(expanded),
            }
        path_states.append(cur)
    path_states.reverse()

    path_idx = [s[:3] for s in path_states]
    path_world = [
        tuple(map(float, idx_to_world_center(np.array(ii, dtype=np.float64), origin, cell)))
        for ii in path_idx
    ]

    return path_world, {
        "reason": "ok",
        "time": time.time() - t0,
        "expanded": int(expanded),
        "grid_shape": (nx, ny, nz),
        "eps_idx": float(eps_idx),
        "z_clear": float(z_clear),
        "connectivity": int(connectivity),
        "enable_cone": bool(enable_cone),
        "enable_pitch": bool(enable_pitch),
        "enable_turn": bool(enable_turn),
        "cone_deg": float(cone_deg),
        "max_pitch_deg": float(max_pitch_deg),
        "max_turn_deg": float(max_turn_deg),
    }


# ===========================================================
# Progressive ROI wrapper
# ===========================================================
def astar_plan_3d_planner_roi_kc(
    start,
    goal,
    mesh_vertices_all,
    cell_size=30.0,
    max_radius=4000.0,
    scales=(1.0, 1.5, 2.0),
    z_clear=2.0,
    eps_idx=2.5,
    max_expand_total=200000,
    connectivity=26,
    enable_cone=True,
    enable_pitch=True,
    enable_turn=True,
    cone_deg=75.0,
    max_pitch_deg=30.0,
    max_turn_deg=60.0,
    turn_penalty_weight=0.15,
    timeout_total_s=180.0,   # 整体总超时，默认 180s
):
    pts = np.asarray(mesh_vertices_all, dtype=np.float64)
    t0 = time.time()

    scales = list(scales)
    per_stage = max(20000, int(max_expand_total / max(1, len(scales))))

    last_dbg = None
    for sc in scales:
        # ---------------- 整体总超时检查（进入每个 scale 前） ----------------
        elapsed_total = time.time() - t0
        if timeout_total_s is not None and elapsed_total >= float(timeout_total_s):
            last_dbg = last_dbg or {}
            last_dbg["reason"] = f"timeout_total_{int(timeout_total_s)}s"
            last_dbg["time_total"] = elapsed_total
            last_dbg["max_expand_total"] = int(max_expand_total)
            print(f"[A*-KC TIMEOUT] total elapsed = {elapsed_total:.2f}s >= {float(timeout_total_s):.1f}s, stop all scales.")
            return None, last_dbg

        bmin, bmax, radius = compute_planner_like_roi_bounds(
            start, goal, cell_size=cell_size, max_radius=max_radius, scale=sc
        )
        x0, y0, z0 = bmin
        x1, y1, z1 = bmax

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

        path, dbg = astar_grid_3d_kc(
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
            enable_cone=enable_cone,
            enable_pitch=enable_pitch,
            enable_turn=enable_turn,
            cone_deg=cone_deg,
            max_pitch_deg=max_pitch_deg,
            max_turn_deg=max_turn_deg,
            turn_penalty_weight=turn_penalty_weight,
            timeout_total_s=timeout_total_s,
            global_t0=t0,
        )
        dbg["roi_scale"] = float(sc)
        dbg["roi_radius"] = float(radius)
        dbg["expand_budget_stage"] = int(per_stage)
        last_dbg = dbg

        if dbg.get("reason", "") == f"timeout_total_{int(timeout_total_s)}s":
            dbg["time_total"] = time.time() - t0
            print(f"[A*-KC TIMEOUT] total elapsed = {dbg['time_total']:.2f}s >= {float(timeout_total_s):.1f}s, stop all scales.")
            return None, dbg

        if path is not None and len(path) > 1:
            dbg["time_total"] = time.time() - t0
            return path, dbg

    last_dbg = last_dbg or {}
    last_dbg["reason"] = "goal_not_reached_all_scales"
    last_dbg["time_total"] = time.time() - t0
    last_dbg["max_expand_total"] = int(max_expand_total)
    return None, last_dbg