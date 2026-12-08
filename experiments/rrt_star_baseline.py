# -*- coding: utf-8 -*-
"""
rrt_star_baseline.py
------------------------------------------------------------
RRT* baseline with planner-like ROI fairness.

特点：
- ROI / 网格构建 / 地表立柱填充 / 安全膨胀 参考主方法
- 支持 turn / pitch / cone 轻量约束
- 时间预算控制，适合论文实验
"""

import time
import math
import numpy as np
from scipy.ndimage import binary_dilation


SAFE_DIST_M = 45.0
MAX_PITCH_DEG = 30.0
MAX_TURN_DEG = 60.0
CONE_DEG = 75.0


# ===========================================================
# ROI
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


def euclid(a, b):
    return float(np.linalg.norm(np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)))


def angle_between_deg(v1, v2):
    v1 = np.asarray(v1, dtype=np.float64)
    v2 = np.asarray(v2, dtype=np.float64)
    n1 = np.linalg.norm(v1)
    n2 = np.linalg.norm(v2)
    if n1 < 1e-12 or n2 < 1e-12:
        return 0.0
    c = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
    return float(np.degrees(np.arccos(c)))


# ===========================================================
# Grid build (planner-like)
# ===========================================================
def build_fair_grid_from_points(points_xyz_all, start, goal, cell_size=30.0, max_radius=4000.0, scale=1.0):
    pts = np.asarray(points_xyz_all, dtype=np.float64)
    bmin, bmax, radius = compute_planner_like_roi_bounds(
        start, goal, cell_size=cell_size, max_radius=max_radius, scale=scale
    )
    x0, y0, z0 = bmin
    x1, y1, z1 = bmax

    cropped = pts[
        (pts[:, 0] >= x0) & (pts[:, 0] <= x1) &
        (pts[:, 1] >= y0) & (pts[:, 1] <= y1)
    ]
    if len(cropped) < 300:
        return None

    nx = int(np.ceil((x1 - x0) / cell_size)) + 1
    ny = int(np.ceil((y1 - y0) / cell_size)) + 1
    nz = int(np.ceil((z1 - z0) / cell_size)) + 1
    if nx <= 2 or ny <= 2 or nz <= 2:
        return None

    grid = np.zeros((nx, ny, nz), dtype=np.uint8)

    idx = ((cropped - [x0, y0, z0]) / cell_size).astype(int)
    idx[:, 0] = np.clip(idx[:, 0], 0, nx - 1)
    idx[:, 1] = np.clip(idx[:, 1], 0, ny - 1)
    idx[:, 2] = np.clip(idx[:, 2], 0, nz - 1)
    grid[idx[:, 0], idx[:, 1], idx[:, 2]] = 1

    top_idx = grid.shape[2] - np.argmax(grid[:, :, ::-1] > 0, axis=2)
    top_idx[top_idx == grid.shape[2]] = 0
    mask = (np.arange(grid.shape[2])[None, None, :] <= top_idx[:, :, None])
    grid = np.logical_or(grid, mask).astype(np.uint8)

    s_idx = np.round((np.array(start) - [x0, y0, z0]) / cell_size).astype(int)
    g_idx = np.round((np.array(goal) - [x0, y0, z0]) / cell_size).astype(int)

    if not (0 <= s_idx[0] < nx and 0 <= s_idx[1] < ny and 0 <= s_idx[2] < nz and
            0 <= g_idx[0] < nx and 0 <= g_idx[1] < ny and 0 <= g_idx[2] < nz):
        return None

    # 起终点豁免
    mark = np.zeros_like(grid, dtype=np.uint8)

    def mark_region(center):
        r = max(2, int(round(SAFE_DIST_M / cell_size)))
        cx, cy, cz = center
        for x in range(max(0, cx - r), min(nx, cx + r + 1)):
            for y in range(max(0, cy - r), min(ny, cy + r + 1)):
                for z in range(max(0, cz - r), min(nz, cz + r + 1)):
                    mark[x, y, z] = 1

    mark_region(s_idx)
    mark_region(g_idx)

    inflate_layers = max(1, int(np.ceil(SAFE_DIST_M / cell_size)))
    occ = binary_dilation(grid == 1, iterations=inflate_layers).astype(np.uint8)
    occ[mark == 1] = 0

    for c in [s_idx, g_idx]:
        x0_, y0_, z0_ = c
        occ[max(0, x0_ - 1):x0_ + 2, max(0, y0_ - 1):y0_ + 2, max(0, z0_ - 1):z0_ + 2] = 0

    return {
        "grid": occ,
        "origin": bmin,
        "shape": (nx, ny, nz),
        "s_idx": s_idx,
        "g_idx": g_idx,
        "roi_radius": radius,
        "roi_scale": scale,
    }


# ===========================================================
# collision / los
# ===========================================================
def is_free_idx(idx, grid):
    x, y, z = map(int, idx)
    sx, sy, sz = grid.shape
    if not (0 <= x < sx and 0 <= y < sy and 0 <= z < sz):
        return False
    return grid[x, y, z] == 0


def line_of_sight_idx(p1, p2, grid):
    p1 = np.asarray(p1, dtype=np.float64)
    p2 = np.asarray(p2, dtype=np.float64)
    dist = np.linalg.norm(p2 - p1)
    if dist < 1e-9:
        return True
    n = max(10, int(dist * 2))
    for i in range(n + 1):
        t = i / n
        pt = p1 + (p2 - p1) * t
        ii = np.round(pt).astype(int)
        if not is_free_idx(ii, grid):
            return False
    return True


# ===========================================================
# node
# ===========================================================
class Node:
    __slots__ = ("idx", "parent", "cost")

    def __init__(self, idx, parent=None, cost=0.0):
        self.idx = tuple(map(int, idx))
        self.parent = parent
        self.cost = float(cost)


# ===========================================================
# kinematic checks
# ===========================================================
def move_pitch_ok(a, b, max_pitch_deg):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    d = b - a
    horiz = np.linalg.norm(d[:2])
    if horiz < 1e-12:
        return False
    pitch = abs(np.degrees(np.arctan2(d[2], horiz)))
    return pitch <= float(max_pitch_deg)


def turn_ok(parent_idx, cur_idx, nxt_idx, max_turn_deg):
    if parent_idx is None:
        return True
    v1 = np.asarray(cur_idx, dtype=np.float64) - np.asarray(parent_idx, dtype=np.float64)
    v2 = np.asarray(nxt_idx, dtype=np.float64) - np.asarray(cur_idx, dtype=np.float64)
    return angle_between_deg(v1[:2], v2[:2]) <= float(max_turn_deg)


def cone_ok(cur_idx, nxt_idx, goal_idx, cone_deg):
    move_xy = np.asarray(nxt_idx, dtype=np.float64)[:2] - np.asarray(cur_idx, dtype=np.float64)[:2]
    goal_xy = np.asarray(goal_idx, dtype=np.float64)[:2] - np.asarray(cur_idx, dtype=np.float64)[:2]
    n1 = np.linalg.norm(move_xy)
    n2 = np.linalg.norm(goal_xy)
    if n1 < 1e-12 or n2 < 1e-12:
        return True
    c = float(np.dot(move_xy / n1, goal_xy / n2))
    return c >= math.cos(math.radians(cone_deg))


# ===========================================================
# RRT*
# ===========================================================
def rrt_star_grid(
    grid,
    s_idx,
    g_idx,
    *,
    time_limit_s=5.0,
    max_iter=20000,
    step_vox=3.0,
    goal_radius_vox=2.5,
    neighbor_radius_vox=6.0,
    goal_sample_rate=0.12,
    enable_cone=True,
    enable_pitch=True,
    enable_turn=True,
    cone_deg=CONE_DEG,
    max_pitch_deg=MAX_PITCH_DEG,
    max_turn_deg=MAX_TURN_DEG,
):
    t0 = time.time()
    sx, sy, sz = grid.shape

    root = Node(s_idx, parent=None, cost=0.0)
    nodes = [root]
    best_goal = None

    def sample_free():
        if np.random.rand() < goal_sample_rate:
            return tuple(map(int, g_idx))
        for _ in range(200):
            q = (
                np.random.randint(0, sx),
                np.random.randint(0, sy),
                np.random.randint(0, sz),
            )
            if is_free_idx(q, grid):
                return q
        return tuple(map(int, g_idx))

    def nearest(q):
        qv = np.asarray(q, dtype=np.float64)
        ds = [np.linalg.norm(np.asarray(n.idx, dtype=np.float64) - qv) for n in nodes]
        return nodes[int(np.argmin(ds))]

    def steer(q_from, q_to, step_vox):
        a = np.asarray(q_from, dtype=np.float64)
        b = np.asarray(q_to, dtype=np.float64)
        d = b - a
        n = np.linalg.norm(d)
        if n < 1e-12:
            return tuple(map(int, q_from))
        step = min(float(step_vox), float(n))
        q_new = np.round(a + d / n * step).astype(int)
        return tuple(map(int, q_new))

    def near_nodes(q, radius):
        qv = np.asarray(q, dtype=np.float64)
        out = []
        r2 = float(radius) * float(radius)
        for n in nodes:
            d2 = float(np.sum((np.asarray(n.idx, dtype=np.float64) - qv) ** 2))
            if d2 <= r2:
                out.append(n)
        return out

    it = 0
    while it < int(max_iter):
        it += 1
        if (time.time() - t0) >= float(time_limit_s):
            break

        q_rand = sample_free()
        q_near = nearest(q_rand)
        q_new = steer(q_near.idx, q_rand, step_vox)

        if q_new == q_near.idx:
            continue
        if not is_free_idx(q_new, grid):
            continue
        if not line_of_sight_idx(q_near.idx, q_new, grid):
            continue

        if enable_pitch and (not move_pitch_ok(q_near.idx, q_new, max_pitch_deg)):
            continue
        if enable_turn and (not turn_ok(q_near.parent.idx if q_near.parent is not None else None, q_near.idx, q_new, max_turn_deg)):
            continue
        if enable_cone and (not cone_ok(q_near.idx, q_new, g_idx, cone_deg)):
            continue

        near = near_nodes(q_new, neighbor_radius_vox)

        best_parent = q_near
        best_cost = q_near.cost + euclid(q_near.idx, q_new)

        for nb in near:
            if not line_of_sight_idx(nb.idx, q_new, grid):
                continue
            if enable_pitch and (not move_pitch_ok(nb.idx, q_new, max_pitch_deg)):
                continue
            if enable_turn and (not turn_ok(nb.parent.idx if nb.parent is not None else None, nb.idx, q_new, max_turn_deg)):
                continue
            if enable_cone and (not cone_ok(nb.idx, q_new, g_idx, cone_deg)):
                continue

            cand = nb.cost + euclid(nb.idx, q_new)
            if cand < best_cost:
                best_cost = cand
                best_parent = nb

        new_node = Node(q_new, parent=best_parent, cost=best_cost)
        nodes.append(new_node)

        for nb in near:
            if nb is best_parent:
                continue
            if not line_of_sight_idx(new_node.idx, nb.idx, grid):
                continue
            if enable_pitch and (not move_pitch_ok(new_node.idx, nb.idx, max_pitch_deg)):
                continue
            if enable_turn and (not turn_ok(new_node.parent.idx if new_node.parent is not None else None, new_node.idx, nb.idx, max_turn_deg)):
                continue

            cand = new_node.cost + euclid(new_node.idx, nb.idx)
            if cand + 1e-9 < nb.cost:
                nb.parent = new_node
                nb.cost = cand

        if euclid(new_node.idx, g_idx) <= float(goal_radius_vox):
            best_goal = new_node
            break

    if best_goal is None:
        dmin = float("inf")
        for n in nodes:
            d = euclid(n.idx, g_idx)
            if d < dmin:
                dmin = d
                best_goal = n

    path_idx = []
    cur = best_goal
    visited = set()
    while cur is not None:
        if cur.idx in visited:
            break
        visited.add(cur.idx)
        path_idx.append(cur.idx)
        cur = cur.parent
    path_idx.reverse()

    ok = euclid(path_idx[-1], g_idx) <= float(goal_radius_vox) if len(path_idx) > 0 else False

    return path_idx, {
        "reason": "ok" if ok else "goal_not_reached",
        "time_total": time.time() - t0,
        "nodes": len(nodes),
        "iterations": int(it),
        "goal_radius_vox": float(goal_radius_vox),
        "best_goal_dist_idx": float(euclid(path_idx[-1], g_idx)) if len(path_idx) > 0 else float("inf"),
    }


# ===========================================================
# Progressive ROI wrapper
# ===========================================================
def rrt_star_plan_3d_planner_roi(
    start,
    goal,
    mesh_vertices_all,
    cell_size=30.0,
    max_radius=4000.0,
    scales=(1.0, 1.5, 2.0),
    time_limit_total=5.0,
    max_iter_total=20000,
    step_vox=3.0,
    goal_radius_vox=2.5,
    neighbor_radius_vox=6.0,
    goal_sample_rate=0.12,
    enable_cone=True,
    enable_pitch=True,
    enable_turn=True,
    cone_deg=CONE_DEG,
    max_pitch_deg=MAX_PITCH_DEG,
    max_turn_deg=MAX_TURN_DEG,
):
    pts = np.asarray(mesh_vertices_all, dtype=np.float64)
    t0 = time.time()

    scales = list(scales)
    per_stage_time = float(time_limit_total) / max(1, len(scales))
    per_stage_iter = max(3000, int(max_iter_total / max(1, len(scales))))

    last_dbg = None
    for sc in scales:
        grid_pack = build_fair_grid_from_points(
            pts, start, goal,
            cell_size=cell_size,
            max_radius=max_radius,
            scale=sc,
        )
        if grid_pack is None:
            last_dbg = {"reason": "roi_build_failed", "roi_scale": float(sc)}
            continue

        path_idx, dbg = rrt_star_grid(
            grid_pack["grid"],
            grid_pack["s_idx"],
            grid_pack["g_idx"],
            time_limit_s=per_stage_time,
            max_iter=per_stage_iter,
            step_vox=step_vox,
            goal_radius_vox=goal_radius_vox,
            neighbor_radius_vox=neighbor_radius_vox,
            goal_sample_rate=goal_sample_rate,
            enable_cone=enable_cone,
            enable_pitch=enable_pitch,
            enable_turn=enable_turn,
            cone_deg=cone_deg,
            max_pitch_deg=max_pitch_deg,
            max_turn_deg=max_turn_deg,
        )

        dbg["roi_scale"] = float(sc)
        dbg["roi_radius"] = float(grid_pack["roi_radius"])
        dbg["grid_shape"] = tuple(map(int, grid_pack["shape"]))
        last_dbg = dbg

        if len(path_idx) > 1:
            path_world = [
                tuple(map(float, idx_to_world_center(np.array(ii, dtype=np.float64), grid_pack["origin"], cell_size)))
                for ii in path_idx
            ]
            dbg["time_total_all_scales"] = time.time() - t0
            return path_world, dbg

    last_dbg = last_dbg or {}
    last_dbg["reason"] = "goal_not_reached_all_scales"
    last_dbg["time_total_all_scales"] = time.time() - t0
    return None, last_dbg