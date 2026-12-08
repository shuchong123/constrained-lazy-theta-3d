# -*- coding: utf-8 -*-
"""
Coarse_LazyTheta3D_constrained_fast_protected_dynamic_final.py
------------------------------------------------------------
Lazy-Theta* 粗框架 + 飞行约束 + PLY地形支持 + 动态豁免保护版（终点修复旧逻辑版）
✅ 改进要点：
  - 旧版距离终止条件 (<2.5 idx) 回归，保证稳定退出
  - 起终点豁免保护
  - 平滑路径（首尾固定，快速版本）
  - 搜索与显示稳定，SAFE_DIST=45 仍能收敛
  - ✅ 修复：ROI/grid bbox 用 start/goal±radius 定义，避免 g_idx 越界

【计时口径】
  - ✅ 只统计：路径规划执行(search) + 平滑(smooth) 时间
  - ❌ 不统计：地形加载/下采样/ROI裁剪/grid建立/膨胀等预处理时间
  - coarse_lazytheta_path() 返回 (path, mesh, timing)

【消融支持参数】
  - enable_smoothing: 是否平滑（默认 True）
  - enable_los_jump: Lazy-Theta 的 LOS 跳线是否启用（默认 True）
  - enable_cone / enable_pitch / enable_turn: 三类约束开关（默认全 True）
  - roi_scales: ROI 多尺度列表（默认 (1.0,1.5,2.0)）

【新增：限时】
  - time_limit_s: 单次 ROI scale 内的搜索限时（秒），默认 600s=10min
    超时则退出本 scale，尝试下一个 scale
"""

import numpy as np
import open3d as o3d
import heapq, time, math
from scipy.ndimage import binary_dilation

# ===========================================================
# 参数区（默认参数）
# ===========================================================
MAX_PITCH_DEG = 30.0
MAX_TURN_DEG  = 60.0
SAFE_Z_MARGIN = 2
SAFE_DIST_M   = 45.0
STEP_BASE_M   = 15.0
CONE_DEG      = 75.0
W_HEURISTIC   = 1.6


# ===========================================================
# 工具函数
# ===========================================================
def euclid(a, b):
    return float(np.linalg.norm(np.array(a) - np.array(b)))


def angle_between(v1, v2):
    dot = np.dot(v1, v2)
    denom = np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-6
    cos_a = np.clip(dot / denom, -1.0, 1.0)
    return np.degrees(np.arccos(cos_a))


def line_of_sight(p1, p2, grid, step_base_vox=1, safe_dist_layers=1):
    """密采样线视检测（用于 Lazy-Theta 跳线判定）"""
    p1, p2 = np.array(p1, float), np.array(p2, float)
    dist = np.linalg.norm(p2 - p1)
    if dist < 1e-6:
        return True
    n_steps = max(int(dist * 2), int(dist / max(1, step_base_vox)), 20)
    direction = (p2 - p1) / n_steps
    shape = grid.shape
    for i in range(n_steps + 1):
        pt = p1 + direction * i
        x, y, z = np.round(pt).astype(int)
        if not (0 <= x < shape[0] and 0 <= y < shape[1] and 0 <= z < shape[2]):
            continue
        x0, x1 = max(0, x - safe_dist_layers), min(shape[0], x + safe_dist_layers + 1)
        y0, y1 = max(0, y - safe_dist_layers), min(shape[1], y + safe_dist_layers + 1)
        z0, z1 = max(0, z - safe_dist_layers), min(shape[2], z + safe_dist_layers + 1)
        if np.any(grid[x0:x1, y0:y1, z0:z1] == 1):
            return False
    return True


# ===========================================================
# Lazy-Theta 主体（支持消融开关 + 限时）
# ===========================================================
def lazy_theta_star_constrained(
    grid,
    start,
    goal,
    step_base_vox=1,
    safe_dist_layers=1,
    *,
    enable_los_jump=True,
    enable_cone=True,
    enable_pitch=True,
    enable_turn=True,
    cone_deg=CONE_DEG,
    max_pitch_deg=MAX_PITCH_DEG,
    max_turn_deg=MAX_TURN_DEG,
    time_limit_s=600.0,   # ✅ 新增：搜索限时（秒）
):
    start, goal = tuple(start), tuple(goal)
    print(f"[SEARCH] enter lazy_theta_star_constrained: grid={grid.shape}, start={start}, goal={goal}")

    open_list = [(euclid(start, goal), start)]
    came_from = {start: None}
    g = {start: 0.0}
    closed = set()

    # 心跳打印参数
    progress_every = 20000
    time_every = 5.0
    t0 = time.time()
    last_print_t = t0
    popped = 0

    # 记录“最好到终点”的节点（用于调试）
    best_node = start
    best_dist = euclid(start, goal)

    while open_list:
        # ✅ 限时：只限搜索循环（算法执行）
        now = time.time()
        if (time_limit_s is not None) and ((now - t0) >= float(time_limit_s)):
            dt = now - t0
            print(f"[TIMEOUT] search exceeded {float(time_limit_s):.1f}s (elapsed={dt:.1f}s). "
                  f"Skip this ROI scale.")
            return []  # 让上层进入下一个 scale

        _, current = heapq.heappop(open_list)
        if current in closed:
            continue
        closed.add(current)
        popped += 1

        # 维护 best（调试用）
        dcur = euclid(current, goal)
        if dcur < best_dist:
            best_dist = dcur
            best_node = current

        now = time.time()
        if (popped % progress_every == 0) or ((now - last_print_t) >= time_every):
            best_f = open_list[0][0] if open_list else float("inf")
            dt = now - t0
            print(f"[SEARCH] t={dt:.1f}s  expanded={popped}  open={len(open_list)}  "
                  f"best_f={best_f:.2f}  current={current}  best_dist={best_dist:.2f}")
            last_print_t = now

        # 旧版终止条件（不强制 LOS）
        if euclid(current, goal) < 2.5:
            if current != goal:
                came_from[goal] = current
                g[goal] = g[current] + euclid(current, goal)
            current = goal
            print(f"[EXIT] 终止条件触发: 当前 {current}, 距离 {euclid(current, goal):.2f} < 2.5")
            break

        # cone 用到的“朝向目标”方向（XY）
        goal_vec = np.array(goal[:2]) - np.array(current[:2])
        gnorm = np.linalg.norm(goal_vec) + 1e-9
        goal_dir = goal_vec / gnorm

        for dx in range(-3, 4):
            for dy in range(-3, 4):
                for dz in (-1, 0, 1):
                    if dx == dy == dz == 0:
                        continue

                    nb = (current[0] + dx, current[1] + dy, current[2] + dz)

                    # 越界/高度检查
                    if (
                        nb[0] < 0 or nb[0] >= grid.shape[0]
                        or nb[1] < 0 or nb[1] >= grid.shape[1]
                        or nb[2] < SAFE_Z_MARGIN or nb[2] >= grid.shape[2]
                    ):
                        continue

                    # 障碍
                    if grid[nb] > 0:
                        continue

                    # ---------------------------
                    # 约束：cone / pitch / turn
                    # ---------------------------
                    if enable_cone:
                        move_dir = np.array([dx, dy], float)
                        if np.linalg.norm(move_dir) > 1e-9:
                            cosang = np.dot(move_dir / np.linalg.norm(move_dir), goal_dir)
                            if cosang < np.cos(np.radians(cone_deg)):
                                continue

                    if enable_pitch:
                        dz_val = nb[2] - current[2]
                        dist_xy = np.linalg.norm([dx, dy])
                        if dist_xy == 0:
                            continue
                        pitch = np.degrees(np.arctan2(dz_val, dist_xy))
                        if abs(pitch) > max_pitch_deg:
                            continue

                    parent = came_from.get(current)

                    if enable_turn and (parent is not None):
                        v1 = np.array(current) - np.array(parent)
                        v2 = np.array(nb) - np.array(current)
                        turn_angle = angle_between(v1[:2], v2[:2])
                        if turn_angle > max_turn_deg:
                            continue

                    # ---------------------------
                    # Lazy-Theta 跳线（可消融）
                    # ---------------------------
                    if enable_los_jump and parent and line_of_sight(parent, nb, grid, step_base_vox, safe_dist_layers):
                        cand_parent = parent
                        new_g = g[parent] + euclid(parent, nb)
                    else:
                        cand_parent = current
                        new_g = g[current] + euclid(current, nb)

                    # 防止自指
                    if nb == cand_parent:
                        continue

                    # 仅在更优时更新（防乱链/环）
                    if (nb not in g) or (new_g + 1e-9 < g[nb]):
                        g[nb] = new_g
                        came_from[nb] = cand_parent
                        f_new = new_g + W_HEURISTIC * euclid(nb, goal)
                        heapq.heappush(open_list, (f_new, nb))

    if len(g) == 0:
        return []

    node = goal if goal in came_from else min(g.keys(), key=lambda n: euclid(n, goal))
    dist_end = euclid(node, goal)
    print(f"[DEBUG] 最接近终点节点: {node}, 偏差={dist_end:.2f} 体素")

    # 回溯：visited 防环
    path, visited = [], set()
    while node is not None:
        if node in visited:
            print(f"[ERROR] 回溯检测到环: node={node}, came_from[node]={came_from.get(node)}")
            break
        visited.add(node)
        path.append(node)
        node = came_from.get(node, None)

    return path[::-1]


# ===========================================================
# 平滑函数（快速版）
# ===========================================================
def smooth_path(path_points, grid, step_vox=1, safe_layers=1,
                alpha=0.4, iter_max=12, sample_stride=2):
    """快速平滑（降采样 + 早停 + 首尾固定）"""
    if len(path_points) < 4:
        return path_points
    pts = np.array(path_points, float)
    smoothed = pts.copy()
    shape = grid.shape

    def fast_los(p1, p2):
        p1, p2 = np.array(p1, float), np.array(p2, float)
        d = np.linalg.norm(p2 - p1)
        if d < 1e-6:
            return True
        n = max(8, int(d / sample_stride))
        t = np.linspace(0, 1, n)
        xs = np.round(p1[0] + (p2[0] - p1[0]) * t).astype(int)
        ys = np.round(p1[1] + (p2[1] - p1[1]) * t).astype(int)
        zs = np.round(p1[2] + (p2[2] - p1[2]) * t).astype(int)
        xs = np.clip(xs, 0, shape[0]-1)
        ys = np.clip(ys, 0, shape[1]-1)
        zs = np.clip(zs, 0, shape[2]-1)
        return not np.any(grid[xs, ys, zs] > 0)

    for _ in range(iter_max):
        moved = False
        for i in range(1, len(pts)-1):
            p_prev, p_next = smoothed[i-1], smoothed[i+1]
            p_target = (p_prev + p_next) / 2
            if fast_los(p_prev, p_target) and fast_los(p_target, p_next):
                smoothed[i] = smoothed[i]*(1-alpha) + p_target*alpha
                moved = True
        if not moved:
            break

    smoothed[0] = pts[0]
    smoothed[-1] = pts[-1]

    return [tuple(p) for p in smoothed]


# ===========================================================
# 主函数（支持消融开关 + 搜索限时）
# ===========================================================
def coarse_lazytheta_path(
    ply_path,
    start,
    goal,
    voxel_size=5.0,
    cell_size=30.0,
    max_radius=4000,
    *,
    roi_scales=(1.0, 1.5, 2.0),
    enable_smoothing=True,
    smooth_alpha=0.4,
    smooth_iter_max=40,
    enable_los_jump=True,
    enable_cone=True,
    enable_pitch=True,
    enable_turn=True,
    cone_deg=CONE_DEG,
    max_pitch_deg=MAX_PITCH_DEG,
    max_turn_deg=MAX_TURN_DEG,
    time_limit_s=600.0,   # ✅ 新增：每个 ROI scale 的搜索限时（秒）
):
    """
    返回:
      path_world, mesh_s, timing
    timing 只包含:
      - search_time: 路径规划搜索时间
      - smooth_time: 平滑时间（若 enable_smoothing=False 则为 0）
      - plan_smooth_time: search + smooth
    """
    timing = {"search_time": 0.0, "smooth_time": 0.0, "plan_smooth_time": 0.0}

    print("[STEP1] 读取并下采样地形 ...")
    mesh = o3d.io.read_triangle_mesh(ply_path)
    mesh_s = mesh.simplify_vertex_clustering(voxel_size=voxel_size)
    print(f"[DEBUG] simplify_vertex_clustering(voxel_size={voxel_size}) 后 mesh_s 顶点数 = {len(mesh_s.vertices)}")

    pts = np.asarray(mesh_s.vertices)

    safe_dist_layers = max(1, int(round(SAFE_DIST_M / cell_size)))
    step_base_vox = max(1, int(round(STEP_BASE_M / cell_size)))
    dist_xy = np.linalg.norm(np.array(start[:2]) - np.array(goal[:2]))
    base_radius = max(200.0, 0.5 * dist_xy)

    for scale in list(roi_scales):
        print(f"\n[STEP2] ROI 裁剪 scale={scale:.1f} ...")
        radius = min(max_radius, base_radius * float(scale))

        # bbox（start/goal ± radius）
        x0 = min(start[0], goal[0]) - radius
        x1 = max(start[0], goal[0]) + radius
        y0 = min(start[1], goal[1]) - radius
        y1 = max(start[1], goal[1]) + radius

        z_margin = 2.0 * float(cell_size)
        z0 = min(start[2], goal[2]) - z_margin
        z1 = max(start[2], goal[2]) + z_margin

        cropped = pts[
            (pts[:, 0] >= x0) & (pts[:, 0] <= x1) &
            (pts[:, 1] >= y0) & (pts[:, 1] <= y1)
        ]
        print(f"[INFO] ROI点数={len(cropped)}")
        if len(cropped) < 300:
            continue

        xmin, ymin, zmin = x0, y0, z0
        xmax, ymax, zmax = x1, y1, z1

        nx = int(np.ceil((xmax - xmin) / cell_size)) + 1
        ny = int(np.ceil((ymax - ymin) / cell_size)) + 1
        nz = int(np.ceil((zmax - zmin) / cell_size)) + 1

        grid = np.zeros((nx, ny, nz), dtype=np.uint8)

        idx = ((cropped - [xmin, ymin, zmin]) / cell_size).astype(int)
        idx[:, 0] = np.clip(idx[:, 0], 0, nx - 1)
        idx[:, 1] = np.clip(idx[:, 1], 0, ny - 1)
        idx[:, 2] = np.clip(idx[:, 2], 0, nz - 1)
        grid[idx[:, 0], idx[:, 1], idx[:, 2]] = 1

        print(f"[DEBUG] Grid 建立完成: 尺寸=({nx},{ny},{nz})")

        # 填充地表（单层地表 -> 立柱填充）
        top_idx = grid.shape[2] - np.argmax(grid[:, :, ::-1] > 0, axis=2)
        top_idx[top_idx == grid.shape[2]] = 0
        mask = (np.arange(grid.shape[2])[None, None, :] <= top_idx[:, :, None])
        grid = np.logical_or(grid, mask).astype(np.uint8)

        s_idx = np.round((np.array(start) - [xmin, ymin, zmin]) / cell_size).astype(int)
        g_idx = np.round((np.array(goal) - [xmin, ymin, zmin]) / cell_size).astype(int)

        print("s_idx =", s_idx)
        print("g_idx =", g_idx)

        if not (0 <= s_idx[0] < nx and 0 <= s_idx[1] < ny and 0 <= s_idx[2] < nz and
                0 <= g_idx[0] < nx and 0 <= g_idx[1] < ny and 0 <= g_idx[2] < nz):
            print(f"[WARN] s/g out of grid -> continue扩大ROI. grid=({nx},{ny},{nz})")
            continue

        print("top_idx at goal XY =", top_idx[g_idx[0], g_idx[1]])
        print("grid[g_idx] =", grid[g_idx[0], g_idx[1], g_idx[2]])

        # 起终点豁免区域
        def mark_region(center):
            r = max(2, int(round(SAFE_DIST_M / cell_size)))
            x0_, y0_, z0_ = center
            for x in range(max(0, x0_-r), min(nx, x0_+r+1)):
                for y in range(max(0, y0_-r), min(ny, y0_+r+1)):
                    for z in range(max(0, z0_-r), min(nz, z0_+r+1)):
                        grid[x, y, z] = 2

        mark_region(s_idx)
        mark_region(g_idx)

        inflate_layers = max(1, int(np.ceil(SAFE_DIST_M / cell_size)))
        print(f"[STEP2.4] binary_dilation begin: inflate_layers={inflate_layers}, grid_shape={grid.shape}")
        t_bd = time.time()
        grid = binary_dilation(grid == 1, iterations=inflate_layers).astype(np.uint8)
        bd_time = time.time() - t_bd
        print(f"[STEP2.4] binary_dilation done: {bd_time:.2f}s")

        # 恢复豁免
        grid[grid == 2] = 0
        for c in [s_idx, g_idx]:
            x0_, y0_, z0_ = c
            grid[max(0, x0_-1):x0_+2, max(0, y0_-1):y0_+2, max(0, z0_-1):z0_+2] = 0

        # -----------------------------
        # 搜索计时（仅算法执行）
        # -----------------------------
        print("[STEP2.5] 开始 Lazy-Theta 搜索 ...")
        t_search = time.time()
        path_idx = lazy_theta_star_constrained(
            grid, s_idx, g_idx,
            step_base_vox=step_base_vox,
            safe_dist_layers=safe_dist_layers,
            enable_los_jump=enable_los_jump,
            enable_cone=enable_cone,
            enable_pitch=enable_pitch,
            enable_turn=enable_turn,
            cone_deg=cone_deg,
            max_pitch_deg=max_pitch_deg,
            max_turn_deg=max_turn_deg,
            time_limit_s=time_limit_s,   # ✅ 传入限时
        )
        search_time = time.time() - t_search

        if len(path_idx) > 2:
            # -----------------------------
            # 平滑计时（仅平滑）
            # -----------------------------
            smooth_time = 0.0
            if enable_smoothing:
                print("[STEP3] 执行路径平滑 ...")
                t_smooth = time.time()
                path_smooth_vox = smooth_path(
                    path_idx, grid,
                    step_vox=step_base_vox,
                    safe_layers=safe_dist_layers,
                    alpha=float(smooth_alpha),
                    iter_max=int(smooth_iter_max),
                )
                smooth_time = time.time() - t_smooth
            else:
                path_smooth_vox = path_idx

            path_world = [tuple(np.array(p) * cell_size + [xmin, ymin, zmin]) for p in path_smooth_vox]

            timing["search_time"] = float(search_time)
            timing["smooth_time"] = float(smooth_time)
            timing["plan_smooth_time"] = float(search_time + smooth_time)

            print(f"[TIME] search={timing['search_time']:.2f}s  smooth={timing['smooth_time']:.2f}s  "
                  f"search+smooth={timing['plan_smooth_time']:.2f}s")

            return path_world, mesh_s, timing
        else:
            # 包含：找不到路 / 触发 TIMEOUT
            print(f"[INFO] 本轮 ROI 未找到有效路径（search耗时 {search_time:.2f}s）")

    print("[WARN] 所有 ROI 均失败，使用全图（此版本仍返回空路径）")
    return [], mesh_s, timing
