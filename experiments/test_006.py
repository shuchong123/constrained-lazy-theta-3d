# -*- coding: utf-8 -*-
"""
test_005.py
------------------------------------------------------------
对比：
1) coarse_lazytheta_path (MAIN)
2) A*-KC (A* with kinematic constraints)
3) RRT* baseline

说明：
- 直接基于 test_004.py 改写
- 删除 Ablation Study
- 保留同一批 start-goal 对进行公平对比
- 修复 RRT* 成功判定：只有末端真正到达 goal_idx 邻域才算成功
"""

import open3d as o3d
import open3d.visualization.gui as gui
import open3d.visualization.rendering as rendering
import numpy as np
import os
import sys

from Lazy_theta_star_coarse_3 import coarse_lazytheta_path
from astar_kc_baseline_2 import astar_plan_3d_planner_roi_kc
from rrt_star_baseline import rrt_star_plan_3d_planner_roi


# ===========================================================
# 同时输出到屏幕 + 文件（Tee）
# ===========================================================
class TeeStdout:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for st in self.streams:
            try:
                st.write(s)
            except Exception:
                pass

    def flush(self):
        for st in self.streams:
            try:
                st.flush()
            except Exception:
                pass


# ===========================================================
# 日志：屏幕 + txt 同时输出
# ===========================================================
LOG_PATH = "lazytheta_compare_test_006.txt"
log_file = open(LOG_PATH, "w", encoding="utf-8")
_console_stdout = sys.stdout
sys.stdout = TeeStdout(_console_stdout, log_file)
print(f"[LOG] 日志文件: {os.path.abspath(LOG_PATH)}\n")


# ===========================================================
# 参数区
# ===========================================================
PLY_PATH = os.environ.get("ABLATION_TERRAIN_PATH") or os.path.join(os.path.dirname(__file__), "data_sample", "Dense_hill.ply")

N_PAIRS = 30
RANDOM_SEED = 2

XY_INSET_M = 800.0

DO_PAIR_DIST_FILTER = False
MIN_HORIZ_DIST = 500.0
MAX_HORIZ_DIST = 9000.0

VOXEL_SIZE = 5.0
CELL_SIZE = 30.0
MAX_RADIUS = 4000.0

Z_ABOVE_MIN = 100.0
Z_ABOVE_MAX = 150.0

REQUIRE_GRID_ZERO = True

# 可视化（论文截图用）
SHOW_EACH_CASE = False


# ===========================================================
# MAIN 参数
# ===========================================================
MAIN_ROI_SCALES = (1.0, 1.5, 2.0)
MAIN_ENABLE_SMOOTHING = True
MAIN_ENABLE_LOS_JUMP = True
MAIN_ENABLE_CONE = True
MAIN_ENABLE_PITCH = True
MAIN_ENABLE_TURN = True


# ===========================================================
# A*-KC 参数
# ===========================================================
ENABLE_ASTAR_KC = True
ASTAR_KC_Z_CLEAR = 2.0
ASTAR_KC_SCALES = (1.0, 1.5, 2.0)
ASTAR_KC_MAX_EXPAND_TOTAL = 2000000
ASTAR_KC_CONNECTIVITY = 26
ASTAR_KC_EPS_IDX = 2.5

ASTAR_KC_ENABLE_CONE = True
ASTAR_KC_ENABLE_PITCH = True
ASTAR_KC_ENABLE_TURN = True
ASTAR_KC_CONE_DEG = 75.0
ASTAR_KC_MAX_PITCH_DEG = 30.0
ASTAR_KC_MAX_TURN_DEG = 60.0


# ===========================================================
# RRT* 参数（无约束版）
# ===========================================================
ENABLE_RRTSTAR = True
RRT_SCALES = (1.0, 1.5, 2.0)
RRT_TIME_LIMIT_TOTAL = 5.0
RRT_MAX_ITER_TOTAL = 24000
RRT_STEP_VOX = 2.0
RRT_GOAL_RADIUS_VOX = 2.0
RRT_NEIGHBOR_RADIUS_VOX = 8.0
RRT_GOAL_SAMPLE_RATE = 0.10


# ===========================================================
# 工具函数
# ===========================================================
def print_ply_xyz_range(ply_path):
    mesh = o3d.io.read_triangle_mesh(ply_path)
    v = np.asarray(mesh.vertices)
    xmin, ymin, zmin = v.min(axis=0)
    xmax, ymax, zmax = v.max(axis=0)
    print("[DEBUG] --- PLY 顶点坐标范围 ---")
    print(f"X[{xmin:.1f},{xmax:.1f}] Y[{ymin:.1f},{ymax:.1f}] Z[{zmin:.1f},{zmax:.1f}]")
    print(f"[INFO] 顶点数: {len(v)}\n")
    return v


def path_length(path):
    if path is None or len(path) < 2:
        return 0.0
    p = np.asarray(path, dtype=np.float64)
    return float(np.linalg.norm(p[1:] - p[:-1], axis=1).sum())


def straight_dist(start, goal):
    s = np.asarray(start, dtype=np.float64)
    g = np.asarray(goal, dtype=np.float64)
    return float(np.linalg.norm(g - s))


def summarize_stats(name, arr):
    arr = [x for x in arr if x is not None and np.isfinite(x)]
    if len(arr) == 0:
        print(f"[SUMMARY] {name}: empty")
        return
    a = np.asarray(arr, dtype=np.float64)
    print(f"[SUMMARY] {name}: mean={a.mean():.3f}  max={a.max():.3f}  std={a.std():.3f}  P95={np.percentile(a,95):.3f}")


def build_surface_height_map(mesh_vertices, cell_size=30.0):
    pts = np.asarray(mesh_vertices, dtype=np.float64)
    xmin, ymin, _ = pts.min(axis=0)
    xmax, ymax, _ = pts.max(axis=0)

    nx = int(np.floor((xmax - xmin) / cell_size)) + 1
    ny = int(np.floor((ymax - ymin) / cell_size)) + 1

    ix = np.floor((pts[:, 0] - xmin) / cell_size).astype(int)
    iy = np.floor((pts[:, 1] - ymin) / cell_size).astype(int)

    top_z = np.full((nx, ny), -np.inf, dtype=np.float64)
    valid = np.zeros((nx, ny), dtype=bool)

    for x, y, z in zip(ix, iy, pts[:, 2]):
        if 0 <= x < nx and 0 <= y < ny:
            if z > top_z[x, y]:
                top_z[x, y] = z
                valid[x, y] = True

    top_z[~valid] = 0.0
    return xmin, ymin, top_z, valid


def quick_check_grid_zero(mesh_vertices_for_gridcheck, start, goal, cell_size=30.0, max_radius=4000.0):
    pts = np.asarray(mesh_vertices_for_gridcheck, dtype=np.float64)
    dist_xy = np.linalg.norm(np.array(start[:2]) - np.array(goal[:2]))
    base_radius = max(200.0, 0.5 * dist_xy)
    radius = min(max_radius, base_radius)

    x0 = min(start[0], goal[0]) - radius
    x1 = max(start[0], goal[0]) + radius
    y0 = min(start[1], goal[1]) - radius
    y1 = max(start[1], goal[1]) + radius

    z_margin = 2.0 * float(cell_size)
    z0 = min(start[2], goal[2]) - z_margin
    z1 = max(start[2], goal[2]) + z_margin

    cropped = pts[(pts[:, 0] >= x0) & (pts[:, 0] <= x1) & (pts[:, 1] >= y0) & (pts[:, 1] <= y1)]
    if len(cropped) < 300:
        return False, None, None, None, None, None, None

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

    top_idx = grid.shape[2] - np.argmax(grid[:, :, ::-1] > 0, axis=2)
    top_idx[top_idx == grid.shape[2]] = 0
    mask = (np.arange(grid.shape[2])[None, None, :] <= top_idx[:, :, None])
    grid = np.logical_or(grid, mask).astype(np.uint8)

    s_idx = np.round((np.array(start) - [xmin, ymin, zmin]) / cell_size).astype(int)
    g_idx = np.round((np.array(goal) - [xmin, ymin, zmin]) / cell_size).astype(int)

    if not (0 <= s_idx[0] < nx and 0 <= s_idx[1] < ny and 0 <= s_idx[2] < nz and
            0 <= g_idx[0] < nx and 0 <= g_idx[1] < ny and 0 <= g_idx[2] < nz):
        return False, grid, None, s_idx, g_idx, None, grid.shape

    ok = (grid[s_idx[0], s_idx[1], s_idx[2]] == 0) and (grid[g_idx[0], g_idx[1], g_idx[2]] == 0)
    top_goal = int(top_idx[g_idx[0], g_idx[1]])
    return bool(ok), grid, (xmin, ymin, zmin), s_idx, g_idx, top_goal, grid.shape


def reached_goal_by_planner_index(mesh_vertices, start, goal, end_world, cell_size=30.0, max_radius=4000.0, eps_idx=2.5):
    ok_grid, grid, origin, s_idx, g_idx, top_goal, gshape = quick_check_grid_zero(
        mesh_vertices_for_gridcheck=mesh_vertices,
        start=start, goal=goal,
        cell_size=cell_size,
        max_radius=max_radius
    )
    if origin is None:
        return False, float("inf"), None, None, None, None

    xmin, ymin, zmin = origin
    end_idx = np.round((np.array(end_world) - [xmin, ymin, zmin]) / cell_size).astype(int)
    end_idx = np.clip(end_idx, [0, 0, 0], np.array(gshape) - 1)
    dist_idx = float(np.linalg.norm(end_idx - g_idx))
    ok = (dist_idx <= float(eps_idx))
    return ok, dist_idx, end_idx, g_idx, gshape, 1.0


def sample_pairs_on_ground(
    mesh_vertices_for_gridcheck,
    xmin, ymin, top_z, valid,
    bbox_min, bbox_max,
    n_pairs,
    rng,
    cell_size,
    min_horiz_dist,
    max_horiz_dist,
    z_above_min=50.0,
    z_above_max=150.0,
    require_grid_zero=True,
    max_radius_for_gridcheck=4000.0,
):
    nx, ny = top_z.shape

    def sample_one_point():
        for _ in range(5000):
            x = float(rng.uniform(bbox_min[0], bbox_max[0]))
            y = float(rng.uniform(bbox_min[1], bbox_max[1]))

            ix = int(np.floor((x - xmin) / cell_size))
            iy = int(np.floor((y - ymin) / cell_size))
            if not (0 <= ix < nx and 0 <= iy < ny):
                continue
            if not valid[ix, iy]:
                continue

            zg = float(top_z[ix, iy])
            z = zg + float(rng.uniform(z_above_min, z_above_max))
            z = float(np.clip(z, bbox_min[2] + 5.0, bbox_max[2] + 300.0))
            return (x, y, z), zg, (ix, iy)

        return None, None, None

    pairs = []
    tries = 0
    print(f"[SAMPLE] 目标：采满 {n_pairs} 组")
    print(f"[SAMPLE] 约束：start/goal 均在地表上方 {z_above_min:.1f}~{z_above_max:.1f} m")
    if DO_PAIR_DIST_FILTER:
        print(f"[SAMPLE] 点对距离过滤：水平 {min_horiz_dist:.1f}~{max_horiz_dist:.1f} m")
    else:
        print("[SAMPLE] 点对距离过滤：关闭（只限制边缘，不限制点对距离）")

    if require_grid_zero:
        print("[SAMPLE] 额外过滤：要求 start/goal 映射到 grid 后 grid==0（自由空间）")
    else:
        print("[SAMPLE] 额外过滤：关闭 grid==0 检查")

    while len(pairs) < n_pairs:
        tries += 1

        s_pack = sample_one_point()
        g_pack = sample_one_point()
        if s_pack[0] is None or g_pack[0] is None:
            continue

        s, szg, sxy = s_pack
        g, gzg, gxy = g_pack

        if DO_PAIR_DIST_FILTER:
            dxy = np.hypot(s[0] - g[0], s[1] - g[1])
            if not (min_horiz_dist <= dxy <= max_horiz_dist):
                continue

        if require_grid_zero:
            ok_grid, grid, origin, s_idx, g_idx, top_goal, gshape = quick_check_grid_zero(
                mesh_vertices_for_gridcheck, s, g,
                cell_size=cell_size,
                max_radius=max_radius_for_gridcheck
            )
            if not ok_grid:
                continue

        pairs.append((s, g))

        if len(pairs) == 1 or len(pairs) % 5 == 0:
            print(f"[SAMPLE] accepted={len(pairs)}/{n_pairs}  try={tries}")
            print(f"         S: xy={sxy}  z={s[2]:.1f}  ground={szg:.1f}  dz={s[2]-szg:.1f}")
            print(f"         G: xy={gxy}  z={g[2]:.1f}  ground={gzg:.1f}  dz={g[2]-gzg:.1f}")
            if require_grid_zero:
                print(f"         grid_check: grid[s]=0 grid[g]=0  s_idx={s_idx} g_idx={g_idx}  top_goal={top_goal}  grid_shape={gshape}")

    print(f"[SAMPLE] 完成采样: {len(pairs)} 组 (tries={tries})\n")
    return pairs


def print_summary(title, ok_list):
    total = len(ok_list)
    succ = int(np.sum(ok_list))
    rate = 100.0 * succ / max(1, total)
    print("\n" + "#" * 90)
    print(title)
    print("#" * 90)
    print(f"Total        : {total}")
    print(f"Success      : {succ}")
    print(f"Success rate : {rate:.1f}%")
    return total, succ, rate


def main():
    global SHOW_EACH_CASE

    pts_mesh0 = print_ply_xyz_range(PLY_PATH)

    vmin = pts_mesh0.min(axis=0)
    vmax = pts_mesh0.max(axis=0)
    minb = np.array([vmin[0] + XY_INSET_M, vmin[1] + XY_INSET_M, vmin[2]], dtype=np.float64)
    maxb = np.array([vmax[0] - XY_INSET_M, vmax[1] - XY_INSET_M, vmax[2]], dtype=np.float64)
    assert (minb[0] < maxb[0]) and (minb[1] < maxb[1]), "[ERR] XY_INSET_M 太大，把可采样 XY 范围挤没了"

    print(f"[SAMPLE] XY edge-inset={XY_INSET_M:.1f}m  "
          f"X[{minb[0]:.1f},{maxb[0]:.1f}]  "
          f"Y[{minb[1]:.1f},{maxb[1]:.1f}]  "
          f"Z[{minb[2]:.1f},{maxb[2]:.1f}]\n")

    xmin_map, ymin_map, top_z_map, valid_map = build_surface_height_map(pts_mesh0, cell_size=CELL_SIZE)
    print(f"[SAMPLE] surface map built: shape={top_z_map.shape}, valid={float(valid_map.mean()*100):.1f}%\n")

    rng = np.random.RandomState(RANDOM_SEED)

    pairs = sample_pairs_on_ground(
        mesh_vertices_for_gridcheck=pts_mesh0,
        xmin=xmin_map, ymin=ymin_map,
        top_z=top_z_map, valid=valid_map,
        bbox_min=minb,
        bbox_max=maxb,
        n_pairs=N_PAIRS,
        rng=rng,
        cell_size=CELL_SIZE,
        min_horiz_dist=MIN_HORIZ_DIST,
        max_horiz_dist=MAX_HORIZ_DIST,
        z_above_min=Z_ABOVE_MIN,
        z_above_max=Z_ABOVE_MAX,
        require_grid_zero=REQUIRE_GRID_ZERO,
        max_radius_for_gridcheck=MAX_RADIUS,
    )

    print(f"[TEST] 实际采样到 {len(pairs)} 组 start/goal\n")

    print("\n" + "#" * 90)
    print("# BASELINE COMPARISON: MAIN vs A*-KC vs RRT*")
    print("#" * 90)

    ok_main = []
    ok_astar = []
    ok_rrt = []

    main_plan_t = []
    main_search_t = []
    main_smooth_t = []
    main_len = []
    main_stretch = []
    main_end_idx_dist = []

    astar_time = []
    astar_len = []
    astar_stretch = []
    astar_expanded = []
    astar_roi_scale = []
    astar_fail_reason = {}

    rrt_time = []
    rrt_len = []
    rrt_stretch = []
    rrt_nodes = []
    rrt_roi_scale = []
    rrt_end_idx_dist = []
    rrt_fail_reason = {}

    if SHOW_EACH_CASE:
        gui.Application.instance.initialize()

    for i, (START, GOAL) in enumerate(pairs):
        print("\n" + "=" * 90)
        print(f"[ROUND {i:02d}] BASELINE")
        print(f"Start = {START}")
        print(f"Goal  = {GOAL}")
        print("=" * 90)

        D = straight_dist(START, GOAL)

        # ---------------- MAIN ----------------
        path_main, mesh_vis, timing = coarse_lazytheta_path(
            ply_path=PLY_PATH,
            start=START,
            goal=GOAL,
            voxel_size=VOXEL_SIZE,
            cell_size=CELL_SIZE,
            max_radius=MAX_RADIUS,
            roi_scales=MAIN_ROI_SCALES,
            enable_smoothing=MAIN_ENABLE_SMOOTHING,
            enable_los_jump=MAIN_ENABLE_LOS_JUMP,
            enable_cone=MAIN_ENABLE_CONE,
            enable_pitch=MAIN_ENABLE_PITCH,
            enable_turn=MAIN_ENABLE_TURN,
        )

        has_path = (path_main is not None) and (len(path_main) > 1)
        if has_path:
            ok_idx, dist_idx, end_idx, goal_idx, gshape, scale_used = reached_goal_by_planner_index(
                mesh_vertices=pts_mesh0,
                start=START,
                goal=GOAL,
                end_world=path_main[-1],
                cell_size=CELL_SIZE,
                max_radius=MAX_RADIUS,
                eps_idx=ASTAR_KC_EPS_IDX
            )
            ok_m = bool(ok_idx)
        else:
            ok_m = False
            dist_idx = float("inf")

        Lm = path_length(path_main) if has_path else 0.0
        Sm = (Lm / max(D, 1e-9)) if has_path else float("inf")

        ok_main.append(ok_m)
        if ok_m:
            main_plan_t.append(float(timing.get("plan_smooth_time", 0.0)))
            main_search_t.append(float(timing.get("search_time", 0.0)))
            main_smooth_t.append(float(timing.get("smooth_time", 0.0)))
            main_len.append(float(Lm))
            main_stretch.append(float(Sm))
            main_end_idx_dist.append(float(dist_idx))

        print(f"[MAIN ] ok={ok_m}  plan+smooth={timing.get('plan_smooth_time',0.0):.2f}s  "
              f"(search={timing.get('search_time',0.0):.2f}s, smooth={timing.get('smooth_time',0.0):.2f}s)  "
              f"length={Lm:.1f}  stretch={Sm:.3f}  end_idx_dist={dist_idx:.2f}")

        # ---------------- A*-KC ----------------
        path_astar = None
        ok_a = False
        dbg_astar = {"reason": "disabled", "time_total": 0.0, "expanded": 0, "roi_scale": None}

        if ENABLE_ASTAR_KC:
            path_astar, dbg_astar = astar_plan_3d_planner_roi_kc(
                start=START,
                goal=GOAL,
                mesh_vertices_all=pts_mesh0,
                cell_size=CELL_SIZE,
                max_radius=MAX_RADIUS,
                scales=ASTAR_KC_SCALES,
                z_clear=ASTAR_KC_Z_CLEAR,
                eps_idx=ASTAR_KC_EPS_IDX,
                max_expand_total=ASTAR_KC_MAX_EXPAND_TOTAL,
                connectivity=ASTAR_KC_CONNECTIVITY,
                enable_cone=ASTAR_KC_ENABLE_CONE,
                enable_pitch=ASTAR_KC_ENABLE_PITCH,
                enable_turn=ASTAR_KC_ENABLE_TURN,
                cone_deg=ASTAR_KC_CONE_DEG,
                max_pitch_deg=ASTAR_KC_MAX_PITCH_DEG,
                max_turn_deg=ASTAR_KC_MAX_TURN_DEG,
            )
            ok_a = (path_astar is not None) and (len(path_astar) > 1)

        ok_astar.append(ok_a)
        if ok_a:
            La = path_length(path_astar)
            Sa = La / max(D, 1e-9)
            astar_time.append(float(dbg_astar.get("time_total", 0.0)))
            astar_len.append(float(La))
            astar_stretch.append(float(Sa))
            astar_expanded.append(int(dbg_astar.get("expanded", 0)))
            astar_roi_scale.append(float(dbg_astar.get("roi_scale", 0.0) or 0.0))
            print(f"[A*-KC] ok=True  time_total={dbg_astar.get('time_total',0.0):.2f}s  expanded={dbg_astar.get('expanded',0)}  scale={dbg_astar.get('roi_scale',None)}")
            print(f"[A*-KC] length={La:.1f}  stretch={Sa:.3f}  z_clear={ASTAR_KC_Z_CLEAR:.1f}m  conn={ASTAR_KC_CONNECTIVITY}")
        else:
            reason = str(dbg_astar.get("reason", "unknown"))
            astar_fail_reason[reason] = astar_fail_reason.get(reason, 0) + 1
            print(f"[A*-KC] ok=False  reason={reason}")

        # ---------------- RRT* ----------------
        path_rrt = None
        ok_r = False
        dbg_rrt = {"reason": "disabled", "time_total_all_scales": 0.0, "nodes": 0, "roi_scale": None}

        if ENABLE_RRTSTAR:
            path_rrt, dbg_rrt = rrt_star_plan_3d_planner_roi(
                start=START,
                goal=GOAL,
                mesh_vertices_all=pts_mesh0,
                cell_size=CELL_SIZE,
                max_radius=MAX_RADIUS,
                scales=RRT_SCALES,
                time_limit_total=RRT_TIME_LIMIT_TOTAL,
                max_iter_total=RRT_MAX_ITER_TOTAL,
                step_vox=RRT_STEP_VOX,
                goal_radius_vox=RRT_GOAL_RADIUS_VOX,
                neighbor_radius_vox=RRT_NEIGHBOR_RADIUS_VOX,
                goal_sample_rate=RRT_GOAL_SAMPLE_RATE,
            )

            has_rrt_path = (path_rrt is not None) and (len(path_rrt) > 1)
            if has_rrt_path:
                ok_idx_r, dist_idx_r, end_idx_r, goal_idx_r, gshape_r, scale_used_r = reached_goal_by_planner_index(
                    mesh_vertices=pts_mesh0,
                    start=START,
                    goal=GOAL,
                    end_world=path_rrt[-1],
                    cell_size=CELL_SIZE,
                    max_radius=MAX_RADIUS,
                    eps_idx=ASTAR_KC_EPS_IDX
                )
                ok_r = bool(ok_idx_r)
            else:
                ok_r = False
                dist_idx_r = float("inf")
        else:
            dist_idx_r = float("inf")

        ok_rrt.append(ok_r)
        if ok_r:
            Lr = path_length(path_rrt)
            Sr = Lr / max(D, 1e-9)
            rrt_time.append(float(dbg_rrt.get("time_total_all_scales", 0.0)))
            rrt_len.append(float(Lr))
            rrt_stretch.append(float(Sr))
            rrt_nodes.append(int(dbg_rrt.get("nodes", 0)))
            rrt_roi_scale.append(float(dbg_rrt.get("roi_scale", 0.0) or 0.0))
            rrt_end_idx_dist.append(float(dist_idx_r))
            print(f"[RRT* ] ok=True  time_total={dbg_rrt.get('time_total_all_scales',0.0):.2f}s  nodes={dbg_rrt.get('nodes',0)}  scale={dbg_rrt.get('roi_scale',None)}")
            print(f"[RRT* ] length={Lr:.1f}  stretch={Sr:.3f}  end_idx_dist={dist_idx_r:.2f}")
        else:
            reason = str(dbg_rrt.get("reason", "unknown"))
            rrt_fail_reason[reason] = rrt_fail_reason.get(reason, 0) + 1
            print(f"[RRT* ] ok=False  reason={reason}  end_idx_dist={dist_idx_r:.2f}")

    # ---------------- SUMMARY ----------------
    print_summary("# SUMMARY - MAIN (coarse_lazytheta_path)", ok_main)
    print("\n# --- MAIN (success only) ---")
    summarize_stats("Plan+Smooth [s]", main_plan_t)
    summarize_stats("Search [s]", main_search_t)
    summarize_stats("Smooth [s]", main_smooth_t)
    summarize_stats("Path length [m]", main_len)
    summarize_stats("Stretch [-]:", main_stretch)
    summarize_stats("End idx dist [-]:", main_end_idx_dist)

    print_summary("# SUMMARY - A*-KC baseline", ok_astar)
    if len(astar_fail_reason) > 0:
        print("[A*-KC] Fail reasons:")
        for k, v in astar_fail_reason.items():
            print(f"  - {k}: {v}")

    print("\n# --- A*-KC (success only) ---")
    summarize_stats("A*-KC time_total [s]", astar_time)
    summarize_stats("A*-KC expanded [-]:", astar_expanded)
    summarize_stats("A*-KC path length [m]", astar_len)
    summarize_stats("A*-KC stretch [-]:", astar_stretch)

    if len(astar_roi_scale) > 0:
        print("\n[A*-KC] ROI scale usage (success only):")
        vals, cnts = np.unique(np.asarray(astar_roi_scale), return_counts=True)
        for v, c in zip(vals, cnts):
            print(f"  scale={v:.1f}: {int(c)}")

    print_summary("# SUMMARY - RRT* baseline", ok_rrt)
    if len(rrt_fail_reason) > 0:
        print("[RRT*] Fail reasons:")
        for k, v in rrt_fail_reason.items():
            print(f"  - {k}: {v}")

    print("\n# --- RRT* (success only) ---")
    summarize_stats("RRT* time_total [s]", rrt_time)
    summarize_stats("RRT* nodes [-]:", rrt_nodes)
    summarize_stats("RRT* path length [m]", rrt_len)
    summarize_stats("RRT* stretch [-]:", rrt_stretch)
    summarize_stats("RRT* end idx dist [-]:", rrt_end_idx_dist)

    if len(rrt_roi_scale) > 0:
        print("\n[RRT*] ROI scale usage (success only):")
        vals, cnts = np.unique(np.asarray(rrt_roi_scale), return_counts=True)
        for v, c in zip(vals, cnts):
            print(f"  scale={v:.1f}: {int(c)}")

    # 论文表格简版
    print("\n" + "=" * 90)
    print("[TABLE] copy to paper")
    print("=" * 90)
    print("Method, SuccessRate(%), TimeMean(s), PathLengthMean(m), StretchMean, SearchComplexityMean")

    main_rate = 100.0 * np.sum(ok_main) / max(1, len(ok_main))
    astar_rate = 100.0 * np.sum(ok_astar) / max(1, len(ok_astar))
    rrt_rate = 100.0 * np.sum(ok_rrt) / max(1, len(ok_rrt))

    print(f"Proposed, {main_rate:.1f}, "
          f"{np.mean(main_plan_t) if len(main_plan_t)>0 else np.nan:.3f}, "
          f"{np.mean(main_len) if len(main_len)>0 else np.nan:.3f}, "
          f"{np.mean(main_stretch) if len(main_stretch)>0 else np.nan:.3f}, "
          f"{np.mean(main_search_t) if len(main_search_t)>0 else np.nan:.3f}")

    print(f"A*-KC, {astar_rate:.1f}, "
          f"{np.mean(astar_time) if len(astar_time)>0 else np.nan:.3f}, "
          f"{np.mean(astar_len) if len(astar_len)>0 else np.nan:.3f}, "
          f"{np.mean(astar_stretch) if len(astar_stretch)>0 else np.nan:.3f}, "
          f"{np.mean(astar_expanded) if len(astar_expanded)>0 else np.nan:.3f}")

    print(f"RRT*, {rrt_rate:.1f}, "
          f"{np.mean(rrt_time) if len(rrt_time)>0 else np.nan:.3f}, "
          f"{np.mean(rrt_len) if len(rrt_len)>0 else np.nan:.3f}, "
          f"{np.mean(rrt_stretch) if len(rrt_stretch)>0 else np.nan:.3f}, "
          f"{np.mean(rrt_nodes) if len(rrt_nodes)>0 else np.nan:.3f}")

    print("\n[DONE] all finished.")
    log_file.flush()


if __name__ == "__main__":
    main()