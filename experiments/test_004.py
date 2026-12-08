# -*- coding: utf-8 -*-
"""
test_003.py
------------------------------------------------------------
对比：coarse_lazytheta_path (MAIN) vs A* baseline (ROI公平)
并且支持：Ablation Study 一键跑表（同一批 start-goal 对）

颜色约定（如果你开 SHOW_EACH_CASE 可视化）：
- 红线：MAIN
- 蓝线：A*
- 绿球：Start
- 紫球：Goal
"""

import open3d as o3d
import open3d.visualization.gui as gui
import open3d.visualization.rendering as rendering
import numpy as np
import os
import time
import sys

from Lazy_theta_star_coarse_3 import coarse_lazytheta_path
from astar_baseline import astar_plan_3d_planner_roi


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
LOG_PATH = "lazytheta_ablation_2.txt"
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
# A* baseline 参数（ROI公平版）
# ===========================================================
ENABLE_ASTAR = True
ASTAR_Z_CLEAR = 2.0
ASTAR_SCALES = (1.0, 1.5, 2.0)
ASTAR_MAX_EXPAND_TOTAL = 2000000
ASTAR_CONNECTIVITY = 26
ASTAR_EPS_IDX = 2.5

# ===========================================================
# Ablation Study 开关
# ===========================================================
ABLATION_STUDY = True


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

    # 将无效列补 0（但 valid 仍为 False）
    top_z[~valid] = 0.0
    return xmin, ymin, top_z, valid


def quick_check_grid_zero(mesh_vertices_for_gridcheck, start, goal, cell_size=30.0, max_radius=4000.0):
    """
    快速 grid==0 检查：在 (start/goal ± max_radius) ROI 里建立 grid，看 s/g 映射是否为自由空间
    """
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

    # 填充地表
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
    """
    复用 quick_check 的 ROI bbox 定义，将 end_world 映射回 idx，输出 idx 级别误差
    """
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


def run_one_main_config(cfg_name, cfg_kwargs, pairs, pts_mesh0):
    """
    跑一组 MAIN 配置（用于消融）
    """
    ok_main = []
    main_plan_t = []
    main_search_t = []
    main_smooth_t = []
    main_len = []
    main_stretch = []
    main_end_idx_dist = []

    print("\n" + "#" * 90)
    print(f"# ABLATION - MAIN CONFIG: {cfg_name}")
    print("#" * 90)

    for i, (START, GOAL) in enumerate(pairs):
        print("\n" + "=" * 90)
        print(f"[ROUND {i:02d}] {cfg_name}")
        print(f"Start = {START}")
        print(f"Goal  = {GOAL}")
        print("=" * 90)

        D = straight_dist(START, GOAL)

        path_main, mesh_vis, timing = coarse_lazytheta_path(
            ply_path=PLY_PATH,
            start=START,
            goal=GOAL,
            voxel_size=VOXEL_SIZE,
            cell_size=CELL_SIZE,
            max_radius=MAX_RADIUS,
            **cfg_kwargs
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
                eps_idx=ASTAR_EPS_IDX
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

        print(f"[MAIN] ok={ok_m}  plan+smooth={timing.get('plan_smooth_time',0.0):.2f}s  "
              f"(search={timing.get('search_time',0.0):.2f}s, smooth={timing.get('smooth_time',0.0):.2f}s)  "
              f"length={Lm:.1f}  stretch={Sm:.3f}  end_idx_dist={dist_idx:.2f}")

    # 汇总
    total = len(ok_main)
    succ = int(np.sum(ok_main))
    rate = 100.0 * succ / max(1, total)

    print("\n" + "#" * 90)
    print(f"# SUMMARY - MAIN ({cfg_name})")
    print("#" * 90)
    print(f"Total        : {total}")
    print(f"Success      : {succ}")
    print(f"Success rate : {rate:.1f}%")

    print("\n# --- MAIN (success only) ---")
    summarize_stats("Plan+Smooth [s]", main_plan_t)
    summarize_stats("Search [s]", main_search_t)
    summarize_stats("Smooth [s]", main_smooth_t)
    summarize_stats("Path length [m]", main_len)
    summarize_stats("Stretch [-]:", main_stretch)
    summarize_stats("End idx dist [-]:", main_end_idx_dist)

    return {
        "cfg": cfg_name,
        "total": total,
        "succ": succ,
        "rate": rate,
        "plan_mean": float(np.mean(main_plan_t)) if main_plan_t else np.nan,
        "search_mean": float(np.mean(main_search_t)) if main_search_t else np.nan,
        "smooth_mean": float(np.mean(main_smooth_t)) if main_smooth_t else np.nan,
    }


def main():
    global SHOW_EACH_CASE

    # 1) 读 PLY、打印范围
    pts_mesh0 = print_ply_xyz_range(PLY_PATH)

    # 2) 采样 bbox（边缘内缩）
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

    # ===========================================================
    # Ablation Study
    # ===========================================================
    if ABLATION_STUDY:
        # 消融建议：消融时一般不弹窗
        SHOW_EACH_CASE = False

        configs = [
            ("Full", dict(
                roi_scales=(1.0, 1.5, 2.0),
                enable_smoothing=True,
                enable_los_jump=True,
                enable_cone=True,
                enable_pitch=True,
                enable_turn=True,
            )),
            ("NoSmooth", dict(
                roi_scales=(1.0, 1.5, 2.0),
                enable_smoothing=False,
                enable_los_jump=True,
                enable_cone=True,
                enable_pitch=True,
                enable_turn=True,
            )),
            ("NoLOSJump", dict(
                roi_scales=(1.0, 1.5, 2.0),
                enable_smoothing=True,
                enable_los_jump=False,
                enable_cone=True,
                enable_pitch=True,
                enable_turn=True,
            )),
            ("NoTurn", dict(
                roi_scales=(1.0, 1.5, 2.0),
                enable_smoothing=True,
                enable_los_jump=True,
                enable_cone=True,
                enable_pitch=True,
                enable_turn=False,
            )),
            ("NoPitch", dict(
                roi_scales=(1.0, 1.5, 2.0),
                enable_smoothing=True,
                enable_los_jump=True,
                enable_cone=True,
                enable_pitch=False,
                enable_turn=True,
            )),
            ("NoCone", dict(
                roi_scales=(1.0, 1.5, 2.0),
                enable_smoothing=True,
                enable_los_jump=True,
                enable_cone=False,
                enable_pitch=True,
                enable_turn=True,
            )),
            ("ROIOnlyScale1.0", dict(
                roi_scales=(1.0,),
                enable_smoothing=True,
                enable_los_jump=True,
                enable_cone=True,
                enable_pitch=True,
                enable_turn=True,
            )),
        ]

        rows = []
        for name, kwargs in configs:
            out = run_one_main_config(name, kwargs, pairs, pts_mesh0)
            rows.append(out)

        print("\n" + "=" * 90)
        print("[ABLATION TABLE] (copy to paper)")
        print("=" * 90)
        print("Config, SuccessRate(%), Plan+SmoothMean(s), SearchMean(s), SmoothMean(s)")
        for r in rows:
            print(f"{r['cfg']}, {r['rate']:.1f}, {r['plan_mean']:.3f}, {r['search_mean']:.3f}, {r['smooth_mean']:.3f}")

    # ===========================================================
    # Baseline Comparison (Full MAIN vs A*)
    # ===========================================================
    print("\n" + "#" * 90)
    print("# BASELINE COMPARISON: MAIN (Full) vs A* (ROI fairness)")
    print("#" * 90)

    ok_main = []
    ok_astar = []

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

    if SHOW_EACH_CASE:
        gui.Application.instance.initialize()

    for i, (START, GOAL) in enumerate(pairs):
        print("\n" + "=" * 90)
        print(f"[ROUND {i:02d}] BASELINE")
        print(f"Start = {START}")
        print(f"Goal  = {GOAL}")
        print("=" * 90)

        D = straight_dist(START, GOAL)

        # ---------------- MAIN (Full) ----------------
        path_main, mesh_vis, timing = coarse_lazytheta_path(
            ply_path=PLY_PATH,
            start=START,
            goal=GOAL,
            voxel_size=VOXEL_SIZE,
            cell_size=CELL_SIZE,
            max_radius=MAX_RADIUS,
            roi_scales=(1.0, 1.5, 2.0),
            enable_smoothing=True,
            enable_los_jump=True,
            enable_cone=True,
            enable_pitch=True,
            enable_turn=True,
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
                eps_idx=ASTAR_EPS_IDX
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

        print(f"[MAIN] ok={ok_m}  plan+smooth={timing.get('plan_smooth_time',0.0):.2f}s  "
              f"(search={timing.get('search_time',0.0):.2f}s, smooth={timing.get('smooth_time',0.0):.2f}s)  "
              f"length={Lm:.1f}  stretch={Sm:.3f}  end_idx_dist={dist_idx:.2f}")

        # ---------------- A* ----------------
        path_astar = None
        ok_a = False
        dbg = {"reason": "disabled", "time_total": 0.0, "expanded": 0, "scale": None}

        if ENABLE_ASTAR:
            path_astar, dbg = astar_plan_3d_planner_roi(
                start=START, goal=GOAL,
                mesh_vertices_all=pts_mesh0,
                cell_size=CELL_SIZE,
                max_radius=MAX_RADIUS,
                scales=ASTAR_SCALES,
                z_clear=ASTAR_Z_CLEAR,
                eps_idx=ASTAR_EPS_IDX,
                max_expand_total=ASTAR_MAX_EXPAND_TOTAL,
                connectivity=ASTAR_CONNECTIVITY,
            )
            ok_a = (path_astar is not None) and (len(path_astar) > 1)

        ok_astar.append(ok_a)
        if ok_a:
            La = path_length(path_astar)
            Sa = La / max(D, 1e-9)
            astar_time.append(float(dbg.get("time_total", 0.0)))
            astar_len.append(float(La))
            astar_stretch.append(float(Sa))
            astar_expanded.append(int(dbg.get("expanded", 0)))
            astar_roi_scale.append(float(dbg.get("scale", 0.0) or 0.0))
            print(f"[A*  ] ok=True  time_total={dbg.get('time_total',0.0):.2f}s  expanded={dbg.get('expanded',0)}  scale={dbg.get('scale',None)}")
            print(f"[A*  ] length={La:.1f}  stretch={Sa:.3f}  z_clear={ASTAR_Z_CLEAR:.1f}m  conn={ASTAR_CONNECTIVITY}")
            print(f"[A*  ] smooth_time=0.00s (no smoothing applied)")
        else:
            reason = str(dbg.get("reason", "unknown"))
            astar_fail_reason[reason] = astar_fail_reason.get(reason, 0) + 1
            print(f"[A*  ] ok=False  reason={reason}")

    # ---------------- SUMMARY ----------------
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

    print_summary("# SUMMARY - MAIN (coarse_lazytheta_path)", ok_main)
    print("\n# --- MAIN (success only) ---")
    summarize_stats("Plan+Smooth [s]", main_plan_t)
    summarize_stats("Search [s]", main_search_t)
    summarize_stats("Smooth [s]", main_smooth_t)
    summarize_stats("Path length [m]", main_len)
    summarize_stats("Stretch [-]:", main_stretch)
    summarize_stats("End idx dist [-]:", main_end_idx_dist)

    print_summary("# SUMMARY - A* baseline (ROI fairness)", ok_astar)
    if len(astar_fail_reason) > 0:
        print("[A*] Fail reasons:")
        for k, v in astar_fail_reason.items():
            print(f"  - {k}: {v}")

    print("\n# --- A* (success only) ---")
    summarize_stats("A* time_total [s]", astar_time)
    summarize_stats("A* expanded [-]:", astar_expanded)
    summarize_stats("A* path length [m]", astar_len)
    summarize_stats("A* stretch [-]:", astar_stretch)

    if len(astar_roi_scale) > 0:
        print("\n[A*] ROI scale usage (success only):")
        vals, cnts = np.unique(np.asarray(astar_roi_scale), return_counts=True)
        for v, c in zip(vals, cnts):
            print(f"  scale={v:.1f}: {int(c)}")

    print("\n[DONE] all finished.")
    log_file.flush()


if __name__ == "__main__":
    main()
