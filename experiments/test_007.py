# -*- coding: utf-8 -*-
"""
test_007.py
------------------------------------------------------------
用于补充实验：
1) 参数敏感性分析
   - Pitch sensitivity
   - Turn sensitivity
   - ROI scale sensitivity
2) 固定地图下的经验复杂度分析
   - 按 start-goal 直线距离分组（Short / Medium / Long）

说明：
- 基于 Lazy_theta_star_coarse_3.py 的 coarse_lazytheta_path 接口
- 基于 test_005.py 的采样、成功判定和统计逻辑
- 使用同一批 30 组 start-goal 对，保证公平可比
"""

import os
import sys
import numpy as np
import open3d as o3d

from Lazy_theta_star_coarse_3 import coarse_lazytheta_path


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
# 日志
# ===========================================================
LOG_PATH = "lazytheta_param_complexity_test_007.txt"
log_file = open(LOG_PATH, "w", encoding="utf-8")
_console_stdout = sys.stdout
sys.stdout = TeeStdout(_console_stdout, log_file)
print(f"[LOG] 日志文件: {os.path.abspath(LOG_PATH)}\n")


# ===========================================================
# 参数区（与 test_005 保持一致）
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

# 主方法默认参数
DEFAULT_ROI_SCALES = (1.0, 1.5, 2.0)
DEFAULT_ENABLE_SMOOTHING = True
DEFAULT_ENABLE_LOS_JUMP = True
DEFAULT_ENABLE_CONE = True
DEFAULT_ENABLE_PITCH = True
DEFAULT_ENABLE_TURN = True
DEFAULT_CONE_DEG = 75.0
DEFAULT_MAX_PITCH_DEG = 30.0
DEFAULT_MAX_TURN_DEG = 60.0
DEFAULT_TIME_LIMIT_S = 600.0  # 单个 ROI scale 搜索限时

# 参数敏感性扫描
PITCH_LIST = [20.0, 25.0, 30.0, 35.0, 40.0]
TURN_LIST = [40.0, 50.0, 60.0, 70.0, 80.0]
ROI_SINGLE_SCALE_LIST = [0.8, 1.0, 1.2, 1.5, 2.0]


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


def p95(arr):
    arr = [x for x in arr if x is not None and np.isfinite(x)]
    if len(arr) == 0:
        return np.nan
    return float(np.percentile(np.asarray(arr), 95))


def safe_mean(arr):
    arr = [x for x in arr if x is not None and np.isfinite(x)]
    if len(arr) == 0:
        return np.nan
    return float(np.mean(np.asarray(arr)))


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


def run_one_config(cfg_name, pairs, pts_mesh0, *,
                   roi_scales,
                   max_pitch_deg,
                   max_turn_deg,
                   cone_deg=DEFAULT_CONE_DEG,
                   enable_smoothing=DEFAULT_ENABLE_SMOOTHING,
                   enable_los_jump=DEFAULT_ENABLE_LOS_JUMP,
                   enable_cone=DEFAULT_ENABLE_CONE,
                   enable_pitch=DEFAULT_ENABLE_PITCH,
                   enable_turn=DEFAULT_ENABLE_TURN,
                   time_limit_s=DEFAULT_TIME_LIMIT_S):
    print("\n" + "#" * 90)
    print(f"# RUN CONFIG: {cfg_name}")
    print("#" * 90)

    records = []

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
            roi_scales=roi_scales,
            enable_smoothing=enable_smoothing,
            enable_los_jump=enable_los_jump,
            enable_cone=enable_cone,
            enable_pitch=enable_pitch,
            enable_turn=enable_turn,
            cone_deg=cone_deg,
            max_pitch_deg=max_pitch_deg,
            max_turn_deg=max_turn_deg,
            time_limit_s=time_limit_s,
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
                eps_idx=2.5
            )
            ok_m = bool(ok_idx)
        else:
            ok_m = False
            dist_idx = float("inf")

        Lm = path_length(path_main) if has_path else 0.0
        Sm = (Lm / max(D, 1e-9)) if has_path else float("inf")

        rec = {
            "idx": i,
            "start": START,
            "goal": GOAL,
            "dist": D,
            "success": ok_m,
            "plan_time": float(timing.get("plan_smooth_time", 0.0)),
            "search_time": float(timing.get("search_time", 0.0)),
            "smooth_time": float(timing.get("smooth_time", 0.0)),
            "length": float(Lm),
            "stretch": float(Sm),
            "end_idx_dist": float(dist_idx),
            "roi_scales": tuple(roi_scales),
            "max_pitch_deg": float(max_pitch_deg),
            "max_turn_deg": float(max_turn_deg),
            "cone_deg": float(cone_deg),
        }
        records.append(rec)

        print(f"[MAIN ] ok={ok_m}  plan+smooth={rec['plan_time']:.2f}s  "
              f"(search={rec['search_time']:.2f}s, smooth={rec['smooth_time']:.2f}s)  "
              f"length={rec['length']:.1f}  stretch={rec['stretch']:.3f}  end_idx_dist={rec['end_idx_dist']:.2f}")

    return records


def summarize_records(title, records):
    ok_list = [r["success"] for r in records]
    print_summary(title, ok_list)

    succ = [r for r in records if r["success"]]

    plan_t = [r["plan_time"] for r in succ]
    search_t = [r["search_time"] for r in succ]
    smooth_t = [r["smooth_time"] for r in succ]
    lengths = [r["length"] for r in succ]
    stretchs = [r["stretch"] for r in succ]
    end_idx_dist = [r["end_idx_dist"] for r in succ]

    print("\n# --- success only ---")
    summarize_stats("Plan+Smooth [s]", plan_t)
    summarize_stats("Search [s]", search_t)
    summarize_stats("Smooth [s]", smooth_t)
    summarize_stats("Path length [m]", lengths)
    summarize_stats("Stretch [-]:", stretchs)
    summarize_stats("End idx dist [-]:", end_idx_dist)

    row = {
        "name": title,
        "total": len(records),
        "succ": int(np.sum(ok_list)),
        "rate": 100.0 * np.sum(ok_list) / max(1, len(records)),
        "plan_mean": safe_mean(plan_t),
        "plan_p95": p95(plan_t),
        "search_mean": safe_mean(search_t),
        "length_mean": safe_mean(lengths),
        "stretch_mean": safe_mean(stretchs),
    }
    return row


def print_csv_rows(header, rows):
    print("\n" + "=" * 90)
    print(header)
    print("=" * 90)
    for r in rows:
        print(
            f"{r['name']}, "
            f"{r['rate']:.1f}, "
            f"{r['plan_mean']:.3f}, "
            f"{r['plan_p95']:.3f}, "
            f"{r['search_mean']:.3f}, "
            f"{r['length_mean']:.3f}, "
            f"{r['stretch_mean']:.3f}"
        )


def summarize_complexity_by_distance(records, n_bins=3):
    valid = [r for r in records]
    dists = np.asarray([r["dist"] for r in valid], dtype=np.float64)
    if len(dists) == 0:
        return []

    qs = np.quantile(dists, [0.0, 1.0 / n_bins, 2.0 / n_bins, 1.0])
    # 避免分位点重合
    qs = np.maximum.accumulate(qs)

    labels = ["Short", "Medium", "Long"] if n_bins == 3 else [f"Bin{i}" for i in range(n_bins)]
    rows = []

    print("\n" + "#" * 90)
    print("# EMPIRICAL COMPLEXITY BY DISTANCE GROUP")
    print("#" * 90)

    for bi in range(n_bins):
        lo = qs[bi]
        hi = qs[bi + 1]
        if bi < n_bins - 1:
            group = [r for r in valid if (r["dist"] >= lo and r["dist"] < hi)]
        else:
            group = [r for r in valid if (r["dist"] >= lo and r["dist"] <= hi)]

        ok = [r["success"] for r in group]
        succ = [r for r in group if r["success"]]

        print(f"\n[GROUP] {labels[bi]}  dist in [{lo:.1f}, {hi:.1f}]  n={len(group)}")

        row = {
            "name": labels[bi],
            "dist_lo": float(lo),
            "dist_hi": float(hi),
            "n": len(group),
            "rate": 100.0 * np.sum(ok) / max(1, len(group)),
            "plan_mean": safe_mean([r["plan_time"] for r in succ]),
            "plan_p95": p95([r["plan_time"] for r in succ]),
            "search_mean": safe_mean([r["search_time"] for r in succ]),
            "length_mean": safe_mean([r["length"] for r in succ]),
            "stretch_mean": safe_mean([r["stretch"] for r in succ]),
        }
        print(f"Success rate = {row['rate']:.1f}%")
        print(f"Plan+Smooth mean = {row['plan_mean']:.3f}s, P95 = {row['plan_p95']:.3f}s")
        print(f"Search mean = {row['search_mean']:.3f}s")
        print(f"Path length mean = {row['length_mean']:.3f}m")
        print(f"Stretch mean = {row['stretch_mean']:.3f}")

        rows.append(row)

    return rows


def main():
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

    # 3) 固定同一批样本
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
    # A) Pitch sensitivity
    # ===========================================================
    pitch_rows = []
    pitch_records_default = None

    for pitch_deg in PITCH_LIST:
        cfg_name = f"Pitch={pitch_deg:.0f}"
        recs = run_one_config(
            cfg_name, pairs, pts_mesh0,
            roi_scales=DEFAULT_ROI_SCALES,
            max_pitch_deg=pitch_deg,
            max_turn_deg=DEFAULT_MAX_TURN_DEG,
            cone_deg=DEFAULT_CONE_DEG,
            enable_smoothing=DEFAULT_ENABLE_SMOOTHING,
            enable_los_jump=DEFAULT_ENABLE_LOS_JUMP,
            enable_cone=DEFAULT_ENABLE_CONE,
            enable_pitch=True,
            enable_turn=DEFAULT_ENABLE_TURN,
            time_limit_s=DEFAULT_TIME_LIMIT_S,
        )
        row = summarize_records(f"Pitch={pitch_deg:.0f}", recs)
        pitch_rows.append(row)

        if abs(pitch_deg - DEFAULT_MAX_PITCH_DEG) < 1e-9:
            pitch_records_default = recs

    print_csv_rows(
        "PITCH_SENSITIVITY: Config, SuccessRate(%), PlanMean(s), PlanP95(s), SearchMean(s), PathLengthMean(m), StretchMean",
        pitch_rows
    )

    # ===========================================================
    # B) Turn sensitivity
    # ===========================================================
    turn_rows = []
    turn_records_default = None

    for turn_deg in TURN_LIST:
        cfg_name = f"Turn={turn_deg:.0f}"
        recs = run_one_config(
            cfg_name, pairs, pts_mesh0,
            roi_scales=DEFAULT_ROI_SCALES,
            max_pitch_deg=DEFAULT_MAX_PITCH_DEG,
            max_turn_deg=turn_deg,
            cone_deg=DEFAULT_CONE_DEG,
            enable_smoothing=DEFAULT_ENABLE_SMOOTHING,
            enable_los_jump=DEFAULT_ENABLE_LOS_JUMP,
            enable_cone=DEFAULT_ENABLE_CONE,
            enable_pitch=DEFAULT_ENABLE_PITCH,
            enable_turn=True,
            time_limit_s=DEFAULT_TIME_LIMIT_S,
        )
        row = summarize_records(f"Turn={turn_deg:.0f}", recs)
        turn_rows.append(row)

        if abs(turn_deg - DEFAULT_MAX_TURN_DEG) < 1e-9:
            turn_records_default = recs

    print_csv_rows(
        "TURN_SENSITIVITY: Config, SuccessRate(%), PlanMean(s), PlanP95(s), SearchMean(s), PathLengthMean(m), StretchMean",
        turn_rows
    )

    # ===========================================================
    # C) ROI single-scale sensitivity
    # ===========================================================
    roi_rows = []
    roi_records_default = None

    for sc in ROI_SINGLE_SCALE_LIST:
        cfg_name = f"ROI={sc:.1f}"
        recs = run_one_config(
            cfg_name, pairs, pts_mesh0,
            roi_scales=(float(sc),),
            max_pitch_deg=DEFAULT_MAX_PITCH_DEG,
            max_turn_deg=DEFAULT_MAX_TURN_DEG,
            cone_deg=DEFAULT_CONE_DEG,
            enable_smoothing=DEFAULT_ENABLE_SMOOTHING,
            enable_los_jump=DEFAULT_ENABLE_LOS_JUMP,
            enable_cone=DEFAULT_ENABLE_CONE,
            enable_pitch=DEFAULT_ENABLE_PITCH,
            enable_turn=DEFAULT_ENABLE_TURN,
            time_limit_s=DEFAULT_TIME_LIMIT_S,
        )
        row = summarize_records(f"ROI={sc:.1f}", recs)
        roi_rows.append(row)

        if abs(sc - 1.0) < 1e-9:
            roi_records_default = recs

    print_csv_rows(
        "ROI_SENSITIVITY: Config, SuccessRate(%), PlanMean(s), PlanP95(s), SearchMean(s), PathLengthMean(m), StretchMean",
        roi_rows
    )

    # ===========================================================
    # D) Default multi-scale config for empirical complexity
    # ===========================================================
    default_records = run_one_config(
        "DefaultMultiROI", pairs, pts_mesh0,
        roi_scales=DEFAULT_ROI_SCALES,
        max_pitch_deg=DEFAULT_MAX_PITCH_DEG,
        max_turn_deg=DEFAULT_MAX_TURN_DEG,
        cone_deg=DEFAULT_CONE_DEG,
        enable_smoothing=DEFAULT_ENABLE_SMOOTHING,
        enable_los_jump=DEFAULT_ENABLE_LOS_JUMP,
        enable_cone=DEFAULT_ENABLE_CONE,
        enable_pitch=DEFAULT_ENABLE_PITCH,
        enable_turn=DEFAULT_ENABLE_TURN,
        time_limit_s=DEFAULT_TIME_LIMIT_S,
    )
    _ = summarize_records("DefaultMultiROI", default_records)

    complexity_rows = summarize_complexity_by_distance(default_records, n_bins=3)

    print("\n" + "=" * 90)
    print("COMPLEXITY_BY_DISTANCE: Group, SuccessRate(%), PlanMean(s), PlanP95(s), SearchMean(s), PathLengthMean(m), StretchMean")
    print("=" * 90)
    for r in complexity_rows:
        print(
            f"{r['name']}, "
            f"{r['rate']:.1f}, "
            f"{r['plan_mean']:.3f}, "
            f"{r['plan_p95']:.3f}, "
            f"{r['search_mean']:.3f}, "
            f"{r['length_mean']:.3f}, "
            f"{r['stretch_mean']:.3f}"
        )

    print("\n[DONE] test_007 finished.")
    log_file.flush()


if __name__ == "__main__":
    main()