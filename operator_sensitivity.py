"""
模拟操作者 landmark 误差对 ICP 结果的影响
==========================================
对于 29 对跨患者配对，在 FPFH+RANSAC 粗配准基础上加随机扰动，
对比标准 ICP vs 死锁 ICP 的稳定性。
"""
import open3d as o3d
import numpy as np
import json, os, glob, copy, time

LOWER_DIR = "data_part_1/lower"
OUT = "operator_sensitivity_results.json"

# ---- 1. 读跨患者配对 ----
with open("cross_patient_results.json", encoding="utf-8") as f:
    xp = json.load(f)
pairs = [(r["src"], r["tgt"], r["tooth"]) for r in xp]

# ---- 2. 建案例索引 ----
print("索引 149 例数据...")
case_teeth = {}
for case_dir in sorted(glob.glob(os.path.join(LOWER_DIR, "*"))):
    cid = os.path.basename(case_dir)
    obj_path = os.path.join(case_dir, f"{cid}_lower.obj")
    js_path = os.path.join(case_dir, f"{cid}_lower.json")
    if not os.path.exists(obj_path) or not os.path.exists(js_path):
        continue
    with open(js_path) as f:
        labels = json.load(f)["labels"]
    mesh = o3d.io.read_triangle_mesh(obj_path)
    nv = len(mesh.vertices)
    labels = labels[:nv]
    verts = np.asarray(mesh.vertices)
    tris = np.asarray(mesh.triangles)
    case_teeth[cid] = {"mesh": mesh, "verts": verts, "tris": tris, "labels": labels}
print(f"  索引了 {len(case_teeth)} 例")

# ---- 3. 扰动参数 ----
# 模拟不同量级的 landmark 放置误差
perturb_levels = [
    ("none", 0.0, 0.0),        # 无扰动（基线）
    ("mild", 0.3, 1.0),         # 0.3mm 平移 + 1° 旋转
    ("moderate", 0.7, 3.0),     # 0.7mm 平移 + 3° 旋转
    ("severe", 1.5, 7.0),       # 1.5mm 平移 + 7° 旋转
]
n_repeats = 5  # 每个扰动级别重复 5 次

results = []

# ---- 4. 主循环 ----
print(f"\n处理 {len(pairs)} 对，{len(perturb_levels)} 扰动级别 × {n_repeats} 次重复...")

for pi, (src_id, tgt_id, tooth_label) in enumerate(pairs):
    if src_id not in case_teeth or tgt_id not in case_teeth:
        continue

    src = case_teeth[src_id]
    tgt = case_teeth[tgt_id]

    # 提取源牙
    tooth_idxs = [i for i, l in enumerate(src["labels"]) if l == tooth_label]
    if len(tooth_idxs) < 100: continue
    tooth_set = set(tooth_idxs)
    tooth_tri_idxs = [ti for ti, tri in enumerate(src["tris"])
                       if tri[0] in tooth_set and tri[1] in tooth_set and tri[2] in tooth_set]
    if len(tooth_tri_idxs) < 50: continue

    old2new = {}
    new_verts, new_tris = [], []
    for t in src["tris"][tooth_tri_idxs]:
        nt = []
        for vi in t:
            if vi not in old2new:
                old2new[vi] = len(new_verts)
                new_verts.append(src["verts"][vi])
            nt.append(old2new[vi])
        new_tris.append(nt)

    tooth_mesh = o3d.geometry.TriangleMesh()
    tooth_mesh.vertices = o3d.utility.Vector3dVector(new_verts)
    tooth_mesh.triangles = o3d.utility.Vector3iVector(new_tris)

    tooth_pcd = o3d.geometry.PointCloud()
    tooth_pcd.points = tooth_mesh.vertices
    arch_pcd = o3d.geometry.PointCloud()
    arch_pcd.points = tgt["mesh"].vertices

    # FPFH+RANSAC 粗配准（基线）
    vs = 0.5
    td = tooth_pcd.voxel_down_sample(vs)
    ad = arch_pcd.voxel_down_sample(vs)
    td.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=2.0, max_nn=30))
    ad.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=2.0, max_nn=30))
    tf = o3d.pipelines.registration.compute_fpfh_feature(
        td, o3d.geometry.KDTreeSearchParamHybrid(radius=3.0, max_nn=100))
    af = o3d.pipelines.registration.compute_fpfh_feature(
        ad, o3d.geometry.KDTreeSearchParamHybrid(radius=3.0, max_nn=100))

    ransac = o3d.pipelines.registration.registration_ransac_based_on_feature_matching(
        td, ad, tf, af, mutual_filter=True, max_correspondence_distance=2.0,
        estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPoint(False),
        ransac_n=3,
        checkers=[o3d.pipelines.registration.CorrespondenceCheckerBasedOnEdgeLength(0.9),
                  o3d.pipelines.registration.CorrespondenceCheckerBasedOnDistance(2.0)],
        criteria=o3d.pipelines.registration.RANSACConvergenceCriteria(100000, 0.999))

    bbox = tooth_pcd.get_axis_aligned_bounding_box()
    tooth_size = max(bbox.get_extent())
    radius_deadlock = tooth_size * 0.05

    # Arch KD-tree for Chamfer
    arch_verts = np.asarray(arch_pcd.points)
    arch_tree = o3d.geometry.KDTreeFlann(arch_pcd)

    for level_name, trans_mm, rot_deg in perturb_levels:
        for rep in range(n_repeats):
            # 生成随机扰动
            if trans_mm > 0:
                rand_trans = (np.random.rand(3) - 0.5) * 2 * trans_mm / 1000.0  # mm → m
                rand_axis = np.random.rand(3) - 0.5
                rand_axis /= np.linalg.norm(rand_axis)
                rand_rot = rot_deg * np.pi / 180.0
                R_perturb = o3d.geometry.get_rotation_matrix_from_axis_angle(
                    rand_axis * rand_rot)
            else:
                rand_trans = np.zeros(3)
                R_perturb = np.eye(3)

            perturb = np.eye(4)
            perturb[:3, :3] = R_perturb
            perturb[:3, 3] = rand_trans

            coarse_with_perturb = perturb @ ransac.transformation

            # --- 标准 ICP ---
            tooth_coarse = copy.deepcopy(tooth_pcd)
            tooth_coarse.transform(coarse_with_perturb)
            try:
                icp_std = o3d.pipelines.registration.registration_icp(
                    tooth_coarse, arch_pcd, 2.0, np.identity(4),
                    o3d.pipelines.registration.TransformationEstimationPointToPoint(),
                    o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=2000))
                final_std = icp_std.transformation @ coarse_with_perturb
            except:
                final_std = coarse_with_perturb

            tp_std = copy.deepcopy(tooth_pcd)
            tp_std.transform(final_std)
            tp_arr = np.asarray(tp_std.points)
            dists_std = [np.sqrt(d2[0]) for pt in tp_arr[::5]
                         for _, _, d2 in [arch_tree.search_knn_vector_3d(pt, 1)] if d2]
            mean_std = float(np.mean(dists_std)) if dists_std else 999

            # --- 死锁 ICP ---
            tooth_coarse2 = copy.deepcopy(tooth_pcd)
            tooth_coarse2.transform(coarse_with_perturb)
            try:
                icp_dl = o3d.pipelines.registration.registration_icp(
                    tooth_coarse2, arch_pcd, radius_deadlock, np.identity(4),
                    o3d.pipelines.registration.TransformationEstimationPointToPoint(),
                    o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=2000))
                final_dl = icp_dl.transformation @ coarse_with_perturb
            except:
                final_dl = coarse_with_perturb

            tp_dl = copy.deepcopy(tooth_pcd)
            tp_dl.transform(final_dl)
            tp_arr2 = np.asarray(tp_dl.points)
            dists_dl = [np.sqrt(d2[0]) for pt in tp_arr2[::5]
                        for _, _, d2 in [arch_tree.search_knn_vector_3d(pt, 1)] if d2]
            mean_dl = float(np.mean(dists_dl)) if dists_dl else 999

            results.append({
                "pair_idx": pi, "src": src_id, "tgt": tgt_id,
                "perturb_level": level_name, "repeat": rep,
                "trans_mm": trans_mm, "rot_deg": rot_deg,
                "chamfer_std_icp": round(mean_std, 4),
                "chamfer_deadlock_icp": round(mean_dl, 4),
            })

    n_done = pi + 1
    if n_done % 5 == 0:
        print(f"  [{n_done}/{len(pairs)}] 完成，已生成 {len(results)} 条记录")
        with open(OUT, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

# ---- 5. 汇总 ----
print(f"\n{'='*60}")
print(f"完成！共 {len(results)} 条记录")
print(f"保存到: {OUT}")

# 按扰动级别汇总
from collections import defaultdict
summary = defaultdict(lambda: {"std_means": [], "dl_means": [], "std_sds": [], "dl_sds": []})
for r in results:
    level = r["perturb_level"]
    # 对每个 pair+level，收集多次重复的标准差
    pass

# 简单汇总：每个级别的均值和 SD
by_level = defaultdict(lambda: {"std_vals": [], "dl_vals": []})
for r in results:
    by_level[r["perturb_level"]]["std_vals"].append(r["chamfer_std_icp"])
    by_level[r["perturb_level"]]["dl_vals"].append(r["chamfer_deadlock_icp"])

print("\n扰动稳健性汇总:")
print(f"{'级别':<12s} {'标准ICP均值':>12s} {'标准ICP SD':>12s} {'死锁ICP均值':>12s} {'死锁ICP SD':>12s}")
print("-" * 60)
for level in ["none", "mild", "moderate", "severe"]:
    sv = by_level[level]["std_vals"]
    dv = by_level[level]["dl_vals"]
    print(f"{level:<12s} {np.mean(sv):>12.3f} {np.std(sv):>12.3f} {np.mean(dv):>12.3f} {np.std(dv):>12.3f}")
