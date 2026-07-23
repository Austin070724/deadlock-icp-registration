"""
批量半自动配准: FPFH+RANSAC 粗配准 + 死锁ICP (5%牙尺寸)
=======================================================
对 cross_patient_results.json 的 29 对，用死锁ICP替代标准ICP
产生配对数据用于配对t检验
"""
import open3d as o3d
import numpy as np
import json, os, glob, copy, time

LOWER_DIR = "data_part_1/lower"
OUT = "batch_semi_auto_results.json"

# ---- 1. 读跨患者配对列表 ----
with open("cross_patient_results.json", encoding="utf-8") as f:
    xp = json.load(f)

# 获取src-tgt配对
pairs = [(r["src"], r["tgt"], r["tooth"]) for r in xp]

# ---- 2. 预处理: 为每例建索引 ----
print("索引 149 例数据...")
case_teeth = {}  # case_id -> {tooth_label: (tooth_mesh, arch_mesh)}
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

# ---- 3. 批量半自动配准 ----
results = []

for i, (src_id, tgt_id, tooth_label) in enumerate(pairs):
    if src_id not in case_teeth or tgt_id not in case_teeth:
        print(f"  [{i+1}] SKIP {src_id}->{tgt_id}: 缺失")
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

    # 目标牙弓
    arch = tgt["mesh"]

    tooth_pcd = o3d.geometry.PointCloud()
    tooth_pcd.points = tooth_mesh.vertices
    arch_pcd = o3d.geometry.PointCloud()
    arch_pcd.points = arch.vertices

    try:
        # ---- FPFH+RANSAC 粗配准 ----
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

        # ---- 死锁ICP (半径=5%牙尺寸) ----
        tooth_coarse = copy.deepcopy(tooth_pcd)
        tooth_coarse.transform(ransac.transformation)
        bbox = tooth_pcd.get_axis_aligned_bounding_box()
        tooth_size = max(bbox.get_extent())
        radius_deadlock = tooth_size * 0.05
        icp = o3d.pipelines.registration.registration_icp(
            tooth_coarse, arch_pcd, radius_deadlock, np.identity(4),
            o3d.pipelines.registration.TransformationEstimationPointToPoint(),
            o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=2000))

        reg_matrix = icp.transformation @ ransac.transformation
        tooth_reg = copy.deepcopy(tooth_pcd)
        tooth_reg.transform(reg_matrix)

        # Chamfer
        tp = np.asarray(tooth_reg.points)
        arch_tree = o3d.geometry.KDTreeFlann(arch_pcd)
        dists = [np.sqrt(d2[0]) for pt in tp[::5]
                 for _, _, d2 in [arch_tree.search_knn_vector_3d(pt, 1)] if d2]
        dists = np.array(dists)

        mean_mm = float(np.mean(dists)); rms_mm = float(np.sqrt(np.mean(dists**2)))
        pct05 = float(np.sum(dists < 0.5) / len(dists) * 100)

        results.append({"src": src_id, "tgt": tgt_id, "tooth": tooth_label,
                        "mean_mm": round(mean_mm,4), "rms_mm": round(rms_mm,4),
                        "pct_under_0.5mm": round(pct05,1)})
        print(f"  [{len(results)}/{len(pairs)}] {src_id}->{tgt_id}: mean={mean_mm:.3f}mm")
    except Exception as e:
        print(f"  [{i+1}] ERROR {src_id}->{tgt_id}: {e}")
        continue

# ---- 4. 汇总 ----
means = [r["mean_mm"] for r in results]
print(f"\n半自动 N={len(results)}: mean={np.mean(means):.2f}±{np.std(means, ddof=1):.2f}mm")

with open(OUT, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)
print(f"保存: {OUT}")
