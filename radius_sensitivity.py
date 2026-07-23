"""
5% search radius sensitivity: test 3%, 5%, 7%, 10% on 29 cross-patient pairs
"""
import open3d as o3d
import numpy as np
import json, os, glob, copy

LOWER_DIR = "data_part_1/lower"
OUT = "radius_sensitivity_results.json"

with open("cross_patient_results.json", encoding="utf-8") as f:
    xp = json.load(f)
pairs = [(r["src"], r["tgt"], r["tooth"]) for r in xp]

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

percentages = [0.03, 0.05, 0.07, 0.10]
results = []

for pi, (src_id, tgt_id, tooth_label) in enumerate(pairs):
    if src_id not in case_teeth or tgt_id not in case_teeth:
        continue
    src = case_teeth[src_id]; tgt = case_teeth[tgt_id]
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

    # FPFH+RANSAC coarse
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
    arch_verts = np.asarray(arch_pcd.points)
    arch_tree = o3d.geometry.KDTreeFlann(arch_pcd)

    for pct in percentages:
        radius = tooth_size * pct
        tooth_coarse = copy.deepcopy(tooth_pcd)
        tooth_coarse.transform(ransac.transformation)
        try:
            icp_result = o3d.pipelines.registration.registration_icp(
                tooth_coarse, arch_pcd, radius, np.identity(4),
                o3d.pipelines.registration.TransformationEstimationPointToPoint(),
                o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=2000))
            reg_matrix = icp_result.transformation @ ransac.transformation
        except:
            reg_matrix = ransac.transformation

        tooth_reg = copy.deepcopy(tooth_pcd)
        tooth_reg.transform(reg_matrix)
        tp = np.asarray(tooth_reg.points)
        dists = [np.sqrt(d2[0]) for pt in tp[::5]
                 for _, _, d2 in [arch_tree.search_knn_vector_3d(pt, 1)] if d2]
        dists = np.array(dists)
        mean_mm = float(np.mean(dists))
        results.append({"pair_idx": pi, "src": src_id, "tgt": tgt_id,
                        "radius_pct": round(pct*100), "chamfer_mean_mm": round(mean_mm, 4)})

    if (pi+1) % 5 == 0:
        print(f"  [{pi+1}/{len(pairs)}] 完成，{len(results)} 条记录")

# Save
with open(OUT, 'w', encoding='utf-8') as f:
    json.dump(results, f, indent=2, ensure_ascii=False)

# Summarize
from collections import defaultdict
by_pct = defaultdict(list)
for r in results:
    by_pct[r["radius_pct"]].append(r["chamfer_mean_mm"])

print(f"\n搜索半径敏感度 ({len(pairs)} 对):")
print(f"{'半径%':<8s} {'均值(mm)':<10s} {'SD':<10s} {'中位数':<10s}")
print("-" * 40)
for pct in [3, 5, 7, 10]:
    vals = by_pct[pct]
    print(f"{pct}%     {np.mean(vals):<10.3f} {np.std(vals):<10.3f} {np.median(vals):<10.3f}")

print(f"\n保存到: {OUT}")
