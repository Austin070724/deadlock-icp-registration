"""
Point-to-Plane ICP baseline: 29 pairs, compare with Point-to-Point
"""
import open3d as o3d, numpy as np, json, os, glob, copy

LOWER_DIR = "data_part_1/lower"
OUT = "point_to_plane_results.json"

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
    case_teeth[cid] = {"mesh": mesh, "verts": np.asarray(mesh.vertices),
                        "tris": np.asarray(mesh.triangles), "labels": labels[:nv]}
print(f"  索引了 {len(case_teeth)} 例")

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
    tooth_mesh.compute_vertex_normals()
    tooth_pcd = o3d.geometry.PointCloud(); tooth_pcd.points = tooth_mesh.vertices

    arch_mesh = tgt["mesh"]
    arch_mesh.compute_vertex_normals()
    arch_pcd = o3d.geometry.PointCloud()
    arch_pcd.points = arch_mesh.vertices
    arch_pcd.normals = arch_mesh.vertex_normals

    # FPFH+RANSAC
    vs = 0.5
    td = tooth_pcd.voxel_down_sample(vs); ad = arch_pcd.voxel_down_sample(vs)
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

    tooth_coarse = copy.deepcopy(tooth_pcd)
    tooth_coarse.transform(ransac.transformation)
    tooth_coarse.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=2.0, max_nn=30))

    # Point-to-Point ICP
    try:
        icp_pt2pt = o3d.pipelines.registration.registration_icp(
            tooth_coarse, arch_pcd, 2.0, np.identity(4),
            o3d.pipelines.registration.TransformationEstimationPointToPoint(),
            o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=2000))
    except:
        icp_pt2pt = None

    # Point-to-Plane ICP
    try:
        icp_pt2pl = o3d.pipelines.registration.registration_icp(
            tooth_coarse, arch_pcd, 2.0, np.identity(4),
            o3d.pipelines.registration.TransformationEstimationPointToPlane(),
            o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=2000))
    except:
        icp_pt2pl = None

    def chamfer(pcd, apcd, T):
        tmp = copy.deepcopy(pcd); tmp.transform(T)
        tp = np.asarray(tmp.points)
        tree = o3d.geometry.KDTreeFlann(apcd)
        dists = [np.sqrt(d2[0]) for pt in tp[::5]
                 for _, _, d2 in [tree.search_knn_vector_3d(pt, 1)] if d2]
        return float(np.mean(dists)) if dists else 999

    r = {"pair_idx": pi, "src": src_id, "tgt": tgt_id, "tooth": tooth_label}
    if icp_pt2pt:
        r["pt2pt_mm"] = round(chamfer(tooth_pcd, arch_pcd,
                                       icp_pt2pt.transformation @ ransac.transformation), 4)
    if icp_pt2pl:
        r["pt2pl_mm"] = round(chamfer(tooth_pcd, arch_pcd,
                                       icp_pt2pl.transformation @ ransac.transformation), 4)
    results.append(r)

    if (pi + 1) % 5 == 0:
        print(f"  [{pi+1}/{len(pairs)}] 完成")
        with open(OUT, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

with open(OUT, 'w', encoding='utf-8') as f:
    json.dump(results, f, indent=2, ensure_ascii=False)

# Summary
pt2pt_vals = [r["pt2pt_mm"] for r in results if "pt2pt_mm" in r]
pt2pl_vals = [r["pt2pl_mm"] for r in results if "pt2pl_mm" in r]
print(f"\nPoint-to-Point: {np.mean(pt2pt_vals):.3f} ± {np.std(pt2pt_vals):.3f} mm (N={len(pt2pt_vals)})")
print(f"Point-to-Plane: {np.mean(pt2pl_vals):.3f} ± {np.std(pt2pl_vals):.3f} mm (N={len(pt2pl_vals)})")
print(f"Diff (Pt2Pt - Pt2Pl): {np.mean(pt2pt_vals)-np.mean(pt2pl_vals):+.3f} mm")
print(f"\n结果: {OUT}")
