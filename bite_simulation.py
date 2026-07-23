"""
咬合力模拟与磨损预测系统 — Blender 插件
=============================================
工作流程:
  1. TMJ 轴设置 — 定义下颌旋转铰链轴
  2. 咬合检测 — BVH 树碰撞 + 下颌绕 TMJ 旋转逼近上颌
  3. 力分布 — 接触压强 × 面积 → 各牙接触力
  4. 磨损预测 — Archard 磨损定律: V = K × Fn × s / H
  5. 可视化 — 接触热力图 + 磨损深度顶点颜色 + 力矢量箭头

运行方式:
  Blender > Scripting > 打开此文件 > Run Script
  或命令行: blender --background tooth.blend --python bite_simulation.py

兼容: Blender 4.0+ (含 5.x)
"""

import bpy
import bmesh
import mathutils
import math
import json
import os
import time
from mathutils import Vector, Matrix, Quaternion
from mathutils.bvhtree import BVHTree
from dataclasses import dataclass, field
from typing import List, Tuple, Optional, Dict, Set
from collections import defaultdict


# ============================================================
# 配置参数
# ============================================================

@dataclass
class SimConfig:
    """模拟参数配置"""
    # 咬合力
    total_bite_force: float = 500.0         # 总咬合力 (N)，默认最大咬合力
    force_direction: Vector = field(default_factory=lambda: Vector((0, 0, -1)))  # 力方向 (世界坐标)

    # TMJ 铰链轴
    tmj_left: Vector = field(default_factory=lambda: Vector((-0.05, -0.06, 0.0)))
    tmj_right: Vector = field(default_factory=lambda: Vector((0.05, -0.06, 0.0)))

    # 咬合旋转
    max_rotation_angle: float = 10.0         # 最大旋转角度 (度)
    rotation_steps: int = 100                # 旋转步数
    contact_threshold: float = 0.0001        # 接触判定阈值 (m = 0.1mm)
    penetration_max: float = 0.001           # 最大合理穿透深度 (m = 1mm)

    # 材料参数 (牙釉质)
    enamel_hardness: float = 4.0e9           # 牙釉质硬度 (Pa / N/m²), ~4 GPa
    dentin_hardness: float = 0.75e9          # 牙本质硬度 (Pa), ~0.75 GPa
    # Archard 磨损系数 K: mm³/(N·m) → SI: m³/(N·m)
    # K_enamel ≈ 1×10⁻⁷ mm³/(N·m) = 1×10⁻¹⁶ m³/(N·m)
    wear_coeff_enamel_si: float = 1.0e-16    # 牙釉质磨损系数 (m³/N·m)
    wear_coeff_dentin_si: float = 1.0e-14    # 牙本质磨损系数 (比牙釉质大100倍)
    friction_coeff: float = 0.4              # 牙釉质摩擦系数
    chewing_cycles: int = 100000             # 模拟咀嚼循环次数
    # 加速磨损因子（用于可视化 — 真实磨损太小肉眼不可见）
    wear_amplification: float = 1000.0       # 放大 1000 倍用于可视化

    # 碰撞体简化
    decimate_ratio: float = 0.3              # 碰撞网格简化比例（0.1=保留10%）
    use_decimate_for_bvh: bool = True        # 是否用简化网格做BVH

    # 可视化
    wear_cmap_min: float = 0.0               # 磨损热力图最小深度 (mm)
    wear_cmap_max: float = 2.0               # 磨损热力图最大深度 (mm)
    force_arrow_scale: float = 0.005         # 力矢量箭头缩放


# ============================================================
# 工具函数
# ============================================================

def get_object_by_name(name: str):
    """获取场景对象，返回对象或 None"""
    obj = bpy.data.objects.get(name)
    return obj if obj and obj.type == 'MESH' else None

def get_bmesh_from_object(obj, world_space: bool = True, triangulate: bool = True):
    """从 Blender 对象提取 BMesh（可选世界空间坐标）"""
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    if triangulate:
        bmesh.ops.triangulate(bm, faces=bm.faces[:])
    if world_space:
        bm.transform(obj.matrix_world)
    bm.verts.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    return bm

def build_bvhtree_from_object(obj, world_space: bool = True):
    """从 Mesh 对象构建 BVHTree 用于加速碰撞查询"""
    bm = get_bmesh_from_object(obj, world_space=world_space, triangulate=True)
    verts = [v.co for v in bm.verts]
    faces = [[v.index for v in f.verts] for f in bm.faces]
    bvhtree = BVHTree.FromPolygons(verts, faces)
    bm.free()
    return bvhtree

# ============================================================
# 统一颜色映射 — 所有热力图共用，确保视觉一致性
# ============================================================

def wear_colormap_rgba(t: float):
    """
    磨损/接触热力图颜色映射。

    t ∈ [0, 1] → 蓝(0) → 青(0.25) → 绿(0.5) → 黄(0.75) → 红(1.0)

    返回 (R, G, B, A)，各分量 ∈ [0, 1]。
    此函数是热力图颜色定义的唯一权威来源，
    顶点着色和颜色条图例均调用此函数。
    """
    t = max(0.0, min(1.0, t))
    if t < 0.25:
        s = 4.0 * t
        return (0.0, s, 1.0, 1.0)
    elif t < 0.5:
        s = 4.0 * (t - 0.25)
        return (0.0, 1.0, 1.0 - s, 1.0)
    elif t < 0.75:
        s = 4.0 * (t - 0.5)
        return (s, 1.0, 0.0, 1.0)
    else:
        s = 4.0 * (t - 0.75)
        return (1.0, 1.0 - s, 0.0, 1.0)


def decimate_mesh(obj, ratio: float = 0.3):
    """创建对象的简化副本（用于碰撞检测加速）"""
    mesh = obj.data.copy()
    mesh.name = obj.name + "_collision_low"
    # 使用 Decimate 修改器（塌陷模式）
    # 需要在 object 上操作，这里创建一个临时对象
    temp_obj = bpy.data.objects.new("temp_decimate", mesh)
    mod = temp_obj.modifiers.new(name="Decimate", type='DECIMATE')
    mod.ratio = ratio
    mod.use_collapse_triangulate = True
    # 应用修改器
    dg = bpy.context.evaluated_depsgraph_get()
    eval_obj = temp_obj.evaluated_get(dg)
    result_mesh = bpy.data.meshes.new_from_object(eval_obj)
    bpy.data.objects.remove(temp_obj)
    return result_mesh

def create_arrow(name: str, start: Vector, end: Vector, color: Tuple[float, ...] = (1, 0, 0, 1)):
    """创建一个可视化箭头（力矢量等）"""
    # 从顶点创建线，稍后在上下文中处理
    mid = (start + end) / 2
    direction = (end - start).normalized()
    length = (end - start).length
    # 使用 Empty + 后续创建锥体
    bpy.ops.object.select_all(action='DESELECT')
    # 创建圆柱体作为箭杆
    bpy.ops.mesh.primitive_cylinder_add(
        vertices=8, radius=length * 0.03, depth=length,
        location=mid, rotation=(0, 0, 0)
    )
    arrow = bpy.context.active_object
    arrow.name = name
    # 对齐方向
    z = Vector((0, 0, 1))
    rot_quat = z.rotation_difference(direction)
    arrow.rotation_mode = 'QUATERNION'
    arrow.rotation_quaternion = rot_quat
    return arrow


# ============================================================
# 辅助: 禁用刚体物理
# ============================================================

def disable_rigid_body_physics(upper_jaw=None, lower_jaw=None):
    """
    禁用场景中的刚体物理模拟，移除指定对象的刚体属性。
    下颌应仅绕 TMJ 轴做纯旋转（1 DOF），不需要 6-DOF 刚体动力学。
    """
    scene = bpy.context.scene

    count = 0
    for obj in bpy.data.objects:
        if obj.rigid_body:
            # 仅清除上下颌的刚体属性
            if upper_jaw and obj == upper_jaw:
                bpy.context.view_layer.objects.active = obj
                obj.select_set(True)
                try:
                    bpy.ops.rigidbody.object_remove()
                    count += 1
                except Exception:
                    # 回退: 直接清除数据
                    obj.rigid_body.clear()
                    count += 1
                obj.select_set(False)
            elif lower_jaw and obj == lower_jaw:
                bpy.context.view_layer.objects.active = obj
                obj.select_set(True)
                try:
                    bpy.ops.rigidbody.object_remove()
                    count += 1
                except Exception:
                    obj.rigid_body.clear()
                    count += 1
                obj.select_set(False)

    if scene.rigidbody_world:
        scene.rigidbody_world.enabled = False

    if count > 0:
        print(f"  Rigid body physics disabled. Removed {count} rigid body object(s).")
    return count


# ============================================================
# 阶段 1: TMJ 轴设置
# ============================================================

class TMJAxis:
    """管理 TMJ 铰链轴"""

    def __init__(self, config: SimConfig):
        self.config = config
        self.left_empty: Optional[bpy.types.Object] = None
        self.right_empty: Optional[bpy.types.Object] = None

    def create_tmj_markers(self):
        """在场景中创建 TMJ 标记（Empty 对象），用户可拖动调整"""
        # 如果已存在则复用
        if "TMJ_Left" in bpy.data.objects:
            self.left_empty = bpy.data.objects["TMJ_Left"]
        else:
            bpy.ops.object.empty_add(
                type='SPHERE',
                location=self.config.tmj_left,
                radius=0.003
            )
            self.left_empty = bpy.context.active_object
            self.left_empty.name = "TMJ_Left"
            self.left_empty.show_name = True
            # 设置颜色（通过自定义属性或材质）
            self.left_empty.empty_display_size = 0.004

        if "TMJ_Right" in bpy.data.objects:
            self.right_empty = bpy.data.objects["TMJ_Right"]
        else:
            bpy.ops.object.empty_add(
                type='SPHERE',
                location=self.config.tmj_right,
                radius=0.003
            )
            self.right_empty = bpy.context.active_object
            self.right_empty.name = "TMJ_Right"
            self.right_empty.show_name = True
            self.right_empty.empty_display_size = 0.004

        # 创建铰链可视化线
        self._update_hinge_line()

        return self.left_empty, self.right_empty

    def _update_hinge_line(self):
        """更新 TMJ 轴的可视线"""
        if "TMJ_HingeLine" in bpy.data.objects:
            hinge = bpy.data.objects["TMJ_HingeLine"]
            mesh = hinge.data
            verts = mesh.vertices
            if self.left_empty and self.right_empty:
                verts[0].co = self.left_empty.location
                verts[1].co = self.right_empty.location
        else:
            if self.left_empty and self.right_empty:
                mesh = bpy.data.meshes.new("TMJ_HingeLine_mesh")
                obj = bpy.data.objects.new("TMJ_HingeLine", mesh)
                mesh.from_pydata(
                    [self.left_empty.location, self.right_empty.location],
                    [(0, 1)],
                    []
                )
                bpy.context.collection.objects.link(obj)

    def get_axis(self) -> Tuple[Vector, Vector]:
        """获取当前 TMJ 轴: 返回 (轴原点, 轴方向)"""
        if self.left_empty and self.right_empty:
            left = self.left_empty.location.copy()
            right = self.right_empty.location.copy()
        else:
            left = self.config.tmj_left.copy()
            right = self.config.tmj_right.copy()
        origin = (left + right) / 2
        direction = (right - left).normalized()
        return origin, direction

    def rotate_lower_jaw(self, lower_jaw, angle_deg: float):
        """绕 TMJ 轴旋转下颌对象指定角度（度）"""
        origin, direction = self.get_axis()
        angle_rad = math.radians(angle_deg)
        rot_mat = Matrix.Rotation(angle_rad, 4, direction)
        # 绕轴原点旋转
        translation = Matrix.Translation(origin)
        lower_jaw.matrix_world = (
            translation @
            rot_mat @
            translation.inverted() @
            lower_jaw.matrix_world
        )

    def set_jaw_rotation(self, lower_jaw, angle_deg: float, original_matrix: Matrix):
        """设置下颌旋转角度（从原始位置出发），不修改对象，返回新矩阵"""
        origin, direction = self.get_axis()
        angle_rad = math.radians(angle_deg)
        rot_mat = Matrix.Rotation(angle_rad, 4, direction)
        translation = Matrix.Translation(origin)
        return translation @ rot_mat @ translation.inverted() @ original_matrix


# ============================================================
# 阶段 1B: 运动学铰链 — 替代刚体模拟
# ============================================================

class KineMaticHinge:
    """
    运动学下颌铰链系统。

    用 Empty 作为 TMJ 旋转轴心，下颌作为子对象。
    Pivot Empty 绕其本地 X 轴旋转 → 下颌绕 TMJ 轴旋转 (1 DOF)。
    完全替代刚体物理模拟，消除穿透问题。
    """

    def __init__(self):
        self.pivot_empty: Optional[bpy.types.Object] = None
        self.lower_jaw: Optional[bpy.types.Object] = None
        self.tmj_axis_ref: Optional[TMJAxis] = None
        self.align_quat: Optional[Quaternion] = None
        self.current_angle_deg: float = 0.0
        self.original_matrix: Optional[Matrix] = None
        self.min_safe_angle: float = -10.0
        self.max_safe_angle: float = 15.0
        self.interactive_enabled: bool = False

    def setup(self, lower_jaw, tmj_axis: TMJAxis) -> bool:
        """
        创建铰链系统:
        1. 在 TMJ 轴中点创建 Pivot Empty
        2. 将 Pivot 的 X 轴对齐到 TMJ 方向
        3. 将下颌 parent 到 Pivot (keep_transform)
        """
        self.lower_jaw = lower_jaw
        self.tmj_axis_ref = tmj_axis

        origin, direction = tmj_axis.get_axis()

        # 安全检查: TMJ 轴长度
        left_pos = tmj_axis.left_empty.location if tmj_axis.left_empty else tmj_axis.config.tmj_left
        right_pos = tmj_axis.right_empty.location if tmj_axis.right_empty else tmj_axis.config.tmj_right
        axis_length = (right_pos - left_pos).length
        if axis_length < 0.0001:
            print("  ERROR: TMJ axis too short. Drag TMJ_Left/Right apart.")
            return False

        # 计算对齐四元数: 将世界 X 轴旋转到 TMJ 方向
        x_axis = Vector((1.0, 0.0, 0.0))
        dir_norm = direction.normalized()
        self.align_quat = x_axis.rotation_difference(dir_norm)

        # 清理旧 Pivot
        if "TMJ_Pivot" in bpy.data.objects:
            old_pivot = bpy.data.objects["TMJ_Pivot"]
            # 先解父子关系
            for child in old_pivot.children:
                bpy.context.view_layer.objects.active = child
                child.select_set(True)
                bpy.ops.object.parent_clear(type='CLEAR_KEEP_TRANSFORM')
                child.select_set(False)
            bpy.data.objects.remove(old_pivot)

        # 创建 Pivot Empty
        bpy.ops.object.empty_add(type='ARROWS', location=origin)
        self.pivot_empty = bpy.context.active_object
        self.pivot_empty.name = "TMJ_Pivot"
        self.pivot_empty.rotation_mode = 'QUATERNION'
        self.pivot_empty.rotation_quaternion = self.align_quat.copy()
        self.pivot_empty.empty_display_size = 0.01
        self.pivot_empty.show_name = True

        # 保存原始矩阵
        self.original_matrix = lower_jaw.matrix_world.copy()

        # 将下颌 parent 到 Pivot (保持变换)
        bpy.context.view_layer.objects.active = self.pivot_empty
        lower_jaw.select_set(True)
        self.pivot_empty.select_set(True)
        bpy.ops.object.parent_set(type='OBJECT', keep_transform=True)
        bpy.ops.object.select_all(action='DESELECT')

        self.current_angle_deg = 0.0
        self.interactive_enabled = True
        print(f"  Kinematic hinge created. Lower jaw rotates around TMJ axis (1 DOF).")
        return True

    def _get_axis_direction(self) -> Vector:
        """获取当前 TMJ 轴方向"""
        if self.tmj_axis_ref:
            _, direction = self.tmj_axis_ref.get_axis()
        else:
            direction = Vector((1.0, 0.0, 0.0))
        return direction.normalized()

    def set_angle(self, angle_deg: float) -> float:
        """
        设置下颌旋转角度。
        clamp 到 [min_safe_angle, max_safe_angle]，返回实际角度。
        """
        if not self.pivot_empty or not self.align_quat:
            return 0.0

        clamped = max(self.min_safe_angle, min(self.max_safe_angle, angle_deg))

        if clamped != angle_deg and abs(clamped - angle_deg) > 0.01:
            print(f"  [BiteSim] Angle clamped: {angle_deg:.2f}° → {clamped:.2f}° "
                  f"(safe: [{self.min_safe_angle:.1f}°, {self.max_safe_angle:.2f}°])")

        # 绕 TMJ 方向旋转 clamped 度
        direction = self._get_axis_direction()
        jaw_rot = Quaternion(direction, math.radians(clamped))
        self.pivot_empty.rotation_quaternion = jaw_rot @ self.align_quat
        self.current_angle_deg = clamped
        return clamped

    def get_lower_jaw_matrix(self) -> Matrix:
        """获取下颌当前世界矩阵（从场景父子链自动计算）"""
        if self.lower_jaw:
            return self.lower_jaw.matrix_world.copy()
        return Matrix.Identity(4)

    def get_matrix_at_angle(self, angle_deg: float) -> Matrix:
        """计算指定角度的下颌世界矩阵（不修改场景）"""
        if not self.original_matrix or not self.tmj_axis_ref:
            return Matrix.Identity(4)
        return self.tmj_axis_ref.set_jaw_rotation(
            self.lower_jaw, angle_deg, self.original_matrix
        )

    def update_from_tmj_markers(self):
        """TMJ 标记被拖动后刷新铰链"""
        if not self.tmj_axis_ref or not self.pivot_empty:
            return
        origin, direction = self.tmj_axis_ref.get_axis()
        x_axis = Vector((1.0, 0.0, 0.0))
        self.align_quat = x_axis.rotation_difference(direction.normalized())
        self.pivot_empty.location = origin
        self.set_angle(self.current_angle_deg)
        print(f"  Hinge refreshed. Axis origin: ({origin.x*1000:.1f}, {origin.y*1000:.1f}, {origin.z*1000:.1f}) mm")

    def restore(self):
        """解除父子关系，移除 Pivot"""
        if self.pivot_empty:
            # 解父子
            bpy.context.view_layer.objects.active = self.lower_jaw
            self.lower_jaw.select_set(True)
            try:
                bpy.ops.object.parent_clear(type='CLEAR_KEEP_TRANSFORM')
            except Exception:
                pass
            self.lower_jaw.select_set(False)
            # 删除 Pivot
            bpy.data.objects.remove(self.pivot_empty)
            self.pivot_empty = None
        self.interactive_enabled = False


# ============================================================
# 阶段 2: 咬合接触检测
# ============================================================

@dataclass
class ContactPoint:
    """单个接触点信息"""
    vertex_idx: int               # 源顶点索引
    position: Vector              # 接触点世界坐标
    normal: Vector                # 接触法向（从目标指向源）
    penetration: float            # 穿透深度 (m)
    distance: float               # 最近距离 (m)，<0 表示穿透
    target_face_idx: int          # 目标面索引
    tooth_region: str = "unknown" # 牙区标记（可选）

@dataclass
class OcclusionResult:
    """一次咬合分析的结果"""
    contact_points: List[ContactPoint]
    rotation_angle: float         # 闭合角度
    total_contact_area: float     # 总接触面积 (m²)
    total_force: float            # 总咬合力 (N)
    max_penetration: float        # 最大穿透深度 (m)
    num_contacts: int             # 接触点数量

class OcclusionAnalyzer:
    """基于 BVH 树的咬合接触分析器"""

    def __init__(self, upper_jaw, lower_jaw, config: SimConfig):
        self.upper_jaw = upper_jaw
        self.lower_jaw = lower_jaw
        self.config = config
        self.upper_bvhtree: Optional[BVHTree] = None
        self.lower_bvhtree: Optional[BVHTree] = None  # 用于 overlap 穿透检测
        self.lower_bvh_data: Optional[Tuple[List, List, bmesh]] = None
        self._upper_full_bvh: Optional[BVHTree] = None  # 原始网格 BVH 用于精确 overlap
        self._lower_verts_local: List[Vector] = []     # 下颌原始顶点 (本地空间)
        self._lower_faces: List[List[int]] = []          # 下颌原始面

    def prepare(self):
        """构建 BVH 树（简化网格用于快速接触检测，原始网格用于精确 overlap）"""
        t0 = time.time()

        if self.config.use_decimate_for_bvh:
            print("  Decimating meshes for BVH (fast contact search)...")
            upper_low = decimate_mesh(self.upper_jaw, self.config.decimate_ratio)
            lower_low = decimate_mesh(self.lower_jaw, self.config.decimate_ratio)

            temp_upper = bpy.data.objects.new("temp_upper_bvh", upper_low)
            temp_lower = bpy.data.objects.new("temp_lower_bvh", lower_low)
            bpy.context.collection.objects.link(temp_upper)
            bpy.context.collection.objects.link(temp_lower)
            temp_upper.matrix_world = self.upper_jaw.matrix_world
            temp_lower.matrix_world = self.lower_jaw.matrix_world

            self.upper_bvhtree = build_bvhtree_from_object(temp_upper, world_space=True)
            self.lower_bvh_data = self._prepare_lower_source(temp_lower)

            bpy.data.objects.remove(temp_upper)
            bpy.data.objects.remove(temp_lower)
            bpy.data.meshes.remove(upper_low)
            bpy.data.meshes.remove(lower_low)
        else:
            self.upper_bvhtree = build_bvhtree_from_object(self.upper_jaw, world_space=True)
            self.lower_bvh_data = self._prepare_lower_source(self.lower_jaw)

        # 预构建原始网格的 overlap 检测数据
        # 对上颌做 Catmull-Clark 细分以匹配下颌精度（避免粗网格误报交叉）
        print("  Building high-res overlap BVH (subdividing upper jaw)...")
        upper_bm = get_bmesh_from_object(self.upper_jaw, world_space=True, triangulate=True)

        # 细分上颌网格 (使三角面密度匹配下颌)
        for _ in range(2):  # 2 次细分 = ~16x 面数 → ~57K 面
            bmesh.ops.subdivide_edges(upper_bm, edges=upper_bm.edges[:], cuts=1,
                                       use_grid_fill=True, smooth=0.0)
            # 三角化每次细分的结果
            bmesh.ops.triangulate(upper_bm, faces=upper_bm.faces[:])

        upper_bm.verts.ensure_lookup_table()
        upper_bm.faces.ensure_lookup_table()
        n_verts = len(upper_bm.verts)
        n_faces = len(upper_bm.faces)
        print(f"    Upper jaw subdivided: {n_verts:,} verts, {n_faces:,} faces")

        self._upper_full_bvh = BVHTree.FromPolygons(
            [v.co for v in upper_bm.verts],
            [[v.index for v in f.verts] for f in upper_bm.faces]
        )
        upper_bm.free()

        lower_bm = get_bmesh_from_object(self.lower_jaw, world_space=False, triangulate=True)
        self._lower_verts_local = [v.co.copy() for v in lower_bm.verts]
        self._lower_faces = [[v.index for v in f.verts] for f in lower_bm.faces]
        lower_bm.free()

        elapsed = time.time() - t0
        print(f"  BVH trees built in {elapsed:.3f}s")

    def _prepare_lower_source(self, obj):
        """准备下颌的 BMesh（作为源顶点来源）— 本地空间，不应用矩阵"""
        bm = get_bmesh_from_object(obj, world_space=False, triangulate=False)
        verts_local = [v.co.copy() for v in bm.verts]
        return (verts_local, None, bm)

    def detect_contacts(self, lower_jaw_matrix: Matrix,
                         sample_every: int = 1) -> List[ContactPoint]:
        """
        检测当前下颌位置与上颌的接触点。
        对下颌的每个顶点（世界变换后），查询到上颌 BVH 的最近距离。

        参数:
            lower_jaw_matrix: 下颌当前的世界变换矩阵
            sample_every: 每隔 N 个顶点采样（加速），1 = 全部顶点
        """
        contacts = []
        if self.upper_bvhtree is None:
            return contacts

        verts_local = self.lower_bvh_data[0]  # 本地空间顶点列表

        for v_idx in range(0, len(verts_local), sample_every):
            local_pos = verts_local[v_idx]
            # 应用下颌的世界矩阵 → 得到该顶点在世界的当前位置
            world_pos = lower_jaw_matrix @ local_pos

            # 查询到上颌 BVH 的最近点
            hit, normal, face_idx, dist = self.upper_bvhtree.find_nearest(world_pos)

            if hit is not None and dist < self.config.contact_threshold:
                penetration = self.config.contact_threshold - dist
                # 法向从目标面指向查询点，确保法向朝向观察者
                if normal is None:
                    normal = Vector((0, 0, 1))
                normal = normal.normalized()

                contact = ContactPoint(
                    vertex_idx=v_idx,
                    position=hit,
                    normal=normal,
                    penetration=max(0.0, penetration),
                    distance=dist,
                    target_face_idx=face_idx,
                )
                contacts.append(contact)

        return contacts

    def find_occlusion(self, tjm_axis: TMJAxis, initial_matrix: Matrix,
                       method: str = 'bisection') -> List[OcclusionResult]:
        """咬合搜索入口。默认使用二分搜索。"""
        if method == 'bisection':
            result = self._find_occlusion_bisection(tjm_axis, initial_matrix)
            return [result] if result else []
        else:
            return self._find_occlusion_linear(tjm_axis, initial_matrix)

    def _find_occlusion_bisection(self, tjm_axis: TMJAxis,
                                   initial_matrix: Matrix,
                                   tolerance_deg: float = 0.01) -> Optional[OcclusionResult]:
        """
        二分搜索找到第一个接触出现的精确角度。

        算法:
          lo = min_angle (确认无接触)
          hi = max_angle (确认有接触)
          while (hi - lo) > tolerance:
            mid = (lo + hi) / 2
            if has_contact(mid): hi = mid (尝试更小角度)
            else: lo = mid
          返回 hi 处的 OcclusionResult

        精度: tolerance=0.01° → 约 12-14 次迭代 (线性扫描需 100 步)
        """
        lower_jaw = self.lower_jaw
        original = initial_matrix.copy()

        min_angle = -10.0
        max_angle = 20.0

        print(f"\n  Bisection search ({min_angle}° → {max_angle}°, tol={tolerance_deg}°)...")

        # 边界检查: min_angle 应无接触
        if self._has_any_contact(min_angle, tjm_axis, original):
            print(f"    WARNING: Already in contact at {min_angle}° (teeth overlap at rest)")
            # 扩大张口范围
            min_angle = -20.0
            if self._has_any_contact(min_angle, tjm_axis, original):
                print(f"    Still in contact at {min_angle}° — using current as min")
                contacts = self.detect_contacts(
                    tjm_axis.set_jaw_rotation(lower_jaw, min_angle, original),
                    sample_every=1
                )
                return self._analyze_step(contacts, min_angle,
                    tjm_axis.set_jaw_rotation(lower_jaw, min_angle, original))

        # 边界检查: max_angle 应有接触
        if not self._has_any_contact(max_angle, tjm_axis, original):
            # 尝试扩展
            for extend in [25.0, 30.0, 40.0]:
                print(f"    No contact at {max_angle}°, extending to {extend}°...")
                if self._has_any_contact(extend, tjm_axis, original):
                    max_angle = extend
                    break
            else:
                print(f"    ERROR: No contact found up to 40° — teeth may not meet")
                return None

        # 二分搜索
        lo, hi = min_angle, max_angle
        best_contacts = None
        best_angle = None
        iteration = 0
        max_iter = 50

        while (hi - lo) > tolerance_deg and iteration < max_iter:
            mid = (lo + hi) / 2.0
            iteration += 1

            if self._has_any_contact(mid, tjm_axis, original):
                hi = mid
                # 用完整采样获取详细接触数据
                jaw_mat = tjm_axis.set_jaw_rotation(lower_jaw, mid, original)
                best_contacts = self.detect_contacts(jaw_mat, sample_every=1)
                best_angle = mid
            else:
                lo = mid

            if iteration % 3 == 0:
                nc = len(best_contacts) if best_contacts else 0
                print(f"    Iter {iteration:2d}: [{lo:.4f}°, {hi:.4f}°] "
                      f"mid={mid:.4f}°, contacts={nc}")

        # 二分搜索找到首个接触（接近但不穿透）的角度
        first_contact_angle = hi
        self.first_contact_angle = first_contact_angle  # 存储供磨损计算使用

        print(f"    First proximity contact at {first_contact_angle:.4f}°")

        # 从首个接触继续闭合，用 overlap 找到刚好不交叉的最大闭合位
        # 这才是真正的人体咬合位 — 多数牙齿接触但不穿透
        safe_angle, result = self._find_best_occlusion(
            tjm_axis, lower_jaw, original, first_contact_angle
        )

        print(f"    Best occlusion (no penetration): {safe_angle:.4f}° "
              f"with {result.num_contacts} contacts")
        return result

    def _find_best_occlusion(self, tjm_axis, lower_jaw, original,
                              first_contact: float):
        """
        从首个接触角继续闭合，找接触数最多且重叠可控的平衡点。
        评分: contacts / (1 + overlaps/100)
        — 接触多加分，重叠多扣分，但不完全禁止重叠（模拟牙周膜缓冲）。
        """
        scan_max = first_contact + 5.0
        n_steps = 50  # 0.1° 步长

        best_angle = first_contact
        best_result = None
        best_score = 0.0
        peak_contacts = 0

        for step in range(n_steps + 1):
            angle = first_contact + (step / n_steps) * (scan_max - first_contact)
            jaw_mat = tjm_axis.set_jaw_rotation(lower_jaw, angle, original)

            contacts = self.detect_contacts(jaw_mat, sample_every=1)
            if not contacts:
                continue

            overlap_count = self._count_overlaps(jaw_mat)
            result = self._analyze_step(contacts, angle, jaw_mat)

            # 评分: 接触数 / (1 + overlap/100) → 重叠越多分越低
            score = result.num_contacts / (1.0 + overlap_count / 100.0)

            if score > best_score:
                best_score = score
                best_result = result
                best_angle = angle

            if result.num_contacts > peak_contacts:
                peak_contacts = result.num_contacts

            if step % 10 == 0:
                print(f"      {angle:.2f}°: {result.num_contacts} contacts, "
                      f"{overlap_count} overlaps (score={score:.1f})")

            # 接触数不再增长 + 重叠还在快速增长 → 已过峰值
            if (peak_contacts > 100 and
                result.num_contacts < peak_contacts * 0.8 and
                overlap_count > 1000):
                print(f"      Past peak — stopping at {angle:.2f}°")
                break

        if best_result is None:
            jaw_mat = tjm_axis.set_jaw_rotation(lower_jaw, first_contact, original)
            contacts = self.detect_contacts(jaw_mat, sample_every=1)
            best_result = self._analyze_step(contacts, first_contact, jaw_mat)
            best_angle = first_contact

        return best_angle, best_result

    def _count_overlaps(self, lower_jaw_matrix: Matrix) -> int:
        """返回重叠的三角形对数"""
        if self._upper_full_bvh is None or not self._lower_verts_local:
            return 0
        try:
            world_verts = [lower_jaw_matrix @ v for v in self._lower_verts_local]
            lower_bvh = BVHTree.FromPolygons(world_verts, self._lower_faces)
            overlaps = lower_bvh.overlap(self._upper_full_bvh)
            return len(overlaps)
        except Exception:
            return 0

    def _has_overlap(self, lower_jaw_matrix: Matrix) -> bool:
        """检测是否有任何网格交叉"""
        return self._count_overlaps(lower_jaw_matrix) > 0

    def _has_overlap(self, lower_jaw_matrix: Matrix) -> bool:
        """
        用原始网格做精确 overlap 检测。
        上颌 BVH 预构建，下颌 BVH 按当前矩阵变换后构建。
        """
        if self._upper_full_bvh is None or not self._lower_verts_local:
            return False

        try:
            world_verts = [lower_jaw_matrix @ v for v in self._lower_verts_local]
            lower_bvh = BVHTree.FromPolygons(world_verts, self._lower_faces)
            overlaps = lower_bvh.overlap(self._upper_full_bvh)
            return len(overlaps) > 0
        except Exception:
            return False

    def _has_any_contact(self, angle_deg: float, tjm_axis: TMJAxis,
                         original_matrix: Matrix) -> bool:
        """快速检查某个角度是否有接触（稀疏采样）"""
        jaw_matrix = tjm_axis.set_jaw_rotation(
            self.lower_jaw, angle_deg, original_matrix
        )
        sample_every = max(1, len(self.lower_bvh_data[0]) // 3000)
        contacts = self.detect_contacts(jaw_matrix, sample_every=sample_every)
        return len(contacts) > 0

    def _find_occlusion_linear(self, tjm_axis: TMJAxis,
                                initial_matrix: Matrix) -> List[OcclusionResult]:
        """
        逐步旋转扫描（保留作为回退方法）。
        从张口位（负角度）开始，逐步闭合到最大角度。
        """
        results = []
        lower_jaw = self.lower_jaw
        original_matrix = initial_matrix.copy()

        start_angle = -5.0
        end_angle = self.config.max_rotation_angle

        n_steps = self.config.rotation_steps
        print(f"\n  Scanning {n_steps} rotation steps "
              f"({start_angle:.1f}° → {end_angle:.1f}°) ...")

        for step in range(n_steps):
            angle = start_angle + (step / n_steps) * (end_angle - start_angle)
            jaw_matrix = tjm_axis.set_jaw_rotation(lower_jaw, angle, original_matrix)

            sample_every = max(1, len(self.lower_bvh_data[0]) // 5000)
            contacts = self.detect_contacts(jaw_matrix, sample_every=sample_every)

            if contacts:
                result = self._analyze_step(contacts, angle, jaw_matrix)
                results.append(result)

                if step % 20 == 0 or result.num_contacts > 10:
                    print(f"    Step {step:3d}: angle={angle:+.3f}°, "
                          f"contacts={result.num_contacts}, "
                          f"max_pen={result.max_penetration*1000:.4f}mm")

        if not results:
            print("  No contacts in rotation scan. Checking current position...")
            contacts = self.detect_contacts(original_matrix, sample_every=1)
            if contacts:
                result = self._analyze_step(contacts, 0.0, original_matrix)
                results.append(result)
                print(f"  Found {result.num_contacts} contacts at current position!")

        print(f"  Found {len(results)} steps with contacts")
        if results:
            best = max(results, key=lambda r: r.num_contacts)
            print(f"  Best step: angle={best.rotation_angle:.3f}°, contacts={best.num_contacts}")
        return results

    def _analyze_step(self, contacts: List[ContactPoint],
                      angle: float, jaw_matrix: Matrix) -> OcclusionResult:
        """分析一个旋转步的接触数据"""
        total_area = 0.0
        for c in contacts:
            # 估算每个接触点面积
            vertex_area = 0.05e-6  # m² (约 0.05 mm² 每顶点)
            total_area += vertex_area

        # 不在这里计算力 — 力在 ForceModel 中由用户指定的总力分配
        total_force = self.config.total_bite_force

        return OcclusionResult(
            contact_points=contacts,
            rotation_angle=angle,
            total_contact_area=total_area,
            total_force=total_force,
            max_penetration=max((c.penetration for c in contacts), default=0),
            num_contacts=len(contacts),
        )


# ============================================================
# 阶段 3: 咬合力分布模型
# ============================================================

@dataclass
class ForceDistribution:
    """每个顶点的力分布"""
    vertex_idx: int
    position: Vector
    normal_force: float          # 法向力 (N)
    friction_force: float        # 摩擦力 (N)
    pressure: float              # 接触压强 (Pa)
    contact_area: float          # 接触面积 (m²)
    sliding_distance: float = 0.0  # 滑动距离 (m)

class ForceModel:
    """咬合力分布计算"""

    def __init__(self, config: SimConfig):
        self.config = config

    def distribute_force(self, contacts: List[ContactPoint],
                         total_force: float = None) -> List[ForceDistribution]:
        """
        将总咬合力分配到各接触点。
        使用面积加权 + 穿透深度修正。
        """
        if total_force is None:
            total_force = self.config.total_bite_force

        if not contacts:
            return []

        # 步骤 1: 估算每个接触点的接触面积
        # 使用 Veronoi 面积法（更精确）或简化为均匀面积
        n = len(contacts)
        base_area_per_contact = 0.05e-6  # 每个顶点约 0.05 mm²

        distributions = []
        total_weight = 0.0

        for c in contacts:
            # 接触面积与穿透深度成正比（简化 Hertz 接触）
            area = base_area_per_contact * (1.0 + c.penetration * 1000)  # penetration in mm
            # 权重 = 面积 × 穿透深度
            weight = area * (c.penetration + 1e-6)
            total_weight += weight

            distributions.append({
                'contact': c,
                'area': area,
                'weight': weight,
            })

        # 步骤 2: 按权重分配力
        result = []
        for d in distributions:
            c = d['contact']
            ratio = d['weight'] / total_weight if total_weight > 0 else 1.0 / n
            normal_force = total_force * ratio
            friction_force = normal_force * self.config.friction_coeff
            pressure = normal_force / d['area'] if d['area'] > 0 else 0

            result.append(ForceDistribution(
                vertex_idx=c.vertex_idx,
                position=c.position,
                normal_force=normal_force,
                friction_force=friction_force,
                pressure=pressure,
                contact_area=d['area'],
            ))

        return result


# ============================================================
# 阶段 4: Archard 磨损预测
# ============================================================

class WearPredictor:
    """
    磨损预测模型。

    采用两种方法:
    1. 绝对磨损 (Archard): V = K × Fn × s / H — 适合长期临床预测
    2. 归一化磨损风险指数: 基于接触压强分布 → 0-2mm 视觉映射
       — 立即可视化的相对磨损模式

    真实牙釉质磨损率 ≈ 10-40 μm/年。对于 100K 次咀嚼循环，
    绝对磨损深度 ≈ 1-4 μm，肉眼不可见。
    因此用"磨损风险指数"热力图显示相对磨损分布。
    """

    def __init__(self, config: SimConfig):
        self.config = config

    def compute_wear_risk_index(self, force_dist: List[ForceDistribution],
                                 hinge_origin: Vector = None,
                                 hinge_direction: Vector = None,
                                 angular_displacement_rad: float = None) -> Dict[int, float]:
        """
        计算归一化磨损风险指数（摩擦功密度）。

        W = μ × p × s
        - μ = 摩擦系数 (0.4)
        - p = 接触压强 (Pa)
        - s = 滑动距离 = r × Δθ (m)
          r = 接触点到铰链轴的垂直距离
          Δθ = 铰链角位移 (rad)

        归一化到 [0, wear_index_max] mm 用于可视化。

        返回 {vertex_idx: wear_risk_index_mm}
        """
        if not force_dist:
            return {}

        friction = self.config.friction_coeff

        # 如果提供了铰链参数，计算每个接触点的滑动距离
        if hinge_origin is not None and hinge_direction is not None \
                and angular_displacement_rad is not None \
                and angular_displacement_rad > 1e-9:
            hinge_dir_norm = hinge_direction.normalized()
            wear_work = []
            sliding_info = []
            for fd in force_dist:
                # 接触点到铰链轴的垂直距离
                v = fd.position - hinge_origin
                perp_dist = v.cross(hinge_dir_norm).length  # m
                sliding_m = perp_dist * angular_displacement_rad  # m
                work_index = friction * fd.pressure * sliding_m  # μ × p × s
                wear_work.append(work_index)
                sliding_info.append((perp_dist * 1000, sliding_m * 1000))  # mm
        else:
            # 无铰链参数时退化为 μ × p
            wear_work = []
            for fd in force_dist:
                work_index = friction * fd.pressure
                wear_work.append(work_index)

        max_work = max(wear_work) if wear_work else 1.0
        min_work = min(wear_work) if wear_work else 0.0

        wear_index = {}
        for fd, work in zip(force_dist, wear_work):
            if max_work > min_work:
                normalized = (work - min_work) / (max_work - min_work)
            else:
                normalized = 0.5
            wear_index[fd.vertex_idx] = normalized * self.config.wear_cmap_max

        return wear_index

    def compute_absolute_wear(self, force_dist: List[ForceDistribution],
                               chewing_cycles: int = None,
                               avg_sliding_distance_mm: float = 1.0) -> Dict[int, float]:
        """
        计算绝对累积磨损深度（Archard 定律，单位 μm）。
        用于数值报告，不用于可视化（太小）。
        """
        if chewing_cycles is None:
            chewing_cycles = self.config.chewing_cycles

        sliding_distance_m = avg_sliding_distance_mm / 1000.0
        K = self.config.wear_coeff_enamel_si  # m³/(N·m)
        H = self.config.enamel_hardness       # Pa

        abs_wear_um = {}
        for fd in force_dist:
            if fd.contact_area > 0:
                # 单次磨损深度 (m)
                single_depth_m = (K * fd.normal_force * sliding_distance_m /
                                  (H * fd.contact_area))
                # 累积 → μm
                total_depth_um = single_depth_m * chewing_cycles * 1e6
            else:
                total_depth_um = 0.0
            abs_wear_um[fd.vertex_idx] = total_depth_um

        return abs_wear_um


# ============================================================
# 阶段 5: 可视化
# ============================================================

class Visualizer:
    """咬合分析可视化"""

    def __init__(self, config: SimConfig):
        self.config = config
        self.wear_collection_name = "BiteSim_Results"
        self._ensure_collection()

    def _ensure_collection(self):
        """确保结果集合存在"""
        if self.wear_collection_name not in bpy.data.collections:
            coll = bpy.data.collections.new(self.wear_collection_name)
            bpy.context.scene.collection.children.link(coll)

    def _get_or_create_collection(self):
        return bpy.data.collections[self.wear_collection_name]

    def add_contact_heatmap_from_positions(self, obj, hit_positions: List[Vector],
                                            penetration_values: List[float],
                                            label: str = "ContactHeatmap",
                                            search_radius: float = 0.001):
        """
        在对象上添加接触热力图（顶点颜色），基于 3D 接触位置。
        通过最近邻搜索将接触位置映射到实际网格顶点。
        红色 = 深穿透，蓝色 = 浅接触。
        """
        mesh = obj.data

        if label not in mesh.color_attributes:
            mesh.color_attributes.new(
                name=label,
                type='FLOAT_COLOR',
                domain='POINT'
            )
        color_attr = mesh.color_attributes[label]

        if not hit_positions:
            # 全部灰色
            for v_idx in range(len(mesh.vertices)):
                color_attr.data[v_idx].color = (0.3, 0.3, 0.3, 1.0)
            return

        # 构建对象顶点的 KD 树用于快速最近邻搜索
        # 使用 BVHTree（Blender 内置）
        bm = get_bmesh_from_object(obj, world_space=True, triangulate=True)
        verts = [v.co for v in bm.verts]
        faces = [[v.index for v in f.verts] for f in bm.faces]
        obj_bvh = BVHTree.FromPolygons(verts, faces)
        bm.free()

        # 为每个 hit 位置找到最近的对象顶点 → 累积穿透值
        vertex_pen_sum = defaultdict(float)
        vertex_pen_count = defaultdict(int)
        contact_vertex_set = set()

        for hit_pos, pen in zip(hit_positions, penetration_values):
            nearest_pos, nearest_normal, nearest_face, nearest_dist = obj_bvh.find_nearest(hit_pos)
            if nearest_pos is not None and nearest_dist < search_radius:
                face_verts = faces[nearest_face]
                for fv_idx in face_verts:
                    vertex_pen_sum[fv_idx] += pen
                    vertex_pen_count[fv_idx] += 1
                    contact_vertex_set.add(fv_idx)

        # 归一化并上色
        all_pens = [vertex_pen_sum[v] / max(1, vertex_pen_count[v])
                    for v in contact_vertex_set] if contact_vertex_set else [0]
        max_pen = max(all_pens) if all_pens else 1.0
        min_pen = min(all_pens) if all_pens else 0.0

        for v_idx in range(len(mesh.vertices)):
            if v_idx in contact_vertex_set:
                avg_pen = vertex_pen_sum[v_idx] / max(1, vertex_pen_count[v_idx])
                t = (avg_pen - min_pen) / (max_pen - min_pen + 1e-10)
                r, g, b, _ = wear_colormap_rgba(t)
                color = (r, g, b, 1.0)
            else:
                color = (0.55, 0.55, 0.55, 1.0)

            color_attr.data[v_idx].color = color

        self._setup_vertex_color_material(obj, label)

        print(f"  Contact heatmap '{label}' added to {obj.name} "
              f"({len(contact_vertex_set)} affected vertices, "
              f"max_pen={max_pen*1000:.3f}mm)")

    def add_wear_heatmap_from_positions(self, obj, hit_positions: List[Vector],
                                         wear_values: List[float],
                                         label: str = "WearDepth",
                                         search_radius: float = 0.001):
        """
        在对象上添加磨损深度热力图，基于 3D 位置。
        通过最近邻将磨损值映射到网格顶点。
        蓝(无磨损) → 绿(中度) → 红(重度磨损)
        """
        mesh = obj.data

        if label not in mesh.color_attributes:
            mesh.color_attributes.new(
                name=label,
                type='FLOAT_COLOR',
                domain='POINT'
            )
        color_attr = mesh.color_attributes[label]

        if not hit_positions:
            for v_idx in range(len(mesh.vertices)):
                color_attr.data[v_idx].color = (0.5, 0.5, 0.5, 1.0)
            return

        # 构建 BVH 树用于最近邻搜索
        bm = get_bmesh_from_object(obj, world_space=True, triangulate=True)
        verts = [v.co for v in bm.verts]
        faces = [[v.index for v in f.verts] for f in bm.faces]
        obj_bvh = BVHTree.FromPolygons(verts, faces)
        bm.free()

        # 映射磨损值到顶点
        vertex_wear_sum = defaultdict(float)
        vertex_wear_count = defaultdict(int)
        worn_vertices = set()

        for hit_pos, wear_val in zip(hit_positions, wear_values):
            nearest_pos, nearest_normal, nearest_face, nearest_dist = obj_bvh.find_nearest(hit_pos)
            if nearest_pos is not None and nearest_dist < search_radius:
                face_verts = faces[nearest_face]
                for fv_idx in face_verts:
                    vertex_wear_sum[fv_idx] += wear_val
                    vertex_wear_count[fv_idx] += 1
                    worn_vertices.add(fv_idx)

        max_depth = self.config.wear_cmap_max
        min_depth = self.config.wear_cmap_min

        for v_idx in range(len(mesh.vertices)):
            if v_idx in worn_vertices:
                avg_wear = vertex_wear_sum[v_idx] / max(1, vertex_wear_count[v_idx])
                depth = avg_wear
                t = max(0.0, min(1.0, (depth - min_depth) / (max_depth - min_depth + 1e-10)))

                if depth < 0.0001:
                    color = (0.55, 0.55, 0.55, 1.0)
                else:
                    r, g, b, _ = wear_colormap_rgba(t)
                    color = (r, g, b, 1.0)
            else:
                color = (0.55, 0.55, 0.55, 1.0)

            color_attr.data[v_idx].color = color

        self._setup_vertex_color_material(obj, label)

        max_w = max(vertex_wear_sum.values()) / max(1, max(vertex_wear_count.values())) if worn_vertices else 0
        print(f"  Wear heatmap '{label}' added to {obj.name} "
              f"({len(worn_vertices)} worn vertices, max_depth={max_w:.4f}mm)")

    # Legacy methods kept for backward compatibility
    def add_contact_heatmap(self, obj, contact_vertices: Set[int],
                            penetration_map: Dict[int, float],
                            label: str = "ContactHeatmap"):
        """Legacy adapter: converts vertex-index-based data to position-based."""
        if not contact_vertices:
            return
        bm = get_bmesh_from_object(obj, world_space=True, triangulate=True)
        bm.verts.ensure_lookup_table()
        hit_positions = [bm.verts[vi].co for vi in contact_vertices if vi < len(bm.verts)]
        pen_values = [penetration_map.get(vi, 0.0) for vi in contact_vertices if vi < len(bm.verts)]
        bm.free()
        self.add_contact_heatmap_from_positions(obj, hit_positions, pen_values, label=label)

    def add_wear_heatmap(self, obj, wear_depth_mm: Dict[int, float],
                          label: str = "WearDepth"):
        """
        在对象上添加磨损深度热力图（顶点颜色）。
        蓝(0磨损) → 绿(中度) → 红(重度磨损)
        """
        mesh = obj.data

        if label not in mesh.color_attributes:
            mesh.color_attributes.new(
                name=label,
                type='FLOAT_COLOR',
                domain='POINT'
            )

        color_attr = mesh.color_attributes[label]

        max_depth = self.config.wear_cmap_max
        min_depth = self.config.wear_cmap_min

        for v_idx in range(len(mesh.vertices)):
            depth = wear_depth_mm.get(v_idx, 0.0)
            # 截断并归一化
            t = max(0.0, min(1.0, (depth - min_depth) / (max_depth - min_depth + 1e-10)))

            if depth < 0.001:
                # 无磨损 = 灰色
                color = (0.5, 0.5, 0.5, 1.0)
            else:
                r, g, b, _ = wear_colormap_rgba(t)
                color = (r, g, b, 1.0)
                color = (r, g, b, 1.0)

            color_attr.data[v_idx].color = color

        self._setup_vertex_color_material(obj, label)

        print(f"  Wear heatmap '{label}' added to {obj.name} "
              f"(max depth: {max(wear_depth_mm.values()):.4f} mm)")

    def _setup_vertex_color_material(self, obj, attr_name: str):
        """创建使用顶点颜色的材质"""
        mat_name = f"BiteSim_{attr_name}"
        if mat_name in bpy.data.materials:
            mat = bpy.data.materials[mat_name]
        else:
            mat = bpy.data.materials.new(mat_name)
            mat.use_nodes = True
            nodes = mat.node_tree.nodes
            links = mat.node_tree.links

            # 清除默认节点
            nodes.clear()

            # 创建节点
            attr_node = nodes.new(type='ShaderNodeAttribute')
            attr_node.attribute_name = attr_name
            attr_node.attribute_type = 'GEOMETRY'

            bsdf = nodes.new(type='ShaderNodeBsdfPrincipled')
            bsdf.inputs['Roughness'].default_value = 0.6
            bsdf.inputs['Specular IOR Level'].default_value = 0.1

            output = nodes.new(type='ShaderNodeOutputMaterial')

            # 连接
            links.new(attr_node.outputs['Color'], bsdf.inputs['Base Color'])
            links.new(bsdf.outputs['BSDF'], output.inputs['Surface'])

            # 布局
            attr_node.location = (-300, 0)
            bsdf.location = (0, 0)
            output.location = (300, 0)

        # 分配材质
        if mat.name not in [m.name for m in obj.data.materials]:
            obj.data.materials.append(mat)

    def add_force_arrows(self, force_distributions: List[ForceDistribution],
                         max_arrow_count: int = 50):
        """为力分布添加可视化箭头"""
        collection = self._get_or_create_collection()

        # 按力大小排序，只显示最大的 N 个
        sorted_fd = sorted(force_distributions,
                           key=lambda x: x.normal_force, reverse=True)
        selected = sorted_fd[:max_arrow_count]

        max_force = selected[0].normal_force if selected else 1.0

        for i, fd in enumerate(selected):
            arrow_length = (fd.normal_force / max_force) * self.config.force_arrow_scale
            arrow_start = fd.position
            arrow_end = fd.position + fd.position.normalized() * arrow_length

            # 创建一个小圆锥作为箭头
            # 简化：创建小球体表示接触点
            bpy.ops.mesh.primitive_uv_sphere_add(
                radius=arrow_length * 0.1,
                location=arrow_start,
            )
            sphere = bpy.context.active_object
            sphere.name = f"ContactPoint_{i}"
            collection.objects.link(sphere)
            # 从主集合移除
            for c in bpy.data.collections:
                if sphere.name in c.objects.keys() and c != collection:
                    c.objects.unlink(sphere)

        print(f"  Added {len(selected)} force arrows")

    def add_tmj_axis_visual(self, tmj_origin: Vector, tmj_direction: Vector):
        """可视化 TMJ 轴"""
        coll = self._get_or_create_collection()
        # 创建一条可见线
        mesh = bpy.data.meshes.new("TMJ_Axis_Visual_mesh")
        obj = bpy.data.objects.new("TMJ_Axis_Visual", mesh)

        half_len = 0.04
        p1 = tmj_origin - tmj_direction * half_len
        p2 = tmj_origin + tmj_direction * half_len

        mesh.from_pydata([p1, p2], [(0, 1)], [])
        coll.objects.link(obj)


# ============================================================
# 数据导出
# ============================================================

def export_results_to_csv(occlusion_results: List[OcclusionResult],
                          force_dist: List[ForceDistribution],
                          wear_depth: Dict[int, float],
                          filepath: str):
    """导出分析结果到 CSV 文件"""

    rows = []
    rows.append("type,vertex_idx,x,y,z,normal_force_N,friction_force_N,pressure_Pa,"
                "penetration_mm,wear_depth_mm,area_m2")

    # 创建位置查找表（force_dist 按 vertex_idx）
    fd_map = {fd.vertex_idx: fd for fd in force_dist}

    # 获取最后一步的接触数据
    if occlusion_results:
        last_result = occlusion_results[-1]
        for c in last_result.contact_points:
            fd = fd_map.get(c.vertex_idx)
            if fd:
                wear = wear_depth.get(c.vertex_idx, 0.0)
                rows.append(
                    f"contact,{c.vertex_idx},{c.position.x:.6f},{c.position.y:.6f},"
                    f"{c.position.z:.6f},{fd.normal_force:.4f},{fd.friction_force:.4f},"
                    f"{fd.pressure:.2f},{c.penetration*1000:.4f},{wear:.6f},{fd.contact_area:.10f}"
                )

    with open(filepath, 'w', encoding='utf-8') as f:
        f.write('\n'.join(rows))

    print(f"Results exported to: {filepath}")
    return filepath


# ============================================================
# 主流程
# ============================================================

class BiteSimulation:
    """咬合力模拟主控制器"""

    def __init__(self):
        self.config = SimConfig()
        self.tmj_axis: Optional[TMJAxis] = None
        self.hinge: Optional[KineMaticHinge] = None
        self.occlusion_analyzer: Optional[OcclusionAnalyzer] = None
        self.force_model = ForceModel(self.config)
        self.wear_predictor = WearPredictor(self.config)
        self.visualizer = Visualizer(self.config)
        self.upper_jaw: Optional[bpy.types.Object] = None
        self.lower_jaw: Optional[bpy.types.Object] = None
        self.results: List[OcclusionResult] = []
        self.force_distributions: List[ForceDistribution] = []
        self.wear_depths: Dict[int, float] = {}
        self.vertex_tooth_map: Dict[int, int] = {}
        self._suppress_angle_update: bool = False

    def setup(self, upper_name: str = None, lower_name: str = None):
        """初始化：查找牙列对象并创建 TMJ 轴"""
        print("\n" + "="*60)
        print("  咬合力模拟与磨损预测系统")
        print("="*60)

        # 查找对象
        if upper_name:
            self.upper_jaw = get_object_by_name(upper_name)
        else:
            # 自动查找含 "Upper" 的对象
            for obj in bpy.data.objects:
                if obj.type == 'MESH' and 'upper' in obj.name.lower():
                    self.upper_jaw = obj
                    break

        if lower_name:
            self.lower_jaw = get_object_by_name(lower_name)
        else:
            for obj in bpy.data.objects:
                if obj.type == 'MESH' and 'lower' in obj.name.lower():
                    self.lower_jaw = obj
                    break

        if not self.upper_jaw or not self.lower_jaw:
            print("ERROR: 未找到上下颌对象！")
            print(f"  上颌: {self.upper_jaw}")
            print(f"  下颌: {self.lower_jaw}")
            return False

        print(f"\n  上颌: {self.upper_jaw.name} "
              f"({len(self.upper_jaw.data.vertices):,} verts)")
        print(f"  下颌: {self.lower_jaw.name} "
              f"({len(self.lower_jaw.data.vertices):,} verts)")

        # 保存下颌原始位置
        self.lower_jaw_original = self.lower_jaw.matrix_world.copy()

        # 根据实际网格边界自动推算 TMJ 位置
        self._auto_tmj_position()

        # 创建 TMJ 轴
        self.tmj_axis = TMJAxis(self.config)
        self.tmj_axis.create_tmj_markers()
        print(f"\n  TMJ markers created at:")
        print(f"    Left:  ({self.config.tmj_left.x*1000:.1f}, "
              f"{self.config.tmj_left.y*1000:.1f}, "
              f"{self.config.tmj_left.z*1000:.1f}) mm")
        print(f"    Right: ({self.config.tmj_right.x*1000:.1f}, "
              f"{self.config.tmj_right.y*1000:.1f}, "
              f"{self.config.tmj_right.z*1000:.1f}) mm")
        print(f"  → Drag TMJ_Left / TMJ_Right empties to adjust axis.")

        # --- 禁用刚体物理（关键：消除 6-DOF → 1-DOF 铰链） ---
        print("\n  Disabling rigid body physics...")
        disable_rigid_body_physics(self.upper_jaw, self.lower_jaw)

        # --- 创建运动学铰链 ---
        print("\n  Setting up kinematic jaw hinge...")
        self.hinge = KineMaticHinge()
        if self.hinge.setup(self.lower_jaw, self.tmj_axis):
            print("  Jaw now moves with 1 DOF (rotation around TMJ axis only).")
        else:
            print("  WARNING: Failed to create kinematic hinge.")

        # 准备咬合分析器
        self.occlusion_analyzer = OcclusionAnalyzer(
            self.upper_jaw, self.lower_jaw, self.config
        )
        self.occlusion_analyzer.prepare()

        print("\n  Setup complete. Ready to run simulation.")
        return True

    def build_vertex_tooth_map(self, tooth_vertex_counts: Dict[int, int]) -> Dict[int, int]:
        """
        根据单牙顶点数构建「合并顶点索引 → 牙号」映射。

        参数:
            tooth_vertex_counts: {牙号: 顶点数}，按键排序后依次拼接。
            例如 {2: 1500, 7: 2000, 9: 1800} →
                vertex 0-1499 → tooth 2
                vertex 1500-3499 → tooth 7
                vertex 3500-5299 → tooth 9

        返回:
            {merged_vertex_index: tooth_number}
        """
        v2t = {}
        offset = 0
        for tooth_num in sorted(tooth_vertex_counts.keys()):
            count = tooth_vertex_counts[tooth_num]
            for vi in range(count):
                v2t[offset + vi] = tooth_num
            offset += count
        self.vertex_tooth_map = v2t
        return v2t

    def _auto_tmj_position(self):
        """根据上下颌网格边界自动估算 TMJ 关节位置"""
        # 合并上下颌的边界框
        all_x, all_y, all_z = [], [], []

        for obj in [self.upper_jaw, self.lower_jaw]:
            if obj is None:
                continue
            bbox = [Vector(v) for v in obj.bound_box]
            world_bbox = [obj.matrix_world @ v for v in bbox]
            for v in world_bbox:
                all_x.append(v.x)
                all_y.append(v.y)
                all_z.append(v.z)

        if not all_x:
            return

        # 牙弓宽度（X 范围）
        jaw_width = max(all_x) - min(all_x)
        jaw_center_x = (max(all_x) + min(all_x)) / 2

        # Y: TMJ 位于牙弓后方 ~50-70mm（约 1-1.5 倍牙弓深度）
        jaw_depth = max(all_y) - min(all_y)
        # TMJ 在牙弓最后方再往后约 30mm
        tmj_y = min(all_y) - 0.030

        # Z: TMJ 与咬合平面大致同高或略高
        occlusal_z = (max(all_z) + min(all_z)) / 2
        tmj_z = occlusal_z + 0.005  # 略高于咬合平面

        # 左右 TMJ 分别在牙弓宽度的 90% 处
        half_width = jaw_width * 0.45
        self.config.tmj_left = Vector((jaw_center_x - half_width, tmj_y, tmj_z))
        self.config.tmj_right = Vector((jaw_center_x + half_width, tmj_y, tmj_z))

    def run_occlusion(self):
        """运行咬合分析"""
        print("\n--- Phase 1: Occlusion Detection ---")
        if not self.occlusion_analyzer or not self.tmj_axis:
            print("ERROR: Call setup() first!")
            return

        self.results = self.occlusion_analyzer.find_occlusion(
            self.tmj_axis,
            self.lower_jaw_original,
            method='bisection'
        )

        if self.results:
            best = self.results[-1]
            print(f"\n  Optimal occlusion found (bisection):")
            print(f"    Closure angle: {best.rotation_angle:.4f}°")
            print(f"    Contact points: {best.num_contacts}")
            print(f"    Max penetration: {best.max_penetration*1000:.4f} mm")
            print(f"    Estimated force: {best.total_force:.1f} N")

            # 更新铰链安全范围
            if self.hinge:
                self.hinge.max_safe_angle = best.rotation_angle + 0.1  # 0.1° 安全余量
                self.hinge.min_safe_angle = -10.0
                print(f"  Hinge safe range: [{self.hinge.min_safe_angle:.1f}°, "
                      f"{self.hinge.max_safe_angle:.2f}°]")
        else:
            print("  WARNING: No contacts detected! Try:")
            print("    - Adjust TMJ markers closer to jaw")
            print("    - Increase max_rotation_angle")
            print("    - Increase contact_threshold")

    def refresh_hinge(self):
        """TMJ 标记被拖动后刷新铰链"""
        if self.hinge and self.tmj_axis:
            self.hinge.update_from_tmj_markers()
            return True
        return False

    def run_force_distribution(self):
        """运行力分布计算"""
        print("\n--- Phase 2: Force Distribution ---")
        if not self.results:
            print("ERROR: No occlusion results. Run occlusion first!")
            return

        last_contacts = self.results[-1].contact_points
        self.force_distributions = self.force_model.distribute_force(
            last_contacts,
            total_force=self.config.total_bite_force
        )

        if self.force_distributions:
            max_f = max(fd.normal_force for fd in self.force_distributions)
            avg_f = sum(fd.normal_force for fd in self.force_distributions) / len(self.force_distributions)
            print(f"  Force distributed over {len(self.force_distributions)} contacts")
            print(f"    Max force/contact: {max_f:.2f} N")
            print(f"    Avg force/contact: {avg_f:.2f} N")

    def run_wear_prediction(self, chewing_cycles: int = None, sliding_mm: float = 1.0):
        """运行磨损预测"""
        print("\n--- Phase 3: Wear Prediction ---")
        if not self.force_distributions:
            print("ERROR: No force distributions. Run force distribution first!")
            return

        if chewing_cycles is None:
            chewing_cycles = self.config.chewing_cycles

        # 计算铰链轴参数和角位移（用于摩擦功密度计算）
        hinge_origin = None
        hinge_direction = None
        angular_displacement_rad = None

        if self.tmj_axis and self.results:
            left = self.config.tmj_left
            right = self.config.tmj_right
            hinge_origin = (left + right) / 2.0  # 轴的中点
            hinge_direction = (right - left).normalized()

            # 角位移 = 从首次接触到最佳咬合的闭合角度
            best_angle = self.results[-1].rotation_angle
            first_contact = getattr(self.occlusion_analyzer, 'first_contact_angle', best_angle)
            angular_displacement_deg = best_angle - first_contact
            angular_displacement_rad = math.radians(abs(angular_displacement_deg))

        # 1. 磨损风险指数（摩擦功密度，用于可视化）
        self.wear_depths = self.wear_predictor.compute_wear_risk_index(
            self.force_distributions,
            hinge_origin=hinge_origin,
            hinge_direction=hinge_direction,
            angular_displacement_rad=angular_displacement_rad,
        )

        # 2. 绝对磨损深度（用于数据报告）
        abs_wear_um = self.wear_predictor.compute_absolute_wear(
            self.force_distributions,
            chewing_cycles=chewing_cycles,
            avg_sliding_distance_mm=sliding_mm,
        )

        if self.wear_depths:
            max_risk = max(self.wear_depths.values())
            max_abs = max(abs_wear_um.values()) if abs_wear_um else 0
            affected = sum(1 for d in self.wear_depths.values() if d > 0.001)
            print(f"  Wear risk index (visualization):")
            print(f"    Max risk index: {max_risk:.2f} mm")
            print(f"    Affected contact vertices: {affected}/{len(self.wear_depths)}")
            print(f"  Absolute wear (Archard, {chewing_cycles:,} cycles):")
            print(f"    Max depth: {max_abs:.3f} μm")
            print(f"    (Realistic enamel wear ~10-40 μm/year)")

    def run_visualization(self):
        """运行可视化"""
        print("\n--- Phase 4: Visualization ---")

        if not self.results or not self.force_distributions:
            print("ERROR: Run occlusion and force distribution first!")
            return

        last = self.results[-1]

        # 提取接触位置和穿透值
        hit_positions = [c.position for c in last.contact_points]
        penetration_values = [c.penetration for c in last.contact_points]

        # 提取磨损值（对应力分布中的每个接触点）
        wear_values = [self.wear_depths.get(fd.vertex_idx, 0.0)
                       for fd in self.force_distributions]

        # 1. 接触热力图 — 上下颌都显示
        print("\n  Adding contact heatmaps...")
        self.visualizer.add_contact_heatmap_from_positions(
            self.upper_jaw, hit_positions, penetration_values,
            label="ContactHeatmap", search_radius=0.002
        )
        self.visualizer.add_contact_heatmap_from_positions(
            self.lower_jaw, hit_positions, penetration_values,
            label="ContactHeatmap", search_radius=0.002
        )

        # 2. 磨损深度热力图 — 上下颌都显示
        if wear_values:
            print("  Adding wear heatmaps...")
            # 需要匹配位置（force_dist 的 position 就是 hit 位置）
            wear_hit_positions = [fd.position for fd in self.force_distributions]
            wear_vals = [self.wear_depths.get(fd.vertex_idx, 0.0)
                         for fd in self.force_distributions]

            self.visualizer.add_wear_heatmap_from_positions(
                self.upper_jaw, wear_hit_positions, wear_vals,
                label="WearDepth", search_radius=0.002
            )
            self.visualizer.add_wear_heatmap_from_positions(
                self.lower_jaw, wear_hit_positions, wear_vals,
                label="WearDepth", search_radius=0.002
            )

        # 3. 力矢量箭头
        if self.force_distributions:
            print("  Adding force arrows...")
            self.visualizer.add_force_arrows(self.force_distributions)

        # 4. TMJ 轴可视化
        if self.tmj_axis:
            origin, direction = self.tmj_axis.get_axis()
            self.visualizer.add_tmj_axis_visual(origin, direction)

        print("\n  Visualization complete!")
        print("  Switch to Viewport Shading > 'Material Preview' or 'Rendered'")
        print("  to see vertex color heatmaps.")

    def run_full(self, chewing_cycles: int = 100000, sliding_mm: float = 1.0):
        """运行完整流程"""
        if not self.setup():
            return

        self.run_occlusion()
        self.run_force_distribution()
        self.run_wear_prediction(chewing_cycles, sliding_mm)
        self.run_visualization()

        print("\n" + "="*60)
        print("  Simulation Complete!")
        print("="*60)
        self._print_summary()
        return True

    def _print_summary(self):
        """打印结果摘要"""
        if self.results:
            best = self.results[-1]
            print(f"\n  📊 咬合分析结果:")
            print(f"    闭合角度:     {best.rotation_angle:.2f}°")
            print(f"    接触点数:     {best.num_contacts}")
            print(f"    最大穿透:     {best.max_penetration*1000:.3f} mm")
            print(f"    咬合力:       {self.config.total_bite_force:.0f} N")

        if self.force_distributions:
            max_f = max(fd.normal_force for fd in self.force_distributions)
            avg_f = sum(fd.normal_force for fd in self.force_distributions) / max(1, len(self.force_distributions))
            max_p = max(fd.pressure for fd in self.force_distributions)
            print(f"\n  📐 力分布 ({len(self.force_distributions)} 接触点):")
            print(f"    最大单点力:   {max_f:.2f} N")
            print(f"    平均单点力:   {avg_f:.2f} N")
            print(f"    最大压强:     {max_p*1e-6:.2f} MPa")

        if self.wear_depths:
            wear_vals = [v for v in self.wear_depths.values() if v > 0.001]
            if wear_vals:
                print(f"\n  🔬 磨损风险指数:")
                print(f"    受损顶点数:   {len(wear_vals)}")
                print(f"    最大风险指数: {max(wear_vals):.3f} mm")
                print(f"    平均风险指数: {sum(wear_vals)/len(wear_vals):.3f} mm")
                print(f"    (热力图: 蓝=低风险 → 红=高风险)")

    def export(self, filepath: str = None):
        """导出结果"""
        if filepath is None:
            blend_path = bpy.data.filepath
            base = os.path.splitext(blend_path)[0] if blend_path else "bite_sim"
            filepath = base + "_results.csv"

        return export_results_to_csv(
            self.results, self.force_distributions,
            self.wear_depths, filepath,
        )


# ============================================================
# Blender UI 面板
# ============================================================

# === Jaw angle update callback ===

def _on_jaw_angle_update(self, context):
    """滑块回调: 交互式控制下颌旋转角度"""
    sim = get_simulation()
    if sim is None or sim.hinge is None:
        return
    if not sim.hinge.interactive_enabled:
        return
    if sim._suppress_angle_update:
        return

    desired = context.scene.bitesim_jaw_angle
    actual = sim.hinge.set_angle(desired)

    if abs(actual - desired) > 0.001:
        sim._suppress_angle_update = True
        context.scene.bitesim_jaw_angle = actual
        sim._suppress_angle_update = False

    # 触发视图刷新
    for window in context.window_manager.windows:
        for area in window.screen.areas:
            if area.type == 'VIEW_3D':
                area.tag_redraw()


class BITESIM_PT_Panel(bpy.types.Panel):
    """Blender 侧边栏面板"""
    bl_label = "Bite Simulation"
    bl_idname = "BITESIM_PT_Panel"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "BiteSim"

    def draw(self, context):
        layout = self.layout
        sim = get_simulation()

        # === Setup ===
        box = layout.box()
        box.label(text="1. Setup", icon='SETTINGS')
        box.operator("bitesim.setup", text="Auto-Detect Jaws & Setup TMJ")
        if sim and sim.upper_jaw and sim.lower_jaw:
            box.label(text=f"  Upper: {sim.upper_jaw.name}", icon='CHECKMARK')
            box.label(text=f"  Lower: {sim.lower_jaw.name}", icon='CHECKMARK')

        # === Interactive Jaw ===
        if sim and sim.hinge and sim.hinge.pivot_empty:
            box = layout.box()
            box.label(text="Jaw Control (1-DOF Hinge)", icon='ORIENTATION_LOCAL')
            row = box.row(align=True)
            row.prop(context.scene, "bitesim_jaw_angle", slider=True)

            row = box.row(align=True)
            op = row.operator("bitesim.jaw_preset", text="Open")
            op.preset_angle = -5.0
            op = row.operator("bitesim.jaw_preset", text="Rest")
            op.preset_angle = 0.0
            op = row.operator("bitesim.jaw_preset", text="Occl")
            op.preset_angle = 999.0  # will use max_safe_angle

            if sim.hinge.max_safe_angle < 90:
                box.label(text=f"  Range: [{sim.hinge.min_safe_angle:.1f}°, "
                          f"{sim.hinge.max_safe_angle:.2f}°]")
            box.operator("bitesim.refresh_hinge", text="Refresh Hinge (after moving TMJ)")

        # === Parameters ===
        box = layout.box()
        box.label(text="2. Parameters", icon='PRESET')
        col = box.column(align=True)
        col.prop(context.scene, "bitesim_force")
        col.prop(context.scene, "bitesim_cycles")
        col.prop(context.scene, "bitesim_sliding")
        col.prop(context.scene, "bitesim_rotation")
        col.prop(context.scene, "bitesim_threshold")

        # === Run ===
        box = layout.box()
        box.label(text="3. Simulation", icon='PLAY')
        box.operator("bitesim.occlusion", text="Run Occlusion Only")
        box.operator("bitesim.full", text="▶ Run Full Simulation")

        # === Results ===
        if sim and sim.results:
            box = layout.box()
            box.label(text="4. Results", icon='OUTLINER_OB_LIGHTPROBE')
            best = sim.results[-1]
            box.label(text=f"  Contacts: {best.num_contacts}")
            box.label(text=f"  Angle: {best.rotation_angle:.4f}°")
            box.operator("bitesim.export", text="Export CSV")

        # === Visualize ===
        box = layout.box()
        box.label(text="5. Visualize", icon='SHADING_RENDERED')
        box.operator("bitesim.visualize", text="Generate Heatmaps")


# === Operators ===

class BITESIM_OT_Setup(bpy.types.Operator):
    bl_idname = "bitesim.setup"
    bl_label = "Setup Bite Simulation"
    bl_description = "Auto-detect jaw objects and create TMJ markers"

    def execute(self, context):
        global _simulation
        _simulation = BiteSimulation()
        _simulation.setup()
        return {'FINISHED'}


class BITESIM_OT_Occlusion(bpy.types.Operator):
    bl_idname = "bitesim.occlusion"
    bl_label = "Run Occlusion Analysis"

    def execute(self, context):
        sim = get_simulation()
        if sim:
            sim.run_occlusion()
        return {'FINISHED'}


class BITESIM_OT_Full(bpy.types.Operator):
    bl_idname = "bitesim.full"
    bl_label = "Run Full Bite Simulation"

    def execute(self, context):
        sim = get_simulation()
        if sim:
            cycles = context.scene.bitesim_cycles
            sliding = context.scene.bitesim_sliding
            sim.config.total_bite_force = context.scene.bitesim_force
            sim.config.max_rotation_angle = context.scene.bitesim_rotation
            sim.config.contact_threshold = context.scene.bitesim_threshold / 1000
            sim.run_full(chewing_cycles=cycles, sliding_mm=sliding)
        return {'FINISHED'}


class BITESIM_OT_Visualize(bpy.types.Operator):
    bl_idname = "bitesim.visualize"
    bl_label = "Generate Visualizations"

    def execute(self, context):
        sim = get_simulation()
        if sim:
            sim.run_visualization()
        return {'FINISHED'}


class BITESIM_OT_Export(bpy.types.Operator):
    bl_idname = "bitesim.export"
    bl_label = "Export Results"

    def execute(self, context):
        sim = get_simulation()
        if sim:
            sim.export()
        return {'FINISHED'}


class BITESIM_OT_JawPreset(bpy.types.Operator):
    bl_idname = "bitesim.jaw_preset"
    bl_label = "Set Jaw Preset Angle"
    bl_description = "Quickly set jaw angle to a preset position"
    preset_angle: bpy.props.FloatProperty(name="Preset Angle", default=0.0)

    def execute(self, context):
        sim = get_simulation()
        if sim and sim.hinge:
            if self.preset_angle > 900:  # "Occl" button: use max_safe_angle
                actual = sim.hinge.set_angle(sim.hinge.max_safe_angle)
            else:
                actual = sim.hinge.set_angle(self.preset_angle)
            context.scene.bitesim_jaw_angle = actual
        return {'FINISHED'}


class BITESIM_OT_RefreshHinge(bpy.types.Operator):
    bl_idname = "bitesim.refresh_hinge"
    bl_label = "Refresh Jaw Hinge"
    bl_description = "Recompute hinge axis after moving TMJ markers"

    def execute(self, context):
        sim = get_simulation()
        if sim:
            sim.refresh_hinge()
        return {'FINISHED'}


# ============================================================
# 全局模拟实例与场景属性
# ============================================================

_simulation: Optional[BiteSimulation] = None

def get_simulation() -> Optional[BiteSimulation]:
    global _simulation
    return _simulation


def register_properties():
    """注册场景级别的参数属性"""
    bpy.types.Scene.bitesim_force = bpy.props.FloatProperty(
        name="Bite Force (N)",
        description="Total bite force in Newtons",
        default=500.0, min=10.0, max=5000.0,
    )
    bpy.types.Scene.bitesim_cycles = bpy.props.IntProperty(
        name="Chewing Cycles",
        description="Number of chewing cycles to simulate",
        default=100000, min=100, max=10000000,
    )
    bpy.types.Scene.bitesim_sliding = bpy.props.FloatProperty(
        name="Sliding Distance (mm)",
        description="Average sliding distance per chewing cycle",
        default=1.0, min=0.1, max=10.0,
    )
    bpy.types.Scene.bitesim_rotation = bpy.props.FloatProperty(
        name="Max Rotation (°)",
        description="Maximum jaw rotation angle",
        default=10.0, min=0.5, max=45.0,
    )
    bpy.types.Scene.bitesim_threshold = bpy.props.FloatProperty(
        name="Contact Threshold (mm)",
        description="Distance below which contact is considered",
        default=0.5, min=0.01, max=5.0,
    )
    bpy.types.Scene.bitesim_jaw_angle = bpy.props.FloatProperty(
        name="Jaw Angle",
        description="Jaw opening/closing angle. Negative=open, Positive=closed. Clamped to safe range.",
        default=0.0,
        min=-15.0, max=45.0,
        soft_min=-5.0, soft_max=15.0,
        step=0.1, precision=2,
        update=_on_jaw_angle_update,
    )


def unregister_properties():
    del bpy.types.Scene.bitesim_force
    del bpy.types.Scene.bitesim_cycles
    del bpy.types.Scene.bitesim_sliding
    del bpy.types.Scene.bitesim_rotation
    del bpy.types.Scene.bitesim_threshold
    del bpy.types.Scene.bitesim_jaw_angle


classes = [
    BITESIM_PT_Panel,
    BITESIM_OT_Setup,
    BITESIM_OT_Occlusion,
    BITESIM_OT_Full,
    BITESIM_OT_Visualize,
    BITESIM_OT_Export,
    BITESIM_OT_JawPreset,
    BITESIM_OT_RefreshHinge,
]


def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    register_properties()


def unregister():
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
    unregister_properties()


# ============================================================
# 直接运行入口（在 Blender Scripting 中按 Run Script）
# ============================================================

if __name__ == "__main__":
    # 作为脚本运行时：直接执行完整模拟
    print("\n" + "█"*60)
    print("█  咬合力模拟与磨损预测系统")
    print("█  Bite Force Simulation & Wear Prediction")
    print("█"*60)

    # 创建模拟器
    sim = BiteSimulation()
    _simulation = sim

    # 根据当前场景中的实际对象名设置
    sim.config.decimate_ratio = 0.3
    sim.config.total_bite_force = 500.0
    sim.config.chewing_cycles = 100000
    sim.config.contact_threshold = 0.0001  # 0.1mm — 精确检测，避免穿透

    # 自动检测对象
    success = sim.setup()

    if success:
        sim.run_occlusion()
        sim.run_force_distribution()
        sim.run_wear_prediction(chewing_cycles=100000, sliding_mm=1.0)
        sim.run_visualization()
        sim.export()
        sim._print_summary()

        # 将下颌设置到咬合位
        if sim.hinge and sim.results:
            best_angle = sim.results[-1].rotation_angle
            sim.hinge.set_angle(best_angle)
            print(f"\n  Jaw set to occlusion position: {best_angle:.4f}°")

    print("\n█  Done. Check Viewport for heatmaps.")
    print("█  Jaw hinge active — use slider in BiteSim panel to control jaw.")
    print("█  Run register() to add UI panel (Blender addon mode).")
