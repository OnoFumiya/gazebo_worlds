#!/usr/bin/env python3
import os
from ament_index_python.packages import get_package_share_directory

import rclpy
from rclpy.node import Node

import xml.etree.ElementTree as ET
import collada
import numpy as np
import open3d as o3d
import trimesh
import struct
from dataclasses import dataclass

from scipy.spatial.transform import Rotation

from sensor_msgs.msg import PointCloud2
from sensor_msgs.msg import PointField
from sensor_msgs_py import point_cloud2
from std_msgs.msg import Header

from pathlib import Path
from PIL import Image

ENABLE_FLOOR_POINTCLOUD = True
SAMPLE_RESOLUTION = 0.05


@dataclass
class ColoredCloud:

    points: np.ndarray   # Nx3
    colors: np.ndarray   # Nx3 uint8


def rgb_to_float(r, g, b):

    rgb = (
        int(r) << 16 |
        int(g) << 8  |
        int(b)
    )

    return struct.unpack('f', struct.pack('I', rgb))[0]


def parse_color(visual):

    material = visual.find("material")

    if material is None:
        return np.array([180, 180, 180], dtype=np.uint8)

    diffuse = material.find("diffuse")

    if diffuse is None:
        diffuse = material.find("ambient")

    if diffuse is None:
        return np.array([180, 180, 180], dtype=np.uint8)

    rgba = [float(v) for v in diffuse.text.split()]

    return np.array([
        int(rgba[0] * 255),
        int(rgba[1] * 255),
        int(rgba[2] * 255)
    ], dtype=np.uint8)


def resolve_model_path(file_path):
    prefix = "model://"
    if not file_path.startswith(prefix):
        return None

    rel_path = file_path[len(prefix):]
    gz_resource_path = os.environ.get("GZ_SIM_RESOURCE_PATH", "")

    for base_dir in gz_resource_path.split(os.pathsep):
        if not base_dir:
            continue
        candidate = Path(base_dir) / rel_path
        if candidate.exists():
            if candidate.is_file():
                return str(candidate)
            else:
                for f in candidate.glob("*.sdf"):
                    if f.is_file():
                        return str(f)

    return None


def get_albedo_map(visual):

    material = visual.find("material")

    if material is None:
        return None

    pbr = material.find("pbr")

    if pbr is None:
        return None

    metal = pbr.find("metal")

    if metal is None:
        return None

    albedo = metal.find("albedo_map")

    if albedo is None:
        return None

    value = albedo.text.strip()

    if "model://" in value:
        value = resolve_model_path(value)

    return value


def parse_pose(elem):
    pose = elem.find("pose")

    if pose is None:
        return np.zeros(3), np.zeros(3)

    vals = [float(v) for v in pose.text.split()]

    xyz = np.array(vals[:3])

    if len(vals) >= 6:
        rpy = np.array(vals[3:6])
    else:
        rpy = np.zeros(3)

    return xyz, rpy


def pose_matrix(xyz, rpy):

    T = np.eye(4)

    T[:3, :3] = Rotation.from_euler(
        "xyz",
        rpy
    ).as_matrix()

    T[:3, 3] = xyz

    return T


def transform_points(points, T):

    xyz1 = np.hstack([
        points,
        np.ones((len(points), 1))
    ])

    return (T @ xyz1.T).T[:, :3]


def sample_plane(size, texture_path, resolution):

    sx, sy = size

    xs = np.arange(
        -sx / 2,
        sx / 2,
        resolution
    )

    ys = np.arange(
        -sy / 2,
        sy / 2,
        resolution
    )

    X, Y = np.meshgrid(xs, ys)

    points = np.column_stack([
        X.reshape(-1),
        Y.reshape(-1),
        np.zeros(X.size)
    ])

    # textureなし
    if texture_path is None:
        return points, None

    image = np.array(
        Image.open(texture_path)
             .convert("RGB")
    )

    img_h, img_w = image.shape[:2]

    colors = np.zeros(
        (len(points), 3),
        dtype=np.uint8
    )

    for i, (x, y, _) in enumerate(points):

        u = (x + sx / 2.0) / sx
        v = (y + sy / 2.0) / sy

        px = min(
            img_w - 1,
            max(
                0,
                int(u * (img_w - 1))
            )
        )

        py = min(
            img_h - 1,
            max(
                0,
                int((1.0 - v) * (img_h - 1))
            )
        )

        colors[i] = image[py, px]

    return points, colors


def sample_box(size, resolution):

    sx, sy, sz = size

    xs = np.arange(-sx/2, sx/2, resolution)
    ys = np.arange(-sy/2, sy/2, resolution)
    zs = np.arange(-sz/2, sz/2, resolution)

    pts = []

    for x in xs:
        for y in ys:
            pts.append([x, y, -sz/2])
            pts.append([x, y,  sz/2])

    for x in xs:
        for z in zs:
            pts.append([x, -sy/2, z])
            pts.append([x,  sy/2, z])

    for y in ys:
        for z in zs:
            pts.append([-sx/2, y, z])
            pts.append([ sx/2, y, z])

    return np.array(pts)


def sample_sphere(radius, count=1000):

    phi = np.random.uniform(
        0,
        2*np.pi,
        count
    )

    costheta = np.random.uniform(
        -1,
        1,
        count
    )

    theta = np.arccos(costheta)

    x = radius*np.sin(theta)*np.cos(phi)
    y = radius*np.sin(theta)*np.sin(phi)
    z = radius*np.cos(theta)

    return np.column_stack([x, y, z])


def sample_cylinder(radius, length,
                    resolution=0.05):

    n_theta = int(
        2*np.pi*radius/resolution
    )

    n_z = int(length/resolution)

    points = []

    for i in range(n_theta):

        theta = i*2*np.pi/n_theta

        x = radius*np.cos(theta)
        y = radius*np.sin(theta)

        for j in range(n_z):

            z = (
                j/(n_z-1)-0.5
            )*length

            points.append([x,y,z])

    return np.array(points)


def sample_mesh(mesh_path, scale=[1.0, 1.0, 1.0]):

    size_bytes = Path(mesh_path).stat().st_size

    if (".stl" in mesh_path.lower()):

        mesh = o3d.io.read_triangle_mesh(mesh_path)

        if not mesh.has_triangles():
            return np.empty((0,3)), None

        pcd = mesh.sample_points_uniformly(
            number_of_points = size_bytes // 200
        )

        return np.asarray(pcd.points), None

    elif (".dae" in mesh_path.lower()):

        dae_dir = os.path.dirname(os.path.abspath(mesh_path))
        mesh_dae = collada.Collada(mesh_path)

        # 1. 画像IDとPIL Imageの辞書を作成（スペース入りのIDにも完全対応）
        images = {}
        for img in mesh_dae.images:
            # 相対パスを解決して画像を読み込む
            img_path = os.path.normpath(os.path.join(dae_dir, img.path))
            if os.path.exists(img_path):
                images[img.id] = Image.open(img_path).convert('RGB')
            else:
                print(f'警告: テクスチャ画像が見つかりません -> {img_path}')

        all_triangles = []
        all_uvs = []
        all_tex_ids = []

        # 2. シーン内の全ジオメトリとマテリアルを走査
        for geom in mesh_dae.scene.objects('geometry'):
            for prim in geom.primitives():
                if not isinstance(prim, collada.triangleset.BoundTriangleSet):
                    prim = prim.triangleset()

                # このプリミティブに割り当てられたテクスチャIDを探す
                tex_id = None
                if prim.material and prim.material.effect:
                    diffuse = prim.material.effect.diffuse
                    # diffuseがテクスチャオブジェクトの場合、元画像のIDを取得
                    if hasattr(diffuse, 'sampler') and hasattr(diffuse.sampler, 'surface'):
                        tex_id = diffuse.sampler.surface.image.id

                # 頂点座標 (N, 3, 3)
                tris = prim.vertex[prim.vertex_index]
                all_triangles.append(tris)
                all_tex_ids.extend([tex_id] * len(tris))

                # UV座標 (N, 3, 2)
                if prim.texcoordset and len(prim.texcoord_indexset) > 0:
                    uvs = prim.texcoordset[0][prim.texcoord_indexset[0]]
                else:
                    uvs = np.zeros((len(tris), 3, 2))
                all_uvs.append(uvs)

        triangles = np.vstack(all_triangles)
        uvs = np.vstack(all_uvs)

        # 3. 三角形の面積比に応じてサンプリング
        v0, v1, v2 = triangles[:, 0], triangles[:, 1], triangles[:, 2]
        areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
        probs = areas / np.sum(areas)

        # 面積に比例した確率で三角形のインデックスを抽選
        tri_indices = np.random.choice(len(triangles), size=size_bytes // 200, p=probs)

        # 重心座標 (Barycentric coordinates) をランダム生成して三角形内の点を計算
        r1 = np.sqrt(np.random.rand(size_bytes // 200, 1))
        r2 = np.random.rand(size_bytes // 200, 1)
        w0 = 1 - r1
        w1 = r1 * (1 - r2)
        w2 = r1 * r2

        sampled_tris = triangles[tri_indices]
        points = (
            w0 * sampled_tris[:, 0] + w1 * sampled_tris[:, 1] + w2 * sampled_tris[:, 2]
        )

        # 同じ重心座標を使ってUV座標も補間
        sampled_uvs = uvs[tri_indices]
        interp_uvs = (
            w0 * sampled_uvs[:, 0] + w1 * sampled_uvs[:, 1] + w2 * sampled_uvs[:, 2]
        )

        # 4. UV座標からテクスチャ画像のピクセル色を取得
        colors = np.full((size_bytes // 200, 3), 0.7)  # デフォルトはグレー
        sampled_tex_ids = np.array(all_tex_ids, dtype=object)[tri_indices]

        for tid, pil_img in images.items():
            mask = sampled_tex_ids == tid
            if not np.any(mask):
                continue

            img_arr = np.asarray(pil_img) # / 255.0
            h, w, _ = img_arr.shape

            # UVは0.0〜1.0（wrapU/wrapV=TRUEに対応するため剰余をとる、V軸は上下反転）
            u = interp_uvs[mask, 0] % 1.0
            v = 1.0 - (interp_uvs[mask, 1] % 1.0)

            px = np.clip((u * (w - 1)).astype(int), 0, w - 1)
            py = np.clip((v * (h - 1)).astype(int), 0, h - 1)

            colors[mask] = img_arr[py, px]

        # 5. スケール補正
        all_scale = 0.01
        for i in range(len(points)):
            points[i][0] *= scale[0] * all_scale
            points[i][1] *= scale[1] * all_scale
            points[i][2] *= scale[2] * all_scale

        # 6. PCD保存
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points)
        pcd.colors = o3d.utility.Vector3dVector(colors)

        return np.asarray(pcd.points), np.asarray(pcd.colors)

    return np.empty((0,3)), None # dummy


def process_visual(
        visual,
        parent_T=np.eye(4)
    ):

    geom = visual.find("geometry")

    if geom is None:
        return ColoredCloud(
            np.empty((0,3)),
            np.empty((0,3), dtype=np.uint8)
        )

    color = parse_color(visual)

    xyz, rpy = parse_pose(visual)

    T = parent_T @ pose_matrix(
        xyz,
        rpy
    )

    points = np.empty((0,3))

    plane = geom.find("plane")
    box = geom.find("box")
    sphere = geom.find("sphere")
    cylinder = geom.find("cylinder")
    mesh = geom.find("mesh")

    texture_colors = None

    if plane is not None:
        if ENABLE_FLOOR_POINTCLOUD:
            size = [
                float(v)
                for v in plane.find("size").text.split()
            ]
            if 30 < size[0]:
                size[0] = 20
            if 30 < size[1]:
                size[1] = 20
            if size[0] * size[1] > 200:
                s = size[0] * size[1]
                size[0] *= 200 / s
                size[1] *= 200 / s

            texture = get_albedo_map(visual)

            points, texture_colors = sample_plane(
                size,
                texture,
                SAMPLE_RESOLUTION
            )

    elif box is not None:

        size = [
            float(v)
            for v in box.find("size").text.split()
        ]

        points = sample_box(
            size,
            SAMPLE_RESOLUTION
        )

    elif sphere is not None:

        radius = float(
            sphere.find("radius").text
        )

        points = sample_sphere(radius)

    elif cylinder is not None:

        radius = float(
            cylinder.find("radius").text
        )

        length = float(
            cylinder.find("length").text
        )

        points = sample_cylinder(
            radius,
            length,
            SAMPLE_RESOLUTION
        )

    elif mesh is not None:

        uri = mesh.find("uri").text
        scale = mesh.find("scale")

        if "model://" in uri:
            uri = resolve_model_path(uri)

        if scale is None:
            scale = [1.0, 1.0, 1.0]
        else:
            scale = [
                float(v)
                for v in scale.text.split()
            ]

        points, texture_colors = sample_mesh(uri, scale=scale)

    points = transform_points(
        points,
        T
    )


    if texture_colors is not None:
        colors = texture_colors

    else:
        colors = np.tile(
            color,
            (len(points), 1)
        )

    return ColoredCloud(
        points,
        colors
    )


def visual_to_cloud(sdf_file, 
        offset_x = 0.0, offset_y = 0.0, offset_z = 0.0,
        offset_roll = 0.0, offset_pitch = 0.0, offset_yaw = 0.0
    ):

    root = ET.parse(
        sdf_file
    ).getroot()

    current_points = []
    current_colors = []

    parent_T = pose_matrix(
        np.array([
            offset_x,
            offset_y,
            offset_z
        ]),
        np.array([
            offset_roll,
            offset_pitch,
            offset_yaw
        ])
    )

    for include in root.findall(".//include"):
        uri = include.find("uri").text
        xyz, rpy = parse_pose(include)
        local_T = pose_matrix(xyz, rpy)
        child_T = parent_T @ local_T

        if "model://" in uri:
            uri = resolve_model_path(uri)

        if uri is None:
            continue

        add_points, add_colors = visual_to_cloud(
            uri,
            child_T[:3, 3][0],
            child_T[:3, 3][1],
            child_T[:3, 3][2],
            *Rotation.from_matrix(
                child_T[:3, :3]
            ).as_euler("xyz")
        )

        current_points.extend(add_points)
        current_colors.extend(add_colors)

    for visual in root.findall(".//visual"):

        cloud = process_visual(
            visual, parent_T
        )

        if len(cloud.points) == 0:
            continue

        current_points.append(
            cloud.points
        )

        current_colors.append(
            cloud.colors
        )

    return current_points, current_colors


def sdf_to_cloud(sdf_file, 
        offset_x = 0.0,
        offset_y = 0.0,
        offset_z = 0.0,
        offset_roll = 0.0,
        offset_pitch = 0.0,
        offset_yaw = 0.0
    ):

    all_points = []
    all_colors = []

    all_points, all_colors = visual_to_cloud(sdf_file, offset_x, offset_y, offset_z, offset_roll, offset_pitch, offset_yaw)

    return ColoredCloud(
        np.vstack(all_points),
        np.vstack(all_colors)
    )


def create_pointcloud2(
        cloud,
        frame_id="map"
    ):

    header = Header()

    header.frame_id = frame_id

    points = []

    for p, c in zip(
        cloud.points,
        cloud.colors
    ):

        rgb = rgb_to_float(
            c[0],
            c[1],
            c[2]
        )

        points.append([
            float(p[0]),
            float(p[1]),
            float(p[2]),
            rgb
        ])

    fields = [

        PointField(
            name="x",
            offset=0,
            datatype=PointField.FLOAT32,
            count=1
        ),

        PointField(
            name="y",
            offset=4,
            datatype=PointField.FLOAT32,
            count=1
        ),

        PointField(
            name="z",
            offset=8,
            datatype=PointField.FLOAT32,
            count=1
        ),

        PointField(
            name="rgb",
            offset=12,
            datatype=PointField.FLOAT32,
            count=1
        )
    ]

    return point_cloud2.create_cloud(
        header,
        fields,
        points
    )



def main():
    global ENABLE_FLOOR_POINTCLOUD
    global SAMPLE_RESOLUTION
    rclpy.init()
    node = Node("sdf_to_pcd")

    file_path = os.path.join(get_package_share_directory('gazebo_worlds'), 'worlds', 'rcjo2025_arena.world.xacro')

    node.declare_parameter("topic_name", "pointcloud")
    node.declare_parameter("world_file", file_path)
    node.declare_parameter("base_tf_frame", "map")
    node.declare_parameter("use_floor_pointcloud", True)
    node.declare_parameter("sample_resolution", 0.0)
    node.declare_parameter("offset_x", 0.0)
    node.declare_parameter("offset_y", 0.0)
    node.declare_parameter("offset_z", 0.0)
    node.declare_parameter("offset_roll", 0.0)
    node.declare_parameter("offset_pitch", 0.0)
    node.declare_parameter("offset_yaw", 0.0)

    offset_x = -1 * node.get_parameter("offset_x").get_parameter_value().double_value
    offset_y = -1 * node.get_parameter("offset_y").get_parameter_value().double_value
    offset_z = -1 * node.get_parameter("offset_z").get_parameter_value().double_value
    offset_roll = -1 * node.get_parameter("offset_roll").get_parameter_value().double_value
    offset_pitch = -1 * node.get_parameter("offset_pitch").get_parameter_value().double_value
    offset_yaw = -1 * node.get_parameter("offset_yaw").get_parameter_value().double_value

    ENABLE_FLOOR_POINTCLOUD = node.get_parameter("use_floor_pointcloud").get_parameter_value().bool_value
    SAMPLE_RESOLUTION = node.get_parameter("sample_resolution").get_parameter_value().double_value
    points = sdf_to_cloud(node.get_parameter("world_file").get_parameter_value().string_value, offset_x, offset_y, offset_z, offset_roll, offset_pitch, offset_yaw)
    msg = create_pointcloud2(points, node.get_parameter("base_tf_frame").get_parameter_value().string_value)

    qos_policy = rclpy.qos.QoSProfile(
        reliability=rclpy.qos.ReliabilityPolicy.RELIABLE,
        history=rclpy.qos.HistoryPolicy.KEEP_LAST,
        durability=rclpy.qos.DurabilityPolicy.TRANSIENT_LOCAL,
        depth=1
    )
    pub = node.create_publisher(PointCloud2, node.get_parameter("topic_name").get_parameter_value().string_value, qos_policy)

    pub.publish(msg)

    rclpy.spin_once(node, timeout_sec=0.1)
    rclpy.spin(node)

    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()

