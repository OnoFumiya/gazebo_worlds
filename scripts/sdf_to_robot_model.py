#!/usr/bin/env python3
"""
Convert a Gazebo (SDF) world into a URDF robot_description suitable for RViz's
RobotModel display.

Features:
- Reads models in <world> and recursively expands <include> elements.
- Resolves model:// and other relative model resources through
  GZ_SIM_RESOURCE_PATH.
- Converts visual geometry (box, cylinder, sphere, mesh) and diffuse colors.
- Preserves world placement by creating one fixed URDF link per SDF visual.

Usage:
  python3 sdf_world_to_urdf.py world.sdf -o world.urdf
  python3 sdf_world_to_urdf.py world.sdf -o world.urdf --package-prefix file://

Then publish the generated URDF as robot_description (or load it in a
robot_state_publisher) and add an RViz RobotModel display.

Limitations:
- This is a visual-scene conversion, not a physics conversion. Collision,
  joints, sensors, lights, actors, plugins and Gazebo-only rendering features
  are not exported.
- SDF pose `relative_to` frame graphs are not fully interpreted; poses are
  composed along the model/link/visual nesting hierarchy.
- SDF material script/PBR texture definitions are not converted to URDF
  materials. Inline ambient/diffuse colors are converted when present.
"""

from __future__ import annotations

import rclpy
from geometry_msgs.msg import TransformStamped
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
from std_msgs.msg import String
from tf2_ros.static_transform_broadcaster import StaticTransformBroadcaster

import argparse
import math
import os
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
from ament_index_python.packages import get_package_share_directory


def local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def child(element: ET.Element, name: str) -> Optional[ET.Element]:
    for item in element:
        if local_name(item.tag) == name:
            return item
    return None


def children(element: ET.Element, name: str) -> list[ET.Element]:
    return [item for item in element if local_name(item.tag) == name]


def text_of(element: Optional[ET.Element], default: str = "") -> str:
    if element is None or element.text is None:
        return default
    return element.text.strip()


def parse_floats(value: str, count: int, default: Iterable[float]) -> list[float]:
    try:
        vals = [float(x) for x in value.replace(",", " ").split()]
        if len(vals) >= count:
            return vals[:count]
    except (TypeError, ValueError):
        pass
    return list(default)


def pose_matrix(pose_element: Optional[ET.Element]) -> np.ndarray:
    """Parse the common SDF pose form: x y z roll pitch yaw."""
    if pose_element is None:
        return np.eye(4)

    values = parse_floats(text_of(pose_element), 6, [0, 0, 0, 0, 0, 0])
    x, y, z, roll, pitch, yaw = values

    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)

    # SDF Euler convention: fixed-axis roll, pitch, yaw (Rz * Ry * Rx).
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]], dtype=float)
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]], dtype=float)
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]], dtype=float)

    result = np.eye(4)
    result[:3, :3] = rz @ ry @ rx
    result[:3, 3] = [x, y, z]
    return result


def matrix_xyz_rpy(matrix: np.ndarray) -> tuple[list[float], list[float]]:
    """Convert a rigid transform to URDF xyz/rpy."""
    r = matrix[:3, :3]
    sy = math.sqrt(r[0, 0] * r[0, 0] + r[1, 0] * r[1, 0])
    singular = sy < 1e-9
    if not singular:
        roll = math.atan2(r[2, 1], r[2, 2])
        pitch = math.atan2(-r[2, 0], sy)
        yaw = math.atan2(r[1, 0], r[0, 0])
    else:
        roll = math.atan2(-r[1, 2], r[1, 1])
        pitch = math.atan2(-r[2, 0], sy)
        yaw = 0.0
    return matrix[:3, 3].tolist(), [roll, pitch, yaw]



def rotation_from_z_axis(normal: Iterable[float]) -> np.ndarray:
    """Return a 3x3 rotation that maps local +Z to the supplied normal."""
    n = np.asarray(list(normal), dtype=float)
    norm = float(np.linalg.norm(n))
    if norm < 1e-12:
        return np.eye(3)
    n /= norm
    z = np.array([0.0, 0.0, 1.0])
    dot = float(np.clip(np.dot(z, n), -1.0, 1.0))

    if dot > 1.0 - 1e-12:
        return np.eye(3)
    if dot < -1.0 + 1e-12:
        # A 180-degree rotation around X maps +Z to -Z.
        return np.array([
            [1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, -1.0],
        ])

    axis = np.cross(z, n)
    axis /= np.linalg.norm(axis)
    angle = math.acos(dot)
    x, y, zc = axis
    c, s = math.cos(angle), math.sin(angle)
    one_c = 1.0 - c
    return np.array([
        [c + x*x*one_c, x*y*one_c - zc*s, x*zc*one_c + y*s],
        [y*x*one_c + zc*s, c + y*y*one_c, y*zc*one_c - x*s],
        [zc*x*one_c - y*s, zc*y*one_c + x*s, c + zc*zc*one_c],
    ])

def fmt(values: Iterable[float]) -> str:
    return " ".join(f"{float(v):.9g}" for v in values)


def resource_roots() -> list[Path]:
    raw = os.environ.get("GZ_SIM_RESOURCE_PATH", "")
    roots = []
    for entry in raw.split(os.pathsep):
        if entry:
            path = Path(entry).expanduser()
            if path.is_dir():
                roots.append(path.resolve())
    return roots


def resolve_uri(uri: str, containing_dir: Optional[Path] = None) -> Optional[Path]:
    """Resolve model://, file://, and ordinary relative/absolute paths."""
    uri = uri.strip()
    if not uri:
        return None

    candidates: list[Path] = []
    if uri.startswith("model://"):
        rel = uri[len("model://"):].lstrip("/")
        for root in resource_roots():
            candidates.append(root / rel)
    elif uri.startswith("file://"):
        candidates.append(Path(uri[len("file://"):]))
    elif uri.startswith("file:"):
        candidates.append(Path(uri[len("file:"):]))
    else:
        p = Path(uri).expanduser()
        if p.is_absolute():
            candidates.append(p)
        else:
            if containing_dir is not None:
                candidates.append(containing_dir / p)
            for root in resource_roots():
                candidates.append(root / p)

    for candidate in candidates:
        try:
            candidate = candidate.resolve()
            if candidate.exists():
                return candidate
        except OSError:
            continue
    return None


def sdf_file_in_model(path: Path) -> Optional[Path]:
    if path.is_file():
        return path if path.suffix.lower() in (".sdf", ".world") else None

    config = path / "model.config"
    if config.is_file():
        try:
            root = ET.parse(config).getroot()
            for sdf_tag in children(root, "sdf"):
                version_file = text_of(sdf_tag)
                if version_file and (path / version_file).is_file():
                    return path / version_file
        except ET.ParseError:
            pass

    for name in ("model.sdf", "model-1_10.sdf", "model-1_9.sdf"):
        candidate = path / name
        if candidate.is_file():
            return candidate
    matches = sorted(path.glob("*.sdf"))
    return matches[0] if matches else None


def model_root_from_sdf(root: ET.Element) -> Optional[ET.Element]:
    tag = local_name(root.tag)
    if tag == "model":
        return root
    if tag == "sdf":
        return child(root, "model")
    if tag == "world":
        return None
    return child(root, "model")


def matrix_to_quaternion(matrix: np.ndarray) -> tuple[list[float], list[float]]:
    """Return translation and quaternion (x,y,z,w) from a 4x4 matrix."""
    r = matrix[:3, :3]
    trace = float(np.trace(r))
    if trace > 0.0:
        s4 = math.sqrt(trace + 1.0) * 2.0
        qw = 0.25 * s4
        qx = (r[2, 1] - r[1, 2]) / s4
        qy = (r[0, 2] - r[2, 0]) / s4
        qz = (r[1, 0] - r[0, 1]) / s4
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s4 = math.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2.0
        qw = (r[2, 1] - r[1, 2]) / s4
        qx = 0.25 * s4
        qy = (r[0, 1] + r[1, 0]) / s4
        qz = (r[0, 2] + r[2, 0]) / s4
    elif r[1, 1] > r[2, 2]:
        s4 = math.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2.0
        qw = (r[0, 2] - r[2, 0]) / s4
        qx = (r[0, 1] + r[1, 0]) / s4
        qy = 0.25 * s4
        qz = (r[1, 2] + r[2, 1]) / s4
    else:
        s4 = math.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2.0
        qw = (r[1, 0] - r[0, 1]) / s4
        qx = (r[0, 2] + r[2, 0]) / s4
        qy = (r[1, 2] + r[2, 1]) / s4
        qz = 0.25 * s4
    return matrix[:3, 3].tolist(), [qx, qy, qz, qw]


class Converter:
    def __init__(self, world_path: Path, plane_thickness: float = 0.0001):
        self.world_path = world_path.resolve()
        self.plane_thickness = max(float(plane_thickness), 1e-9)
        self.robot = ET.Element("robot", {"name": "gazebo_world"})
        self.base_name = "world"
        self.link_count = 0
        self.joint_count = 0
        self.visited_model_files: set[Path] = set()
        self.warnings: list[str] = []
        # (URDF child-link name, transform from the world root to that link)
        self.visual_transforms: list[tuple[str, np.ndarray]] = []
        ET.SubElement(self.robot, "link", {"name": self.base_name})

    def warn(self, message: str) -> None:
        self.warnings.append(message)
        print(f"[WARN] {message}", file=sys.stderr)

    def unique(self, prefix: str) -> str:
        self.link_count += 1
        safe = re.sub(r"[^A-Za-z0-9_]", "_", prefix).strip("_") or "visual"
        return f"{safe}_{self.link_count}"

    def add_fixed_visual(self, visual: ET.Element, world_T_visual: np.ndarray,
                         prefix: str, source_dir: Path) -> None:
        geometry = child(visual, "geometry")
        if geometry is None:
            return

        shape = next(iter(geometry), None)
        if shape is not None and local_name(shape.tag) == "plane":
            normal = parse_floats(
                text_of(child(shape, "normal")), 3, [0.0, 0.0, 1.0]
            )
            plane_rotation = np.eye(4)
            plane_rotation[:3, :3] = rotation_from_z_axis(normal)
            world_T_visual = world_T_visual @ plane_rotation

        visual_geometry = self.convert_geometry(geometry, source_dir)
        if visual_geometry is None:
            return

        link_name = self.unique(prefix)
        link = ET.SubElement(self.robot, "link", {"name": link_name})
        visual_node = ET.SubElement(link, "visual")
        ET.SubElement(visual_node, "origin", {"xyz": "0 0 0", "rpy": "0 0 0"})
        visual_node.append(visual_geometry)

        material = self.convert_material(child(visual, "material"), source_dir)
        if material is not None:
            visual_node.append(material)

        self.joint_count += 1
        joint = ET.SubElement(
            self.robot, "joint",
            {"name": f"fixed_{self.joint_count}", "type": "fixed"}
        )
        ET.SubElement(joint, "parent", {"link": self.base_name})
        ET.SubElement(joint, "child", {"link": link_name})
        xyz, rpy = matrix_xyz_rpy(world_T_visual)
        ET.SubElement(joint, "origin", {"xyz": fmt(xyz), "rpy": fmt(rpy)})
        self.visual_transforms.append((link_name, world_T_visual.copy()))

    def convert_geometry(self, geometry: ET.Element,
                         source_dir: Path) -> Optional[ET.Element]:
        shape = next(iter(geometry), None)
        if shape is None:
            return None
        kind = local_name(shape.tag)
        result = ET.Element("geometry")

        if kind == "box":
            size = parse_floats(text_of(child(shape, "size")), 3, [1, 1, 1])
            ET.SubElement(result, "box", {"size": fmt(size)})
        elif kind == "plane":
            # URDF has no zero-thickness plane primitive. Approximate it with
            # a very thin box centered on the original SDF plane.
            size = parse_floats(text_of(child(shape, "size")), 2, [1, 1])
            size_x = max(abs(size[0]), 1e-9)
            size_y = max(abs(size[1]), 1e-9)
            ET.SubElement(result, "box", {
                "size": fmt([size_x, size_y, self.plane_thickness])
            })
        elif kind == "sphere":
            radius = float(text_of(child(shape, "radius"), "0.5"))
            ET.SubElement(result, "sphere", {"radius": f"{radius:.9g}"})
        elif kind == "cylinder":
            radius = float(text_of(child(shape, "radius"), "0.5"))
            length = float(text_of(child(shape, "length"), "1"))
            ET.SubElement(result, "cylinder", {
                "radius": f"{radius:.9g}", "length": f"{length:.9g}"
            })
        elif kind == "mesh":
            uri = text_of(child(shape, "uri"))
            resolved = resolve_uri(uri, source_dir)
            if resolved is None or not resolved.is_file():
                self.warn(f"Mesh not found; skipping visual: {uri}")
                return None
            scale = parse_floats(text_of(child(shape, "scale")), 3, [1, 1, 1])
            mesh_uri = resolved.as_uri()
            ET.SubElement(result, "mesh", {
                "filename": mesh_uri, "scale": fmt(scale)
            })
        else:
            self.warn(f"Unsupported geometry '{kind}'; skipping visual")
            return None
        return result

    def convert_material(
        self, material: Optional[ET.Element], source_dir: Path
    ) -> Optional[ET.Element]:
        if material is None:
            return None

        diffuse = child(material, "diffuse")
        ambient = child(material, "ambient")
        color_text = text_of(diffuse) or text_of(ambient)

        # SDF PBR albedo maps can be represented as URDF material textures.
        # Resolve them with the same GZ_SIM_RESOURCE_PATH rules as model:// meshes.
        pbr = child(material, "pbr")
        texture_path: Optional[Path] = None
        if pbr is not None:
            for workflow_name in ("metal", "specular"):
                workflow = child(pbr, workflow_name)
                if workflow is None:
                    continue
                albedo_map = child(workflow, "albedo_map")
                if albedo_map is None:
                    continue
                uri = text_of(albedo_map)
                if uri:
                    texture_path = resolve_uri(uri, source_dir)
                    if texture_path is None or not texture_path.is_file():
                        self.warn(
                            f"Albedo texture not found; falling back to diffuse: {uri}"
                        )
                        texture_path = None
                    break

        mat = ET.Element("material", {"name": f"material_{self.link_count}"})
        if texture_path is not None:
            ET.SubElement(mat, "texture", {"filename": texture_path.as_uri()})
            return mat

        if color_text:
            # SDF commonly supplies RGB (three values); URDF requires RGBA.
            try:
                rgba = [float(v) for v in color_text.replace(",", " ").split()]
            except ValueError:
                rgba = []
            if len(rgba) == 3:
                rgba.append(1.0)
            elif len(rgba) != 4:
                rgba = [0.7, 0.7, 0.7, 1.0]
            ET.SubElement(mat, "color", {"rgba": fmt(rgba)})
            return mat

        # Script/PBR definitions without an available albedo image do not
        # have a portable URDF equivalent; leave the material unspecified.
        for script in children(material, "script"):
            for uri_node in children(script, "uri"):
                uri = text_of(uri_node)
                if uri and resolve_uri(uri, source_dir) is None:
                    self.warn(f"Material resource not found; ignoring material: {uri}")
        return None

    def process_model(self, model: ET.Element, parent_T: np.ndarray,
                      source_dir: Path, inherited_name: Optional[str] = None,
                      include_stack: tuple[Path, ...] = ()) -> None:
        name = inherited_name or model.get("name", "model")
        model_T = parent_T @ pose_matrix(child(model, "pose"))

        # Direct links in this model.
        for link in children(model, "link"):
            link_name = link.get("name", "link")
            link_T = model_T @ pose_matrix(child(link, "pose"))
            for visual in children(link, "visual"):
                visual_name = visual.get("name", "visual")
                visual_T = link_T @ pose_matrix(child(visual, "pose"))
                self.add_fixed_visual(
                    visual, visual_T, f"{name}_{link_name}_{visual_name}", source_dir
                )

        # Nested models.
        for nested in children(model, "model"):
            self.process_model(nested, model_T, source_dir, include_stack=include_stack)

        # SDF <include> elements may occur inside models.
        for include in children(model, "include"):
            self.process_include(include, model_T, source_dir, include_stack)

    def process_include(self, include: ET.Element, parent_T: np.ndarray,
                        source_dir: Path, include_stack: tuple[Path, ...] = ()) -> None:
        uri = text_of(child(include, "uri"))
        resolved = resolve_uri(uri, source_dir)
        if resolved is None:
            self.warn(f"Include not found; ignoring: {uri}")
            return
        sdf_path = sdf_file_in_model(resolved)
        if sdf_path is None:
            self.warn(f"No SDF model file found for include; ignoring: {uri}")
            return
        sdf_path = sdf_path.resolve()
        if sdf_path in include_stack:
            self.warn(f"Recursive include detected; ignoring: {sdf_path}")
            return

        try:
            root = ET.parse(sdf_path).getroot()
        except (ET.ParseError, OSError) as exc:
            self.warn(f"Cannot read included SDF {sdf_path}: {exc}")
            return

        model = model_root_from_sdf(root)
        if model is None:
            self.warn(f"Included SDF has no <model>: {sdf_path}")
            return

        # The <include><pose> overrides/sets the included model's placement.
        # Avoid applying the model file's top-level pose twice.
        model_copy = ET.fromstring(ET.tostring(model, encoding="unicode"))
        model_pose = child(model_copy, "pose")
        if model_pose is not None:
            model_copy.remove(model_pose)
        include_T = parent_T @ pose_matrix(child(include, "pose"))
        override_name = text_of(child(include, "name")) or model.get("name", "included_model")
        self.process_model(
            model_copy, include_T, sdf_path.parent, inherited_name=override_name,
            include_stack=include_stack + (sdf_path,)
        )

    def convert(self) -> ET.Element:
        try:
            root = ET.parse(self.world_path).getroot()
        except (ET.ParseError, OSError) as exc:
            raise RuntimeError(f"Failed to read world SDF: {exc}") from exc

        world = child(root, "world")
        if world is None and local_name(root.tag) == "world":
            world = root
        if world is None:
            raise RuntimeError("Input file does not contain an <sdf><world> element")

        for model in children(world, "model"):
            self.process_model(model, np.eye(4), self.world_path.parent)

        for include in children(world, "include"):
            self.process_include(include, np.eye(4), self.world_path.parent)

        return self.robot



class WorldPublisher:
    """ROS 2 publisher wrapper; defined locally to keep imports optional."""

    def __init__(self, node):
        self.node = node
        self.base_tf_frame = self.node.get_parameter("base_tf_frame").get_parameter_value().string_value
        self.topic_name = self.node.get_parameter("topic_name").get_parameter_value().string_value
        qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.description_pub = self.node.create_publisher(
            String, self.topic_name, qos
        )
        self.static_tf = StaticTransformBroadcaster(self.node)

    def publish(self, urdf_xml, converter):
        description = String()
        description.data = urdf_xml
        self.description_pub.publish(description)

        stamp = self.node.get_clock().now().to_msg()
        transforms = []

        # The URDF root link is named "world". Attach it to the requested
        # RViz fixed frame using an identity transform.
        if self.base_tf_frame != converter.base_name:
            root_tf = TransformStamped()
            root_tf.header.stamp = stamp
            root_tf.header.frame_id = self.base_tf_frame
            root_tf.child_frame_id = converter.base_name
            root_tf.transform.rotation.w = 1.0
            transforms.append(root_tf)

        # Each visual is a separate URDF link. Its pose is published as
        # a static transform from the world root link.
        for link_name, matrix in converter.visual_transforms:
            xyz, q = matrix_to_quaternion(matrix)
            tf_msg = TransformStamped()
            tf_msg.header.stamp = stamp
            tf_msg.header.frame_id = converter.base_name
            tf_msg.child_frame_id = link_name
            tf_msg.transform.translation.x = float(xyz[0])
            tf_msg.transform.translation.y = float(xyz[1])
            tf_msg.transform.translation.z = float(xyz[2])
            tf_msg.transform.rotation.x = float(q[0])
            tf_msg.transform.rotation.y = float(q[1])
            tf_msg.transform.rotation.z = float(q[2])
            tf_msg.transform.rotation.w = float(q[3])
            transforms.append(tf_msg)

        if transforms:
            self.static_tf.sendTransform(transforms)

        self.node.get_logger().info(
            f"Published URDF on '{self.topic_name}' and "
            f"{len(transforms)} static TF transform(s)."
        )
        self.node.get_logger().info(
            f"Set RViz Fixed Frame to '{self.base_tf_frame}'. "
            f"Add RobotModel and set its Description Topic to '{self.topic_name}'."
        )


def main() -> int:
    rclpy.init()
    node = rclpy.create_node("sdf_world_publisher")

    file_path = os.path.join(get_package_share_directory('gazebo_worlds'), 'worlds', 'rcjo2025_arena.world.xacro')

    node.declare_parameter("topic_name", "environment_description")
    node.declare_parameter("world_file", file_path)
    node.declare_parameter("base_tf_frame", "world")

    file_path = node.get_parameter("world_file").get_parameter_value().string_value

    converter = Converter(Path(file_path))
    try:
        robot = converter.convert()
    except RuntimeError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    ET.indent(robot, space="  ")
    urdf_xml = ET.tostring(robot, encoding="unicode")

    publisher = WorldPublisher(node)
    try:
        publisher.publish(urdf_xml, converter)
        # Keep the node alive: the transient-local publishers and /tf_static
        # must remain available to late-joining RViz subscribers.
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
