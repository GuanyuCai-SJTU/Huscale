from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import trimesh
from omegaconf import OmegaConf

from humanoidverse.deploy_gripper.bottle_grasp_profile import (
    BOTTLE_CONTACT_MARGIN,
    COMPLIANT_OBJECT_CONTACT_SOLIMP,
    COMPLIANT_OBJECT_CONTACT_SOLREF,
    CONTACT_PRESETS,
    PAD_CONTACT_SOLIMP,
    PAD_CONTACT_SOLREF,
    SOLIMP,
    SOLREF,
)
from humanoidverse.deploy_gripper.grasp_pose_config import (
    GRIPPER_EE_FROM_OP_BASE_LOCAL_DEFAULT,
    GRIPPER_FRAME_QUAT_WXYZ_DEFAULT,
    LEFT_GRIPPER_CENTER_FRAME_QUAT_WXYZ_DEFAULT,
    LEFT_GRIPPER_CENTER_FROM_OP_BASE_LOCAL_DEFAULT,
    LEFT_GRIPPER_CENTER_SITE_NAME,
    LEFT_GRIPPER_EE_SITE_NAME,
    RIGHT_GRIPPER_CENTER_FRAME_QUAT_WXYZ_DEFAULT,
    RIGHT_GRIPPER_CENTER_FROM_OP_BASE_LOCAL_DEFAULT,
    RIGHT_GRIPPER_CENTER_SITE_NAME,
    RIGHT_GRIPPER_EE_SITE_NAME,
)
from humanoidverse.deploy_gripper.g1_hand_collision_profile import (
    G1_FITTED_LINK_AXIS_PAD_COLLIDER_SPECS,
)
from humanoidverse.deploy_gripper.reference_overrides import (
    G1_LEFT_GRIPPER_CENTER_FRAME_QUAT_WXYZ_DEFAULT,
    G1_LEFT_GRIPPER_CENTER_FROM_WRIST_LOCAL,
    G1_RIGHT_GRIPPER_CENTER_FRAME_QUAT_WXYZ_DEFAULT,
    G1_RIGHT_GRIPPER_CENTER_FROM_WRIST_LOCAL,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
ROBOT_MESH_DIR = REPO_ROOT / "humanoidverse/data/robots/adam_pro_picker/meshes_stl_0.25"
G1_WRIST_BODY_NAME = "right_wrist_yaw_link"
G1_LEFT_WRIST_BODY_NAME = "left_wrist_yaw_link"
GROOT_EGO_CAMERA_NAME = "groot_ego_view"
G1_RIGHT_GRIPPER_EE_FROM_WRIST_LOCAL = (0.118, -0.003, 0.0)
G1_LEFT_GRIPPER_EE_FROM_WRIST_LOCAL = (0.118, 0.003, 0.0)
# The shared virtual center comes from reference_overrides so planning-time
# exact FK and the runtime physical scene cannot silently use different hand
# geometry.

EE_SITE_NAME = RIGHT_GRIPPER_EE_SITE_NAME
RIGHT_PAD_WIDE = "right_gripper_pad_wide"
RIGHT_PAD_NARROW = "right_gripper_pad_narrow"
RIGHT_PAD_WIDE_GEOMS = (
    f"{RIGHT_PAD_WIDE}_link1",
    f"{RIGHT_PAD_WIDE}_link2",
    f"{RIGHT_PAD_WIDE}_link3",
)
RIGHT_PAD_NARROW_GEOMS = (
    f"{RIGHT_PAD_NARROW}_link1",
    f"{RIGHT_PAD_NARROW}_link2",
    f"{RIGHT_PAD_NARROW}_link3",
)
RIGHT_PAD_GEOMS = RIGHT_PAD_NARROW_GEOMS + RIGHT_PAD_WIDE_GEOMS
LEFT_PAD_WIDE = "left_gripper_pad_wide"
LEFT_PAD_NARROW = "left_gripper_pad_narrow"
LEFT_PAD_WIDE_GEOMS = (
    f"{LEFT_PAD_WIDE}_link1",
    f"{LEFT_PAD_WIDE}_link2",
    f"{LEFT_PAD_WIDE}_link3",
)
LEFT_PAD_NARROW_GEOMS = (
    f"{LEFT_PAD_NARROW}_link1",
    f"{LEFT_PAD_NARROW}_link2",
    f"{LEFT_PAD_NARROW}_link3",
)
LEFT_PAD_GEOMS = LEFT_PAD_NARROW_GEOMS + LEFT_PAD_WIDE_GEOMS
HAND_PAD_BODIES = (
    ("op_r_hand_narrow1_Link", RIGHT_PAD_NARROW_GEOMS[0], 1.0),
    ("op_r_hand_narrow2_Link", RIGHT_PAD_NARROW_GEOMS[1], 1.0),
    ("op_r_hand_narrow3_Link", RIGHT_PAD_NARROW_GEOMS[2], 1.0),
    ("op_r_hand_wide1_Link", RIGHT_PAD_WIDE_GEOMS[0], -1.0),
    ("op_r_hand_wide2_Link", RIGHT_PAD_WIDE_GEOMS[1], -1.0),
    ("op_r_hand_wide3_Link", RIGHT_PAD_WIDE_GEOMS[2], -1.0),
    ("op_l_hand_narrow1_Link", LEFT_PAD_NARROW_GEOMS[0], 1.0),
    ("op_l_hand_narrow2_Link", LEFT_PAD_NARROW_GEOMS[1], 1.0),
    ("op_l_hand_narrow3_Link", LEFT_PAD_NARROW_GEOMS[2], 1.0),
    ("op_l_hand_wide1_Link", LEFT_PAD_WIDE_GEOMS[0], -1.0),
    ("op_l_hand_wide2_Link", LEFT_PAD_WIDE_GEOMS[1], -1.0),
    ("op_l_hand_wide3_Link", LEFT_PAD_WIDE_GEOMS[2], -1.0),
)
ALL_PAD_GEOMS = RIGHT_PAD_GEOMS + LEFT_PAD_GEOMS
G1_RIGHT_THUMB_PAD_GEOMS = (
    "g1_right_thumb_pad_0",
    "g1_right_thumb_pad_1",
    "g1_right_thumb_pad_2",
)
G1_RIGHT_FINGER_PAD_GEOMS = (
    "g1_right_index_pad_0",
    "g1_right_index_pad_1",
    "g1_right_middle_pad_0",
    "g1_right_middle_pad_1",
)
G1_LEFT_THUMB_PAD_GEOMS = (
    "g1_left_thumb_pad_0",
    "g1_left_thumb_pad_1",
    "g1_left_thumb_pad_2",
)
G1_LEFT_FINGER_PAD_GEOMS = (
    "g1_left_index_pad_0",
    "g1_left_index_pad_1",
    "g1_left_middle_pad_0",
    "g1_left_middle_pad_1",
)
G1_ALL_PAD_GEOMS = (
    G1_RIGHT_THUMB_PAD_GEOMS
    + G1_RIGHT_FINGER_PAD_GEOMS
    + G1_LEFT_THUMB_PAD_GEOMS
    + G1_LEFT_FINGER_PAD_GEOMS
)
G1_RIGHT_PALM_PAD_GEOM = "g1_right_palm_pad"
G1_LEFT_PALM_PAD_GEOM = "g1_left_palm_pad"
G1_RIGHT_PALM_NATIVE_COLLISION_GEOM = "g1_right_palm_native_collision"
G1_LEFT_PALM_NATIVE_COLLISION_GEOM = "g1_left_palm_native_collision"

G1_HAND_PAD_SPECS = (
    ("right_hand_thumb_0_link", G1_RIGHT_THUMB_PAD_GEOMS[0], (0.010, 0.018, 0.0), (0.010, 0.006, 0.010)),
    ("right_hand_thumb_1_link", G1_RIGHT_THUMB_PAD_GEOMS[1], (0.002, 0.028, 0.0), (0.010, 0.005, 0.009)),
    ("right_hand_thumb_2_link", G1_RIGHT_THUMB_PAD_GEOMS[2], (0.000, 0.024, 0.0), (0.010, 0.004, 0.008)),
    ("right_hand_index_0_link", G1_RIGHT_FINGER_PAD_GEOMS[0], (0.024, 0.002, 0.0), (0.014, 0.004, 0.008)),
    ("right_hand_index_1_link", G1_RIGHT_FINGER_PAD_GEOMS[1], (0.024, 0.000, 0.0), (0.012, 0.004, 0.007)),
    ("right_hand_middle_0_link", G1_RIGHT_FINGER_PAD_GEOMS[2], (0.024, 0.002, 0.0), (0.014, 0.004, 0.008)),
    ("right_hand_middle_1_link", G1_RIGHT_FINGER_PAD_GEOMS[3], (0.024, 0.000, 0.0), (0.012, 0.004, 0.007)),
    ("left_hand_thumb_0_link", G1_LEFT_THUMB_PAD_GEOMS[0], (0.010, -0.018, 0.0), (0.010, 0.006, 0.010)),
    ("left_hand_thumb_1_link", G1_LEFT_THUMB_PAD_GEOMS[1], (0.002, -0.028, 0.0), (0.010, 0.005, 0.009)),
    ("left_hand_thumb_2_link", G1_LEFT_THUMB_PAD_GEOMS[2], (0.000, -0.024, 0.0), (0.010, 0.004, 0.008)),
    ("left_hand_index_0_link", G1_LEFT_FINGER_PAD_GEOMS[0], (0.024, -0.002, 0.0), (0.014, 0.004, 0.008)),
    ("left_hand_index_1_link", G1_LEFT_FINGER_PAD_GEOMS[1], (0.024, 0.000, 0.0), (0.012, 0.004, 0.007)),
    ("left_hand_middle_0_link", G1_LEFT_FINGER_PAD_GEOMS[2], (0.024, -0.002, 0.0), (0.014, 0.004, 0.008)),
    ("left_hand_middle_1_link", G1_LEFT_FINGER_PAD_GEOMS[3], (0.024, 0.000, 0.0), (0.012, 0.004, 0.007)),
)

# Backward-compatible alias for Task10 callers.  The geometry is now owned by
# the shared G1 hand-collision profile and is also reused by the lever task.
G1_TASK10_INNER_PAD_COLLIDER_SPECS = (
    G1_FITTED_LINK_AXIS_PAD_COLLIDER_SPECS
)

# The native palm is a non-convex triangle mesh.  When the light Task10 can is
# already constrained by the thumb and fingers, individual palm triangles can
# add a rapidly changing third contact normal and spin the can out of the hand.
# These boxes are strictly inscribed in the measured visible-palm bounds; they
# preserve a broad physical palm backstop without changing the rendered mesh.
G1_TASK10_PALM_BOX_SPECS = {
    G1_RIGHT_PALM_PAD_GEOM: (
        G1_WRIST_BODY_NAME,
        (0.0966, -0.0030, 0.0),
        (0.0530, 0.0210, 0.0400),
        "right_hand_palm_link",
        G1_RIGHT_PALM_NATIVE_COLLISION_GEOM,
    ),
    G1_LEFT_PALM_PAD_GEOM: (
        G1_LEFT_WRIST_BODY_NAME,
        (0.0966, 0.0030, 0.0),
        (0.0530, 0.0210, 0.0400),
        "left_hand_palm_link",
        G1_LEFT_PALM_NATIVE_COLLISION_GEOM,
    ),
}

PAD_FACE_BAND = 0.0035
PAD_FACE_NORMAL_Y_MIN = 0.45
PAD_FACE_MARGIN_X = 0.0008
PAD_FACE_MARGIN_Z = 0.0008
PAD_MIN_HALF_EXTENT_X = 0.0032
PAD_MIN_HALF_EXTENT_Z = 0.0040

SCENE_BOTTLE_COLLISION_BANDS = (
    ("col_lower", 0.00, 0.42, 1.00),
    ("col_mid", 0.42, 0.76, 0.96),
    ("col_upper", 0.76, 1.00, 0.72),
)

# The Task10 can is only 89 g. The generic near-rigid pad parameters create
# 50--70 N alternating impulses when several fitted faces close at once. These
# contact settings model compliant rubber on the collision proxies; they do
# not alter any rendered mesh, reference point, joint target, or controller.
TASK10_PAD_CONTACT_SOLREF = (0.010, 5.00)
TASK10_PAD_CONTACT_SOLIMP = (0.90, 0.98, 0.001)
TASK10_TABLE_CONTACT_SOLREF = (0.006, 1.00)
TASK10_TABLE_CONTACT_SOLIMP = (0.90, 0.98, 0.001)
TASK10_CONTACT_MARGIN = 0.0004
COMPLIANT_PAD_CONTACT_SOLREF = (0.010, 2.00)
COMPLIANT_PAD_CONTACT_SOLIMP = (0.90, 0.98, 0.001)
COMPLIANT_TABLE_CONTACT_SOLREF = (0.006, 1.00)
COMPLIANT_TABLE_CONTACT_SOLIMP = (0.90, 0.98, 0.001)
COMPLIANT_CONTACT_MARGIN = 0.0004
TABLE_VISUAL_SUPPORT_FLOOR_Z = 0.0
TABLE_VISUAL_SUPPORT_MIN_HEIGHT = 0.015
TABLE_VISUAL_SUPPORT_MIN_HALF_WIDTH = 0.018
TABLE_VISUAL_SUPPORT_MAX_HALF_WIDTH = 0.035
TABLE_VISUAL_SUPPORT_INSET = 0.055


@dataclass(frozen=True)
class GeneratedGraspScene:
    xml_path: Path
    ee_site_name: str = EE_SITE_NAME
    right_finger_pad_names: tuple[str, ...] = RIGHT_PAD_GEOMS
    left_finger_pad_names: tuple[str, ...] = LEFT_PAD_GEOMS
    all_pad_geom_names: tuple[str, ...] = ALL_PAD_GEOMS
    scene_geom_names: tuple[str, ...] = ()
    scene_body_names: tuple[str, ...] = ()


def _friction_text(values: tuple[float, float, float]) -> str:
    return " ".join(f"{v:.6g}" for v in values)


def _triple_text(values) -> str:
    return " ".join(f"{float(v):.6g}" for v in values)


def _quat_text(values) -> str:
    return " ".join(f"{float(v):.8g}" for v in values)


def _rgba_text(values) -> str:
    return " ".join(f"{float(v):.6g}" for v in values)


def _filename_token(value: str, *, max_len: int = 48) -> str:
    token = "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in str(value))
    token = token.strip("_") or "unnamed"
    return token[:max_len]


def _quat_wxyz_to_matrix(quat: tuple[float, float, float, float]) -> np.ndarray:
    w, x, y, z = [float(v) for v in quat]
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _merge_worldbodies(root: ET.Element) -> ET.Element:
    worldbodies = root.findall("worldbody")
    if not worldbodies:
        raise ValueError("Robot XML does not contain a worldbody")
    main_worldbody = worldbodies[0]
    for extra in worldbodies[1:]:
        for child in list(extra):
            main_worldbody.append(child)
        root.remove(extra)
    return main_worldbody


def _find_body(root: ET.Element, body_name: str) -> ET.Element:
    for body in root.iter("body"):
        if body.attrib.get("name") == body_name:
            return body
    raise ValueError(f"Could not find body '{body_name}' in robot XML")


def _add_g1_groot_ego_camera(worldbody: ET.Element) -> None:
    torso = _find_body(worldbody, "torso_link")
    for existing in torso.findall(f"camera[@name='{GROOT_EGO_CAMERA_NAME}']"):
        torso.remove(existing)
    camera = ET.SubElement(torso, "camera")
    camera.set("name", GROOT_EGO_CAMERA_NAME)
    camera.set("pos", "0.05 0 0.38")
    camera.set("xyaxes", "0 -1 0 0.258819 0 0.965926")
    camera.set("fovy", "90")


def _has_body(root: ET.Element, body_name: str) -> bool:
    for body in root.iter("body"):
        if body.attrib.get("name") == body_name:
            return True
    return False


def _add_gripper_reference_frames(op_base: ET.Element, *, side: str) -> None:
    ee_site_name = RIGHT_GRIPPER_EE_SITE_NAME if side == "right" else LEFT_GRIPPER_EE_SITE_NAME
    center_site_name = RIGHT_GRIPPER_CENTER_SITE_NAME if side == "right" else LEFT_GRIPPER_CENTER_SITE_NAME
    center_body_name = f"{center_site_name}_frame"
    center_pos = np.asarray(
        RIGHT_GRIPPER_CENTER_FROM_OP_BASE_LOCAL_DEFAULT
        if side == "right"
        else LEFT_GRIPPER_CENTER_FROM_OP_BASE_LOCAL_DEFAULT,
        dtype=np.float64,
    )
    center_quat = (
        RIGHT_GRIPPER_CENTER_FRAME_QUAT_WXYZ_DEFAULT
        if side == "right"
        else LEFT_GRIPPER_CENTER_FRAME_QUAT_WXYZ_DEFAULT
    )

    if all(site.attrib.get("name") != ee_site_name for site in op_base.findall("site")):
        site = ET.SubElement(op_base, "site")
        site.set("name", ee_site_name)
        site.set("type", "sphere")
        site.set("size", "0.008")
        site.set("pos", _triple_text(GRIPPER_EE_FROM_OP_BASE_LOCAL_DEFAULT))
        site.set("quat", _quat_text(GRIPPER_FRAME_QUAT_WXYZ_DEFAULT))
        site.set("rgba", "0.1 0.9 0.1 0.8")

    center_site_exists = any(
        site.attrib.get("name") == center_site_name for site in op_base.iter("site")
    )
    if not center_site_exists:
        center_body = next((body for body in op_base.findall("body") if body.attrib.get("name") == center_body_name), None)
        if center_body is None:
            center_body = ET.SubElement(op_base, "body")
            center_body.set("name", center_body_name)
        center_body.set("pos", _triple_text(center_pos))
        center_body.set("quat", _quat_text(center_quat))
        site = ET.SubElement(center_body, "site")
        site.set("name", center_site_name)
        site.set("type", "sphere")
        site.set("size", "0.008")
        site.set("pos", "0 0 0")
        site.set("rgba", "0.15 0.75 1 0.85")


def _add_wrist_gripper_reference_frames(
    wrist_body: ET.Element,
    *,
    side: str,
) -> None:
    ee_site_name = RIGHT_GRIPPER_EE_SITE_NAME if side == "right" else LEFT_GRIPPER_EE_SITE_NAME
    center_site_name = RIGHT_GRIPPER_CENTER_SITE_NAME if side == "right" else LEFT_GRIPPER_CENTER_SITE_NAME
    ee_local_pos = (
        G1_RIGHT_GRIPPER_EE_FROM_WRIST_LOCAL if side == "right" else G1_LEFT_GRIPPER_EE_FROM_WRIST_LOCAL
    )
    center_local_pos = (
        G1_RIGHT_GRIPPER_CENTER_FROM_WRIST_LOCAL if side == "right" else G1_LEFT_GRIPPER_CENTER_FROM_WRIST_LOCAL
    )
    center_quat = (
        G1_RIGHT_GRIPPER_CENTER_FRAME_QUAT_WXYZ_DEFAULT
        if side == "right"
        else G1_LEFT_GRIPPER_CENTER_FRAME_QUAT_WXYZ_DEFAULT
    )
    if all(site.attrib.get("name") != ee_site_name for site in wrist_body.findall("site")):
        site = ET.SubElement(wrist_body, "site")
        site.set("name", ee_site_name)
        site.set("type", "sphere")
        site.set("size", "0.008")
        site.set("pos", _triple_text(ee_local_pos))
        site.set("quat", _quat_text(GRIPPER_FRAME_QUAT_WXYZ_DEFAULT))
        site.set("rgba", "0.1 0.9 0.1 0.8")

    center_site_exists = any(
        site.attrib.get("name") == center_site_name for site in wrist_body.iter("site")
    )
    if not center_site_exists:
        center_body_name = f"{center_site_name}_frame"
        center_body = next((body for body in wrist_body.findall("body") if body.attrib.get("name") == center_body_name), None)
        if center_body is None:
            center_body = ET.SubElement(wrist_body, "body")
            center_body.set("name", center_body_name)
        center_body.set("pos", _triple_text(center_local_pos))
        center_body.set("quat", _quat_text(center_quat))
        site = ET.SubElement(center_body, "site")
        site.set("name", center_site_name)
        site.set("type", "sphere")
        site.set("size", "0.008")
        site.set("pos", "0 0 0")
        site.set("rgba", "0.15 0.75 1 0.85")


def _mesh_path_map(root: ET.Element) -> dict[str, Path]:
    asset = root.find("asset")
    if asset is None:
        raise ValueError("Robot XML does not contain an asset block")
    mesh_paths: dict[str, Path] = {}
    for mesh in asset.findall("mesh"):
        name = mesh.attrib.get("name")
        file_attr = mesh.attrib.get("file")
        if not name or not file_attr:
            continue
        path = Path(file_attr)
        if not path.is_absolute():
            path = ROBOT_MESH_DIR / path
        mesh_paths[name] = path
    return mesh_paths


def _fit_inner_face_pad(
    mesh_path: Path,
    inward_sign: float,
    surface_protrusion: float,
    half_thickness: float,
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    mesh = trimesh.load(mesh_path, force="mesh")
    lo, hi = mesh.bounds
    inner_face_y = float(hi[1] if inward_sign > 0.0 else lo[1])
    face_centers = mesh.triangles_center
    face_normals = mesh.face_normals
    if inward_sign > 0.0:
        face_mask = (
            (face_centers[:, 1] >= inner_face_y - PAD_FACE_BAND)
            & (face_normals[:, 1] >= PAD_FACE_NORMAL_Y_MIN)
        )
    else:
        face_mask = (
            (face_centers[:, 1] <= inner_face_y + PAD_FACE_BAND)
            & (face_normals[:, 1] <= -PAD_FACE_NORMAL_Y_MIN)
        )
    if np.count_nonzero(face_mask) >= 12:
        points = face_centers[face_mask]
    else:
        vertices = mesh.vertices
        if inward_sign > 0.0:
            vertex_mask = vertices[:, 1] >= inner_face_y - PAD_FACE_BAND
        else:
            vertex_mask = vertices[:, 1] <= inner_face_y + PAD_FACE_BAND
        points = vertices[vertex_mask]

    if points.shape[0] == 0:
        center_x = float(0.5 * (lo[0] + hi[0]))
        center_z = float(0.5 * (lo[2] + hi[2]))
        half_x = float(max(PAD_MIN_HALF_EXTENT_X, 0.18 * (hi[0] - lo[0])))
        half_z = float(max(PAD_MIN_HALF_EXTENT_Z, 0.18 * (hi[2] - lo[2])))
    else:
        x0 = float(points[:, 0].min())
        x1 = float(points[:, 0].max())
        z0 = float(points[:, 2].min())
        z1 = float(points[:, 2].max())
        center_x = 0.5 * (x0 + x1)
        center_z = 0.5 * (z0 + z1)
        half_x = max(PAD_MIN_HALF_EXTENT_X, 0.5 * (x1 - x0) + PAD_FACE_MARGIN_X)
        half_z = max(PAD_MIN_HALF_EXTENT_Z, 0.5 * (z1 - z0) + PAD_FACE_MARGIN_Z)

    center_y = (
        inner_face_y + surface_protrusion - half_thickness
        if inward_sign > 0.0
        else inner_face_y - surface_protrusion + half_thickness
    )
    return (center_x, center_y, center_z), (half_x, half_thickness, half_z)


def _add_box_finger_pad(
    body: ET.Element,
    geom_name: str,
    mesh_path: Path,
    inward_sign: float,
    finger_friction: tuple[float, float, float],
    surface_protrusion: float,
    half_thickness: float,
    pad_margin: float,
) -> None:
    center, size = _fit_inner_face_pad(mesh_path, inward_sign, surface_protrusion, half_thickness)
    geom = ET.SubElement(body, "geom")
    geom.set("name", geom_name)
    geom.set("type", "box")
    geom.set("pos", _triple_text(center))
    geom.set("size", _triple_text(size))
    geom.set("contype", "1")
    geom.set("conaffinity", "2")
    geom.set("condim", "6")
    geom.set("density", "0")
    geom.set("friction", _friction_text(finger_friction))
    geom.set("margin", f"{pad_margin:.6g}")
    geom.set("gap", "0")
    geom.set("solref", _friction_text(PAD_CONTACT_SOLREF))
    geom.set("solimp", _friction_text(PAD_CONTACT_SOLIMP))
    geom.set("rgba", "0.75 0.75 0.75 0")


def _add_finger_pad_colliders(
    root: ET.Element,
    finger_friction: tuple[float, float, float],
    surface_protrusion: float,
    half_thickness: float,
    pad_margin: float,
) -> None:
    mesh_paths = _mesh_path_map(root)
    worldbody = _merge_worldbodies(root)
    for body_name, geom_name, inward_sign in HAND_PAD_BODIES:
        body = _find_body(worldbody, body_name)
        visual_geom = next((child for child in body.findall("geom") if child.attrib.get("type") == "mesh"), None)
        if visual_geom is None:
            raise ValueError(f"Could not find visible mesh geom for '{body_name}'")
        mesh_name = visual_geom.attrib.get("mesh")
        if mesh_name is None or mesh_name not in mesh_paths:
            raise ValueError(f"Missing mesh asset for finger body '{body_name}'")
        _add_box_finger_pad(
            body,
            geom_name,
            mesh_paths[mesh_name],
            inward_sign,
            finger_friction,
            surface_protrusion,
            half_thickness,
            pad_margin,
        )


def _add_simple_pad_geom(
    body: ET.Element,
    geom_name: str,
    pos: tuple[float, float, float],
    size: tuple[float, float, float],
    finger_friction: tuple[float, float, float],
    pad_margin: float,
    geom_type: str = "box",
) -> None:
    geom = ET.SubElement(body, "geom")
    geom.set("name", geom_name)
    geom.set("type", geom_type)
    geom.set("pos", _triple_text(pos))
    geom.set("size", _triple_text(size))
    geom.set("contype", "1")
    geom.set("conaffinity", "2")
    geom.set("condim", "6")
    geom.set("density", "0")
    geom.set("friction", _friction_text(finger_friction))
    geom.set("margin", f"{pad_margin:.6g}")
    geom.set("gap", "0")
    geom.set("solref", _friction_text(PAD_CONTACT_SOLREF))
    geom.set("solimp", _friction_text(PAD_CONTACT_SOLIMP))
    geom.set("rgba", "0.75 0.75 0.75 0")


def _add_task10_palm_collision_geoms(
    worldbody: ET.Element,
    finger_friction: tuple[float, float, float],
    pad_margin: float,
) -> None:
    for geom_name, (
        body_name,
        pos,
        size,
        native_mesh_name,
        native_collision_name,
    ) in G1_TASK10_PALM_BOX_SPECS.items():
        body = _find_body(worldbody, body_name)
        native_candidates = [
            geom
            for geom in body.findall("geom")
            if geom.attrib.get("mesh") == native_mesh_name
            and not (
                geom.attrib.get("contype") == "0"
                and geom.attrib.get("conaffinity") == "0"
            )
        ]
        if len(native_candidates) != 1:
            raise ValueError(
                f"Expected one physical {native_mesh_name} geom on {body_name}, "
                f"found {len(native_candidates)}"
            )
        native_candidates[0].set("name", native_collision_name)

        geom = ET.SubElement(body, "geom")
        geom.set("name", geom_name)
        geom.set("type", "box")
        geom.set("pos", _triple_text(pos))
        geom.set("size", _triple_text(size))
        geom.set("contype", "1")
        geom.set("conaffinity", "2")
        geom.set("condim", "6")
        geom.set("density", "0")
        geom.set("friction", _friction_text(finger_friction))
        geom.set("margin", f"{pad_margin:.6g}")
        geom.set("gap", "0")
        geom.set("solref", _friction_text(PAD_CONTACT_SOLREF))
        geom.set("solimp", _friction_text(PAD_CONTACT_SOLIMP))
        geom.set("rgba", "0.75 0.75 0.75 0")


def _add_g1_finger_pad_colliders(
    root: ET.Element,
    finger_friction: tuple[float, float, float],
    pad_margin: float,
    thumb_pad_profile: str = "legacy",
) -> None:
    worldbody = _merge_worldbodies(root)
    normalized_profile = str(thumb_pad_profile).strip().lower()
    if normalized_profile not in {"legacy", "task10_link_axis"}:
        raise ValueError(f"Unsupported G1 thumb pad profile: {thumb_pad_profile!r}")
    for default_body_name, geom_name, default_pos, default_size in G1_HAND_PAD_SPECS:
        if normalized_profile == "task10_link_axis":
            body_name, pos, size = G1_TASK10_INNER_PAD_COLLIDER_SPECS[geom_name]
            _add_simple_pad_geom(
                _find_body(worldbody, body_name),
                geom_name,
                pos,
                size,
                finger_friction,
                pad_margin,
                geom_type="box",
            )
            continue
        body_name = default_body_name
        pos = default_pos
        size = default_size
        body = _find_body(worldbody, body_name)
        _add_simple_pad_geom(
            body,
            geom_name,
            pos,
            size,
            finger_friction,
            pad_margin,
        )
    if normalized_profile == "task10_link_axis":
        _add_task10_palm_collision_geoms(
            worldbody,
            finger_friction,
            pad_margin,
        )


def _append_mesh_asset(asset: ET.Element, name: str, file_path: Path) -> None:
    if any(mesh.attrib.get("name") == name for mesh in asset.findall("mesh")):
        return
    mesh = ET.SubElement(asset, "mesh")
    mesh.set("name", name)
    mesh.set("file", str(file_path.resolve()))


def _append_texture_material_assets(
    asset: ET.Element,
    *,
    texture_name: str,
    material_name: str,
    file_path: Path,
) -> None:
    if not any(texture.attrib.get("name") == texture_name for texture in asset.findall("texture")):
        texture = ET.SubElement(asset, "texture")
        texture.set("name", texture_name)
        texture.set("type", "2d")
        texture.set("file", str(file_path.resolve()))
    if not any(material.attrib.get("name") == material_name for material in asset.findall("material")):
        material = ET.SubElement(asset, "material")
        material.set("name", material_name)
        material.set("texture", texture_name)
        material.set("rgba", "1 1 1 1")
        material.set("specular", "0.2")
        material.set("shininess", "0.35")


def _resolve_repo_path(path_value: str | Path) -> Path:
    path = Path(path_value)
    if not path.is_absolute():
        path = REPO_ROOT / path
    return path.resolve()


def _quat_wxyz_to_matrix(quat_wxyz):
    w, x, y, z = [float(v) for v in quat_wxyz]
    return (
        (1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)),
        (2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)),
        (2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)),
    )


def _transpose3(matrix):
    return tuple(tuple(matrix[col][row] for col in range(3)) for row in range(3))


def _matvec3(matrix, vector):
    return [sum(matrix[row][col] * float(vector[col]) for col in range(3)) for row in range(3)]


def _world_to_local_point(body_pos, body_quat_wxyz, world_pos):
    rotation_inv = _transpose3(_quat_wxyz_to_matrix(body_quat_wxyz))
    delta = [float(world_pos[i]) - float(body_pos[i]) for i in range(3)]
    return _matvec3(rotation_inv, delta)


def _compute_cylinder_inertia(mass: float, radius: float, height: float) -> tuple[float, float, float]:
    ixx = (mass / 12.0) * (3.0 * radius * radius + height * height)
    izz = 0.5 * mass * radius * radius
    return (ixx, ixx, izz)


def _load_scene_metadata(metadata_path: Path) -> dict:
    with open(metadata_path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _resolve_local_bounds(scene_object: dict) -> tuple[list[float], list[float], list[float], list[float]]:
    local_bounds = scene_object.get("local_bounds")
    if local_bounds:
        lo = [float(v) for v in local_bounds["min"]]
        hi = [float(v) for v in local_bounds["max"]]
        center = [float(v) for v in local_bounds.get("center", [(lo[i] + hi[i]) * 0.5 for i in range(3)])]
    else:
        size = [float(v) for v in scene_object.get("size", [0.08, 0.08, 0.25])]
        lo = [-0.5 * size[0], -0.5 * size[1], -0.5 * size[2]]
        hi = [0.5 * size[0], 0.5 * size[1], 0.5 * size[2]]
        center = [0.0, 0.0, 0.0]
    dims = [float(hi[i] - lo[i]) for i in range(3)]
    return lo, hi, center, dims


def _set_floor_collision_mask(worldbody: ET.Element, table_friction: tuple[float, float, float]) -> None:
    floor = next((geom for geom in worldbody.iter("geom") if geom.attrib.get("name") == "floor"), None)
    if floor is None:
        return
    floor.set("contype", "2")
    floor.set("conaffinity", "1")
    floor.set("condim", "6")
    floor.set("friction", _friction_text(table_friction))
    floor.set("solref", _friction_text(SOLREF))
    floor.set("solimp", _friction_text(SOLIMP))


def _darker_rgba(values) -> list[float]:
    rgba = [float(v) for v in values]
    while len(rgba) < 4:
        rgba.append(1.0)
    return [
        max(0.0, min(1.0, 0.72 * rgba[0])),
        max(0.0, min(1.0, 0.72 * rgba[1])),
        max(0.0, min(1.0, 0.72 * rgba[2])),
        max(0.0, min(1.0, rgba[3])),
    ]


def _add_table_visual_supports(
    body: ET.Element,
    *,
    body_name: str,
    table_pos: list[float],
    half_size: list[float],
    table_rgba,
) -> list[str]:
    bottom_z = float(table_pos[2]) - float(half_size[2])
    support_height = bottom_z - float(TABLE_VISUAL_SUPPORT_FLOOR_Z)
    if support_height <= TABLE_VISUAL_SUPPORT_MIN_HEIGHT:
        return []

    support_half_width = min(
        TABLE_VISUAL_SUPPORT_MAX_HALF_WIDTH,
        max(TABLE_VISUAL_SUPPORT_MIN_HALF_WIDTH, 0.08 * min(float(half_size[0]), float(half_size[1]))),
    )
    support_x = max(support_half_width, float(half_size[0]) - TABLE_VISUAL_SUPPORT_INSET)
    support_y = max(support_half_width, float(half_size[1]) - TABLE_VISUAL_SUPPORT_INSET)
    support_center_z = float(TABLE_VISUAL_SUPPORT_FLOOR_Z) + 0.5 * support_height - float(table_pos[2])
    support_half_extents = [support_half_width, support_half_width, 0.5 * support_height]
    support_rgba = _darker_rgba(table_rgba)

    support_geom_names: list[str] = []
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            geom_name = f"{body_name}_visual_leg_{len(support_geom_names)}"
            geom = ET.SubElement(body, "geom")
            geom.set("name", geom_name)
            geom.set("type", "box")
            geom.set("size", _triple_text(support_half_extents))
            geom.set("pos", _triple_text([sx * support_x, sy * support_y, support_center_z]))
            geom.set("contype", "0")
            geom.set("conaffinity", "0")
            geom.set("rgba", _rgba_text(support_rgba))
            support_geom_names.append(geom_name)
    return support_geom_names


def _ensure_floor_geom(worldbody: ET.Element) -> ET.Element:
    floor = next((geom for geom in worldbody.iter("geom") if geom.attrib.get("name") == "floor"), None)
    if floor is not None:
        return floor

    floor = ET.SubElement(worldbody, "geom")
    floor.set("name", "floor")
    floor.set("type", "plane")
    floor.set("pos", "0 0 0")
    floor.set("size", "0 0 1")
    floor.set("rgba", "0.24 0.25 0.27 1")
    return floor


def _ensure_contact_block(root: ET.Element) -> ET.Element:
    contact = root.find("contact")
    if contact is None:
        contact = ET.SubElement(root, "contact")
    return contact


def _add_scene_from_metadata(root: ET.Element, worldbody: ET.Element, augment_cfg, preset_cfg) -> tuple[tuple[str, ...], tuple[str, ...]]:
    scene_metadata_value = OmegaConf.select(augment_cfg, "scene_metadata", default=None)
    if not scene_metadata_value:
        return (), ()

    metadata = _load_scene_metadata(_resolve_repo_path(scene_metadata_value))
    asset = root.find("asset")
    if asset is None:
        raise ValueError("Robot XML does not contain an asset block")
    contact = _ensure_contact_block(root)
    equality = root.find("equality")
    grasp_weld_value = augment_cfg.get("grasp_weld_enabled", True)
    grasp_weld_enabled = (
        grasp_weld_value.strip().lower() in {"1", "true", "yes", "on"}
        if isinstance(grasp_weld_value, str)
        else bool(grasp_weld_value)
    )
    if grasp_weld_enabled and equality is None:
        equality = ET.SubElement(root, "equality")

    scene_body_names: list[str] = []
    scene_geom_names: list[str] = []

    table_friction = tuple(float(v) for v in preset_cfg["table_friction"])
    bottle_friction = tuple(float(v) for v in preset_cfg["bottle_friction"])
    finger_friction = tuple(
        float(v)
        for v in OmegaConf.select(
            augment_cfg,
            "finger_friction",
            default=list(preset_cfg["finger_friction"]),
        )
    )
    compliant_contact = bool(preset_cfg.get("compliant_contact", False))
    _ensure_floor_geom(worldbody)

    table_top_geom_names: list[str] = []
    for table_index, table in enumerate(metadata.get("tables", [])):
        # Some task adapters provide exact articulated/mesh scene geometry in
        # the base MJCF while retaining table entries for route planning.
        if not bool(table.get("spawn_physics", True)):
            continue
        table_name = str(table.get("name", f"table_{table_index}")).replace(" ", "_")
        body_name = f"scene_{table_name}"
        geom_name = f"{body_name}_top"
        body = ET.SubElement(worldbody, "body")
        body.set("name", body_name)
        table_pos = [float(v) for v in table["position"]]
        body.set("pos", _triple_text(table_pos))

        full_size = [float(v) for v in table["size"]]
        half_size = [0.5 * value for value in full_size]
        table_rgba = table.get("color_rgba", [0.66, 0.46, 0.28, 1.0])
        geom = ET.SubElement(body, "geom")
        geom.set("name", geom_name)
        geom.set("type", "box")
        geom.set("size", _triple_text(half_size))
        geom.set("pos", "0 0 0")
        geom.set("contype", "2")
        geom.set("conaffinity", "1")
        geom.set("condim", "6")
        geom.set("friction", _friction_text(table_friction))
        geom.set("solref", _friction_text(SOLREF))
        geom.set("solimp", _friction_text(SOLIMP))
        geom.set("rgba", _rgba_text(table_rgba))

        scene_body_names.append(body_name)
        scene_geom_names.append(geom_name)
        if bool(table.get("visual_supports", True)):
            scene_geom_names.extend(
                _add_table_visual_supports(
                    body,
                    body_name=body_name,
                    table_pos=table_pos,
                    half_size=half_size,
                    table_rgba=table_rgba,
                )
            )
        table_top_geom_names.append(geom_name)

    for object_index, scene_object in enumerate(metadata.get("scene_graph", {}).get("objects", [])):
        object_name = str(scene_object.get("name", f"object_{object_index}")).replace(" ", "_")
        mesh_rel = scene_object.get("asset", {}).get("mesh")
        if not mesh_rel:
            # Metadata-only targets (e.g. placement anchors) are valid for planning
            # but should not spawn physics bodies in MuJoCo.
            continue
        mesh_path = _resolve_repo_path(mesh_rel)
        if not mesh_path.exists():
            raise FileNotFoundError(f"Scene mesh does not exist: {mesh_path}")

        mesh_asset_name = f"scene_mesh_{object_name}"
        _append_mesh_asset(asset, mesh_asset_name, mesh_path)
        texture_material_name: str | None = None
        texture_rel = scene_object.get("asset", {}).get("texture")
        if texture_rel:
            texture_path = _resolve_repo_path(texture_rel)
            if not texture_path.exists():
                raise FileNotFoundError(f"Scene texture does not exist: {texture_path}")
            texture_name = f"scene_texture_{object_name}"
            texture_material_name = f"scene_material_{object_name}"
            _append_texture_material_assets(
                asset,
                texture_name=texture_name,
                material_name=texture_material_name,
                file_path=texture_path,
            )

        pose = scene_object.get("pose", {})
        object_pos = [float(v) for v in pose["position"]]
        object_quat = [float(v) for v in pose.get("quaternion", [1.0, 0.0, 0.0, 0.0])]

        body_name = f"scene_{object_name}"
        body = ET.SubElement(worldbody, "body")
        body.set("name", body_name)
        body.set("pos", _triple_text(object_pos))
        body.set("quat", _quat_text(object_quat))

        joint = ET.SubElement(body, "joint")
        joint.set("name", f"{body_name}_freejoint")
        joint.set("type", "free")
        joint.set("limited", "false")

        if grasp_weld_enabled:
            assert equality is not None
            for gripper_side, center_site_name in (
                ("right", RIGHT_GRIPPER_CENTER_SITE_NAME),
                ("left", LEFT_GRIPPER_CENTER_SITE_NAME),
            ):
                grasp_weld = ET.SubElement(equality, "weld")
                # Preserve the legacy right-hand name for existing rollouts/tools.
                equality_name = (
                    f"groot_grasp_weld_{object_name}"
                    if gripper_side == "right"
                    else f"groot_grasp_weld_left_{object_name}"
                )
                grasp_weld.set("name", equality_name)
                grasp_weld.set("body1", f"{center_site_name}_frame")
                grasp_weld.set("body2", body_name)
                grasp_weld.set("active", "false")
                grasp_weld.set("solref", "0.004 1")
                grasp_weld.set("solimp", "0.95 0.99 0.001")

        lo, hi, center, dims = _resolve_local_bounds(scene_object)
        bottle_height = max(float(dims[2]), 0.05)
        bottle_radius = max(0.5 * max(float(dims[0]), float(dims[1])), 0.01)
        bottle_mass = float(scene_object.get("mass", 0.35))
        bottle_inertia = _compute_cylinder_inertia(bottle_mass, bottle_radius, bottle_height)

        inertial = ET.SubElement(body, "inertial")
        inertial.set("pos", _triple_text(center))
        inertial.set("mass", f"{bottle_mass:.6g}")
        inertial.set("diaginertia", _triple_text(bottle_inertia))

        visual_geom_name = f"{body_name}_visual"
        visual = ET.SubElement(body, "geom")
        visual.set("name", visual_geom_name)
        visual.set("type", "mesh")
        visual.set("mesh", mesh_asset_name)
        visual.set("contype", "0")
        visual.set("conaffinity", "0")
        if texture_material_name is not None:
            visual.set("material", texture_material_name)
        else:
            visual.set(
                "rgba",
                _rgba_text(scene_object.get("color_rgba", [0.96, 0.96, 0.96, 1.0])),
            )

        scene_body_names.append(body_name)
        scene_geom_names.append(visual_geom_name)

        collision_geom_names: list[str] = []
        collision_bands = SCENE_BOTTLE_COLLISION_BANDS
        uniform_cylinder = (
            str(scene_object.get("collision_profile", "")).strip().lower()
            == "uniform_cylinder"
        )
        if uniform_cylinder:
            collision_bands = (("col_body", 0.00, 1.00, 1.00),)
        object_contact_margin = (
            COMPLIANT_CONTACT_MARGIN
            if compliant_contact
            else (TASK10_CONTACT_MARGIN if uniform_cylinder else BOTTLE_CONTACT_MARGIN)
        )
        pad_contact_solref = (
            (TASK10_PAD_CONTACT_SOLREF if uniform_cylinder else COMPLIANT_PAD_CONTACT_SOLREF)
            if compliant_contact
            else (TASK10_PAD_CONTACT_SOLREF if uniform_cylinder else PAD_CONTACT_SOLREF)
        )
        pad_contact_solimp = (
            COMPLIANT_PAD_CONTACT_SOLIMP
            if compliant_contact
            else (TASK10_PAD_CONTACT_SOLIMP if uniform_cylinder else PAD_CONTACT_SOLIMP)
        )
        table_contact_solref = (
            COMPLIANT_TABLE_CONTACT_SOLREF
            if compliant_contact
            else (TASK10_TABLE_CONTACT_SOLREF if uniform_cylinder else SOLREF)
        )
        table_contact_solimp = (
            COMPLIANT_TABLE_CONTACT_SOLIMP
            if compliant_contact
            else (TASK10_TABLE_CONTACT_SOLIMP if uniform_cylinder else SOLIMP)
        )
        object_contact_solref = (
            COMPLIANT_OBJECT_CONTACT_SOLREF if compliant_contact else SOLREF
        )
        object_contact_solimp = (
            COMPLIANT_OBJECT_CONTACT_SOLIMP if compliant_contact else SOLIMP
        )
        for band_name, z_start, z_end, radius_scale in collision_bands:
            z0 = lo[2] + z_start * bottle_height
            z1 = lo[2] + z_end * bottle_height
            if z1 <= z0:
                continue
            geom_name = f"{body_name}_{band_name}"
            geom = ET.SubElement(body, "geom")
            geom.set("name", geom_name)
            geom.set("type", "cylinder")
            geom.set("size", f"{max(0.008, bottle_radius * radius_scale):.6g} {0.5 * (z1 - z0):.6g}")
            geom.set("pos", _triple_text([center[0], center[1], 0.5 * (z0 + z1)]))
            geom.set("contype", "2")
            geom.set("conaffinity", "1")
            geom.set("condim", "4" if (uniform_cylinder or compliant_contact) else "6")
            geom.set("friction", _friction_text(bottle_friction))
            geom.set("margin", f"{object_contact_margin:.6g}")
            geom.set("gap", "0")
            geom.set("solref", _friction_text(object_contact_solref))
            geom.set("solimp", _friction_text(object_contact_solimp))
            geom.set("rgba", "0.1 0.4 0.9 0")
            collision_geom_names.append(geom_name)
            scene_geom_names.append(geom_name)

        grasp_pose = scene_object.get("grasp_pose")
        if grasp_pose is not None:
            grasp_site = ET.SubElement(body, "site")
            grasp_site.set("name", f"{body_name}_grasp_site")
            grasp_site.set("type", "sphere")
            grasp_site.set("size", "0.01")
            frame = str(grasp_pose.get("frame", "object")).lower()
            if frame == "object":
                local_grasp_pos = [float(v) for v in grasp_pose["position"]]
            elif frame == "world":
                local_grasp_pos = _world_to_local_point(object_pos, object_quat, grasp_pose["position"])
            else:
                raise ValueError(f"Unsupported grasp pose frame {frame!r} in scene metadata")
            grasp_site.set("pos", _triple_text(local_grasp_pos))
            grasp_site.set("rgba", "0.1 0.9 0.1 0.8")

        all_pad_geom_names = tuple(augment_cfg.get("all_pad_geom_names_override", ALL_PAD_GEOMS))
        for pad_name in all_pad_geom_names:
            for collision_geom_name in collision_geom_names:
                pair = ET.SubElement(contact, "pair")
                pair.set("geom1", pad_name)
                pair.set("geom2", collision_geom_name)
                pair.set("condim", "4" if (uniform_cylinder or compliant_contact) else "6")
                pair.set("friction", _friction_text(finger_friction))
                pair.set("margin", f"{object_contact_margin:.6g}")
                pair.set("gap", "0")
                pair.set("solref", _friction_text(pad_contact_solref))
                pair.set("solimp", _friction_text(pad_contact_solimp))

        for table_top_geom_name in table_top_geom_names:
            for collision_geom_name in collision_geom_names:
                pair = ET.SubElement(contact, "pair")
                pair.set("geom1", collision_geom_name)
                pair.set("geom2", table_top_geom_name)
                pair.set("condim", "4" if (uniform_cylinder or compliant_contact) else "6")
                pair.set("friction", _friction_text(bottle_friction))
                pair.set("solref", _friction_text(table_contact_solref))
                pair.set("solimp", _friction_text(table_contact_solimp))

    _set_floor_collision_mask(worldbody, table_friction)
    return tuple(scene_body_names), tuple(scene_geom_names)


def generate_grasp_scene(cfg) -> GeneratedGraspScene | None:
    augment_cfg = OmegaConf.select(cfg, "deploy.grasp_scene", default=None)
    if not augment_cfg or not augment_cfg.get("enabled", False):
        return None

    preset = str(augment_cfg.get("contact_preset", "stable"))
    if preset not in CONTACT_PRESETS:
        raise ValueError(f"Unknown contact preset '{preset}'. Expected one of {sorted(CONTACT_PRESETS)}")

    robot_xml = REPO_ROOT / cfg.robot.asset.asset_root / cfg.robot.asset.xml_file
    root = ET.parse(robot_xml).getroot()
    compiler = root.find("compiler")
    if compiler is not None:
        meshdir = compiler.attrib.get("meshdir")
        if meshdir:
            meshdir_path = Path(meshdir)
            if not meshdir_path.is_absolute():
                meshdir_path = robot_xml.parent / meshdir_path
            compiler.set("meshdir", str(meshdir_path.resolve()))
        else:
            compiler.set("meshdir", str(ROBOT_MESH_DIR.resolve()))

    worldbody = _merge_worldbodies(root)
    pad_surface_protrusion = float(augment_cfg.get("pad_surface_protrusion", 0.0034))
    pad_half_thickness = float(augment_cfg.get("pad_half_thickness", 0.0016))
    pad_contact_margin = float(augment_cfg.get("pad_contact_margin", 0.0006))
    preset_cfg = CONTACT_PRESETS[preset]
    finger_friction = tuple(
        float(v) for v in OmegaConf.select(augment_cfg, "finger_friction", default=list(preset_cfg["finger_friction"]))
    )

    # Runtime task scenes are merged XMLs (for example Task17's
    # ``scene_43dof.xml``), so the filename no longer identifies the embedded
    # robot. Detect the actual articulated G1 hand bodies; otherwise those
    # scenes silently miss the calibrated, link-attached physical finger pads.
    is_g1_hand = robot_xml.name == "g1_with_hand.xml" or (
        _has_body(worldbody, G1_WRIST_BODY_NAME)
        and _has_body(worldbody, G1_LEFT_WRIST_BODY_NAME)
        and _has_body(worldbody, "right_hand_thumb_0_link")
        and _has_body(worldbody, "left_hand_thumb_0_link")
    )
    if is_g1_hand:
        g1_pad_profile = str(augment_cfg.get("g1_thumb_pad_profile", "legacy"))
        _add_g1_finger_pad_colliders(
            root,
            finger_friction=finger_friction,
            pad_margin=pad_contact_margin,
            thumb_pad_profile=g1_pad_profile,
        )
        _add_wrist_gripper_reference_frames(_find_body(worldbody, G1_WRIST_BODY_NAME), side="right")
        _add_wrist_gripper_reference_frames(_find_body(worldbody, G1_LEFT_WRIST_BODY_NAME), side="left")
        _add_g1_groot_ego_camera(worldbody)
        all_pad_geom_names = G1_ALL_PAD_GEOMS
        if g1_pad_profile.strip().lower() == "task10_link_axis":
            all_pad_geom_names += (
                G1_RIGHT_PALM_PAD_GEOM,
                G1_LEFT_PALM_PAD_GEOM,
            )
        right_finger_pad_names = G1_RIGHT_THUMB_PAD_GEOMS + G1_RIGHT_FINGER_PAD_GEOMS
        left_finger_pad_names = G1_LEFT_THUMB_PAD_GEOMS + G1_LEFT_FINGER_PAD_GEOMS
    elif _has_body(worldbody, "op_r_base_link") and _has_body(worldbody, "op_l_base_link"):
        _add_finger_pad_colliders(
            root,
            finger_friction=finger_friction,
            surface_protrusion=pad_surface_protrusion,
            half_thickness=pad_half_thickness,
            pad_margin=pad_contact_margin,
        )
        _add_gripper_reference_frames(_find_body(worldbody, "op_r_base_link"), side="right")
        _add_gripper_reference_frames(_find_body(worldbody, "op_l_base_link"), side="left")
        all_pad_geom_names = ALL_PAD_GEOMS
        right_finger_pad_names = RIGHT_PAD_GEOMS
        left_finger_pad_names = LEFT_PAD_GEOMS
    else:
        all_pad_geom_names = ()
        right_finger_pad_names = ()
        left_finger_pad_names = ()

    augment_cfg["all_pad_geom_names_override"] = list(all_pad_geom_names)

    scene_body_names, scene_geom_names = _add_scene_from_metadata(root, worldbody, augment_cfg, preset_cfg)

    option = root.find("option")
    if option is None:
        option = ET.SubElement(root, "option")
    option.set("iterations", "120")
    option.set("ls_iterations", "80")
    # MuJoCo's no-slip post-solver can over-constrain passive articulated
    # scene joints when combined with elliptic cones, dense Jacobians and
    # native CCD (observed as an exactly immobile lever despite applied
    # torque).  Keep the historical default for existing grasp tasks, but
    # expose an explicit runtime override for articulated interactions.
    noslip_iterations = max(
        0,
        int(os.environ.get("GROOT_SPATIAL_GRASP_NOSLIP_ITERATIONS", "12")),
    )
    option.set("noslip_iterations", str(noslip_iterations))
    option.set("ccd_iterations", "100")
    option.set(
        "impratio",
        str(float(os.environ.get("GROOT_SPATIAL_GRASP_IMPRATIO", "12"))),
    )
    contact_cone = os.environ.get(
        "GROOT_SPATIAL_GRASP_CONE", "elliptic"
    ).strip().lower()
    if contact_cone not in {"elliptic", "pyramidal"}:
        raise ValueError(
            "GROOT_SPATIAL_GRASP_CONE must be 'elliptic' or 'pyramidal', "
            f"got {contact_cone!r}"
        )
    option.set("cone", contact_cone)
    option.set("jacobian", "dense")
    flag = option.find("flag")
    if flag is None:
        flag = ET.SubElement(option, "flag")
    flag.set("multiccd", "enable")
    flag.set("nativeccd", "enable")

    generated_xml = REPO_ROOT / "logs" / "grasp_scene"
    generated_xml.mkdir(parents=True, exist_ok=True)
    metadata_tag = "robot_only"
    scene_metadata_value = OmegaConf.select(augment_cfg, "scene_metadata", default=None)
    if scene_metadata_value:
        metadata_path = _resolve_repo_path(scene_metadata_value)
        digest = hashlib.sha1(str(metadata_path.resolve()).encode("utf-8")).hexdigest()[:12]
        metadata_tag = "_".join(
            [
                _filename_token(metadata_path.parent.name, max_len=32),
                _filename_token(metadata_path.stem, max_len=32),
                digest,
            ]
        )
    xml_path = generated_xml / f"{robot_xml.stem}_{metadata_tag}.xml"
    ET.indent(root)
    ET.ElementTree(root).write(xml_path, encoding="utf-8", xml_declaration=True)
    return GeneratedGraspScene(
        xml_path=xml_path,
        right_finger_pad_names=right_finger_pad_names,
        left_finger_pad_names=left_finger_pad_names,
        all_pad_geom_names=all_pad_geom_names,
        scene_geom_names=scene_geom_names,
        scene_body_names=scene_body_names,
    )
