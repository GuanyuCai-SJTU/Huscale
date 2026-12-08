"""Shared fitted physical collision geometry for the articulated G1 hand.

The boxes in this module are rigidly attached to individual rendered finger
links and lie inside their measured mesh bounds.  They improve MuJoCo contact
manifold continuity without adding forces, constraints, state feedback, or
runtime pose correction.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
import xml.etree.ElementTree as ET

from humanoidverse.deploy_gripper.bottle_grasp_profile import (
    BOTTLE_CONTACT,
    PAD_CONTACT_SOLIMP,
    PAD_CONTACT_SOLREF,
)
from humanoidverse.deploy_gripper.g1_hand_kinematics import (
    is_g1_thumb_opposition_joint,
)


G1_FITTED_LINK_AXIS_PAD_COLLIDER_SPECS = {
    "g1_right_thumb_pad_0": ("right_hand_thumb_0_link", (0.009, 0.0162, 0.0), (0.004, 0.0174, 0.010)),
    "g1_right_thumb_pad_1": ("right_hand_thumb_1_link", (0.015, 0.0274, 0.0), (0.0045, 0.0314, 0.010)),
    "g1_right_thumb_pad_2": ("right_hand_thumb_2_link", (0.006, 0.0308, 0.0), (0.003, 0.0348, 0.010)),
    "g1_right_index_pad_0": ("right_hand_index_0_link", (0.0274, 0.015, 0.0), (0.0314, 0.0045, 0.010)),
    "g1_right_index_pad_1": ("right_hand_index_1_link", (0.0308, 0.006, 0.0), (0.0348, 0.003, 0.010)),
    "g1_right_middle_pad_0": ("right_hand_middle_0_link", (0.0274, 0.015, 0.0), (0.0314, 0.0045, 0.010)),
    "g1_right_middle_pad_1": ("right_hand_middle_1_link", (0.0308, 0.006, 0.0), (0.0348, 0.003, 0.010)),
    "g1_left_thumb_pad_0": ("left_hand_thumb_0_link", (0.009, -0.0162, 0.0), (0.004, 0.0174, 0.010)),
    "g1_left_thumb_pad_1": ("left_hand_thumb_1_link", (0.015, -0.0274, 0.0), (0.0045, 0.0314, 0.010)),
    "g1_left_thumb_pad_2": ("left_hand_thumb_2_link", (0.006, -0.0308, 0.0), (0.003, 0.0348, 0.010)),
    "g1_left_index_pad_0": ("left_hand_index_0_link", (0.0274, -0.015, 0.0), (0.0314, 0.0045, 0.010)),
    "g1_left_index_pad_1": ("left_hand_index_1_link", (0.0308, -0.006, 0.0), (0.0348, 0.003, 0.010)),
    "g1_left_middle_pad_0": ("left_hand_middle_0_link", (0.0274, -0.015, 0.0), (0.0314, 0.0045, 0.010)),
    "g1_left_middle_pad_1": ("left_hand_middle_1_link", (0.0308, -0.006, 0.0), (0.0348, 0.003, 0.010)),
}

# The rendered Dex3 meshes include material around the next hinge and therefore
# overlap their child link's local workspace.  Using those full mesh bounds as
# collision boxes lets both parent and child drive the same bottle patch while
# the joint curls.  This variant leaves a 2 mm clearance on each side of every
# child hinge; terminal links retain their measured-mesh bounds.
G1_JOINT_BOUNDED_LINK_AXIS_PAD_COLLIDER_SPECS = dict(
    G1_FITTED_LINK_AXIS_PAD_COLLIDER_SPECS
)
G1_JOINT_BOUNDED_LINK_AXIS_PAD_COLLIDER_SPECS.update(
    {
        "g1_right_thumb_pad_0": (
            "right_hand_thumb_0_link", (0.009, 0.0123, 0.0), (0.004, 0.0103, 0.010)
        ),
        "g1_right_thumb_pad_1": (
            "right_hand_thumb_1_link", (0.015, 0.0264, 0.0), (0.0045, 0.0244, 0.010)
        ),
        "g1_right_index_pad_0": (
            "right_hand_index_0_link", (0.0264, 0.015, 0.0), (0.0244, 0.0045, 0.010)
        ),
        "g1_right_middle_pad_0": (
            "right_hand_middle_0_link", (0.0264, 0.015, 0.0), (0.0244, 0.0045, 0.010)
        ),
        "g1_left_thumb_pad_0": (
            "left_hand_thumb_0_link", (0.009, -0.0123, 0.0), (0.004, 0.0103, 0.010)
        ),
        "g1_left_thumb_pad_1": (
            "left_hand_thumb_1_link", (0.015, -0.0264, 0.0), (0.0045, 0.0244, 0.010)
        ),
        "g1_left_index_pad_0": (
            "left_hand_index_0_link", (0.0264, -0.015, 0.0), (0.0244, 0.0045, 0.010)
        ),
        "g1_left_middle_pad_0": (
            "left_hand_middle_0_link", (0.0264, -0.015, 0.0), (0.0244, 0.0045, 0.010)
        ),
    }
)

G1_FITTED_PALM_COLLIDER_SPECS = {
    "right": (
        "right_wrist_yaw_link",
        "right_hand_palm_link",
        "g1_right_palm_native_collision",
        "g1_right_palm_pad",
        (0.0966, -0.0030, 0.0),
        (0.0530, 0.0210, 0.0400),
    ),
    "left": (
        "left_wrist_yaw_link",
        "left_hand_palm_link",
        "g1_left_palm_native_collision",
        "g1_left_palm_pad",
        (0.0966, 0.0030, 0.0),
        (0.0530, 0.0210, 0.0400),
    ),
}


@dataclass(frozen=True)
class G1CompactFistProfile:
    """Ordinary joint-reference fist whose proximal links remain exposed."""

    proximal_fraction: float
    distal_fraction: float
    thumb_fraction: float
    close_frames_at_30fps: int


# Task18/Task19 use a true mechanical-limit fist. Thumb joint 0 is the
# opposition/rotation axis and remains at the open reference; all flexion axes
# (thumb 1/2 and index/middle 0/1) reach their configured mechanical limits.
G1_COMPACT_TOP_PRESS_FIST = G1CompactFistProfile(
    proximal_fraction=1.0,
    distal_fraction=1.0,
    thumb_fraction=1.0,
    close_frames_at_30fps=45,
)

G1_LEFT_MECHANICAL_FIST_JOINT_POSITIONS = {
    "left_hand_thumb_0_joint": 0.0,
    "left_hand_thumb_1_joint": 1.0472,
    "left_hand_thumb_2_joint": 2.0944,
    "left_hand_middle_0_joint": -1.8326,
    "left_hand_middle_1_joint": -2.0944,
    "left_hand_index_0_joint": -1.8326,
    "left_hand_index_1_joint": -2.0944,
}


def compact_top_press_fist_joint_positions(
    *,
    closure_alpha: float = 1.0,
    profile: G1CompactFistProfile = G1_COMPACT_TOP_PRESS_FIST,
) -> dict[str, float]:
    """Return left-hand qpos for a time-authored compact fist reference."""
    alpha = min(1.0, max(0.0, float(closure_alpha)))
    result: dict[str, float] = {}
    for joint_name, closed_position in G1_LEFT_MECHANICAL_FIST_JOINT_POSITIONS.items():
        if is_g1_thumb_opposition_joint(joint_name):
            # Thumb opposition remains at the open/default reference.  Only
            # thumb joints 1 and 2 curl inward during fist closure.
            result[joint_name] = 0.0
            continue
        if "_thumb_" in joint_name:
            fraction = profile.thumb_fraction
        elif "_hand_index_0_" in joint_name or "_hand_middle_0_" in joint_name:
            fraction = profile.proximal_fraction
        else:
            fraction = profile.distal_fraction
        result[joint_name] = alpha * float(fraction) * float(closed_position)
    return result


def _fmt(values: Iterable[float]) -> str:
    return " ".join(f"{float(value):.9g}" for value in values)


def _find_body(root: ET.Element, body_name: str) -> ET.Element:
    body = next(
        (item for item in root.iter("body") if item.get("name") == body_name),
        None,
    )
    if body is None:
        raise ValueError(f"Missing G1 hand body {body_name!r}")
    return body


def configure_fitted_g1_finger_contacts(
    root: ET.Element,
    *,
    sides: Iterable[str] = ("left",),
    digits: Iterable[str] = ("index", "middle"),
    primitive_type: str = "box",
    joint_bounded: bool = False,
    contact_solref: Iterable[float] = PAD_CONTACT_SOLREF,
    contact_solimp: Iterable[float] = PAD_CONTACT_SOLIMP,
) -> dict[str, object]:
    """Replace selected native meshes with one fitted primitive per phalanx.

    ``ellipsoid`` is useful for cylindrical objects: unlike a box it has no
    corners at which MuJoCo's contact manifold can abruptly exchange three
    coplanar contacts for a different set while the finger curls.  The
    primitive remains rigidly attached to the real articulated link and uses
    the same measured link-local bounds; this changes contact geometry only.
    """
    normalized_sides = tuple(dict.fromkeys(str(side).strip().lower() for side in sides))
    normalized_digits = tuple(
        dict.fromkeys(str(digit).strip().lower() for digit in digits)
    )
    normalized_primitive_type = str(primitive_type).strip().lower()
    if not normalized_sides or any(side not in {"left", "right"} for side in normalized_sides):
        raise ValueError(f"Unsupported G1 hand sides: {normalized_sides}")
    if not normalized_digits or any(
        digit not in {"thumb", "index", "middle"} for digit in normalized_digits
    ):
        raise ValueError(f"Unsupported G1 hand digits: {normalized_digits}")
    if normalized_primitive_type not in {"box", "ellipsoid"}:
        raise ValueError(
            "Fitted G1 finger primitive must be 'box' or 'ellipsoid', got "
            f"{primitive_type!r}"
        )

    collider_specs = (
        G1_JOINT_BOUNDED_LINK_AXIS_PAD_COLLIDER_SPECS
        if bool(joint_bounded)
        else G1_FITTED_LINK_AXIS_PAD_COLLIDER_SPECS
    )
    fitted_names: list[str] = []
    disabled_native_names: list[str] = []
    for geom_name, (body_name, position, half_size) in (
        collider_specs.items()
    ):
        if not any(body_name.startswith(f"{side}_hand_") for side in normalized_sides):
            continue
        if not any(f"_hand_{digit}_" in body_name for digit in normalized_digits):
            continue
        body = _find_body(root, body_name)
        if any(geom.get("name") == geom_name for geom in body.findall("geom")):
            fitted_names.append(geom_name)
            continue

        physical_geoms = [
            geom
            for geom in body.findall("geom")
            if int(geom.get("group", "0")) == 0
            and not (
                geom.get("contype") == "0"
                and geom.get("conaffinity") == "0"
            )
        ]
        if len(physical_geoms) != 1:
            raise ValueError(
                f"Expected one active native collider on {body_name}, "
                f"found {len(physical_geoms)}"
            )
        native = physical_geoms[0]
        native.set("contype", "0")
        native.set("conaffinity", "0")
        disabled_native_names.append(body_name)

        geom = ET.SubElement(
            body,
            "geom",
            {
                "name": geom_name,
                "type": normalized_primitive_type,
                "pos": _fmt(position),
                "size": _fmt(half_size),
                "contype": "1",
                "conaffinity": "1",
                "condim": str(BOTTLE_CONTACT.native_hand_condim),
                "density": "0",
                "friction": _fmt(BOTTLE_CONTACT.finger_friction),
                "margin": str(BOTTLE_CONTACT.native_hand_margin_m),
                "gap": "0",
                "solref": _fmt(contact_solref),
                "solimp": _fmt(contact_solimp),
                "rgba": "0.75 0.75 0.75 0",
            },
        )
        if geom.get("name") != geom_name:
            raise AssertionError(geom_name)
        fitted_names.append(geom_name)

    expected_count = sum(
        1
        for _, (body_name, _, _) in collider_specs.items()
        if any(body_name.startswith(f"{side}_hand_") for side in normalized_sides)
        and any(f"_hand_{digit}_" in body_name for digit in normalized_digits)
    )
    if len(fitted_names) != expected_count:
        raise ValueError(
            f"Expected {expected_count} fitted finger colliders, "
            f"configured {len(fitted_names)}"
        )
    return {
        "schema": "g1_fitted_link_axis_contacts_v1",
        "mode": "fitted_link_axis",
        "primitive_type": normalized_primitive_type,
        "joint_bounded": bool(joint_bounded),
        "sides": list(normalized_sides),
        "digits": list(normalized_digits),
        "fitted_geom_names": fitted_names,
        "disabled_native_body_names": disabled_native_names,
        "runtime_compensation": False,
    }


def configure_native_g1_finger_contacts(
    root: ET.Element,
    *,
    sides: Iterable[str] = ("left",),
    digits: Iterable[str] = ("index", "middle"),
) -> dict[str, object]:
    """Retain and name the original rendered-mesh collision manifolds.

    This is the physical rollback counterpart to the fitted-link profile.  It
    does not add geometry or change contact parameters; it only verifies that
    every selected articulated finger link has exactly one active native mesh
    collider and gives unnamed colliders deterministic diagnostic names.
    """
    normalized_sides = tuple(dict.fromkeys(str(side).strip().lower() for side in sides))
    normalized_digits = tuple(
        dict.fromkeys(str(digit).strip().lower() for digit in digits)
    )
    if not normalized_sides or any(side not in {"left", "right"} for side in normalized_sides):
        raise ValueError(f"Unsupported G1 hand sides: {normalized_sides}")
    if not normalized_digits or any(
        digit not in {"thumb", "index", "middle"} for digit in normalized_digits
    ):
        raise ValueError(f"Unsupported G1 hand digits: {normalized_digits}")

    active_native_names: list[str] = []
    active_native_bodies: list[str] = []
    for side in normalized_sides:
        for digit in normalized_digits:
            for link_index in (0, 1):
                body_name = f"{side}_hand_{digit}_{link_index}_link"
                body = _find_body(root, body_name)
                active_meshes = [
                    geom
                    for geom in body.findall("geom")
                    if geom.get("mesh")
                    and int(geom.get("group", "0")) == 0
                    and not (
                        geom.get("contype") == "0"
                        and geom.get("conaffinity") == "0"
                    )
                ]
                if len(active_meshes) != 1:
                    raise ValueError(
                        f"Expected one active native mesh collider on {body_name}, "
                        f"found {len(active_meshes)}"
                    )
                geom = active_meshes[0]
                geom_name = geom.get("name") or f"g1_{side}_{digit}_{link_index}_native_collision"
                geom.set("name", geom_name)
                active_native_names.append(geom_name)
                active_native_bodies.append(body_name)
    return {
        "schema": "g1_native_rendered_mesh_contacts_v1",
        "mode": "native_mesh",
        "sides": list(normalized_sides),
        "digits": list(normalized_digits),
        "active_native_geom_names": active_native_names,
        "active_native_body_names": active_native_bodies,
        "fitted_geom_names": [],
        "disabled_native_body_names": [],
        "contact_parameters_changed": False,
        "runtime_compensation": False,
    }


def configure_fitted_g1_palm_contact(
    root: ET.Element,
    *,
    side: str,
    contact_solref: Iterable[float] = PAD_CONTACT_SOLREF,
    contact_solimp: Iterable[float] = PAD_CONTACT_SOLIMP,
) -> dict[str, object]:
    """Replace the non-convex physical palm mesh with one fitted box.

    The palm is authored on the wrist-yaw body in Unitree's MJCF rather than
    on a separate ``*_hand_palm_link`` body.  Naming both the disabled native
    mesh and fitted primitive makes runtime collision ownership auditable.
    """
    normalized_side = str(side).strip().lower()
    if normalized_side not in G1_FITTED_PALM_COLLIDER_SPECS:
        raise ValueError(f"Unsupported G1 palm side: {side!r}")
    (
        wrist_body_name,
        palm_mesh_name,
        native_geom_name,
        fitted_geom_name,
        position,
        half_size,
    ) = G1_FITTED_PALM_COLLIDER_SPECS[normalized_side]
    wrist = _find_body(root, wrist_body_name)
    native_candidates = [
        geom
        for geom in wrist.findall("geom")
        if geom.get("mesh") == palm_mesh_name
        and int(geom.get("group", "0")) == 0
    ]
    if len(native_candidates) != 1:
        raise ValueError(
            f"Expected one physical {normalized_side} palm mesh on "
            f"{wrist_body_name}, found {len(native_candidates)}"
        )
    native = native_candidates[0]
    native.set("name", native_geom_name)
    native.set("contype", "0")
    native.set("conaffinity", "0")

    existing = next(
        (geom for geom in wrist.findall("geom") if geom.get("name") == fitted_geom_name),
        None,
    )
    if existing is None:
        existing = ET.SubElement(wrist, "geom")
    existing.attrib.update(
        {
            "name": fitted_geom_name,
            "type": "box",
            "pos": _fmt(position),
            "size": _fmt(half_size),
            "contype": "1",
            "conaffinity": "1",
            "condim": str(BOTTLE_CONTACT.native_hand_condim),
            "density": "0",
            "friction": _fmt(BOTTLE_CONTACT.finger_friction),
            "margin": str(BOTTLE_CONTACT.native_hand_margin_m),
            "gap": "0",
            "solref": _fmt(contact_solref),
            "solimp": _fmt(contact_solimp),
            "rgba": "0.75 0.75 0.75 0",
        }
    )
    return {
        "schema": "g1_fitted_palm_contact_v1",
        "side": normalized_side,
        "wrist_body_name": wrist_body_name,
        "disabled_native_geom_name": native_geom_name,
        "fitted_geom_name": fitted_geom_name,
        "runtime_compensation": False,
    }
