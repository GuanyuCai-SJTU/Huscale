"""Scene and pose geometry for pure-physics round-trip tasks."""

import copy
import os
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation as sRot

from humanoidverse.deploy_gripper.reference_overrides import quat_normalize_wxyz
from humanoidverse.deploy_gripper.roundtrip_motion import wrap_to_pi_float


SHARED_TASK_CONNECTOR_TABLE_INFLATION_M = float(
    os.environ.get("G1_SHARED_TASK_CONNECTOR_INFLATION_M", "0.21")
)
SHARED_TASK_CONNECTOR_CLEARANCE_M = 0.035


def upright_error_deg_from_quaternion_wxyz(quaternion_wxyz: Any) -> float:
    quaternion = np.asarray(quaternion_wxyz, dtype=np.float64)
    if quaternion.shape != (4,) or not np.isfinite(quaternion).all():
        return float("inf")
    norm = float(np.linalg.norm(quaternion))
    if norm <= 1e-12:
        return float("inf")
    rotation = sRot.from_quat((quaternion / norm)[[1, 2, 3, 0]])
    local_z_world = rotation.apply(np.asarray([0.0, 0.0, 1.0], dtype=np.float64))
    cosine = float(np.clip(np.dot(local_z_world, [0.0, 0.0, 1.0]), -1.0, 1.0))
    return float(np.degrees(np.arccos(cosine)))


def table_facing_yaw_rad(
    metadata: dict[str, Any],
    table_name: str,
    root_position: Any,
) -> float:
    """Return the world yaw that faces a named table from a root position."""

    table = next(
        (
            item
            for item in metadata.get("tables", [])
            if str(item.get("name")) == str(table_name)
        ),
        None,
    )
    if not isinstance(table, dict):
        raise ValueError(f"table {table_name!r} is missing from scene metadata")
    table_position = np.asarray(table.get("position"), dtype=np.float64)
    root_position_np = np.asarray(root_position, dtype=np.float64)
    if table_position.shape[0] < 2 or root_position_np.shape[0] < 2:
        raise ValueError("table/root position must contain XY coordinates")
    delta = table_position[:2] - root_position_np[:2]
    if not np.isfinite(delta).all() or float(np.linalg.norm(delta)) < 1e-8:
        raise ValueError("cannot determine table-facing yaw from coincident positions")
    return float(np.arctan2(delta[1], delta[0]))


def project_root_xy_outside_inflated_tables(
    metadata: dict[str, Any],
    root_xy: Any,
    *,
    goal_xy: Any | None = None,
    inflation_m: float = 0.21,
    padding_m: float = 0.005,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Project a conservative route start to the nearest table exterior.

    A physically valid grasp stance can be a few millimetres inside the 2-D
    planner's robot-radius-plus-margin rectangle even though the MuJoCo robot
    is collision free.  The authored route should first move directly away
    from that table.  This helper changes only the route reference start; it
    never changes the live root or any physics state.
    """

    start = np.asarray(root_xy, dtype=np.float64)
    goal = None if goal_xy is None else np.asarray(goal_xy, dtype=np.float64)
    inflation = float(inflation_m)
    padding = float(padding_m)
    if (
        start.shape != (2,)
        or not np.isfinite(start).all()
        or (goal is not None and (goal.shape != (2,) or not np.isfinite(goal).all()))
        or not np.isfinite(inflation)
        or not np.isfinite(padding)
        or inflation < 0.0
        or padding <= 0.0
    ):
        raise ValueError("route-start projection requires finite XY and margins")

    # Use the planner's canonical table geometry, including authored yaw and
    # planning_padding_xy.  Reconstructing axis-aligned size boxes here caused
    # a connector to be considered clear by this helper but rejected by the
    # route planner when two interaction tables were close together.
    from humanoidverse.deploy_gripper.route_planner_2d import (
        scene_obstacles_from_metadata,
    )

    inflated_tables: list[dict[str, Any]] = []
    include_boxes = os.environ.get("G1_SHARED_TASK_CONNECTOR_INCLUDE_BOXES", "0") == "1"
    for obstacle in scene_obstacles_from_metadata(
        metadata,
        robot_z_min=-1.0e6,
        robot_z_max=1.0e6,
    ):
        if obstacle.source != "table" and not (
            include_boxes and obstacle.name.endswith("_open_box")
        ):
            continue
        expanded = obstacle.inflated(inflation)
        inflated_tables.append(
            {
                "name": str(expanded.name),
                "min": np.asarray([expanded.min_x, expanded.min_y]),
                "max": np.asarray([expanded.max_x, expanded.max_y]),
            }
        )

    def containing(point: np.ndarray) -> list[dict[str, Any]]:
        return [
            table
            for table in inflated_tables
            if bool(np.all(point >= table["min"]) and np.all(point <= table["max"]))
        ]

    blockers = containing(start)
    if not blockers:
        return start.copy(), {
            "applied": False,
            "original_root_xy": start.tolist(),
            "projected_root_xy": start.tolist(),
            "distance_m": 0.0,
            "inflated_table_names": [],
        }

    candidates: list[np.ndarray] = []
    for table in blockers:
        minimum = table["min"]
        maximum = table["max"]
        candidates.extend(
            [
                np.asarray([minimum[0] - padding, start[1]]),
                np.asarray([maximum[0] + padding, start[1]]),
                np.asarray([start[0], minimum[1] - padding]),
                np.asarray([start[0], maximum[1] + padding]),
            ]
        )
    free_candidates = [candidate for candidate in candidates if not containing(candidate)]
    if not free_candidates:
        raise ValueError("could not project route start outside overlapping tables")
    projected = min(
        free_candidates,
        key=lambda candidate: float(
            np.linalg.norm(candidate - start)
            + (0.0 if goal is None else np.linalg.norm(goal - candidate))
        ),
    )
    return projected, {
        "applied": True,
        "original_root_xy": start.tolist(),
        "projected_root_xy": projected.tolist(),
        "distance_m": float(np.linalg.norm(projected - start)),
        "inflated_table_names": [table["name"] for table in blockers],
        "selection_policy": (
            "nearest_safe_boundary"
            if goal is None
            else "minimum_escape_plus_next_goal_distance"
        ),
        "next_goal_xy": None if goal is None else goal.tolist(),
        "inflation_m": inflation,
        "padding_m": padding,
        "simulation_state_modified": False,
    }


def metadata_with_robot_on_opposite_table_side(
    metadata: dict[str, Any],
    table_name: str,
    *,
    target_object_name: str | None = None,
    seed_clearance_m: float = 0.6,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return an IK-only metadata copy seeded on the table's opposite side.

    The live robot pose is used to identify the side it approached from.  The
    copied pose is mirrored across the table on that same local axis so the IK
    solver selects a table-facing terminal root on the far side.  This helper
    never changes simulation state or Auto Route planning behavior.
    """

    cloned = copy.deepcopy(metadata)
    table = next(
        (
            item
            for item in cloned.get("tables", [])
            if str(item.get("name")) == str(table_name)
        ),
        None,
    )
    if not isinstance(table, dict):
        raise ValueError(f"table {table_name!r} is missing from scene metadata")
    root = cloned.get("robot_state", {}).get("root")
    if not isinstance(root, dict):
        raise ValueError("scene metadata is missing robot_state.root")
    table_position = np.asarray(table.get("position"), dtype=np.float64)
    table_size = np.asarray(table.get("size"), dtype=np.float64)
    root_position = np.asarray(root.get("position"), dtype=np.float64)
    if (
        table_position.shape != (3,)
        or table_size.shape != (3,)
        or root_position.shape != (3,)
        or not np.isfinite(table_position).all()
        or not np.isfinite(table_size).all()
        or not np.isfinite(root_position).all()
    ):
        raise ValueError("opposite-side IK seed requires finite table/root XYZ")
    table_quaternion = np.asarray(
        table.get("quaternion", [1.0, 0.0, 0.0, 0.0]), dtype=np.float64
    )
    if table_quaternion.shape != (4,) or float(np.linalg.norm(table_quaternion)) < 1e-12:
        raise ValueError("opposite-side IK seed requires a valid table quaternion")
    table_quaternion /= float(np.linalg.norm(table_quaternion))
    table_rotation = sRot.from_quat(table_quaternion[[1, 2, 3, 0]])
    live_local = table_rotation.inv().apply(root_position - table_position)
    approach_axis = int(np.argmax(np.abs(live_local[:2])))
    near_sign = 1.0 if float(live_local[approach_axis]) >= 0.0 else -1.0
    far_sign = -near_sign

    seed_local = np.zeros(3, dtype=np.float64)
    seed_local[2] = float(live_local[2])
    object_local = None
    if target_object_name:
        target_object = next(
            (
                item
                for item in cloned.get("scene_graph", {}).get("objects", [])
                if str(item.get("name")) == str(target_object_name)
            ),
            None,
        )
        if isinstance(target_object, dict):
            object_position = np.asarray(
                target_object.get("pose", {}).get("position"), dtype=np.float64
            )
            if object_position.shape == (3,) and np.isfinite(object_position).all():
                object_local = table_rotation.inv().apply(
                    object_position - table_position
                )
                seed_local[1 - approach_axis] = float(object_local[1 - approach_axis])
    seed_local[approach_axis] = far_sign * (
        0.5 * float(table_size[approach_axis])
        + max(0.1, float(seed_clearance_m))
    )
    seed_position = table_position + table_rotation.apply(seed_local)
    seed_yaw = table_facing_yaw_rad(cloned, table_name, seed_position)
    root["position"] = seed_position.tolist()
    root["quaternion"] = [
        float(np.cos(0.5 * seed_yaw)),
        0.0,
        0.0,
        float(np.sin(0.5 * seed_yaw)),
    ]
    summary = {
        "table_name": str(table_name),
        "target_object_name": target_object_name,
        "approach_axis": approach_axis,
        "near_sign": near_sign,
        "far_sign": far_sign,
        "live_root_position": root_position.tolist(),
        "ik_seed_root_position": seed_position.tolist(),
        "ik_seed_root_yaw_rad": seed_yaw,
        "target_object_table_local_position": (
            None if object_local is None else object_local.tolist()
        ),
        "simulation_state_modified": False,
        "auto_route_modified": False,
    }
    return cloned, summary


def object_center_supported_by_table(
    object_position: Any,
    table: dict[str, Any],
    *,
    xy_margin_m: float = 0.01,
    max_center_below_top_m: float = 0.03,
    max_center_above_top_m: float = 0.22,
) -> dict[str, Any]:
    """Check whether an upright or fallen object remains over a tabletop."""

    object_position_np = np.asarray(object_position, dtype=np.float64)
    table_position = np.asarray(table.get("position"), dtype=np.float64)
    table_size = np.asarray(table.get("size"), dtype=np.float64)
    if (
        object_position_np.shape != (3,)
        or table_position.shape != (3,)
        or table_size.shape != (3,)
        or not np.isfinite(object_position_np).all()
        or not np.isfinite(table_position).all()
        or not np.isfinite(table_size).all()
        or np.any(table_size <= 0.0)
    ):
        return {
            "success": False,
            "reason": "roundtrip destination table support geometry is invalid",
        }
    table_quaternion_wxyz = np.asarray(
        table.get("quaternion", [1.0, 0.0, 0.0, 0.0]), dtype=np.float64
    )
    if (
        table_quaternion_wxyz.shape != (4,)
        or not np.isfinite(table_quaternion_wxyz).all()
        or float(np.linalg.norm(table_quaternion_wxyz)) < 1e-12
    ):
        return {
            "success": False,
            "reason": "roundtrip destination table quaternion is invalid",
        }
    table_quaternion_wxyz /= float(np.linalg.norm(table_quaternion_wxyz))
    table_rotation = sRot.from_quat(table_quaternion_wxyz[[1, 2, 3, 0]])
    object_local = table_rotation.inv().apply(object_position_np - table_position)
    half_extents_xy = 0.5 * table_size[:2] + max(0.0, float(xy_margin_m))
    inside_xy = np.abs(object_local[:2]) <= half_extents_xy
    table_top_z = float(table_position[2] + 0.5 * table_size[2])
    center_height_above_top_m = float(object_position_np[2] - table_top_z)
    height_supported = bool(
        -max(0.0, float(max_center_below_top_m))
        <= center_height_above_top_m
        <= max(0.0, float(max_center_above_top_m))
    )
    success = bool(np.all(inside_xy) and height_supported)
    result = {
        "success": success,
        "verification_mode": "roundtrip_table_support",
        "table_name": str(table.get("name", "")),
        "table_position": table_position.tolist(),
        "table_size": table_size.tolist(),
        "object_position": object_position_np.tolist(),
        "object_table_local_position": object_local.tolist(),
        "inside_table_xy_axes": inside_xy.tolist(),
        "table_half_extents_xy_with_margin": half_extents_xy.tolist(),
        "table_top_z": table_top_z,
        "center_height_above_top_m": center_height_above_top_m,
        "height_supported": height_supported,
    }
    if not success:
        result["reason"] = (
            "released bottle is not supported by the destination table: "
            f"inside_xy={inside_xy.tolist()}, "
            f"center_height_above_top={center_height_above_top_m:.4f}m"
        )
    return result


def planned_auto_route_terminal_root_pose(
    constraints: Any,
) -> tuple[np.ndarray, float]:
    """Read the canonical scene-space root endpoint from Auto Route constraints."""

    entry = constraints[0] if isinstance(constraints, list) and constraints else constraints
    if not isinstance(entry, dict):
        raise ValueError("Auto Route constraints must contain a mapping entry")
    source = entry.get("source", {})
    if not isinstance(source, dict):
        raise ValueError("Auto Route constraints are missing source metadata")

    root_position = source.get("terminal_root_scene_position")
    root_yaw = source.get("terminal_yaw_scene_rad")
    planner = source.get("auto_route_planner", {})
    if root_position is None and isinstance(planner, dict):
        path_scene_xy = planner.get("path_scene_xy")
        if isinstance(path_scene_xy, list) and path_scene_xy:
            root_position = [*path_scene_xy[-1], 0.0]
    if root_yaw is None and isinstance(planner, dict):
        root_yaw = planner.get("goal_yaw_rad")

    root_position_np = np.asarray(root_position, dtype=np.float64)
    if root_position_np.shape == (2,):
        root_position_np = np.concatenate([root_position_np, [0.0]])
    if (
        root_position_np.shape != (3,)
        or not np.isfinite(root_position_np).all()
        or root_yaw is None
        or not np.isfinite(float(root_yaw))
    ):
        raise ValueError("Auto Route constraints contain no finite terminal root pose")
    return root_position_np, float(root_yaw)


def _table_planar_pose(
    metadata: dict[str, Any],
    table_name: str,
) -> tuple[np.ndarray, float]:
    table = next(
        (
            item
            for item in metadata.get("tables", [])
            if str(item.get("name")) == str(table_name)
        ),
        None,
    )
    if not isinstance(table, dict):
        raise ValueError(f"table {table_name!r} is missing from scene metadata")
    pose = table.get("pose", {}) if isinstance(table.get("pose"), dict) else {}
    position = np.asarray(
        pose.get("position", table.get("position")),
        dtype=np.float64,
    )
    if position.shape[0] < 2 or not np.isfinite(position[:2]).all():
        raise ValueError(f"table {table_name!r} has no finite XY position")

    yaw_value = pose.get("yaw_rad", table.get("yaw_rad"))
    if yaw_value is None:
        quaternion_wxyz = pose.get("quaternion", table.get("quaternion"))
        if quaternion_wxyz is None:
            yaw_value = 0.0
        else:
            quaternion_np = np.asarray(quaternion_wxyz, dtype=np.float64)
            if quaternion_np.shape != (4,) or not np.isfinite(quaternion_np).all():
                raise ValueError(f"table {table_name!r} has an invalid quaternion")
            yaw_value = float(
                sRot.from_quat(quaternion_np[[1, 2, 3, 0]]).as_euler("xyz")[2]
            )
    return position[:2], float(yaw_value)


def map_root_pose_between_tables(
    metadata: dict[str, Any],
    source_table_name: str,
    destination_table_name: str,
    source_root_position: Any,
    source_root_yaw_rad: float,
) -> tuple[np.ndarray, float]:
    """Map a planned root pose between table-local coordinate frames."""

    source_table_xy, source_table_yaw = _table_planar_pose(
        metadata, source_table_name
    )
    destination_table_xy, destination_table_yaw = _table_planar_pose(
        metadata, destination_table_name
    )
    source_root_np = np.asarray(source_root_position, dtype=np.float64)
    if source_root_np.shape != (3,) or not np.isfinite(source_root_np).all():
        raise ValueError("source root position must be a finite XYZ vector")

    source_rotation = np.asarray(
        [
            [np.cos(source_table_yaw), -np.sin(source_table_yaw)],
            [np.sin(source_table_yaw), np.cos(source_table_yaw)],
        ],
        dtype=np.float64,
    )
    destination_rotation = np.asarray(
        [
            [np.cos(destination_table_yaw), -np.sin(destination_table_yaw)],
            [np.sin(destination_table_yaw), np.cos(destination_table_yaw)],
        ],
        dtype=np.float64,
    )
    local_root_xy = source_rotation.T @ (source_root_np[:2] - source_table_xy)
    destination_root = source_root_np.copy()
    destination_root[:2] = destination_table_xy + destination_rotation @ local_root_xy
    local_root_yaw = wrap_to_pi_float(float(source_root_yaw_rad) - source_table_yaw)
    destination_root_yaw = wrap_to_pi_float(destination_table_yaw + local_root_yaw)
    return destination_root, destination_root_yaw


def exact_table_normal_facing_yaw_rad(
    metadata: dict[str, Any],
    table_name: str,
    root_position: Any,
) -> float:
    """Face the nearest table edge along its exact local surface normal."""

    table_xy, table_yaw = _table_planar_pose(metadata, table_name)
    root_position_np = np.asarray(root_position, dtype=np.float64)
    if root_position_np.shape[0] < 2 or not np.isfinite(root_position_np[:2]).all():
        raise ValueError("root position must contain finite XY coordinates")
    rotation = np.asarray(
        [
            [np.cos(table_yaw), -np.sin(table_yaw)],
            [np.sin(table_yaw), np.cos(table_yaw)],
        ],
        dtype=np.float64,
    )
    root_local_xy = rotation.T @ (root_position_np[:2] - table_xy)
    normal_axis = int(np.argmax(np.abs(root_local_xy)))
    outward_sign = 1.0 if float(root_local_xy[normal_axis]) >= 0.0 else -1.0
    inward_local = np.zeros(2, dtype=np.float64)
    inward_local[normal_axis] = -outward_sign
    inward_world = rotation @ inward_local
    return float(np.arctan2(inward_world[1], inward_world[0]))


def upright_tabletop_place_candidates(
    metadata: dict[str, Any],
    *,
    table_name: str,
    root_position: Any,
    object_size: Any,
    edge_margin_m: float = 0.06,
    release_clearance_m: float = 0.02,
) -> list[dict[str, Any]]:
    """Return safe upright bottle centers, ordered from easiest-looking to wider search.

    Candidate generation depends only on the achieved table-facing root and the
    tabletop bounds. Reachability is deliberately left to the fixed-root IK
    search performed after navigation.
    """

    table = next(
        (
            item
            for item in metadata.get("tables", [])
            if str(item.get("name")) == str(table_name)
        ),
        None,
    )
    if not isinstance(table, dict):
        raise ValueError(f"table {table_name!r} is missing from scene metadata")
    table_position = np.asarray(table.get("position"), dtype=np.float64)
    table_size = np.asarray(table.get("size"), dtype=np.float64)
    object_size_np = np.asarray(object_size, dtype=np.float64)
    root_position_np = np.asarray(root_position, dtype=np.float64)
    if any(
        value.shape != (3,) or not np.isfinite(value).all()
        for value in (table_position, table_size, object_size_np, root_position_np)
    ):
        raise ValueError("tabletop candidate search requires finite XYZ geometry")

    table_yaw = _table_planar_pose(metadata, table_name)[1]
    table_rotation = sRot.from_euler("z", table_yaw)
    root_local = table_rotation.inv().apply(root_position_np - table_position)
    normal_axis = int(np.argmax(np.abs(root_local[:2])))
    tangent_axis = 1 - normal_axis
    outward_sign = 1.0 if float(root_local[normal_axis]) >= 0.0 else -1.0
    safe_half = 0.5 * table_size[:2] - 0.5 * object_size_np[:2] - max(
        0.0, float(edge_margin_m)
    )
    if np.any(safe_half <= 0.0):
        raise ValueError("tabletop is too small for the requested bottle margin")

    # Prefer the near half of the tabletop and its centerline. The fixed-root
    # IK score below chooses the actual right/left-hand optimum from this grid.
    normal_values = outward_sign * safe_half[normal_axis] * np.asarray(
        [0.72, 0.45, 0.15, -0.20], dtype=np.float64
    )
    tangent_values = safe_half[tangent_axis] * np.asarray(
        [0.0, -0.35, 0.35, -0.70, 0.70], dtype=np.float64
    )
    support_z = float(table_position[2] + 0.5 * table_size[2] + 0.5 * object_size_np[2])
    candidates: list[dict[str, Any]] = []
    for normal_value in normal_values:
        for tangent_value in tangent_values:
            local = np.zeros(3, dtype=np.float64)
            local[normal_axis] = float(normal_value)
            local[tangent_axis] = float(tangent_value)
            support_position = table_position + table_rotation.apply(local)
            support_position[2] = support_z
            hover_position = support_position.copy()
            hover_position[2] += max(0.0, float(release_clearance_m))
            candidates.append(
                {
                    "support_object_position": support_position.tolist(),
                    "hover_object_position": hover_position.tolist(),
                    "table_local_xy": local[:2].tolist(),
                    "normal_axis": normal_axis,
                    "tangent_axis": tangent_axis,
                }
            )
    return candidates


def open_container_drop_candidates(
    metadata: dict[str, Any],
    *,
    container_name: str,
    object_size: Any,
    release_clearance_m: float = 0.04,
) -> list[dict[str, Any]]:
    """Return centered physical drop targets above a metadata-defined container."""
    container = next(
        (
            item
            for item in metadata.get("scene_graph", {}).get("objects", [])
            if str(item.get("name")) == str(container_name)
        ),
        None,
    )
    if not isinstance(container, dict):
        raise ValueError(f"open container {container_name!r} is missing from metadata")
    containment = container.get("containment")
    if not isinstance(containment, dict):
        raise ValueError(f"open container {container_name!r} has no containment bounds")
    lower = np.asarray(containment.get("min"), dtype=np.float64)
    upper = np.asarray(containment.get("max"), dtype=np.float64)
    object_size_np = np.asarray(object_size, dtype=np.float64)
    if (
        lower.shape != (3,)
        or upper.shape != (3,)
        or object_size_np.shape != (3,)
        or not np.isfinite(np.concatenate((lower, upper, object_size_np))).all()
        or np.any(upper <= lower)
    ):
        raise ValueError("container drop candidates require finite nonempty XYZ bounds")
    center_xy = 0.5 * (lower[:2] + upper[:2])
    safe_half = 0.5 * (upper[:2] - lower[:2]) - 0.5 * object_size_np[:2] - 0.01
    if np.any(safe_half <= 0.0):
        raise ValueError("open container is too small for the requested object")
    offsets = np.asarray(
        [
            [0.0, 0.0],
            [-0.25 * safe_half[0], 0.0],
            [0.25 * safe_half[0], 0.0],
            [0.0, -0.25 * safe_half[1]],
            [0.0, 0.25 * safe_half[1]],
        ],
        dtype=np.float64,
    )
    support_z = float(lower[2] + 0.5 * object_size_np[2])
    hover_z = float(upper[2] + 0.5 * object_size_np[2] + max(0.0, release_clearance_m))
    candidates: list[dict[str, Any]] = []
    for offset in offsets:
        xy = center_xy + offset
        candidates.append(
            {
                "support_object_position": [float(xy[0]), float(xy[1]), support_z],
                "hover_object_position": [float(xy[0]), float(xy[1]), hover_z],
                "container_name": str(container_name),
                "container_offset_xy": offset.tolist(),
            }
        )
    return candidates


def seed_roundtrip_return_place_ik_from_negative_x(
    metadata: dict[str, Any],
    *,
    table_name: str,
    target_position: Any,
    robot_standoff: float,
) -> dict[str, Any]:
    """Select table A's original operation side for the return-place IK goal."""

    seeded = copy.deepcopy(metadata)
    table = next(
        (item for item in seeded.get("tables", []) if str(item.get("name")) == str(table_name)),
        None,
    )
    if not isinstance(table, dict):
        raise ValueError(f"Round-trip return table {table_name!r} is missing from scene metadata")
    table_position = np.asarray(table.get("position"), dtype=np.float64)
    table_size = np.asarray(table.get("size"), dtype=np.float64)
    target_position_np = np.asarray(target_position, dtype=np.float64)
    root = seeded.setdefault("robot_state", {}).setdefault("root", {})
    current_root_position = np.asarray(root.get("position", [0.0, 0.0, 0.83]), dtype=np.float64)
    negative_x_probe = float(
        table_position[0]
        - 0.5 * table_size[0]
        - max(0.10, float(robot_standoff))
        - 0.20
    )
    root["position"] = [
        negative_x_probe,
        float(target_position_np[1]),
        float(current_root_position[2]),
    ]
    root["quaternion"] = [1.0, 0.0, 0.0, 0.0]
    return seeded


def seed_roundtrip_return_place_ik_from_near_table_side(
    metadata: dict[str, Any],
    *,
    table_name: str,
    source_table_name: str,
    target_position: Any,
    robot_standoff: float,
) -> dict[str, Any]:
    """Seed return placement on the destination side nearest the source table.

    This selects only the terminal IK family.  The live root still reaches the
    solved terminal pose through the ordinary collision-aware Auto Route.
    """

    seeded = copy.deepcopy(metadata)
    tables = {
        str(item.get("name")): item for item in seeded.get("tables", [])
    }
    table = tables.get(str(table_name))
    source_table = tables.get(str(source_table_name))
    if not isinstance(table, dict) or not isinstance(source_table, dict):
        raise ValueError(
            "Round-trip near-side IK seed requires both destination and source tables"
        )
    table_position = np.asarray(table.get("position"), dtype=np.float64)
    table_size = np.asarray(table.get("size"), dtype=np.float64)
    source_position = np.asarray(source_table.get("position"), dtype=np.float64)
    target_position_np = np.asarray(target_position, dtype=np.float64)
    if any(
        value.shape != (3,) or not np.isfinite(value).all()
        for value in (table_position, table_size, source_position, target_position_np)
    ):
        raise ValueError("Round-trip near-side IK seed requires finite XYZ table/target data")

    table_yaw = _table_planar_pose(seeded, table_name)[1]
    table_rotation = np.asarray(
        [
            [np.cos(table_yaw), -np.sin(table_yaw)],
            [np.sin(table_yaw), np.cos(table_yaw)],
        ],
        dtype=np.float64,
    )
    source_local_xy = table_rotation.T @ (source_position[:2] - table_position[:2])
    approach_axis = int(np.argmax(np.abs(source_local_xy)))
    approach_sign = 1.0 if float(source_local_xy[approach_axis]) >= 0.0 else -1.0
    target_local_xy = table_rotation.T @ (target_position_np[:2] - table_position[:2])
    seed_local_xy = target_local_xy.copy()
    seed_local_xy[approach_axis] = approach_sign * (
        0.5 * float(table_size[approach_axis])
        + max(0.10, float(robot_standoff))
        + 0.20
    )
    seed_world_xy = table_position[:2] + table_rotation @ seed_local_xy

    root = seeded.setdefault("robot_state", {}).setdefault("root", {})
    current_root_position = np.asarray(
        root.get("position", [0.0, 0.0, 0.83]), dtype=np.float64
    )
    seed_yaw = float(
        np.arctan2(
            table_position[1] - seed_world_xy[1],
            table_position[0] - seed_world_xy[0],
        )
    )
    root["position"] = [
        float(seed_world_xy[0]),
        float(seed_world_xy[1]),
        float(current_root_position[2]),
    ]
    root["quaternion"] = [
        float(np.cos(0.5 * seed_yaw)),
        0.0,
        0.0,
        float(np.sin(0.5 * seed_yaw)),
    ]
    return seeded


def select_roundtrip_return_place_position(
    metadata: dict[str, Any],
    *,
    table_name: str,
    source_table_name: str,
    nominal_position: Any,
    robot_position: Any,
    object_size: Any,
    edge_margin_m: float = 0.06,
    max_tangent_offset_m: float = 0.18,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Choose a safe upright return point that is natural from the live route.

    The return bottle does not need to hit a semantic marker: it only needs to
    finish upright on the first table.  Keep the point on the table side nearest
    the source table, then choose the tangent half away from the source table
    so the mandatory final straight corridor is not pinched between the two
    obstacles.  This changes only the planning target; it never teleports or
    constrains the physical bottle.
    """

    tables = {str(item.get("name")): item for item in metadata.get("tables", [])}
    table = tables.get(str(table_name))
    source_table = tables.get(str(source_table_name))
    if not isinstance(table, dict) or not isinstance(source_table, dict):
        raise ValueError("adaptive return placement requires both task tables")

    table_position = np.asarray(table.get("position"), dtype=np.float64)
    table_size = np.asarray(table.get("size"), dtype=np.float64)
    source_position = np.asarray(source_table.get("position"), dtype=np.float64)
    nominal_position_np = np.asarray(nominal_position, dtype=np.float64)
    robot_position_np = np.asarray(robot_position, dtype=np.float64)
    object_size_np = np.asarray(object_size, dtype=np.float64)
    if any(
        value.shape != (3,) or not np.isfinite(value).all()
        for value in (
            table_position,
            table_size,
            source_position,
            nominal_position_np,
            robot_position_np,
            object_size_np,
        )
    ):
        raise ValueError("adaptive return placement requires finite XYZ geometry")
    if np.any(table_size <= 0.0) or np.any(object_size_np <= 0.0):
        raise ValueError("adaptive return placement requires positive object/table sizes")

    table_quaternion_wxyz = quat_normalize_wxyz(
        table.get("quaternion", [1.0, 0.0, 0.0, 0.0])
    )
    table_rotation = sRot.from_quat(
        np.asarray(table_quaternion_wxyz, dtype=np.float64)[[1, 2, 3, 0]]
    )
    source_local = table_rotation.inv().apply(source_position - table_position)
    robot_local = table_rotation.inv().apply(robot_position_np - table_position)
    nominal_local = table_rotation.inv().apply(nominal_position_np - table_position)
    approach_axis = int(np.argmax(np.abs(source_local[:2])))
    tangent_axis = 1 - approach_axis
    approach_sign = 1.0 if float(source_local[approach_axis]) >= 0.0 else -1.0

    safe_half_xy = (
        0.5 * table_size[:2]
        - 0.5 * object_size_np[:2]
        - max(0.0, float(edge_margin_m))
    )
    if np.any(safe_half_xy <= 0.0):
        raise ValueError("adaptive return placement has no edge-safe tabletop area")

    selected_local = nominal_local.copy()
    # Use the near-side edge-safe band so the IK root can remain outside the
    # collision envelope instead of being pulled to the minimum clearance.
    selected_local[approach_axis] = approach_sign * safe_half_xy[approach_axis]
    tangent_limit = min(
        float(safe_half_xy[tangent_axis]),
        max(0.0, float(max_tangent_offset_m)),
    )
    source_tangent = float(source_local[tangent_axis])
    if abs(source_tangent) > 1e-8:
        selected_local[tangent_axis] = float(
            -np.sign(source_tangent) * tangent_limit
        )
        tangent_selection_mode = "away_from_source_table_corridor"
    else:
        selected_local[tangent_axis] = float(
            np.clip(robot_local[tangent_axis], -tangent_limit, tangent_limit)
        )
        tangent_selection_mode = "aligned_with_live_route"
    selected_world = table_position + table_rotation.apply(selected_local)
    # A table entry describes its box center.  Preserve the nominal bottle
    # center height; only the safe tabletop XY is selected adaptively.
    selected_world[2] = nominal_position_np[2]
    summary = {
        "mode": "live_route_edge_safe_tabletop",
        "table_name": str(table_name),
        "source_table_name": str(source_table_name),
        "approach_axis": approach_axis,
        "tangent_axis": tangent_axis,
        "approach_sign": approach_sign,
        "edge_margin_m": float(edge_margin_m),
        "max_tangent_offset_m": float(max_tangent_offset_m),
        "tangent_selection_mode": tangent_selection_mode,
        "safe_half_xy": safe_half_xy.tolist(),
        "robot_position": robot_position_np.tolist(),
        "robot_table_local_xy": robot_local[:2].tolist(),
        "nominal_position": nominal_position_np.tolist(),
        "nominal_table_local_xy": nominal_local[:2].tolist(),
        "selected_position": selected_world.tolist(),
        "selected_table_local_xy": selected_local[:2].tolist(),
        "simulation_state_modified": False,
        "physical_object_modified": False,
    }
    return selected_world, summary


def transport_gripper_pose_for_object_target(
    object_position: Any,
    object_quaternion_wxyz: Any,
    relative_position: Any,
    relative_quaternion_wxyz: Any,
) -> tuple[np.ndarray, np.ndarray]:
    """Invert the active gripper-to-object weld for an exact object target pose."""

    object_position_np = np.asarray(object_position, dtype=np.float64)
    object_quaternion_np = np.asarray(object_quaternion_wxyz, dtype=np.float64)
    relative_position_np = np.asarray(relative_position, dtype=np.float64)
    relative_quaternion_np = np.asarray(relative_quaternion_wxyz, dtype=np.float64)
    if object_position_np.shape != (3,) or relative_position_np.shape != (3,):
        raise ValueError("Transport positions must each contain three values")
    if object_quaternion_np.shape != (4,) or relative_quaternion_np.shape != (4,):
        raise ValueError("Transport quaternions must each contain four values")
    if not all(
        np.isfinite(value).all()
        for value in (
            object_position_np,
            object_quaternion_np,
            relative_position_np,
            relative_quaternion_np,
        )
    ):
        raise ValueError("Transport target pose contains non-finite values")
    object_quaternion_np = np.asarray(quat_normalize_wxyz(object_quaternion_np), dtype=np.float64)
    relative_quaternion_np = np.asarray(quat_normalize_wxyz(relative_quaternion_np), dtype=np.float64)
    object_rotation = sRot.from_quat(object_quaternion_np[[1, 2, 3, 0]])
    relative_rotation = sRot.from_quat(relative_quaternion_np[[1, 2, 3, 0]])
    gripper_rotation = object_rotation * relative_rotation.inv()
    gripper_position = object_position_np - gripper_rotation.apply(relative_position_np)
    gripper_quaternion_xyzw = gripper_rotation.as_quat()
    return gripper_position, gripper_quaternion_xyzw[[3, 0, 1, 2]]
