"""Dense whole-body IK solving, interpolation, and foot safety checks."""


from __future__ import annotations

import copy
import contextvars
import functools
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Any, Iterable
import xml.etree.ElementTree as ET

import joblib
import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation, Slerp
from humanoidverse.deploy_gripper.reference_posture import pitch_only_error


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.g1_motion_layout import (  # noqa: E402
    POLICY_DOF_NAMES,
    VLA_PICKER_DOF_INDEX,
    VLA_PICKER_DOF_NAMES,
    WRIST_DOF_NAMES,
    _build_pose_aa,
    _split_full_dof,
)
from scripts.retarget_npz_to_motionlib_pkl import (  # noqa: E402
    find_foot_geom_ids,
    geom_world_bottom_z,
)

from scripts.g1_interactive_ik_project import *  # noqa: F401,F403
from scripts.g1_interactive_ik_project import (
    _free_joint_address, _named_joint_qpos_address,
)

from scripts.g1_interactive_ik_scene_assets import *  # noqa: F401,F403


_MJCF_MODEL_CACHE: contextvars.ContextVar[dict[str, mujoco.MjModel] | None] = (
    contextvars.ContextVar("g1_ik_mjcf_model_cache", default=None)
)


def reuse_mjcf_models_during_call(function):
    """Reuse immutable MJCF models only within one top-level planning call."""

    @functools.wraps(function)
    def wrapped(*args, **kwargs):
        existing = _MJCF_MODEL_CACHE.get()
        if existing is not None:
            return function(*args, **kwargs)
        token = _MJCF_MODEL_CACHE.set({})
        try:
            return function(*args, **kwargs)
        finally:
            _MJCF_MODEL_CACHE.reset(token)

    return wrapped


def _load_mjcf_model(path: str | Path) -> mujoco.MjModel:
    """Load a private IK workspace with scene contact computation disabled.

    Foot/ground geometry and masks remain available for support validation.
    Physical rollout models are loaded separately and retain real contacts.
    """

    resolved = str(Path(path).expanduser().resolve())
    cache = _MJCF_MODEL_CACHE.get()
    model = None if cache is None else cache.get(resolved)
    if model is None:
        model = mujoco.MjModel.from_xml_path(resolved)
        model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
        if cache is not None:
            cache[resolved] = model
    return model


def _kinematic_reference_writer(model: mujoco.MjModel, data: mujoco.MjData):
    """FK-only residual workspace; never use on a physical simulation's data.

    Matches apply_reference's qpos construction exactly. Residuals consume only
    body/site/geom poses. Full mj_forward remains in postsolve safety checks.
    """
    root_adr = _free_joint_address(model)
    addresses = np.asarray([
        _named_joint_qpos_address(model, name) for name in VLA_PICKER_DOF_NAMES
    ], dtype=np.int64)

    def apply(*, root_position, root_quaternion_wxyz, full_dof):
        data.qpos[:] = model.qpos0
        data.qvel[:] = 0.0
        data.qpos[root_adr:root_adr + 3] = np.asarray(root_position, dtype=np.float64)
        data.qpos[root_adr + 3:root_adr + 7] = normalize_wxyz(root_quaternion_wxyz)
        data.qpos[addresses] = np.asarray(full_dof, dtype=np.float64).reshape(len(addresses))
        mujoco.mj_kinematics(model, data)
    return apply


def _batch_frame_pose_reader(model, data, bindings):
    """Resolve immutable frame IDs once; batch the same SO(3) conversion.

    Matrix validity checks and quaternion normalization remain enabled. Local
    point matmuls retain their scalar order to preserve finite differences.
    """
    frames = []
    for binding in bindings:
        kind, name = str(binding["kind"]), str(binding["name"])
        if kind in {"body", "site"}:
            object_type = mujoco.mjtObj.mjOBJ_BODY if kind == "body" else mujoco.mjtObj.mjOBJ_SITE
            frame_id = mujoco.mj_name2id(model, object_type, name)
            if frame_id < 0:
                raise ValueError(f"MJCF is missing {kind} {name!r}")
            position = data.xpos[frame_id] if kind == "body" else data.site_xpos[frame_id]
            rotation = data.xmat[frame_id] if kind == "body" else data.site_xmat[frame_id]
        elif kind == "mesh_geom":
            frame_id = next((i for i in range(model.ngeom)
                            if model.geom_type[i] == mujoco.mjtGeom.mjGEOM_MESH
                            and mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_MESH,
                                                 int(model.geom_dataid[i])) == name), -1)
            if frame_id < 0:
                raise ValueError(f"MJCF is missing mesh geom {name!r}")
            position, rotation = data.geom_xpos[frame_id], data.geom_xmat[frame_id]
        else:
            raise ValueError(f"Unsupported frame kind {kind!r}")
        frames.append((position, rotation.reshape(3, 3),
                       np.asarray(binding.get("local_position", [0, 0, 0]), dtype=np.float64)))

    def read():
        if not frames:
            return []
        quaternions = Rotation.from_matrix(np.asarray([f[1] for f in frames])).as_quat()
        return [(position.copy() + rotation @ local, normalize_wxyz(quat[[3, 0, 1, 2]]))
                for (position, rotation, local), quat in zip(frames, quaternions)]
    return read


def _rotation_residual(target_wxyz: Any, actual_wxyz: Any) -> np.ndarray:
    target = normalize_wxyz(target_wxyz)
    actual = normalize_wxyz(actual_wxyz)
    return (
        Rotation.from_quat(target[[1, 2, 3, 0]])
        * Rotation.from_quat(actual[[1, 2, 3, 0]]).inv()
    ).as_rotvec()


def _so3_left_jacobian_inverse(rotation_vector: Any) -> np.ndarray:
    vector = np.asarray(rotation_vector, dtype=np.float64).reshape(3)
    theta = float(np.linalg.norm(vector))
    skew = np.asarray(
        [
            [0.0, -vector[2], vector[1]],
            [vector[2], 0.0, -vector[0]],
            [-vector[1], vector[0], 0.0],
        ],
        dtype=np.float64,
    )
    theta_squared = theta * theta
    if theta < 1.0e-7:
        beta = (1.0 / 12.0) * (
            1.0
            + theta_squared
            / 60.0
            * (1.0 + theta_squared / 42.0)
        )
    else:
        beta = (1.0 / theta_squared) * (
            1.0
            - theta
            * math.sin(theta)
            / (2.0 * (1.0 - math.cos(theta)))
        )
    return np.eye(3) - 0.5 * skew + beta * (skew @ skew)


def _so3_right_jacobian_inverse(rotation_vector: Any) -> np.ndarray:
    return _so3_left_jacobian_inverse(-np.asarray(rotation_vector))


def _foot_relative_tilt_yaw(
    target_wxyz: Any, actual_wxyz: Any
) -> tuple[np.ndarray, float]:
    """Return target-local sole tilt and in-plane yaw displacement.

    The target foot frame owns translation and its local surface normal.  IK
    may rotate about that normal within a bounded yaw interval, while roll and
    pitch remain constrained.  The rotations involved are deliberately small,
    so the target-local rotation-vector decomposition is stable and avoids
    world-Euler singularities.
    """

    target = normalize_wxyz(target_wxyz)
    actual = normalize_wxyz(actual_wxyz)
    relative = (
        Rotation.from_quat(target[[1, 2, 3, 0]]).inv()
        * Rotation.from_quat(actual[[1, 2, 3, 0]])
    ).as_rotvec()
    return np.asarray(relative[:2], dtype=np.float64), float(relative[2])


def _horizontal_ground_geoms(
    model: mujoco.MjModel, data: mujoco.MjData
) -> list[tuple[float, int]]:
    """Find horizontal planes, or named static box floors in room scenes."""
    planes: list[tuple[float, int]] = []
    boxes: list[tuple[float, int]] = []
    for geom_id in range(int(model.ngeom)):
        if not (int(model.geom_contype[geom_id]) or int(model.geom_conaffinity[geom_id])):
            continue
        rotation = np.asarray(data.geom_xmat[geom_id]).reshape(3, 3)
        if float(rotation[2, 2]) < 0.95:
            continue
        kind = int(model.geom_type[geom_id])
        if kind == int(mujoco.mjtGeom.mjGEOM_PLANE):
            planes.append((float(data.geom_xpos[geom_id, 2]), geom_id))
        elif kind == int(mujoco.mjtGeom.mjGEOM_BOX):
            name = str(model.geom(geom_id).name or '').lower().replace('/', '_')
            tokens = name.split('_')
            if not any(token in {'floor', 'ground'} for token in tokens):
                continue
            body = int(model.geom_bodyid[geom_id]); moving = False
            while body:
                moving = moving or bool(model.body_jntnum[body])
                body = int(model.body_parentid[body])
            if moving:
                continue
            top = float(data.geom_xpos[geom_id, 2] + np.abs(rotation[2]) @ model.geom_size[geom_id])
            boxes.append((top, geom_id))
    return planes if planes else boxes


def _horizontal_ground_height_m(
    model: mujoco.MjModel, data: mujoco.MjData
) -> tuple[float, str]:
    """Return the actual supporting floor surface, including room box floors."""

    mujoco.mj_forward(model, data)
    candidates = _horizontal_ground_geoms(model, data)
    if not candidates:
        return 0.0, "world_z_0_fallback"
    height, geom_id = max(candidates, key=lambda item: item[0])
    kind = 'horizontal_plane' if int(model.geom_type[geom_id]) == int(mujoco.mjtGeom.mjGEOM_PLANE) else 'horizontal_box_floor'
    return height, f"{kind}:{model.geom(geom_id).name or geom_id}"


def _foot_geom_ids_by_keypoint(
    model: mujoco.MjModel,
) -> dict[str, np.ndarray]:
    # A task may attach a special-purpose sensor/contact geom to a sole (for
    # example the task10 pedal probe). ``contype != 0`` alone does not mean
    # that geom can collide with the floor. Including such a probe in ground
    # clearance makes one foot appear underground and creates a large IK jump
    # at the next phase seam. Match MuJoCo's collision-mask rule against the
    # actual highest horizontal ground plane instead.
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    ground_candidates = _horizontal_ground_geoms(model, data)
    ground_ids: list[int] = []
    if ground_candidates:
        highest = max(height for height, _ in ground_candidates)
        ground_ids = [
            geom_id
            for height, geom_id in ground_candidates
            if abs(height - highest) <= 1.0e-6
        ]

    def collides_with_ground(geom_id: int) -> bool:
        if not ground_ids:
            return True
        foot_type = int(model.geom_contype[geom_id])
        foot_affinity = int(model.geom_conaffinity[geom_id])
        return any(
            bool(
                (foot_type & int(model.geom_conaffinity[ground_id]))
                or (int(model.geom_contype[ground_id]) & foot_affinity)
            )
            for ground_id in ground_ids
        )

    result: dict[str, np.ndarray] = {}
    for keypoint, body_name in FOOT_BODY_NAMES.items():
        candidates = find_foot_geom_ids(
            model,
            (body_name,),
            collidable_only=True,
        )
        compatible = np.asarray(
            [int(geom_id) for geom_id in candidates if collides_with_ground(int(geom_id))],
            dtype=np.int32,
        )
        if len(compatible) == 0:
            raise ValueError(
                f"Foot {keypoint!r} has no collision geom compatible with "
                "the horizontal ground plane"
            )
        result[keypoint] = compatible
    return result


def _foot_bottom_z_by_keypoint(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    geom_ids_by_keypoint: dict[str, np.ndarray],
) -> dict[str, float]:
    return {
        keypoint: min(
            geom_world_bottom_z(model, data, int(geom_id))
            for geom_id in geom_ids
        )
        for keypoint, geom_ids in geom_ids_by_keypoint.items()
    }


def _geom_bottom_z_from_world_pose(
    model: mujoco.MjModel,
    geom_id: int,
    world_position: np.ndarray,
    world_rotation: np.ndarray,
) -> float:
    """Project a MuJoCo geom at a supplied pose onto world Z."""

    geom_type = int(model.geom_type[int(geom_id)])
    size = np.asarray(model.geom_size[int(geom_id)], dtype=np.float64)
    row_z = np.asarray(world_rotation, dtype=np.float64).reshape(3, 3)[2]
    center_z = float(np.asarray(world_position, dtype=np.float64)[2])
    if geom_type == int(mujoco.mjtGeom.mjGEOM_SPHERE):
        return center_z - float(size[0])
    if geom_type == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
        return center_z - abs(float(row_z[2])) * float(size[1]) - float(size[0])
    if geom_type == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
        radial_projection = math.hypot(float(row_z[0]), float(row_z[1]))
        return (
            center_z
            - abs(float(row_z[2])) * float(size[1])
            - radial_projection * float(size[0])
        )
    if geom_type == int(mujoco.mjtGeom.mjGEOM_BOX):
        return center_z - float(np.dot(np.abs(row_z), size[:3]))
    if geom_type == int(mujoco.mjtGeom.mjGEOM_ELLIPSOID):
        return center_z - math.sqrt(float(np.sum(np.square(row_z * size[:3]))))
    center = np.asarray(model.geom_aabb[int(geom_id), :3], dtype=np.float64)
    extent = np.asarray(model.geom_aabb[int(geom_id), 3:6], dtype=np.float64)
    return (
        center_z
        + float(np.dot(row_z, center))
        - float(np.dot(np.abs(row_z), extent))
    )


def _geom_bottom_z_batch_from_world_pose(
    model: mujoco.MjModel,
    geom_id: int,
    world_positions: np.ndarray,
    world_rotations: np.ndarray,
) -> np.ndarray:
    """Vectorized equivalent of ``_geom_bottom_z_from_world_pose``."""

    geom_id = int(geom_id)
    positions = np.asarray(world_positions, dtype=np.float64)
    rotations = np.asarray(world_rotations, dtype=np.float64)
    if positions.ndim != 2 or positions.shape[1] != 3:
        raise ValueError(f"Invalid batched geom positions {positions.shape}")
    if rotations.shape != (len(positions), 3, 3):
        raise ValueError(f"Invalid batched geom rotations {rotations.shape}")
    geom_type = int(model.geom_type[geom_id])
    size = np.asarray(model.geom_size[geom_id], dtype=np.float64)
    row_z = rotations[:, 2, :]
    center_z = positions[:, 2]
    if geom_type == int(mujoco.mjtGeom.mjGEOM_SPHERE):
        return center_z - float(size[0])
    if geom_type == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
        return center_z - np.abs(row_z[:, 2]) * float(size[1]) - float(size[0])
    if geom_type == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
        radial_projection = np.linalg.norm(row_z[:, :2], axis=1)
        return (
            center_z
            - np.abs(row_z[:, 2]) * float(size[1])
            - radial_projection * float(size[0])
        )
    if geom_type == int(mujoco.mjtGeom.mjGEOM_BOX):
        return center_z - np.abs(row_z) @ size[:3]
    if geom_type == int(mujoco.mjtGeom.mjGEOM_ELLIPSOID):
        return center_z - np.sqrt(np.sum(np.square(row_z * size[:3]), axis=1))
    center = np.asarray(model.geom_aabb[geom_id, :3], dtype=np.float64)
    extent = np.asarray(model.geom_aabb[geom_id, 3:6], dtype=np.float64)
    return center_z + row_z @ center - np.abs(row_z) @ extent


def _geom_bottom_z_jacobian(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    geom_id: int,
) -> np.ndarray:
    """Differentiate ``geom_world_bottom_z`` w.r.t. MuJoCo qvel."""

    geom_id = int(geom_id)
    body_id = int(model.geom_bodyid[geom_id])
    center_jacobian = np.zeros((3, int(model.nv)), dtype=np.float64)
    rotation_jacobian = np.zeros_like(center_jacobian)
    mujoco.mj_jac(
        model,
        data,
        center_jacobian,
        rotation_jacobian,
        np.asarray(data.geom_xpos[geom_id], dtype=np.float64),
        body_id,
    )
    rotation = np.asarray(data.geom_xmat[geom_id], dtype=np.float64).reshape(
        3, 3
    )
    row_z = rotation[2]
    world_z = np.asarray([0.0, 0.0, 1.0], dtype=np.float64)
    row_z_by_world_rotation = np.stack(
        [np.cross(rotation[:, axis], world_z) for axis in range(3)],
        axis=0,
    )
    geom_type = int(model.geom_type[geom_id])
    size = np.asarray(model.geom_size[geom_id], dtype=np.float64)
    bottom_gradient_by_row_z = np.zeros(3, dtype=np.float64)
    if geom_type == int(mujoco.mjtGeom.mjGEOM_SPHERE):
        pass
    elif geom_type == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
        bottom_gradient_by_row_z[2] = -math.copysign(
            float(size[1]), float(row_z[2])
        )
    elif geom_type == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
        radial = math.hypot(float(row_z[0]), float(row_z[1]))
        if radial > 1.0e-12:
            bottom_gradient_by_row_z[:2] = (
                -float(size[0]) * row_z[:2] / radial
            )
        bottom_gradient_by_row_z[2] = -math.copysign(
            float(size[1]), float(row_z[2])
        )
    elif geom_type == int(mujoco.mjtGeom.mjGEOM_BOX):
        bottom_gradient_by_row_z = -np.sign(row_z) * size[:3]
    elif geom_type == int(mujoco.mjtGeom.mjGEOM_ELLIPSOID):
        support = math.sqrt(float(np.sum(np.square(row_z * size[:3]))))
        if support > 1.0e-12:
            bottom_gradient_by_row_z = (
                -row_z * np.square(size[:3]) / support
            )
    else:
        center = np.asarray(model.geom_aabb[geom_id, :3], dtype=np.float64)
        extent = np.asarray(model.geom_aabb[geom_id, 3:6], dtype=np.float64)
        bottom_gradient_by_row_z = center - np.sign(row_z) * extent
    bottom_gradient_by_world_rotation = (
        bottom_gradient_by_row_z @ row_z_by_world_rotation
    )
    return (
        center_jacobian[2]
        + bottom_gradient_by_world_rotation @ rotation_jacobian
    )


def _foot_target_bottom_z(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    *,
    binding: dict[str, Any],
    geom_ids: np.ndarray,
    target_position: Any,
    target_quaternion_wxyz: Any,
) -> float:
    """Evaluate foot collision geometry at an authored ankle-frame target."""

    if str(binding.get("kind")) != "body":
        raise ValueError("Foot grounding requires a body-frame keypoint binding")
    body_id = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_BODY, str(binding["name"])
    )
    if body_id < 0:
        raise KeyError(f"Unknown foot keypoint body: {binding['name']}")
    body_position = np.asarray(data.xpos[body_id], dtype=np.float64)
    body_rotation = np.asarray(data.xmat[body_id], dtype=np.float64).reshape(3, 3)
    target_position_array = np.asarray(target_position, dtype=np.float64)
    target_rotation = wxyz_to_matrix(target_quaternion_wxyz)
    bottoms: list[float] = []
    for geom_id in geom_ids:
        geom_id = int(geom_id)
        geom_position = np.asarray(data.geom_xpos[geom_id], dtype=np.float64)
        geom_rotation = np.asarray(data.geom_xmat[geom_id], dtype=np.float64).reshape(
            3, 3
        )
        local_position = body_rotation.T @ (geom_position - body_position)
        local_rotation = body_rotation.T @ geom_rotation
        world_position = target_position_array + target_rotation @ local_position
        world_rotation = target_rotation @ local_rotation
        bottoms.append(
            _geom_bottom_z_from_world_pose(
                model, geom_id, world_position, world_rotation
            )
        )
    return min(bottoms)


def validate_motionlib_foot_ground_clearance(
    motion_file: Path | str,
    *,
    mjcf_path: Path | str,
    ground_clearance_m: float = 0.0,
    penetration_tolerance_m: float = 0.0005,
) -> dict[str, Any]:
    """Validate every MotionLib frame against real G1 foot collision geometry."""

    payload = joblib.load(Path(motion_file).expanduser().resolve())
    motion = payload["constrained_motion"]
    root_positions = np.asarray(motion["root_trans_offset"], dtype=np.float64)
    root_quaternions_xyzw = np.asarray(motion["root_rot"], dtype=np.float64)
    policy_dof = np.asarray(motion["dof"], dtype=np.float64)
    if not (
        len(root_positions) == len(root_quaternions_xyzw) == len(policy_dof)
    ):
        raise ValueError("MotionLib root/dof frame counts disagree")

    model = _load_mjcf_model(mjcf_path)
    data = mujoco.MjData(model)
    geom_ids_by_foot = _foot_geom_ids_by_keypoint(model)
    inferred_ground_height_m, ground_height_source = _horizontal_ground_height_m(
        model, data
    )
    minimum_allowed_m = (
        inferred_ground_height_m
        + max(0.0, float(ground_clearance_m))
        - max(0.0, float(penetration_tolerance_m))
    )
    root_address = _free_joint_address(model)
    policy_joint_addresses: list[tuple[int, int]] = []
    for dof_index, joint_name in enumerate(POLICY_DOF_NAMES):
        joint_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_JOINT, joint_name
        )
        if joint_id >= 0:
            policy_joint_addresses.append(
                (dof_index, int(model.jnt_qposadr[joint_id]))
            )

    minimum_by_foot = {keypoint: math.inf for keypoint in FOOT_KEYPOINTS}
    first_invalid_frame: int | None = None
    first_invalid_bottoms: dict[str, float] | None = None
    for frame_index in range(len(policy_dof)):
        data.qpos[:] = model.qpos0
        data.qpos[root_address : root_address + 3] = root_positions[frame_index]
        data.qpos[root_address + 3 : root_address + 7] = normalize_wxyz(
            root_quaternions_xyzw[frame_index][[3, 0, 1, 2]]
        )
        for dof_index, qpos_address in policy_joint_addresses:
            data.qpos[qpos_address] = policy_dof[frame_index, dof_index]
        mujoco.mj_forward(model, data)
        bottoms = _foot_bottom_z_by_keypoint(
            model, data, geom_ids_by_foot
        )
        for keypoint, bottom in bottoms.items():
            minimum_by_foot[keypoint] = min(
                minimum_by_foot[keypoint], float(bottom)
            )
        if (
            first_invalid_frame is None
            and min(bottoms.values()) < minimum_allowed_m
        ):
            first_invalid_frame = frame_index
            first_invalid_bottoms = copy.deepcopy(bottoms)

    passed = first_invalid_frame is None
    return {
        "passed": passed,
        "frames": int(len(policy_dof)),
        "ground_height_m": inferred_ground_height_m,
        "ground_height_source": ground_height_source,
        "ground_clearance_m": max(0.0, float(ground_clearance_m)),
        "penetration_tolerance_m": max(
            0.0, float(penetration_tolerance_m)
        ),
        "minimum_allowed_bottom_z_m": minimum_allowed_m,
        "minimum_foot_bottom_z_m": minimum_by_foot,
        "first_invalid_frame": first_invalid_frame,
        "first_invalid_foot_bottom_z_m": first_invalid_bottoms,
        "uses_actual_mujoco_foot_collision_geometry": True,
    }


def ground_root_height_trajectory_from_foot_geometry(
    *,
    root_positions: Any,
    root_quaternions_xyzw: Any,
    policy_dof: Any,
    mjcf_path: Path | str,
    penetration_tolerance_m: float = 0.0005,
    support_softmin_temperature_m: float = 1.0e-5,
    target_ground_clearance_m: float | None = None,
    support_transition_progress: Any | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Lift/lower root Z smoothly so an interpolated stance stays grounded.

    Joint-space interpolation between two valid poses is not itself a valid
    support trajectory when the pelvis is held at the source height.  This
    projects only root Z, using the actual MuJoCo foot collision geometry, so
    the smooth joint interpolation preserves its initial support height.  A
    very small soft-min avoids a derivative corner when the lower support foot
    changes while remaining conservative to micrometre scale.
    """

    roots = np.asarray(root_positions, dtype=np.float64)
    quaternions = np.asarray(root_quaternions_xyzw, dtype=np.float64)
    dof = np.asarray(policy_dof, dtype=np.float64)
    if roots.ndim != 2 or roots.shape[1] != 3:
        raise ValueError(f"Expected root positions [T, 3], got {roots.shape}")
    if quaternions.shape != (len(roots), 4) or dof.shape != (
        len(roots),
        len(POLICY_DOF_NAMES),
    ):
        raise ValueError("Root quaternion/policy DoF arrays disagree")
    if not (
        np.isfinite(roots).all()
        and np.isfinite(quaternions).all()
        and np.isfinite(dof).all()
    ):
        raise ValueError("Cannot ground a non-finite reference trajectory")

    model = _load_mjcf_model(mjcf_path)
    data = mujoco.MjData(model)
    geom_ids_by_foot = _foot_geom_ids_by_keypoint(model)
    ground_height_m, ground_height_source = _horizontal_ground_height_m(
        model, data
    )
    root_address = _free_joint_address(model)
    policy_joint_addresses: list[tuple[int, int]] = []
    for dof_index, joint_name in enumerate(POLICY_DOF_NAMES):
        joint_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_JOINT, joint_name
        )
        if joint_id >= 0:
            policy_joint_addresses.append(
                (dof_index, int(model.jnt_qposadr[joint_id]))
            )

    foot_names = tuple(FOOT_KEYPOINTS)
    bottoms = np.empty((len(roots), len(foot_names)), dtype=np.float64)
    for frame_index in range(len(roots)):
        data.qpos[:] = model.qpos0
        data.qpos[root_address : root_address + 3] = roots[frame_index]
        data.qpos[root_address + 3 : root_address + 7] = normalize_wxyz(
            quaternions[frame_index][[3, 0, 1, 2]]
        )
        for dof_index, qpos_address in policy_joint_addresses:
            data.qpos[qpos_address] = dof[frame_index, dof_index]
        mujoco.mj_forward(model, data)
        frame_bottoms = _foot_bottom_z_by_keypoint(
            model, data, geom_ids_by_foot
        )
        bottoms[frame_index] = [frame_bottoms[name] for name in foot_names]

    tolerance = max(0.0, float(penetration_tolerance_m))
    minimum_allowed_m = ground_height_m - tolerance
    initial_bottoms = bottoms[0]
    if float(np.min(initial_bottoms)) < minimum_allowed_m:
        raise RuntimeError(
            "Cannot ground a return reference whose source seam is already "
            f"below the floor: bottoms={dict(zip(foot_names, initial_bottoms))}, "
            f"minimum_allowed={minimum_allowed_m}"
        )

    temperature = max(
        np.finfo(np.float64).eps,
        float(support_softmin_temperature_m),
    )
    exact_minimum = np.min(bottoms, axis=1)
    soft_minimum = exact_minimum - temperature * np.log(
        np.sum(
            np.exp(-(bottoms - exact_minimum[:, None]) / temperature),
            axis=1,
        )
    )
    support_heights = np.full(len(roots), soft_minimum[0])
    if target_ground_clearance_m is not None:
        progress = np.asarray(support_transition_progress, dtype=np.float64)
        if progress.shape != (len(roots),) or not np.isfinite(progress).all():
            raise ValueError('Floor settling requires one finite C2 progress value per frame')
        if abs(progress[0]) > 1e-12 or abs(progress[-1] - 1) > 1e-12 or np.any(np.diff(progress) < -1e-12):
            raise ValueError('Floor settling progress must increase from zero to one')
        clearance = float(target_ground_clearance_m)
        if not math.isfinite(clearance) or clearance < 0:
            raise ValueError('Floor clearance must be finite and nonnegative')
        support_heights += progress * (ground_height_m + clearance - soft_minimum[0])
    root_height_offset = support_heights - soft_minimum
    # Preserve the already-active seam bit-for-bit.
    root_height_offset[0] = 0.0
    grounded_roots = roots.copy()
    grounded_roots[:, 2] += root_height_offset
    projected_bottoms = bottoms + root_height_offset[:, None]
    return grounded_roots, {
        "method": "actual_foot_geom_softmin_root_z_projection",
        "ground_height_m": float(ground_height_m),
        "ground_height_source": ground_height_source,
        "penetration_tolerance_m": tolerance,
        "support_softmin_temperature_m": temperature,
        "initial_foot_bottom_z_m": {
            name: float(initial_bottoms[index])
            for index, name in enumerate(foot_names)
        },
        "ungrounded_minimum_foot_bottom_z_m": float(np.min(bottoms)),
        "projected_minimum_foot_bottom_z_m": float(np.min(projected_bottoms)),
        "root_height_offset_final_m": float(root_height_offset[-1]),
        "root_height_offset_min_m": float(np.min(root_height_offset)),
        "root_height_offset_max_m": float(np.max(root_height_offset)),
        "frame0_root_unchanged": bool(root_height_offset[0] == 0.0),
        "root_xy_and_rotation_unchanged": True,
        "target_ground_clearance_m": target_ground_clearance_m,
        "final_foot_bottom_z_m": dict(zip(foot_names, map(float, projected_bottoms[-1]))),
    }


def _body_ancestor_ids(model: mujoco.MjModel, body_id: int) -> set[int]:
    ancestors: set[int] = set()
    current = int(body_id)
    while current > 0:
        ancestors.add(current)
        current = int(model.body_parentid[current])
    return ancestors


# A shared optional heading objective; no state writes or post-solve rotation.
INTERACTION_HEADING_WEIGHT = 50.0


def _interaction_heading_residual(rotvecs: np.ndarray, anchor: float) -> np.ndarray:
    matrices = Rotation.from_rotvec(np.asarray(rotvecs)).as_matrix()
    yaw = np.arctan2(matrices[..., 1, 0], matrices[..., 0, 0])
    delta = yaw - anchor
    return INTERACTION_HEADING_WEIGHT * np.arctan2(np.sin(delta), np.cos(delta))


def _ik_jacobian_sparsity(
    model: mujoco.MjModel,
    *,
    targets: list[tuple[str, dict[str, Any], dict[str, Any]]],
    controlled_names: tuple[str, ...],
    geom_ids_by_foot: dict[str, np.ndarray],
    lock_root: bool,
    interaction_heading: bool = False,
) -> np.ndarray:
    """Return an exact kinematic over-approximation of residual sparsity.

    SciPy otherwise finite-differences every optimization variable separately.
    Coloring this pattern lets independent left/right kinematic branches share
    one perturbation while evaluating the identical residual function.
    """

    root_variables = 0 if lock_root else 6
    variable_count = root_variables + len(controlled_names)
    residual_count = sum(
        3 + (3 if bool(target.get("orientation_enabled", False)) else 0)
        for _keypoint, _binding, target in targets
    )
    residual_count += len(FOOT_KEYPOINTS)
    residual_count += 0 if lock_root else 6
    residual_count += int(interaction_heading and not lock_root)
    residual_count += len(controlled_names)
    pattern = np.zeros((residual_count, variable_count), dtype=bool)

    joint_body_ids = []
    for name in controlled_names:
        joint_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_JOINT, name
        )
        if joint_id < 0:
            raise ValueError(f"MJCF is missing joint {name!r}")
        joint_body_ids.append(int(model.jnt_bodyid[joint_id]))

    def columns_for_bodies(body_ids: set[int]) -> list[int]:
        ancestors: set[int] = set()
        for body_id in body_ids:
            ancestors.update(_body_ancestor_ids(model, body_id))
        columns = list(range(root_variables))
        columns.extend(
            root_variables + index
            for index, body_id in enumerate(joint_body_ids)
            if body_id in ancestors
        )
        return columns

    row = 0
    for _keypoint, binding, target in targets:
        columns = columns_for_bodies({_binding_body_id(model, binding)})
        block_rows = 3 + (
            3 if bool(target.get("orientation_enabled", False)) else 0
        )
        pattern[row : row + block_rows, columns] = True
        row += block_rows

    for keypoint in FOOT_KEYPOINTS:
        body_ids = {
            int(model.geom_bodyid[int(geom_id)])
            for geom_id in geom_ids_by_foot[keypoint]
        }
        pattern[row, columns_for_bodies(body_ids)] = True
        row += 1

    if not lock_root:
        for index in range(6):
            pattern[row + index, index] = True
        row += 6
        if interaction_heading:
            pattern[row, 3:6] = True
            row += 1
    for index in range(len(controlled_names)):
        pattern[row + index, root_variables + index] = True
    row += len(controlled_names)
    if row != residual_count:
        raise RuntimeError(
            f"Internal IK Jacobian row mismatch: {row} != {residual_count}"
        )
    return pattern


def _greedy_column_groups(pattern: np.ndarray) -> list[list[int]]:
    """Color structurally independent Jacobian columns deterministically."""

    structure = np.asarray(pattern, dtype=bool)
    if structure.ndim != 2:
        raise ValueError("Jacobian sparsity must be a matrix")
    conflicts = (structure.T.astype(np.int16) @ structure.astype(np.int16)) > 0
    np.fill_diagonal(conflicts, False)
    order = sorted(
        range(structure.shape[1]),
        key=lambda index: (-int(np.count_nonzero(conflicts[index])), index),
    )
    colors = [-1] * structure.shape[1]
    for column in order:
        unavailable = {
            colors[other]
            for other in np.flatnonzero(conflicts[column])
            if colors[other] >= 0
        }
        color = 0
        while color in unavailable:
            color += 1
        colors[column] = color
    return [
        [index for index, assigned in enumerate(colors) if assigned == color]
        for color in range(max(colors, default=-1) + 1)
    ]


def _colored_forward_difference(
    function: Any,
    x: np.ndarray,
    *,
    lower: np.ndarray,
    upper: np.ndarray,
    pattern: np.ndarray,
    base_value: np.ndarray | None = None,
) -> tuple[np.ndarray, int]:
    """Evaluate a dense finite-difference Jacobian using kinematic coloring."""

    point = np.asarray(x, dtype=np.float64)
    structure = np.asarray(pattern, dtype=bool)
    value = (
        np.asarray(base_value, dtype=np.float64)
        if base_value is not None
        else np.asarray(function(point), dtype=np.float64)
    )
    if structure.shape != (len(value), len(point)):
        raise ValueError(
            "Jacobian sparsity shape does not match residual/variable dimensions: "
            f"{structure.shape} != {(len(value), len(point))}"
        )
    relative_step = math.sqrt(np.finfo(np.float64).eps)
    sign = np.where(point >= 0.0, 1.0, -1.0)
    steps = relative_step * sign * np.maximum(1.0, np.abs(point))
    for index in range(len(point)):
        forward = point[index] + steps[index]
        if forward > upper[index] or forward < lower[index]:
            steps[index] = -steps[index]
        backward = point[index] + steps[index]
        if backward > upper[index] or backward < lower[index]:
            positive_room = upper[index] - point[index]
            negative_room = point[index] - lower[index]
            if positive_room >= negative_room and positive_room > 0.0:
                steps[index] = min(relative_step, 0.5 * positive_room)
            elif negative_room > 0.0:
                steps[index] = -min(relative_step, 0.5 * negative_room)
            else:
                raise ValueError(f"IK variable {index} has no finite-difference room")

    jacobian = np.zeros(structure.shape, dtype=np.float64)
    groups = _greedy_column_groups(structure)
    for columns in groups:
        perturbed = point.copy()
        perturbed[columns] += steps[columns]
        shifted = np.asarray(function(perturbed), dtype=np.float64)
        difference = shifted - value
        for column in columns:
            rows = structure[:, column]
            jacobian[rows, column] = difference[rows] / steps[column]
    return jacobian, len(groups)


def _batched_colored_forward_difference(
    batch_function: Any,
    x: np.ndarray,
    *,
    lower: np.ndarray,
    upper: np.ndarray,
    pattern: np.ndarray,
    base_value: np.ndarray,
) -> tuple[np.ndarray, int]:
    """Evaluate all colored perturbations in one backend batch.

    ``batch_function`` receives a ``[color, variable]`` matrix and returns a
    ``[color, residual]`` matrix.  Step selection and structural unpacking are
    deliberately identical to :func:`_colored_forward_difference` so the only
    numerical change is the selected FK backend.
    """

    point = np.asarray(x, dtype=np.float64)
    structure = np.asarray(pattern, dtype=bool)
    value = np.asarray(base_value, dtype=np.float64)
    if structure.shape != (len(value), len(point)):
        raise ValueError(
            "Jacobian sparsity shape does not match residual/variable dimensions: "
            f"{structure.shape} != {(len(value), len(point))}"
        )
    relative_step = math.sqrt(np.finfo(np.float64).eps)
    sign = np.where(point >= 0.0, 1.0, -1.0)
    steps = relative_step * sign * np.maximum(1.0, np.abs(point))
    for index in range(len(point)):
        forward = point[index] + steps[index]
        if forward > upper[index] or forward < lower[index]:
            steps[index] = -steps[index]
        backward = point[index] + steps[index]
        if backward > upper[index] or backward < lower[index]:
            positive_room = upper[index] - point[index]
            negative_room = point[index] - lower[index]
            if positive_room >= negative_room and positive_room > 0.0:
                steps[index] = min(relative_step, 0.5 * positive_room)
            elif negative_room > 0.0:
                steps[index] = -min(relative_step, 0.5 * negative_room)
            else:
                raise ValueError(
                    f"IK variable {index} has no finite-difference room"
                )

    groups = _greedy_column_groups(structure)
    perturbed = np.repeat(point.reshape(1, -1), len(groups), axis=0)
    for group_index, columns in enumerate(groups):
        perturbed[group_index, columns] += steps[columns]
    shifted_batch = np.asarray(batch_function(perturbed), dtype=np.float64)
    expected = (len(groups), len(value))
    if shifted_batch.shape != expected:
        raise ValueError(
            "Batched residual shape does not match colored finite differences: "
            f"{shifted_batch.shape} != {expected}"
        )
    jacobian = np.zeros(structure.shape, dtype=np.float64)
    for group_index, columns in enumerate(groups):
        difference = shifted_batch[group_index] - value
        for column in columns:
            rows = structure[:, column]
            jacobian[rows, column] = difference[rows] / steps[column]
    return jacobian, len(groups)


def _ik_variable_velocity_map(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    x: np.ndarray,
    *,
    controlled_names: tuple[str, ...],
    lock_root: bool,
) -> np.ndarray:
    """Map solver-coordinate rates to MuJoCo generalized velocities."""

    root_variables = 0 if lock_root else 6
    mapping = np.zeros(
        (int(model.nv), root_variables + len(controlled_names)),
        dtype=np.float64,
    )
    if not lock_root:
        root_qpos_address = _free_joint_address(model)
        qpos = np.asarray(data.qpos, dtype=np.float64).copy()
        step = 1.0e-7
        for variable in range(6):
            perturbed = qpos.copy()
            if variable < 3:
                perturbed[root_qpos_address + variable] += step
            else:
                rotation_vector = np.asarray(x[3:6], dtype=np.float64).copy()
                rotation_vector[variable - 3] += step
                quaternion_xyzw = Rotation.from_rotvec(rotation_vector).as_quat()
                perturbed[root_qpos_address + 3 : root_qpos_address + 7] = (
                    quaternion_xyzw[[3, 0, 1, 2]]
                )
            velocity = np.zeros(int(model.nv), dtype=np.float64)
            mujoco.mj_differentiatePos(
                model, velocity, step, qpos, perturbed
            )
            mapping[:, variable] = velocity
    for index, name in enumerate(controlled_names):
        joint_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_JOINT, name
        )
        if joint_id < 0:
            raise ValueError(f"MJCF is missing joint {name!r}")
        mapping[int(model.jnt_dofadr[joint_id]), root_variables + index] = 1.0
    return mapping


def solve_project_keyframes(
    project: dict[str, Any], *, residual_backend: str | None = None,
) -> dict[str, Any]:
    ensure_phase_schema(project)
    resolve_linked_keypoint_poses(project)
    scene_path = Path(project["scene"]["mjcf_path"]).expanduser().resolve()
    model = _load_mjcf_model(scene_path)
    data = mujoco.MjData(model)
    if residual_backend is None:
        residual_backend = os.environ.get("G1_IK_RESIDUAL_BACKEND", "full_forward")
    if residual_backend not in {
        "full_forward",
        "kinematics",
        "kinematics_batched",
        "gpu_batched_jacobian",
    }:
        raise ValueError(f"Unsupported G1_IK_RESIDUAL_BACKEND {residual_backend!r}")
    kinematic_apply = _kinematic_reference_writer(model, data) if residual_backend != "full_forward" else None
    # GPU workspaces are keyed by the immutable target/foot binding layout and
    # retained for the whole dense solve.  Importing Warp and creating a CUDA
    # context remain explicit opt-in behavior.
    gpu_fk_cache: dict[tuple[Any, ...], Any] = {}
    root_position = np.asarray(project["robot"]["interaction_start"]["position"], dtype=np.float64)
    root_quaternion = interaction_start_quaternion_wxyz(project)
    current = np.asarray(project["robot"]["default_full_dof"], dtype=np.float64)
    bindings = project["robot"]["keypoint_bindings"]
    solver_cfg = project["solver"]
    keypoint_position_weight_scale = {
        str(name): float(value)
        for name, value in dict(
            solver_cfg.get("keypoint_position_weight_scale", {})
        ).items()
    }
    keypoint_rotation_weight_scale = {
        str(name): float(value)
        for name, value in dict(
            solver_cfg.get("keypoint_rotation_weight_scale", {})
        ).items()
    }
    if any(value <= 0.0 for value in keypoint_position_weight_scale.values()):
        raise ValueError("keypoint position weight scales must be positive")
    if any(value <= 0.0 for value in keypoint_rotation_weight_scale.values()):
        raise ValueError("keypoint rotation weight scales must be positive")
    jacobian_mode = str(
        solver_cfg.get("jacobian_mode", "dense_finite_difference")
    )
    if jacobian_mode not in {
        "dense_finite_difference",
        "kinematic_sparsity_finite_difference",
        "colored_kinematic_finite_difference",
        "mujoco_analytic",
    }:
        raise ValueError(f"Unsupported IK jacobian_mode {jacobian_mode!r}")
    if (
        residual_backend == "gpu_batched_jacobian"
        and jacobian_mode != "colored_kinematic_finite_difference"
    ):
        raise ValueError(
            "gpu_batched_jacobian requires "
            "solver.jacobian_mode=colored_kinematic_finite_difference"
        )
    geom_ids_by_foot = _foot_geom_ids_by_keypoint(model)
    inferred_ground_height_m, ground_height_source = _horizontal_ground_height_m(
        model, data
    )
    ground_height_m = float(
        solver_cfg.get("ground_height_m", inferred_ground_height_m)
    )
    foot_ground_clearance_m = max(
        0.0, float(solver_cfg.get("foot_ground_clearance_m", 0.002))
    )
    foot_ground_tolerance_m = max(
        0.0,
        float(
            solver_cfg.get("foot_ground_penetration_tolerance_m", 0.0005)
        ),
    )
    foot_ground_residual_weight = max(
        1.0, float(solver_cfg.get("foot_ground_residual_weight", 120.0))
    )
    # Legacy projects may begin from a root height whose foot collision
    # spheres already penetrate the floor. Repair that baseline with a pure
    # world-Z root translation before creating support-foot anchors. This
    # preserves every authored/default joint angle; repairing it through the
    # knees or ankles would silently change the shared default pose.
    apply_reference(
        model,
        data,
        root_position=root_position,
        root_quaternion_wxyz=root_quaternion,
        full_dof=current,
    )
    initial_foot_bottoms = _foot_bottom_z_by_keypoint(
        model, data, geom_ids_by_foot
    )
    initial_root_ground_lift_m = max(
        0.0,
        ground_height_m
        + foot_ground_clearance_m
        - min(initial_foot_bottoms.values()),
    )
    root_position = root_position.copy()
    root_position[2] += initial_root_ground_lift_m
    # An unedited support foot is a Phase-level safety anchor. Rebuilding its
    # target from the previous 50 Hz IK result turns solver residual into a
    # random walk and can end a long Phase on the toe. Capture both anchors
    # once from the valid Phase entry instead.
    apply_reference(
        model,
        data,
        root_position=root_position,
        root_quaternion_wxyz=root_quaternion,
        full_dof=current,
    )
    support_start_bottoms = _foot_bottom_z_by_keypoint(
        model, data, geom_ids_by_foot
    )
    required_support_bottom_m = ground_height_m + foot_ground_clearance_m
    support_foot_anchors: dict[str, dict[str, Any]] = {}
    for keypoint in FOOT_KEYPOINTS:
        position, quaternion = frame_pose(
            model, data, bindings[keypoint]
        )
        position = position.copy()
        position[2] += max(
            0.0,
            required_support_bottom_m - support_start_bottoms[keypoint],
        )
        support_foot_anchors[keypoint] = {
            "position": position.tolist(),
            "quaternion_wxyz": quaternion.tolist(),
            "orientation_enabled": True,
            "constrained": True,
            "support_safety_constraint": True,
            "immutable_phase_anchor": True,
        }
    lock_root = bool(solver_cfg.get("lock_root", False))
    interaction_heading = solver_cfg.get("interaction_entry_heading_rad")
    if interaction_heading is not None:
        interaction_heading = float(interaction_heading)
        if not math.isfinite(interaction_heading) or lock_root:
            raise ValueError("Interaction heading requires a finite yaw and full-root IK")
    lock_lower_body = bool(solver_cfg.get("lock_lower_body", False))
    controlled_names = tuple(
        name for name in VLA_PICKER_DOF_NAMES
        if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name) >= 0
        and (not lock_lower_body or name in UPPER_BODY_CONTROLLED_JOINTS)
    )
    controlled_dof = np.asarray(
        [VLA_PICKER_DOF_INDEX[name] for name in controlled_names], dtype=np.int64
    )
    lower = []
    upper = []
    for name in controlled_names:
        joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        lo, hi = (float(v) for v in model.jnt_range[joint_id])
        if name == "waist_yaw_joint":
            limit = abs(float(solver_cfg["max_waist_yaw_rad"]))
            lo, hi = max(lo, -limit), min(hi, limit)
        elif name == "waist_roll_joint":
            limit = abs(float(solver_cfg["max_waist_roll_rad"]))
            lo, hi = max(lo, -limit), min(hi, limit)
        elif name == "waist_pitch_joint":
            limit = abs(float(solver_cfg["max_waist_pitch_rad"]))
            lo, hi = max(lo, -limit), min(hi, limit)
        lower.append(lo)
        upper.append(hi)
    joint_lower = np.asarray(lower, dtype=np.float64)
    joint_upper = np.asarray(upper, dtype=np.float64)
    start_root_position = root_position.copy()
    start_root_rotvec = Rotation.from_quat(root_quaternion[[1, 2, 3, 0]]).as_rotvec()
    root_position_lower = start_root_position + np.array([-1.0, -1.0, -0.35])
    root_position_upper = start_root_position + np.array([1.0, 1.0, 0.35])
    variable_lower = (
        joint_lower
        if lock_root
        else np.concatenate(
            [root_position_lower, np.full(3, -math.pi), joint_lower]
        )
    )
    variable_upper = (
        joint_upper
        if lock_root
        else np.concatenate(
            [root_position_upper, np.full(3, math.pi), joint_upper]
        )
    )
    upper_names = set(UPPER_BODY_CONTROLLED_JOINTS)
    joint_regularization = np.asarray(
        [
            float(solver_cfg["joint_regularization"])
            if name in upper_names
            else float(solver_cfg.get("lower_body_regularization", 0.65))
            for name in controlled_names
        ],
        dtype=np.float64,
    )
    for name, weight in dict(
        solver_cfg.get("posture_stability_joint_regularization", {})
    ).items():
        if name in controlled_names:
            joint_regularization[controlled_names.index(name)] = max(
                joint_regularization[controlled_names.index(name)],
                float(weight),
            )
    posture_stability_enabled = bool(
        solver_cfg.get("posture_stability_enabled", False)
    )
    posture_stability_diagnostics_only = bool(
        solver_cfg.get("posture_stability_diagnostics_only", False)
    )
    stability_root_position = np.asarray(
        solver_cfg.get("posture_stability_root_position", root_position),
        dtype=np.float64,
    ).reshape(3)
    stability_root_quaternion = normalize_wxyz(
        solver_cfg.get(
            "posture_stability_root_quaternion_wxyz", root_quaternion
        )
    )
    stability_root_rotvec = Rotation.from_quat(
        stability_root_quaternion[[1, 2, 3, 0]]
    ).as_rotvec()
    stability_joint_target = np.asarray(
        solver_cfg.get(
            "posture_stability_joint_target_full_dof", current
        ),
        dtype=np.float64,
    ).reshape(len(VLA_PICKER_DOF_NAMES))
    # Dense 50 Hz runtime IK may opt into a per-sample trust region.  Warm
    # starting alone is not a continuity guarantee: a redundant whole-body
    # solve can jump to another valid branch even when adjacent Cartesian
    # targets differ by only a fraction of a millimetre.  These bounds are
    # optimization constraints, not a post-solve joint clamp.
    maximum_consecutive_joint_step_rad = float(
        solver_cfg.get("maximum_consecutive_joint_step_rad", 0.0)
    )
    maximum_consecutive_root_step_m = float(
        solver_cfg.get("maximum_consecutive_root_step_m", 0.0)
    )
    maximum_consecutive_root_rotation_step_rad = float(
        solver_cfg.get("maximum_consecutive_root_rotation_step_rad", 0.0)
    )
    for name, value in (
        (
            "maximum_consecutive_joint_step_rad",
            maximum_consecutive_joint_step_rad,
        ),
        ("maximum_consecutive_root_step_m", maximum_consecutive_root_step_m),
        (
            "maximum_consecutive_root_rotation_step_rad",
            maximum_consecutive_root_rotation_step_rad,
        ),
    ):
        if value < 0.0 or not np.isfinite(value):
            raise ValueError(f"solver.{name} must be finite and non-negative")
    records = []
    solved_dof = []
    solved_root_positions = []
    solved_root_quaternions = []
    phase_start_dof = []
    phase_start_root_positions = []
    phase_start_root_quaternions = []
    phase_start_posture_hold_targets: dict[str, np.ndarray] = {}
    default_pose_recovery_root_bases: dict[str, dict[str, np.ndarray]] = {}

    explicit_interaction_heading = interaction_heading
    initial_interaction_heading = float(yaw_from_wxyz(root_quaternion))
    for frame_index, keyframe in enumerate(project["timeline"]["keyframes"]):
        interaction_heading = explicit_interaction_heading
        if keyframe.get("body_heading_reference") == "interaction_entry_v1":
            if lock_root:
                raise ValueError("Interaction heading requires full-root IK")
            if interaction_heading is None:
                interaction_heading = initial_interaction_heading
            for body_keypoint in ("pelvis", "head"):
                pose = keyframe["poses"][body_keypoint]
                if pose.get("constrained") and pose.get("orientation_enabled"):
                    rpy = Rotation.from_quat(normalize_wxyz(
                        pose["quaternion_wxyz"]
                    )[[1, 2, 3, 0]]).as_euler("xyz")
                    rpy[2] = interaction_heading
                    pose["quaternion_wxyz"] = Rotation.from_euler(
                        "xyz", rpy
                    ).as_quat()[[3, 0, 1, 2]].tolist()
        phase_start_dof.append(current.copy())
        phase_start_root_positions.append(root_position.copy())
        phase_start_root_quaternions.append(root_quaternion.copy())
        seed_joint = current[controlled_dof].copy()
        phase_start_posture_holds = validate_phase_start_posture_holds(
            keyframe.get("phase_start_posture_holds"),
            context=(
                f"timeline.keyframes[{frame_index}].phase_start_posture_holds"
            ),
        )
        conflicting_holds = [
            keypoint
            for keypoint in phase_start_posture_holds
            if bool(
                keyframe.get("poses", {})
                .get(keypoint, {})
                .get("constrained", False)
            )
        ]
        if conflicting_holds:
            raise ValueError(
                "A hand cannot be both a Cartesian IK target and a Phase-start "
                f"posture hold: {conflicting_holds}"
            )
        posture_hold_group = str(
            keyframe.get(
                "phase_start_posture_hold_group",
                f"phase_{frame_index:05d}",
            )
        )
        if phase_start_posture_holds and posture_hold_group not in (
            phase_start_posture_hold_targets
        ):
            phase_start_posture_hold_targets[posture_hold_group] = current.copy()
        posture_hold_target = phase_start_posture_hold_targets.get(
            posture_hold_group
        )
        held_joint_names = tuple(
            joint_name
            for keypoint in phase_start_posture_holds
            for joint_name in PHASE_START_POSTURE_HOLD_JOINTS[keypoint]
            if joint_name in controlled_names
        )
        posture_prior = validate_joint_posture_prior(
            keyframe.get("joint_posture_prior"),
            context=f"timeline.keyframes[{frame_index}].joint_posture_prior",
        )
        posture_target_full_dof = current.copy()
        if posture_prior is not None:
            if posture_prior["representation"] == JOINT_POSTURE_PRIOR_RELATIVE:
                posture_target_full_dof = current + np.asarray(
                    posture_prior["delta_rad"], dtype=np.float64
                )
            else:
                posture_target_full_dof = np.asarray(
                    posture_prior["target_full_dof"], dtype=np.float64
                )
        default_pose_recovery_mode = keyframe.get(
            "default_pose_recovery_mode"
        )
        grounded_default_pose_recovery = bool(
            default_pose_recovery_mode
            == GROUNDED_DEFAULT_POSE_RECOVERY_MODE
        )
        if default_pose_recovery_mode not in (
            None,
            GROUNDED_DEFAULT_POSE_RECOVERY_MODE,
        ):
            raise ValueError(
                f"Unsupported default-pose recovery mode "
                f"{default_pose_recovery_mode!r}"
            )
        recovery_group = str(
            keyframe.get(
                "default_pose_recovery_group",
                f"phase_{frame_index:05d}",
            )
        )
        if grounded_default_pose_recovery:
            if posture_prior is None:
                raise ValueError(
                    "Grounded default-pose recovery requires an explicit "
                    "shared default joint target"
                )
            apply_reference(model, data, root_position=root_position,
                            root_quaternion_wxyz=root_quaternion, full_dof=current)
            default_pose_recovery_root_bases.setdefault(
                recovery_group,
                {
                    "position": root_position.copy(),
                    "quaternion_wxyz": root_quaternion.copy(),
                    "support_bottom_z_m": min(_foot_bottom_z_by_keypoint(model, data, geom_ids_by_foot).values()),
                },
            )
            recovery_base = default_pose_recovery_root_bases[recovery_group]
            recovery_progress = float(
                np.clip(
                    keyframe.get("default_pose_recovery_progress", 1.0),
                    0.0,
                    1.0,
                )
            )
            recovery_yaw_quaternion = yaw_wxyz(
                yaw_from_wxyz(recovery_base["quaternion_wxyz"])
            )
            recovery_root_quaternion = Slerp(
                [0.0, 1.0],
                Rotation.from_quat(
                    np.asarray(
                        [
                            recovery_base["quaternion_wxyz"],
                            recovery_yaw_quaternion,
                        ],
                        dtype=np.float64,
                    )[:, [1, 2, 3, 0]]
                ),
            )([recovery_progress]).as_quat()[0][[3, 0, 1, 2]]
            recovery_root_position = root_position.copy()
            recovery_root_position[:2] = recovery_base["position"][:2]
            recovery_root_rotvec = Rotation.from_quat(
                recovery_root_quaternion[[1, 2, 3, 0]]
            ).as_rotvec()
        else:
            recovery_progress = 0.0
            recovery_root_position = None
            recovery_root_quaternion = None
            recovery_root_rotvec = None
        nominal_joint = posture_target_full_dof[controlled_dof].copy()
        nominal_root_position = (
            recovery_root_position
            if grounded_default_pose_recovery
            else (
                stability_root_position.copy()
                if posture_stability_enabled
                else root_position.copy()
            )
        )
        nominal_root_rotvec = (
            recovery_root_rotvec
            if grounded_default_pose_recovery
            else (
                stability_root_rotvec.copy()
                if posture_stability_enabled
                else Rotation.from_quat(
                    root_quaternion[[1, 2, 3, 0]]
                ).as_rotvec()
            )
        )
        nominal = (
            nominal_joint
            if lock_root
            else np.concatenate(
                [nominal_root_position, nominal_root_rotvec, nominal_joint]
            )
        )
        # The active reference endpoint is always the seed. A posture prior is
        # a cost target, not permission to jump the optimization start back to
        # an older compensated endpoint.
        initial_joint = seed_joint
        initial = (
            initial_joint
            if lock_root
            else np.concatenate(
                [
                    root_position,
                    Rotation.from_quat(
                        root_quaternion[[1, 2, 3, 0]]
                    ).as_rotvec(),
                    initial_joint,
                ]
            )
        )
        targets = []
        authored_target_names: set[str] = set()
        if phase_allows_body_pose_editing(keyframe):
            for keypoint in KEYPOINT_ORDER:
                binding = bindings[keypoint]
                if not bool(binding.get("editable", False)):
                    continue
                pose = keyframe["poses"][keypoint]
                if not bool(pose.get("constrained", False)):
                    continue
                if keypoint in FOOT_KEYPOINTS:
                    pose["orientation_enabled"] = True
                targets.append((keypoint, binding, pose))
                authored_target_names.add(keypoint)

            # Unedited feet are safety support constraints, not additional
            # authored interaction targets. They inherit XYZ and the baseline
            # orientation at this phase's valid start; roll/pitch remain fixed
            # while IK may use bounded in-plane yaw.
            if not grounded_default_pose_recovery:
                for keypoint in FOOT_KEYPOINTS:
                    if keypoint in authored_target_names:
                        continue
                    targets.append(
                        (
                            keypoint,
                            bindings[keypoint],
                            copy.deepcopy(support_foot_anchors[keypoint]),
                        )
                    )
            elif authored_target_names:
                raise ValueError(
                    "Grounded default-pose recovery cannot own Cartesian "
                    f"targets: {sorted(authored_target_names)}"
                )

            # Foot XYZ remains an actual constraint. Legacy authoring data can
            # contain an ankle-frame target whose collision sole is below the
            # floor; make only the minimum deterministic Z correction before
            # solving, then keep that corrected XYZ fixed. This is a target
            # sanitation step during frozen-time planning, not a physical-state
            # write or a relaxation of foot position ownership.
            grounded_targets = []
            for target_keypoint, binding, target in targets:
                if target_keypoint not in FOOT_KEYPOINTS:
                    grounded_targets.append((target_keypoint, binding, target))
                    continue
                effective_target = copy.deepcopy(target)
                target_bottom_z = _foot_target_bottom_z(
                    model,
                    data,
                    binding=binding,
                    geom_ids=geom_ids_by_foot[target_keypoint],
                    target_position=effective_target["position"],
                    target_quaternion_wxyz=effective_target[
                        "quaternion_wxyz"
                    ],
                )
                target_ground_lift_m = max(
                    0.0,
                    ground_height_m
                    + foot_ground_clearance_m
                    - target_bottom_z,
                )
                effective_target["authored_position"] = copy.deepcopy(
                    target["position"]
                )
                effective_target["target_bottom_z_before_sanitation_m"] = (
                    target_bottom_z
                )
                effective_target["target_ground_lift_m"] = target_ground_lift_m
                effective_target["position"][2] += target_ground_lift_m
                grounded_targets.append(
                    (target_keypoint, binding, effective_target)
                )
            targets = grounded_targets

        # Automatic torso pitch belongs exclusively to SONIC navigation.
        # Manipulation IK uses authored targets, posture priors and support
        # constraints, including phases without an explicit head target.
        def apply(x: np.ndarray, *, residual_only: bool = False) -> None:
            candidate = current.copy()
            candidate[controlled_dof] = x if lock_root else x[6:]
            candidate_root_position = (
                root_position if lock_root else x[:3]
            )
            candidate_root_quaternion = root_quaternion
            if not lock_root:
                candidate_root_quaternion_xyzw = Rotation.from_rotvec(
                    x[3:6]
                ).as_quat()
                candidate_root_quaternion = (
                    candidate_root_quaternion_xyzw[[3, 0, 1, 2]]
                )
            pose = dict(root_position=candidate_root_position,
                        root_quaternion_wxyz=candidate_root_quaternion, full_dof=candidate)
            if residual_only and kinematic_apply is not None:
                kinematic_apply(**pose)
            else:
                apply_reference(model, data, **pose)

        residual_evaluation_count = 0
        residual_cache_x: np.ndarray | None = None
        residual_cache_value: np.ndarray | None = None
        pose_reader = (
            _batch_frame_pose_reader(
                model, data, [binding for _, binding, _ in targets]
            )
            if residual_backend
            in {"kinematics_batched", "gpu_batched_jacobian"}
            else None
        )

        def residual_from_geometry(
            x: np.ndarray,
            actual_poses: list[tuple[np.ndarray, np.ndarray]],
            foot_bottoms: dict[str, float],
        ) -> np.ndarray:
            """Assemble the unchanged IK objective from supplied FK output."""
            values = []
            for (target_keypoint, binding, target), (actual_position, actual_quaternion) in zip(targets, actual_poses):
                position_weight = (
                    float(solver_cfg.get("foot_position_weight", 40.0))
                    if target_keypoint in FOOT_KEYPOINTS
                    else float(solver_cfg["position_weight"])
                    * keypoint_position_weight_scale.get(target_keypoint, 1.0)
                )
                if target.get("pitch_only"): position_weight = 0.0
                values.append(
                    position_weight
                    * (np.asarray(target["position"], dtype=np.float64) - actual_position)
                )
                if bool(target.get("orientation_enabled", False)):
                    if target.get('pitch_only'):
                        values.append(float(solver_cfg['rotation_weight']) * keypoint_rotation_weight_scale[target_keypoint] * pitch_only_error(target['pitch_target_rad'],actual_quaternion,target.get('roll_target_rad',0.0),target.get('roll_limit_rad')))
                    elif target_keypoint in FOOT_KEYPOINTS:
                        tilt, yaw = _foot_relative_tilt_yaw(
                            target["quaternion_wxyz"], actual_quaternion
                        )
                        yaw_limit = math.radians(
                            max(
                                0.0,
                                float(
                                    solver_cfg.get("foot_yaw_limit_deg", 15.0)
                                ),
                            )
                        )
                        yaw_excess = max(0.0, abs(yaw) - yaw_limit)
                        values.append(
                            float(solver_cfg.get("foot_tilt_weight", 8.0))
                            * tilt
                        )
                        values.append(
                            np.asarray(
                                [
                                    float(
                                        solver_cfg.get(
                                            "foot_yaw_limit_weight", 8.0
                                        )
                                    )
                                    * math.copysign(yaw_excess, yaw)
                                ],
                                dtype=np.float64,
                            )
                        )
                    else:
                        values.append(
                            float(solver_cfg["rotation_weight"])
                            * keypoint_rotation_weight_scale.get(
                                target_keypoint, 1.0
                            )
                            * _rotation_residual(
                                target["quaternion_wxyz"], actual_quaternion
                            )
                        )
            values.append(
                foot_ground_residual_weight
                * np.asarray(
                    [
                        max(
                            0.0,
                            ground_height_m
                            + foot_ground_clearance_m
                            - foot_bottoms[keypoint],
                        )
                        for keypoint in FOOT_KEYPOINTS
                    ],
                    dtype=np.float64,
                )
            )
            if not lock_root:
                values.append(
                    float(solver_cfg.get("root_position_regularization", 2.5))
                    * (x[:3] - nominal[:3])
                )
                values.append(
                    float(solver_cfg.get("root_rotation_regularization", 1.2))
                    * (x[3:6] - nominal[3:6])
                )
                if interaction_heading is not None:
                    values.append(np.atleast_1d(_interaction_heading_residual(
                        x[3:6], interaction_heading
                    )))
                joint_values = x[6:]
                nominal_joint_values = nominal[6:]
            else:
                joint_values = x
                nominal_joint_values = nominal
            values.append(
                joint_regularization
                * (joint_values - nominal_joint_values)
            )
            return np.concatenate(values)

        def residual_batch_from_gpu_geometry(
            samples: np.ndarray,
            positions: np.ndarray,
            quaternions: np.ndarray,
            rotations: np.ndarray,
            *,
            target_count: int,
            foot_entries: list[tuple[str, int]],
        ) -> np.ndarray:
            """Vectorize residual assembly across colored GPU FK samples."""

            batch_size = len(samples)
            values: list[np.ndarray] = []
            for target_index, (target_keypoint, _binding, target) in enumerate(
                targets
            ):
                position_weight = (
                    float(solver_cfg.get("foot_position_weight", 40.0))
                    if target_keypoint in FOOT_KEYPOINTS
                    else float(solver_cfg["position_weight"])
                    * keypoint_position_weight_scale.get(target_keypoint, 1.0)
                )
                if target.get("pitch_only"): position_weight = 0.0
                values.append(
                    position_weight
                    * (
                        np.asarray(target["position"], dtype=np.float64)
                        - positions[:, target_index]
                    )
                )
                if not bool(target.get("orientation_enabled", False)):
                    continue
                target_xyzw = normalize_wxyz(
                    target["quaternion_wxyz"]
                )[[1, 2, 3, 0]]
                actual_xyzw = quaternions[:, target_index, [1, 2, 3, 0]]
                target_rotation = Rotation.from_quat(target_xyzw)
                actual_rotation = Rotation.from_quat(actual_xyzw)
                if target.get('pitch_only'):
                    values.append(float(solver_cfg['rotation_weight']) * keypoint_rotation_weight_scale[target_keypoint] * pitch_only_error(target['pitch_target_rad'],quaternions[:,target_index],target.get('roll_target_rad',0.0),target.get('roll_limit_rad')))
                elif target_keypoint in FOOT_KEYPOINTS:
                    relative = (
                        target_rotation.inv() * actual_rotation
                    ).as_rotvec()
                    values.append(
                        float(solver_cfg.get("foot_tilt_weight", 8.0))
                        * relative[:, :2]
                    )
                    yaw_limit = math.radians(
                        max(
                            0.0,
                            float(solver_cfg.get("foot_yaw_limit_deg", 15.0)),
                        )
                    )
                    yaw = relative[:, 2]
                    yaw_excess = np.maximum(0.0, np.abs(yaw) - yaw_limit)
                    values.append(
                        float(solver_cfg.get("foot_yaw_limit_weight", 8.0))
                        * np.copysign(yaw_excess, yaw).reshape(-1, 1)
                    )
                else:
                    values.append(
                        float(solver_cfg["rotation_weight"])
                        * keypoint_rotation_weight_scale.get(
                            target_keypoint, 1.0
                        )
                        * (
                            target_rotation * actual_rotation.inv()
                        ).as_rotvec()
                    )

            foot_columns = {
                keypoint: np.full(batch_size, math.inf, dtype=np.float64)
                for keypoint in FOOT_KEYPOINTS
            }
            for foot_index, (keypoint, geom_id) in enumerate(foot_entries):
                frame_index = target_count + foot_index
                foot_columns[keypoint] = np.minimum(
                    foot_columns[keypoint],
                    _geom_bottom_z_batch_from_world_pose(
                        model,
                        geom_id,
                        positions[:, frame_index],
                        rotations[:, frame_index],
                    ),
                )
            foot_bottom_matrix = np.stack(
                [foot_columns[keypoint] for keypoint in FOOT_KEYPOINTS], axis=1
            )
            values.append(
                foot_ground_residual_weight
                * np.maximum(
                    0.0,
                    ground_height_m
                    + foot_ground_clearance_m
                    - foot_bottom_matrix,
                )
            )
            if not lock_root:
                values.append(
                    float(solver_cfg.get("root_position_regularization", 2.5))
                    * (samples[:, :3] - nominal[:3])
                )
                values.append(
                    float(solver_cfg.get("root_rotation_regularization", 1.2))
                    * (samples[:, 3:6] - nominal[3:6])
                )
                if interaction_heading is not None:
                    values.append(_interaction_heading_residual(
                        samples[:, 3:6], interaction_heading
                    ).reshape(-1, 1))
                joint_values = samples[:, 6:]
                nominal_joint_values = nominal[6:]
            else:
                joint_values = samples
                nominal_joint_values = nominal
            values.append(
                joint_regularization.reshape(1, -1)
                * (joint_values - nominal_joint_values.reshape(1, -1))
            )
            return np.concatenate(values, axis=1)

        def residual(x: np.ndarray) -> np.ndarray:
            nonlocal residual_evaluation_count, residual_cache_x
            nonlocal residual_cache_value
            residual_evaluation_count += 1
            apply(x, residual_only=True)
            actual_poses = (
                pose_reader()
                if pose_reader is not None
                else [
                    frame_pose(model, data, binding)
                    for _, binding, _ in targets
                ]
            )
            foot_bottoms = _foot_bottom_z_by_keypoint(
                model, data, geom_ids_by_foot
            )
            result_value = residual_from_geometry(
                x, actual_poses, foot_bottoms
            )
            residual_cache_x = np.asarray(x, dtype=np.float64).copy()
            residual_cache_value = result_value.copy()
            return result_value

        def analytic_jacobian(x: np.ndarray) -> np.ndarray:
            if residual_cache_x is None or not np.array_equal(
                residual_cache_x, x
            ):
                residual(x)
            if kinematic_apply is not None:
                mujoco.mj_comPos(model, data)
            velocity_map = _ik_variable_velocity_map(
                model,
                data,
                x,
                controlled_names=controlled_names,
                lock_root=lock_root,
            )
            rows: list[np.ndarray] = []
            for target_keypoint, binding, target in targets:
                actual_position, actual_quaternion = frame_pose(
                    model, data, binding
                )
                body_id = _binding_body_id(model, binding)
                jacobian_position = np.zeros(
                    (3, int(model.nv)), dtype=np.float64
                )
                jacobian_rotation = np.zeros_like(jacobian_position)
                mujoco.mj_jac(
                    model,
                    data,
                    jacobian_position,
                    jacobian_rotation,
                    actual_position,
                    body_id,
                )
                position_weight = (
                    float(solver_cfg.get("foot_position_weight", 40.0))
                    if target_keypoint in FOOT_KEYPOINTS
                    else float(solver_cfg["position_weight"])
                    * keypoint_position_weight_scale.get(target_keypoint, 1.0)
                )
                if target.get("pitch_only"): position_weight = 0.0
                rows.append(
                    -position_weight * jacobian_position @ velocity_map
                )
                if not bool(target.get("orientation_enabled", False)):
                    continue
                angular_jacobian = jacobian_rotation @ velocity_map
                if target.get('pitch_only'):
                    matrix=wxyz_to_matrix(actual_quaternion);forward=matrix[:,0]
                    derivative=np.asarray([-forward[1],forward[0],0.0])/max(float(np.hypot(forward[0],forward[1])),1e-9)
                    roll_derivative=np.asarray([matrix[2,2]*matrix[1,1]-matrix[2,1]*matrix[1,2],-matrix[2,2]*matrix[0,1]+matrix[2,1]*matrix[0,2],0.0])/max(float(matrix[2,1]**2+matrix[2,2]**2),1e-9)
                    block=np.zeros((3,velocity_map.shape[1]));block[1]=-float(solver_cfg['rotation_weight'])*keypoint_rotation_weight_scale[target_keypoint]*(derivative @ angular_jacobian)
                    roll_limit=target.get('roll_limit_rad')
                    if target.get('roll_target_rad') is not None or (roll_limit is not None and abs(math.atan2(matrix[2,1],matrix[2,2]))>roll_limit):
                        block[0]=-float(solver_cfg['rotation_weight'])*keypoint_rotation_weight_scale[target_keypoint]*(roll_derivative @ angular_jacobian)
                    rows.append(block)
                elif target_keypoint in FOOT_KEYPOINTS:
                    target_rotation = wxyz_to_matrix(
                        target["quaternion_wxyz"]
                    )
                    actual_rotation = wxyz_to_matrix(actual_quaternion)
                    relative_vector = Rotation.from_matrix(
                        target_rotation.T @ actual_rotation
                    ).as_rotvec()
                    relative_jacobian = (
                        _so3_left_jacobian_inverse(relative_vector)
                        @ target_rotation.T
                        @ angular_jacobian
                    )
                    rows.append(
                        float(solver_cfg.get("foot_tilt_weight", 8.0))
                        * relative_jacobian[:2]
                    )
                    yaw = float(relative_vector[2])
                    yaw_limit = math.radians(
                        max(
                            0.0,
                            float(solver_cfg.get("foot_yaw_limit_deg", 15.0)),
                        )
                    )
                    yaw_row = np.zeros(
                        (1, velocity_map.shape[1]), dtype=np.float64
                    )
                    if abs(yaw) > yaw_limit:
                        yaw_row[0] = (
                            float(
                                solver_cfg.get("foot_yaw_limit_weight", 8.0)
                            )
                            * math.copysign(1.0, yaw)
                            * relative_jacobian[2]
                        )
                    rows.append(yaw_row)
                else:
                    rotation_error = _rotation_residual(
                        target["quaternion_wxyz"], actual_quaternion
                    )
                    rows.append(
                        -float(solver_cfg["rotation_weight"])
                        * keypoint_rotation_weight_scale.get(
                            target_keypoint, 1.0
                        )
                        * _so3_right_jacobian_inverse(rotation_error)
                        @ angular_jacobian
                    )

            foot_bottoms = _foot_bottom_z_by_keypoint(
                model, data, geom_ids_by_foot
            )
            minimum_bottom = ground_height_m + foot_ground_clearance_m
            for keypoint in FOOT_KEYPOINTS:
                ground_row = np.zeros(
                    (1, velocity_map.shape[1]), dtype=np.float64
                )
                if foot_bottoms[keypoint] < minimum_bottom:
                    geom_id = min(
                        (int(item) for item in geom_ids_by_foot[keypoint]),
                        key=lambda item: geom_world_bottom_z(model, data, item),
                    )
                    ground_row[0] = (
                        -foot_ground_residual_weight
                        * _geom_bottom_z_jacobian(model, data, geom_id)
                        @ velocity_map
                    )
                rows.append(ground_row)
            if not lock_root:
                root_position_jacobian = np.zeros(
                    (3, velocity_map.shape[1]), dtype=np.float64
                )
                root_position_jacobian[:, :3] = (
                    float(solver_cfg.get("root_position_regularization", 2.5))
                    * np.eye(3)
                )
                rows.append(root_position_jacobian)
                root_rotation_jacobian = np.zeros_like(
                    root_position_jacobian
                )
                root_rotation_jacobian[:, 3:6] = (
                    float(solver_cfg.get("root_rotation_regularization", 1.2))
                    * np.eye(3)
                )
                rows.append(root_rotation_jacobian)
                if interaction_heading is not None:
                    # Only three root coordinates affect yaw. This tiny central
                    # difference avoids Euler singularity formula mistakes and
                    # does not require any additional MuJoCo FK evaluations.
                    yaw_row = np.zeros((1, velocity_map.shape[1]))
                    eps = 1.0e-6
                    for component in range(3):
                        delta = np.eye(3)[component] * eps
                        yaw_row[0, 3 + component] = (
                            _interaction_heading_residual(x[3:6] + delta, interaction_heading)
                            - _interaction_heading_residual(x[3:6] - delta, interaction_heading)
                        ) / (2 * eps)
                    rows.append(yaw_row)
            joint_jacobian = np.zeros(
                (len(controlled_names), velocity_map.shape[1]),
                dtype=np.float64,
            )
            joint_offset = 0 if lock_root else 6
            joint_jacobian[
                np.arange(len(controlled_names)),
                joint_offset + np.arange(len(controlled_names)),
            ] = joint_regularization
            rows.append(joint_jacobian)
            result_jacobian = np.vstack(rows)
            expected_rows = int(len(residual_cache_value))
            if result_jacobian.shape != (
                expected_rows,
                velocity_map.shape[1],
            ):
                raise RuntimeError(
                    "Analytic IK Jacobian shape mismatch: "
                    f"{result_jacobian.shape} != "
                    f"{(expected_rows, velocity_map.shape[1])}"
                )
            return result_jacobian

        gpu_jacobian_batch_count = 0
        gpu_jacobian_sample_count = 0
        gpu_jacobian_wall_s = 0.0
        if targets or posture_prior is not None:
            jacobian_structure = (
                _ik_jacobian_sparsity(
                    model,
                    targets=targets,
                    controlled_names=controlled_names,
                    geom_ids_by_foot=geom_ids_by_foot,
                    lock_root=lock_root,
                    interaction_heading=interaction_heading is not None,
                )
                if jacobian_mode
                in {
                    "kinematic_sparsity_finite_difference",
                    "colored_kinematic_finite_difference",
                }
                else None
            )
            jacobian_color_count: int | None = None
            def gpu_residual_batch(points: np.ndarray) -> np.ndarray:
                """Evaluate one colored-Jacobian batch with resident GPU FK."""

                nonlocal residual_evaluation_count
                samples = np.asarray(points, dtype=np.float64)
                if samples.ndim != 2 or samples.shape[1] != len(initial):
                    raise ValueError(
                        "GPU IK residual batch has invalid shape "
                        f"{samples.shape}; expected (*, {len(initial)})"
                    )
                from humanoidverse.deploy_gripper.gpu_batched_fk import (
                    BatchedRobotFK,
                )

                target_bindings = [
                    copy.deepcopy(binding) for _, binding, _ in targets
                ]
                foot_entries = [
                    (keypoint, int(geom_id))
                    for keypoint in FOOT_KEYPOINTS
                    for geom_id in geom_ids_by_foot[keypoint]
                ]
                frame_bindings = target_bindings + [
                    {"kind": "geom_id", "id": geom_id}
                    for _, geom_id in foot_entries
                ]
                gpu_device = os.environ.get("G1_IK_GPU_DEVICE", "cuda:0")
                cache_key = (
                    gpu_device,
                    len(samples),
                    tuple(
                        json.dumps(binding, sort_keys=True)
                        for binding in frame_bindings
                    ),
                )
                fk = gpu_fk_cache.get(cache_key)
                if fk is None:
                    fk = BatchedRobotFK(
                        model,
                        frame_bindings,
                        VLA_PICKER_DOF_NAMES,
                        batch_size=len(samples),
                        device=gpu_device,
                    )
                    gpu_fk_cache[cache_key] = fk

                if lock_root:
                    batch_root_position = np.repeat(
                        root_position.reshape(1, 3), len(samples), axis=0
                    )
                    batch_root_quaternion = np.repeat(
                        root_quaternion.reshape(1, 4), len(samples), axis=0
                    )
                    batch_joint_values = samples
                else:
                    batch_root_position = samples[:, :3]
                    xyzw = Rotation.from_rotvec(samples[:, 3:6]).as_quat()
                    batch_root_quaternion = xyzw[:, [3, 0, 1, 2]]
                    batch_joint_values = samples[:, 6:]
                batch_full_dof = np.repeat(
                    current.reshape(1, -1), len(samples), axis=0
                )
                batch_full_dof[:, controlled_dof] = batch_joint_values
                fk.upload(
                    batch_root_position,
                    batch_root_quaternion,
                    batch_full_dof,
                )
                fk.launch()
                positions, quaternions = fk.download()
                rotations = Rotation.from_quat(
                    quaternions[:, :, [1, 2, 3, 0]].reshape(-1, 4)
                ).as_matrix().reshape(
                    len(samples), len(frame_bindings), 3, 3
                )
                target_count = len(target_bindings)
                result = residual_batch_from_gpu_geometry(
                    samples,
                    positions,
                    quaternions,
                    rotations,
                    target_count=target_count,
                    foot_entries=foot_entries,
                )
                residual_evaluation_count += len(samples)
                return np.asarray(result, dtype=np.float64)

            def colored_jacobian(x: np.ndarray) -> np.ndarray:
                nonlocal jacobian_color_count, gpu_jacobian_batch_count
                nonlocal gpu_jacobian_sample_count, gpu_jacobian_wall_s
                cached = (
                    residual_cache_value
                    if residual_cache_x is not None
                    and np.array_equal(residual_cache_x, x)
                    else None
                )
                if cached is None:
                    cached = residual(x)
                if residual_backend == "gpu_batched_jacobian":
                    started_gpu_batch = time.perf_counter()
                    jacobian, jacobian_color_count = (
                        _batched_colored_forward_difference(
                            gpu_residual_batch,
                            x,
                            lower=variable_lower,
                            upper=variable_upper,
                            pattern=jacobian_structure,
                            base_value=cached,
                        )
                    )
                    gpu_jacobian_batch_count += 1
                    gpu_jacobian_sample_count += int(jacobian_color_count)
                    gpu_jacobian_wall_s += (
                        time.perf_counter() - started_gpu_batch
                    )
                else:
                    jacobian, jacobian_color_count = (
                        _colored_forward_difference(
                            residual,
                            x,
                            lower=variable_lower,
                            upper=variable_upper,
                            pattern=jacobian_structure,
                            base_value=cached,
                        )
                    )
                return jacobian

            solve_lower = variable_lower.copy()
            solve_upper = variable_upper.copy()
            joint_offset = 0 if lock_root else 6
            if maximum_consecutive_joint_step_rad > 0.0:
                solve_lower[joint_offset:] = np.maximum(
                    solve_lower[joint_offset:],
                    initial[joint_offset:]
                    - maximum_consecutive_joint_step_rad,
                )
                solve_upper[joint_offset:] = np.minimum(
                    solve_upper[joint_offset:],
                    initial[joint_offset:]
                    + maximum_consecutive_joint_step_rad,
                )
            if not lock_root and maximum_consecutive_root_step_m > 0.0:
                # SciPy accepts only independent box bounds.  Applying the
                # declared Euclidean root-step limit independently to x/y/z
                # permits a diagonal step up to sqrt(3) times larger than the
                # contract.  Use the inscribed cube so every accepted vector
                # step satisfies the public norm limit.
                root_component_step_m = (
                    maximum_consecutive_root_step_m / math.sqrt(3.0)
                )
                solve_lower[:3] = np.maximum(
                    solve_lower[:3],
                    initial[:3] - root_component_step_m,
                )
                solve_upper[:3] = np.minimum(
                    solve_upper[:3],
                    initial[:3] + root_component_step_m,
                )
            if (
                not lock_root
                and maximum_consecutive_root_rotation_step_rad > 0.0
            ):
                # Rotvec deltas are three-dimensional as well.  Keep their
                # component box inside the configured angular-norm ball;
                # otherwise a diagonal update can violate the downstream
                # SO(3) seam gate even though every component is in bounds.
                root_rotation_component_step_rad = (
                    maximum_consecutive_root_rotation_step_rad
                    / math.sqrt(3.0)
                )
                solve_lower[3:6] = np.maximum(
                    solve_lower[3:6],
                    initial[3:6] - root_rotation_component_step_rad,
                )
                solve_upper[3:6] = np.minimum(
                    solve_upper[3:6],
                    initial[3:6] + root_rotation_component_step_rad,
                )
            # A per-hand default reset is a genuine IK constraint.  Keep that
            # side's shoulder/elbow/wrist at the posture captured on entry to
            # this source Phase.  Tight optimizer bounds avoid both a direct
            # joint-reference override and redundant-IK drift caused by the
            # other hand, pelvis, head, or feet.
            if posture_hold_target is not None:
                for joint_name in held_joint_names:
                    variable_index = (
                        controlled_names.index(joint_name) + joint_offset
                    )
                    target_value = float(
                        posture_hold_target[VLA_PICKER_DOF_INDEX[joint_name]]
                    )
                    solve_lower[variable_index] = target_value - 1.0e-7
                    solve_upper[variable_index] = target_value + 1.0e-7
                    initial[variable_index] = target_value
            if grounded_default_pose_recovery:
                if lock_root:
                    raise ValueError(
                        "Grounded default-pose recovery requires an unlocked root"
                    )
                recovery_tolerance = 1.0e-7
                solve_lower[:2] = recovery_root_position[:2] - recovery_tolerance
                solve_upper[:2] = recovery_root_position[:2] + recovery_tolerance
                solve_lower[3:6] = recovery_root_rotvec - recovery_tolerance
                solve_upper[3:6] = recovery_root_rotvec + recovery_tolerance
                initial[:2] = recovery_root_position[:2]
                initial[3:6] = recovery_root_rotvec
                # Recover every non-held joint to the shared absolute default.
                # A carrying arm instead keeps the immutable phase-entry
                # posture captured above.  Held joints must win over the
                # default target; otherwise a default-recovery phase would
                # silently release or sweep the carried object.
                held_joint_name_set = set(held_joint_names)
                for controlled_index, default_target_value in enumerate(
                    nominal_joint
                ):
                    joint_name = controlled_names[controlled_index]
                    target_value = (
                        float(
                            posture_hold_target[
                                VLA_PICKER_DOF_INDEX[joint_name]
                            ]
                        )
                        if (
                            posture_hold_target is not None
                            and joint_name in held_joint_name_set
                        )
                        else float(default_target_value)
                    )
                    variable_index = joint_offset + controlled_index
                    solve_lower[variable_index] = (
                        target_value - recovery_tolerance
                    )
                    solve_upper[variable_index] = (
                        target_value + recovery_tolerance
                    )
                    initial[variable_index] = target_value
            feasible_initial = np.clip(
                initial,
                solve_lower + 1.0e-8,
                solve_upper - 1.0e-8,
            )
            result = least_squares(
                residual,
                feasible_initial,
                bounds=(solve_lower, solve_upper),
                max_nfev=int(solver_cfg["max_nfev"]),
                xtol=1.0e-6,
                ftol=1.0e-6,
                jac=(
                    analytic_jacobian
                    if jacobian_mode == "mujoco_analytic"
                    else (
                        colored_jacobian
                        if jacobian_mode
                        == "colored_kinematic_finite_difference"
                        else "2-point"
                    )
                ),
                jac_sparsity=(
                    jacobian_structure
                    if jacobian_mode
                    == "kinematic_sparsity_finite_difference"
                    else None
                ),
            )
            solved_variable = result.x
            success = bool(result.success)
            cost = float(result.cost)
            nfev = int(result.nfev)
            njev = None if result.njev is None else int(result.njev)
        else:
            solved_variable = nominal
            success = True
            cost = 0.0
            nfev = 0
            njev = 0
            jacobian_structure = None
            jacobian_color_count = None
        current = current.copy()
        current[controlled_dof] = (
            solved_variable if lock_root else solved_variable[6:]
        )
        if not lock_root:
            root_position = solved_variable[:3].copy()
            root_xyzw = Rotation.from_rotvec(solved_variable[3:6]).as_quat()
            root_quaternion = normalize_wxyz(root_xyzw[[3, 0, 1, 2]])
        maximum_posture_hold_error_rad = 0.0
        if posture_hold_target is not None and held_joint_names:
            maximum_posture_hold_error_rad = float(
                max(
                    abs(
                        float(current[VLA_PICKER_DOF_INDEX[joint_name]])
                        - float(
                            posture_hold_target[
                                VLA_PICKER_DOF_INDEX[joint_name]
                            ]
                        )
                    )
                    for joint_name in held_joint_names
                )
            )
            if maximum_posture_hold_error_rad > 2.0e-7:
                raise RuntimeError(
                    "Phase-start hand posture hold escaped its IK bounds: "
                    f"{maximum_posture_hold_error_rad:.9f} rad"
                )
        consecutive_joint_step_rad = float(
            np.max(
                np.abs(
                    current[controlled_dof] - seed_joint
                ),
                initial=0.0,
            )
        )
        consecutive_root_step_m = (
            0.0
            if lock_root
            else float(np.linalg.norm(root_position - initial[:3]))
        )
        consecutive_root_rotation_step_rad = (
            0.0
            if lock_root
            else float(
                np.linalg.norm(
                    _rotation_residual(
                        normalize_wxyz(
                            Rotation.from_rotvec(initial[3:6]).as_quat()[
                                [3, 0, 1, 2]
                            ]
                        ),
                        root_quaternion,
                    )
                )
            )
        )
        apply(solved_variable)
        foot_bottoms = _foot_bottom_z_by_keypoint(
            model, data, geom_ids_by_foot
        )
        postsolve_root_ground_lift_m = max(
            0.0,
            ground_height_m
            + foot_ground_clearance_m
            - min(foot_bottoms.values()),
        )
        postsolve_root_ground_correction_m = postsolve_root_ground_lift_m
        if grounded_default_pose_recovery:
            desired_bottom = (1.0 - recovery_progress) * recovery_base['support_bottom_z_m'] + recovery_progress * (ground_height_m + foot_ground_clearance_m)
            postsolve_root_ground_correction_m = desired_bottom - min(foot_bottoms.values())
        if abs(postsolve_root_ground_correction_m) > 0.0 and not lock_root:
            corrected_root_z = (
                float(solved_variable[2]) + postsolve_root_ground_correction_m
            )
            if not float(variable_lower[2]) <= corrected_root_z <= float(variable_upper[2]):
                raise RuntimeError(
                    "IK foot-ground root projection exceeds the configured "
                    f"root bound in phase {frame_index} ({keyframe['label']!r})"
                )
            solved_variable = solved_variable.copy()
            solved_variable[2] = corrected_root_z
            root_position = solved_variable[:3].copy()
            apply(solved_variable)
            foot_bottoms = _foot_bottom_z_by_keypoint(
                model, data, geom_ids_by_foot
            )
            consecutive_root_step_m = float(np.linalg.norm(root_position - initial[:3]))
        minimum_allowed_bottom_m = ground_height_m - foot_ground_tolerance_m
        penetrating_feet = {
            keypoint: bottom
            for keypoint, bottom in foot_bottoms.items()
            if bottom < minimum_allowed_bottom_m
        }
        if penetrating_feet:
            details = ", ".join(
                f"{keypoint}={bottom:.6f}m"
                for keypoint, bottom in penetrating_feet.items()
            )
            raise RuntimeError(
                "IK foot-ground validation failed for phase "
                f"{frame_index} ({keyframe['label']!r}): {details}; "
                f"ground={ground_height_m:.6f}m, "
                f"tolerance={foot_ground_tolerance_m:.6f}m"
            )
        errors = {}
        maximum_position = 0.0
        maximum_rotation = 0.0
        for keypoint, binding, target in targets:
            actual_position, actual_quaternion = frame_pose(model, data, binding)
            position_error_xyz = (
                np.asarray(target["position"], dtype=np.float64)
                - actual_position
            )
            if target.get("pitch_only"): position_error_xyz = np.zeros(3)
            position_error = float(np.linalg.norm(position_error_xyz))
            orientation_diagnostics: dict[str, Any] = {}
            if bool(target.get("orientation_enabled", False)):
                full_rotation_error = math.degrees(
                    float(
                        np.linalg.norm(
                            _rotation_residual(
                                target["quaternion_wxyz"], actual_quaternion
                            )
                        )
                    )
                )
                if target.get('pitch_only'):
                    rotation_error=float(np.degrees(np.linalg.norm(pitch_only_error(target['pitch_target_rad'],actual_quaternion,target.get('roll_target_rad',0.0),target.get('roll_limit_rad')))))
                elif keypoint in FOOT_KEYPOINTS:
                    tilt, yaw = _foot_relative_tilt_yaw(
                        target["quaternion_wxyz"], actual_quaternion
                    )
                    foot_tilt_error_deg = math.degrees(
                        float(np.linalg.norm(tilt))
                    )
                    foot_yaw_offset_deg = math.degrees(yaw)
                    foot_yaw_limit_deg = max(
                        0.0,
                        float(solver_cfg.get("foot_yaw_limit_deg", 15.0)),
                    )
                    foot_yaw_excess_deg = max(
                        0.0,
                        abs(foot_yaw_offset_deg) - foot_yaw_limit_deg,
                    )
                    # Generic rotation gates see only constraint violation;
                    # bounded in-plane yaw is an intentional IK degree of
                    # freedom, not tracking error.
                    rotation_error = max(
                        foot_tilt_error_deg, foot_yaw_excess_deg
                    )
                    orientation_diagnostics = {
                        "full_rotation_error_deg": full_rotation_error,
                        "foot_tilt_error_deg": foot_tilt_error_deg,
                        "foot_yaw_offset_deg": foot_yaw_offset_deg,
                        "foot_yaw_limit_deg": foot_yaw_limit_deg,
                        "foot_yaw_excess_deg": foot_yaw_excess_deg,
                    }
                else:
                    rotation_error = full_rotation_error
            else:
                rotation_error = 0.0
            errors[keypoint] = {
                "position_error_m": position_error,
                "position_error_xyz_m": position_error_xyz.tolist(),
                "effective_target_position": copy.deepcopy(target["position"]),
                "authored_target_position": copy.deepcopy(
                    target.get("authored_position", target["position"])
                ),
                "target_ground_lift_m": float(
                    target.get("target_ground_lift_m", 0.0)
                ),
                "rotation_error_deg": rotation_error,
                "actual_position": actual_position.tolist(),
                "actual_quaternion_wxyz": actual_quaternion.tolist(),
                **orientation_diagnostics,
            }
            maximum_position = max(maximum_position, position_error)
            maximum_rotation = max(maximum_rotation, rotation_error)
        posture_stability = {"enabled": posture_stability_enabled}
        if posture_stability_enabled:
            root_position_delta_m = float(
                np.linalg.norm(root_position - stability_root_position)
            )
            root_tilt_vector, _root_yaw_delta = _foot_relative_tilt_yaw(
                stability_root_quaternion, root_quaternion
            )
            root_tilt_delta_deg = math.degrees(
                float(np.linalg.norm(root_tilt_vector))
            )
            waist_tilt_delta_rad = max(
                abs(
                    float(current[VLA_PICKER_DOF_INDEX[name]])
                    - float(stability_joint_target[VLA_PICKER_DOF_INDEX[name]])
                )
                for name in ("waist_roll_joint", "waist_pitch_joint")
            )
            foot_tilt_delta_deg = max(
                float(errors[keypoint].get("foot_tilt_error_deg", 0.0))
                for keypoint in FOOT_KEYPOINTS
            )
            limits = {
                "root_position_delta_m": float(
                    solver_cfg.get(
                        "posture_stability_max_root_position_delta_m", 0.06
                    )
                ),
                "root_tilt_delta_deg": float(
                    solver_cfg.get(
                        "posture_stability_max_root_tilt_delta_deg", 4.0
                    )
                ),
                "waist_tilt_delta_rad": float(
                    solver_cfg.get(
                        "posture_stability_max_waist_tilt_delta_rad", 0.12
                    )
                ),
                "foot_tilt_delta_deg": float(
                    solver_cfg.get(
                        "posture_stability_max_foot_tilt_delta_deg", 2.0
                    )
                ),
            }
            measurements = {
                "root_position_delta_m": root_position_delta_m,
                "root_tilt_delta_deg": root_tilt_delta_deg,
                "waist_tilt_delta_rad": waist_tilt_delta_rad,
                "foot_tilt_delta_deg": foot_tilt_delta_deg,
            }
            violations = {
                name: {"value": value, "limit": limits[name]}
                for name, value in measurements.items()
                if value > limits[name] + 1.0e-9
            }
            posture_stability = {
                "enabled": True,
                "passed": not violations,
                "gate_mode": (
                    "diagnostic_only"
                    if posture_stability_diagnostics_only
                    else "fail_closed"
                ),
                "reference": "immutable_uncompensated_phase_entry",
                "measurements": measurements,
                "limits": limits,
                "violations": violations,
                "pure_reference_gate": True,
            }
            if violations and not posture_stability_diagnostics_only:
                raise RuntimeError(
                    "Compensated IK posture stability gate failed for phase "
                    f"{frame_index} ({keyframe['label']!r}): {violations}"
                )
        record = {
            "index": frame_index,
            "label": str(keyframe["label"]),
            "time_s": float(keyframe["time_s"]),
            "least_squares_success": success,
            "least_squares_cost": cost,
            "least_squares_nfev": nfev,
            "least_squares_njev": njev,
            "residual_evaluation_count": int(residual_evaluation_count),
            "residual_backend": residual_backend,
            "scene_contact_evaluation_enabled": False,
            "scene_obstacle_avoidance_enabled": False,
            "automatic_torso_pitch_constraint_enabled": False,
            "jacobian_mode": jacobian_mode,
            "gpu_jacobian_batch_count": int(gpu_jacobian_batch_count),
            "gpu_jacobian_sample_count": int(gpu_jacobian_sample_count),
            "gpu_jacobian_wall_s": float(gpu_jacobian_wall_s),
            "jacobian_sparsity_density": (
                None
                if jacobian_structure is None
                else float(np.mean(jacobian_structure))
            ),
            "jacobian_color_count": jacobian_color_count,
            # Keep the historical/public meaning: explicit operator intent.
            # Internal support-foot constraints are reported separately.
            "constrained_keypoints": sorted(authored_target_names),
            "solver_constrained_keypoints": [item[0] for item in targets],
            "authored_constrained_keypoints": sorted(authored_target_names),
            "support_foot_constraints": [
                keypoint
                for keypoint in FOOT_KEYPOINTS
                if keypoint not in authored_target_names
            ],
            "foot_bottom_z_m": copy.deepcopy(foot_bottoms),
            "ground_height_m": ground_height_m,
            "foot_ground_clearance_m": foot_ground_clearance_m,
            "postsolve_root_ground_lift_m": postsolve_root_ground_lift_m,
            "foot_ground_validation_passed": True,
            "position_error_m": maximum_position,
            "rotation_error_deg": maximum_rotation,
            "errors": errors,
            "full_dof": current.tolist(),
            "joint_posture_prior": {
                "enabled": posture_prior is not None,
                "representation": (
                    posture_prior["representation"] if posture_prior is not None else None
                ),
                "soft_constraint_only": True,
                "used_as_solver_warm_start": posture_prior is not None,
                "target_full_dof": (
                    posture_target_full_dof.tolist() if posture_prior is not None else None
                ),
                "maximum_controlled_joint_deviation_rad": (
                    float(
                        np.max(
                            np.abs(
                                current[controlled_dof]
                                - posture_target_full_dof[controlled_dof]
                            )
                        )
                    )
                    if posture_prior is not None and len(controlled_dof)
                    else 0.0
                ),
            },
            "phase_start_posture_hold": {
                "keypoints": list(phase_start_posture_holds),
                "joint_names": list(held_joint_names),
                "source": "phase_entry_reference",
                "maximum_joint_error_rad": maximum_posture_hold_error_rad,
                "implemented_as_ik_bounds": True,
                "direct_joint_override_used": False,
            },
            "grounded_default_pose_recovery": {
                "enabled": grounded_default_pose_recovery,
                "mode": default_pose_recovery_mode,
                "progress": recovery_progress,
                "root_xy_source": "phase_entry_reference",
                "root_yaw_source": "phase_entry_reference",
                "root_roll_pitch_target": "level",
                "joint_target": "shared_navigation_default_full_dof",
                "root_z_source": "actual_foot_collision_geometry",
                "implemented_inside_reference_generation": True,
                "physical_state_write_used": False,
            },
            "posture_stability": posture_stability,
            "continuity": {
                "maximum_controlled_joint_step_rad": (
                    consecutive_joint_step_rad
                ),
                "root_position_step_m": consecutive_root_step_m,
                "root_rotation_step_rad": (
                    consecutive_root_rotation_step_rad
                ),
                "trust_region_enabled": bool(
                    maximum_consecutive_joint_step_rad > 0.0
                    or maximum_consecutive_root_step_m > 0.0
                    or maximum_consecutive_root_rotation_step_rad > 0.0
                ),
            },
        }
        records.append(record)
        solved_dof.append(current.copy())
        solved_root_positions.append(root_position.copy())
        solved_root_quaternions.append(root_quaternion.copy())

    stability_records = [
        record["posture_stability"]
        for record in records
        if bool(record["posture_stability"].get("enabled", False))
    ]
    project["solution"] = {
        "records": records,
        "solved_full_dof": np.asarray(solved_dof).tolist(),
        "solved_root_positions": np.asarray(solved_root_positions).tolist(),
        "solved_root_quaternions_wxyz": np.asarray(solved_root_quaternions).tolist(),
        "phase_start_full_dof": np.asarray(phase_start_dof).tolist(),
        "phase_start_root_positions": np.asarray(
            phase_start_root_positions
        ).tolist(),
        "phase_start_root_quaternions_wxyz": np.asarray(
            phase_start_root_quaternions
        ).tolist(),
        "maximum_position_error_m": max(r["position_error_m"] for r in records),
        "maximum_rotation_error_deg": max(r["rotation_error_deg"] for r in records),
        "controlled_joint_names": list(controlled_names),
        "root_locked": lock_root,
        "lower_body_locked": lock_lower_body,
        "foot_constraint_contract": "fixed_xyz_tilt_bounded_yaw_v2",
        "ground_height_m": ground_height_m,
        "ground_height_source": ground_height_source,
        "foot_ground_clearance_m": foot_ground_clearance_m,
        "foot_position_weight": float(
            solver_cfg.get("foot_position_weight", 40.0)
        ),
        "foot_tilt_weight": float(solver_cfg.get("foot_tilt_weight", 8.0)),
        "foot_yaw_limit_deg": float(
            solver_cfg.get("foot_yaw_limit_deg", 15.0)
        ),
        "foot_ground_penetration_tolerance_m": foot_ground_tolerance_m,
        "foot_ground_validation_passed": True,
        "initial_root_ground_lift_m": initial_root_ground_lift_m,
        "initial_foot_bottom_z_before_lift_m": initial_foot_bottoms,
        "support_foot_anchor_contract": "immutable_phase_entry_xyz_tilt_v1",
        "posture_stability": {
            "enabled": bool(stability_records),
            "passed": all(
                bool(record.get("passed", False))
                for record in stability_records
            ),
            "maximum_measurements": (
                {
                    name: max(
                        float(record["measurements"][name])
                        for record in stability_records
                    )
                    for name in (
                        "root_position_delta_m",
                        "root_tilt_delta_deg",
                        "waist_tilt_delta_rad",
                        "foot_tilt_delta_deg",
                    )
                }
                if stability_records
                else {}
            ),
            "limits": (
                copy.deepcopy(stability_records[0]["limits"])
                if stability_records
                else {}
            ),
        },
        "continuity": {
            "maximum_controlled_joint_step_rad": max(
                float(record["continuity"]["maximum_controlled_joint_step_rad"])
                for record in records
            ),
            "maximum_root_position_step_m": max(
                float(record["continuity"]["root_position_step_m"])
                for record in records
            ),
            "maximum_root_rotation_step_rad": max(
                float(record["continuity"]["root_rotation_step_rad"])
                for record in records
            ),
            "configured_limits": {
                "joint_step_rad": maximum_consecutive_joint_step_rad,
                "root_position_step_m": maximum_consecutive_root_step_m,
                "root_rotation_step_rad": (
                    maximum_consecutive_root_rotation_step_rad
                ),
            },
        },
        "root_position": start_root_position.tolist(),
        "root_quaternion_wxyz": interaction_start_quaternion_wxyz(project).tolist(),
        "input_fingerprint": spatial_plan_fingerprint(project),
        "valid_through_phase_index": len(records) - 1,
        "authoring_prefix_only": False,
    }
    return project["solution"]


def _interpolate_pose(
    start: dict[str, Any], end: dict[str, Any], alpha: float
) -> dict[str, Any]:
    amount = float(quintic(np.asarray([np.clip(alpha, 0.0, 1.0)]))[0])
    position = np.asarray(start["position"], dtype=np.float64) + amount * (
        np.asarray(end["position"], dtype=np.float64)
        - np.asarray(start["position"], dtype=np.float64)
    )
    quaternions_wxyz = np.asarray(
        [normalize_wxyz(start["quaternion_wxyz"]), normalize_wxyz(end["quaternion_wxyz"])],
        dtype=np.float64,
    )
    quaternion = Slerp(
        [0.0, 1.0],
        Rotation.from_quat(quaternions_wxyz[:, [1, 2, 3, 0]]),
    )([amount]).as_quat()[0][[3, 0, 1, 2]]
    return {
        "position": position.tolist(),
        "quaternion_wxyz": normalize_wxyz(quaternion).tolist(),
        "orientation_enabled": bool(
            start.get("orientation_enabled", False)
            or end.get("orientation_enabled", False)
        ),
        "constrained": True,
    }


def build_dense_spatial_timeline(project: dict[str, Any]) -> dict[str, Any]:
    """Sample human keypoint anchors at 50 Hz before numerical IK.

    Each source phase pose is its phase-end target. An untouched point has no
    anchors and stays unconstrained. Every authored point starts from FK of the
    default interaction posture at t=0, then phase-end anchors are joined in
    Cartesian position/orientation. The final authored pose is held afterward.
    """

    ensure_phase_schema(project)
    resolve_linked_keypoint_poses(project)
    source = project["timeline"]["keyframes"]
    if not source:
        raise ValueError("At least one keyframe is required")
    times = np.asarray([float(item["time_s"]) for item in source], dtype=np.float64)
    if np.any(np.diff(times) <= 0.0):
        raise ValueError("Keyframe times must be strictly increasing")
    total_duration = times[-1]
    dense_times = (
        np.arange(int(round(total_duration * CONTROL_HZ)) + 1, dtype=np.float64)
        / CONTROL_HZ
    )
    dense = []
    for dense_index, dense_time in enumerate(dense_times):
        source_index = int(np.searchsorted(times, dense_time, side="left"))
        source_index = max(0, min(source_index, len(source) - 1))
        dense.append(
            {
                "label": f"spatial_{dense_index:05d}",
                "time_s": float(dense_time),
                "duration_s": 1.0 / CONTROL_HZ,
                "phase_type": str(source[source_index]["phase_type"]),
                "poses": copy.deepcopy(source[source_index]["poses"]),
                "hands": copy.deepcopy(source[source_index]["hands"]),
                "linked_interaction_frame": str(
                    source[source_index]["linked_interaction_frame"]
                ),
                "runtime_compensation": copy.deepcopy(
                    source[source_index]["runtime_compensation"]
                ),
                "phase_start_posture_holds": copy.deepcopy(
                    source[source_index].get(
                        "phase_start_posture_holds", []
                    )
                ),
                "phase_start_posture_hold_group": (
                    f"source_phase_{source_index:05d}"
                ),
                **({"body_heading_reference": source[source_index]["body_heading_reference"]}
                   if source[source_index].get("body_heading_reference") is not None else {}),
                **(
                    {
                        "default_pose_recovery_mode": source[source_index][
                            "default_pose_recovery_mode"
                        ],
                        "default_pose_recovery_group": (
                            f"source_phase_{source_index:05d}"
                        ),
                        "default_pose_recovery_progress": float(
                            quintic(
                                np.asarray(
                                    [
                                        np.clip(
                                            (
                                                dense_time
                                                - (
                                                    0.0
                                                    if source_index == 0
                                                    else float(
                                                        times[source_index - 1]
                                                    )
                                                )
                                            )
                                            / max(
                                                float(
                                                    source[source_index][
                                                        "duration_s"
                                                    ]
                                                ),
                                                1.0 / CONTROL_HZ,
                                            ),
                                            0.0,
                                            1.0,
                                        )
                                    ]
                                )
                            )[0]
                        ),
                    }
                    if source[source_index].get(
                        "default_pose_recovery_mode"
                    )
                    else {}
                ),
            }
        )
        for pose in dense[-1]["poses"].values():
            pose["constrained"] = False
            pose["link_enabled"] = False

    model = _load_mjcf_model(project["scene"]["mjcf_path"])
    data = mujoco.MjData(model)
    root = project["robot"]["interaction_start"]
    apply_reference(
        model,
        data,
        root_position=root["position"],
        root_quaternion_wxyz=interaction_start_quaternion_wxyz(project),
        full_dof=project["robot"]["default_full_dof"],
    )
    default_poses: dict[str, dict[str, Any]] = {}
    for keypoint in KEYPOINT_ORDER:
        position, quaternion = frame_pose(
            model, data, project["robot"]["keypoint_bindings"][keypoint]
        )
        default_poses[keypoint] = {
            "position": position.tolist(),
            "quaternion_wxyz": quaternion.tolist(),
            "orientation_enabled": bool(
                source[0]["poses"][keypoint].get("orientation_enabled", False)
            ),
            "constrained": True,
            "link_enabled": False,
        }

    for keypoint in KEYPOINT_ORDER:
        authored = [
            index
            for index, item in enumerate(source)
            if phase_allows_body_pose_editing(item)
            and bool(item["poses"][keypoint].get("constrained", False))
        ]
        if not authored:
            continue
        anchors: list[tuple[float, dict[str, Any]]] = [
            (0.0, copy.deepcopy(default_poses[keypoint]))
        ]
        anchors.extend(
            (float(times[index]), copy.deepcopy(source[index]["poses"][keypoint]))
            for index in authored
        )

        def pose_at_anchor_time(query_time: float) -> dict[str, Any]:
            ordered = sorted(anchors, key=lambda item: item[0])
            for anchor_time, anchor_pose in ordered:
                if abs(anchor_time - query_time) <= 1.0e-9:
                    return copy.deepcopy(anchor_pose)
            if query_time <= ordered[0][0]:
                return copy.deepcopy(ordered[0][1])
            if query_time >= ordered[-1][0]:
                return copy.deepcopy(ordered[-1][1])
            right = next(
                index
                for index in range(1, len(ordered))
                if query_time < ordered[index][0]
            )
            start_time, start_pose = ordered[right - 1]
            end_time, end_pose = ordered[right]
            return _interpolate_pose(
                start_pose,
                end_pose,
                (query_time - start_time) / (end_time - start_time),
            )

        # A hand-only phase owns only the gripper schedule. Insert equal body
        # anchors at its start/end so later Cartesian targets cannot start
        # moving the body during the open/close interval.
        for phase in source:
            if phase_allows_body_pose_editing(phase):
                continue
            phase_end = float(phase["time_s"])
            phase_start = phase_end - float(phase["duration_s"])
            inherited_pose = pose_at_anchor_time(phase_start)
            if not any(abs(time - phase_start) <= 1.0e-9 for time, _ in anchors):
                anchors.append((phase_start, copy.deepcopy(inherited_pose)))
            if not any(abs(time - phase_end) <= 1.0e-9 for time, _ in anchors):
                anchors.append((phase_end, copy.deepcopy(inherited_pose)))
            anchors.sort(key=lambda item: item[0])
        for dense_index, dense_time in enumerate(dense_times):
            if dense[dense_index].get("default_pose_recovery_mode"):
                # Recovery owns joint/root posture, not an earlier phase's
                # Cartesian hand/head/pelvis anchors.
                continue
            if dense_time <= anchors[0][0] + 1.0e-12:
                pose = copy.deepcopy(anchors[0][1])
                pose["constrained"] = True
            elif dense_time >= anchors[-1][0] - 1.0e-12:
                pose = copy.deepcopy(anchors[-1][1])
                pose["constrained"] = True
            else:
                right = next(i for i in range(1, len(anchors)) if dense_time <= anchors[i][0])
                start_time, start_pose = anchors[right - 1]
                end_time, end_pose = anchors[right]
                pose = _interpolate_pose(
                    start_pose,
                    end_pose,
                    (dense_time - start_time) / (end_time - start_time),
                )
            pose["link_enabled"] = False
            dense[dense_index]["poses"][keypoint] = pose

    # A phase posture prior is an endpoint preference, not a trajectory. For
    # dense frozen-time IK, interpolate its nominal with the same quintic time
    # parameter so the soft preference cannot create a frame-1 joint jump.
    prior_endpoints: list[np.ndarray] = []
    prior_enabled_through: list[bool] = []
    prior_base = np.asarray(project["robot"]["default_full_dof"], dtype=np.float64)
    seen_prior = False
    for source_index, phase in enumerate(source):
        prior = validate_joint_posture_prior(
            phase.get("joint_posture_prior"),
            context=f"timeline.keyframes[{source_index}].joint_posture_prior",
        )
        if prior is not None:
            seen_prior = True
            if prior["representation"] == JOINT_POSTURE_PRIOR_RELATIVE:
                prior_base = prior_base + np.asarray(prior["delta_rad"], dtype=np.float64)
            else:
                prior_base = np.asarray(prior["target_full_dof"], dtype=np.float64)
        prior_endpoints.append(prior_base.copy())
        prior_enabled_through.append(seen_prior)
    initial_prior = np.asarray(project["robot"]["default_full_dof"], dtype=np.float64)
    for dense_index, dense_time in enumerate(dense_times):
        source_index = int(np.searchsorted(times, dense_time, side="left"))
        source_index = max(0, min(source_index, len(source) - 1))
        if not prior_enabled_through[source_index]:
            dense[dense_index].pop("joint_posture_prior", None)
            continue
        start_time = 0.0 if source_index == 0 else float(times[source_index - 1])
        end_time = float(times[source_index])
        start_target = initial_prior if source_index == 0 else prior_endpoints[source_index - 1]
        end_target = prior_endpoints[source_index]
        raw_alpha = 1.0 if end_time <= start_time else (dense_time - start_time) / (end_time - start_time)
        amount = float(quintic(np.asarray([np.clip(raw_alpha, 0.0, 1.0)]))[0])
        target = start_target + amount * (end_target - start_target)
        dense[dense_index]["joint_posture_prior"] = {
            "enabled": True,
            "representation": JOINT_POSTURE_PRIOR_ABSOLUTE,
            "joint_names": list(VLA_PICKER_DOF_NAMES),
            "target_full_dof": target.tolist(),
            "soft_constraint_only": True,
            "regularization_source": JOINT_POSTURE_REGULARIZATION_SOURCE,
        }
    return {"fps": CONTROL_HZ, "keyframes": dense}


def prepend_operation_initial_pose_handoff(
    project: dict[str, Any], solution: dict[str, Any]
) -> dict[str, Any]:
    """Prepend Auto Route default -> edited operation pose with a C2 seam."""

    duration_s = operation_initial_pose_handoff_duration_s(project)
    source = np.asarray(
        project["robot"]["auto_route_default_full_dof"], dtype=np.float64
    )
    target = np.asarray(
        project["robot"]["default_full_dof"], dtype=np.float64
    )
    if duration_s <= 0.0:
        solution["initial_pose_handoff"] = {
            "enabled": False,
            "duration_s": 0.0,
            "frames": 1,
            "source": "auto_route_default_pose",
            "target": "operation_initial_pose",
            "shared_endpoint_kept_once": True,
        }
        return solution

    phase_frames = int(round(duration_s * CONTROL_HZ)) + 1
    alpha = quintic(np.linspace(0.0, 1.0, phase_frames, dtype=np.float64))
    handoff_dof = source[None] + alpha[:, None] * (target - source)[None]
    root = project["robot"]["interaction_start"]
    root_position = np.asarray(root["position"], dtype=np.float64)
    root_quaternion = interaction_start_quaternion_wxyz(project)
    handoff_root_positions = np.repeat(
        root_position[None], phase_frames, axis=0
    )
    handoff_root_quaternions = np.repeat(
        root_quaternion[None], phase_frames, axis=0
    )

    solved_dof = np.asarray(solution["solved_full_dof"], dtype=np.float64)
    solved_root_positions = np.asarray(
        solution["solved_root_positions"], dtype=np.float64
    )
    solved_root_quaternions = np.asarray(
        solution["solved_root_quaternions_wxyz"], dtype=np.float64
    )
    # The t=0 Cartesian anchors were produced by FK from this exact target.
    # Preserve the authored target bit-for-bit so the handoff endpoint cannot
    # inherit a tiny numerical least-squares perturbation.
    solved_dof[0] = target
    solved_root_positions[0] = root_position
    solved_root_quaternions[0] = root_quaternion
    solution["solved_full_dof"] = np.concatenate(
        [handoff_dof, solved_dof[1:]], axis=0
    ).tolist()
    solution["solved_root_positions"] = np.concatenate(
        [handoff_root_positions, solved_root_positions[1:]], axis=0
    ).tolist()
    solution["solved_root_quaternions_wxyz"] = np.concatenate(
        [handoff_root_quaternions, solved_root_quaternions[1:]], axis=0
    ).tolist()
    solution["initial_pose_handoff"] = {
        "enabled": True,
        "duration_s": float((phase_frames - 1) / CONTROL_HZ),
        "frames": int(phase_frames),
        "source": "auto_route_default_pose",
        "target": "user_edited_operation_initial_pose",
        "interpolation": "quintic_smootherstep",
        "root_position_fixed": True,
        "root_quaternion_fixed": True,
        "all_29_dof_interpolated_together": True,
        "shared_endpoint_kept_once": True,
        "source_pose_path": str(
            project["robot"]["auto_route_default_pose_path"]
        ),
    }
    return solution


def solve_project_spatial_timeline(project: dict[str, Any]) -> dict[str, Any]:
    input_fingerprint = spatial_plan_fingerprint(project)
    dense_project = copy.deepcopy(project)
    dense_project["timeline"] = build_dense_spatial_timeline(project)
    dense_project.pop("solution", None)
    solution = solve_project_keyframes(dense_project)
    prepend_operation_initial_pose_handoff(project, solution)
    solution["sampled_cartesian_keypoints_at_50hz"] = True
    solution["source_keyframe_count"] = len(project["timeline"]["keyframes"])
    solution["input_fingerprint"] = input_fingerprint
    project["solution"] = solution
    return solution


def solve_project_fast_preview_timeline(project: dict[str, Any]) -> dict[str, Any]:
    """Build a fast 50 Hz UI preview from one IK solve per phase endpoint.

    This is deliberately a display artifact, not the rollout reference. The
    runtime executor must resolve live object poses and solve each phase from
    the current reference endpoint, as declared by the exported keypoint plan.
    """

    ensure_phase_schema(project)
    input_fingerprint = spatial_plan_fingerprint(project)
    endpoint_project = copy.deepcopy(project)
    endpoint_project.pop("solution", None)
    endpoint_solution = solve_project_keyframes(endpoint_project)
    endpoint_dof = np.asarray(
        endpoint_solution["solved_full_dof"], dtype=np.float64
    )
    endpoint_root_positions = np.asarray(
        endpoint_solution["solved_root_positions"], dtype=np.float64
    )
    endpoint_root_quaternions = np.asarray(
        endpoint_solution["solved_root_quaternions_wxyz"], dtype=np.float64
    )
    phases = project["timeline"]["keyframes"]

    root = project["robot"]["interaction_start"]
    previous_dof = np.asarray(
        project["robot"]["default_full_dof"], dtype=np.float64
    )
    previous_root_position = np.asarray(root["position"], dtype=np.float64)
    previous_root_quaternion = interaction_start_quaternion_wxyz(project)
    dense_dof = [previous_dof.copy()]
    dense_root_positions = [previous_root_position.copy()]
    dense_root_quaternions = [previous_root_quaternion.copy()]
    recovery_grounding = []

    for index, phase in enumerate(phases):
        frame_count = max(
            1, int(round(float(phase["duration_s"]) * CONTROL_HZ))
        )
        alpha = quintic(
            np.arange(1, frame_count + 1, dtype=np.float64) / frame_count
        )
        end_dof = endpoint_dof[index]
        end_root_position = endpoint_root_positions[index]
        end_root_quaternion = endpoint_root_quaternions[index]
        segment_dof = previous_dof[None] + alpha[:, None] * (
            end_dof - previous_dof
        )[None]
        segment_root_positions = previous_root_position[None] + alpha[:, None] * (
            end_root_position - previous_root_position
        )[None]
        rotations = Slerp(
            [0.0, 1.0],
            Rotation.from_quat(
                np.asarray(
                    [previous_root_quaternion, end_root_quaternion]
                )[:, [1, 2, 3, 0]]
            ),
        )(alpha).as_quat()[:, [3, 0, 1, 2]]
        if phase.get("default_pose_recovery_mode") == GROUNDED_DEFAULT_POSE_RECOVERY_MODE:
            # Use the same support projection as runtime default recovery.
            # Include the active seam so frame zero remains bit-exact, then
            # drop it once when appending this phase to the preview timeline.
            policy_indices = [VLA_PICKER_DOF_INDEX[name] for name in POLICY_DOF_NAMES]
            grounded_roots, grounding = ground_root_height_trajectory_from_foot_geometry(
                root_positions=np.vstack([previous_root_position, segment_root_positions]),
                root_quaternions_xyzw=np.vstack([previous_root_quaternion, rotations])[:, [1, 2, 3, 0]],
                policy_dof=np.vstack([previous_dof, segment_dof])[:, policy_indices],
                mjcf_path=project["scene"]["mjcf_path"],
                target_ground_clearance_m=float(project["solver"].get("foot_ground_clearance_m", 0.002)),
                support_transition_progress=np.concatenate([[0.0], alpha]),
            )
            segment_root_positions = grounded_roots[1:]
            recovery_grounding.append({"phase_index": index, **grounding})
        dense_dof.extend(segment_dof)
        dense_root_positions.extend(segment_root_positions)
        dense_root_quaternions.extend(
            normalize_wxyz(quaternion) for quaternion in rotations
        )
        previous_dof = end_dof.copy()
        previous_root_position = segment_root_positions[-1].copy()
        previous_root_quaternion = end_root_quaternion.copy()

    solution = copy.deepcopy(endpoint_solution)
    solution["solved_full_dof"] = np.asarray(dense_dof).tolist()
    solution["solved_root_positions"] = np.asarray(
        dense_root_positions
    ).tolist()
    solution["solved_root_quaternions_wxyz"] = np.asarray(
        dense_root_quaternions
    ).tolist()
    solution["preview_method"] = "endpoint_ik_plus_quintic_joint_interpolation"
    solution["preview_only_not_rollout_reference"] = True
    solution["endpoint_ik_solves"] = len(phases)
    solution["sampled_at_50hz"] = True
    solution["source_keyframe_count"] = len(phases)
    solution["preview_recovery_grounding"] = recovery_grounding
    solution["input_fingerprint"] = input_fingerprint
    prepend_operation_initial_pose_handoff(project, solution)
    project["solution"] = solution
    return solution


__all__ = ['REPO_ROOT', 'reuse_mjcf_models_during_call', '_rotation_residual', '_so3_left_jacobian_inverse', '_so3_right_jacobian_inverse', '_foot_relative_tilt_yaw', '_horizontal_ground_height_m', '_foot_geom_ids_by_keypoint', '_foot_bottom_z_by_keypoint', '_geom_bottom_z_from_world_pose', '_geom_bottom_z_jacobian', '_foot_target_bottom_z', 'validate_motionlib_foot_ground_clearance', 'ground_root_height_trajectory_from_foot_geometry', '_body_ancestor_ids', '_ik_jacobian_sparsity', '_greedy_column_groups', '_colored_forward_difference', '_ik_variable_velocity_map', 'solve_project_keyframes', '_interpolate_pose', 'build_dense_spatial_timeline', 'prepend_operation_initial_pose_handoff', 'solve_project_spatial_timeline', 'solve_project_fast_preview_timeline']
