#!/usr/bin/env python3
"""Project schema, timeline, pose, and shared math for the G1 IK planner."""

from __future__ import annotations

import copy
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
SCHEMA = "g1_interactive_ik_project_v1"
TASK_TIMELINE_SCHEMA = "g1_interactive_task_timeline_v2"
TASK_SEGMENT_TYPES = ("ik", "sonic")
DEFAULT_SEGMENT_HANDOFF_DURATION_S = 1.0
PHASE_TYPES = ("spatial_motion", "close_hand", "open_hand", "hold")
HAND_ONLY_PHASE_TYPES = frozenset({"close_hand", "open_hand"})
DEFAULT_PHASE_DURATION_S = 3.0
PHASE_DURATION_DEFAULTS_VERSION = "phase_default_3s_v1"
# ``mj_saveLastXML`` writes decimal text and can introduce a few micrometres of
# round-trip error when a compiled scene is saved and loaded again.  Keep this
# validation strict enough to catch real pose propagation bugs, while allowing
# the serializer's harmless numeric quantization.
RUNTIME_MJCF_POSE_ROUNDTRIP_POSITION_TOLERANCE_M = 1.0e-5
RUNTIME_MJCF_POSE_ROUNDTRIP_ROTATION_TOLERANCE_DEG = 1.0e-3
DEFAULT_RUNTIME_COMPENSATION = {
    "enabled": False,
    # Binding does not grant physical rollout correction authority. Authors
    # must explicitly select every keypoint that may trigger a frozen-time
    # compensation replan in this Phase.
    "keypoints": [],
    "gain": 1.0,
    "replan_attempts": 1,
    "stop_rule": "bounded_replan_on_physical_phase_failure",
    "freeze_simulation_time": True,
    "seed_source": "current_phase_reference",
    "algorithm": (
        "humanoidverse.deploy_gripper.phase_keypoint_runtime."
        "live_bound_base_single_sample_compensation"
    ),
    "direct_joint_offset_used": False,
}
JOINT_POSTURE_PRIOR_RELATIVE = "phase_start_relative_full_dof_delta"
JOINT_POSTURE_PRIOR_ABSOLUTE = "absolute_full_dof_nominal"
JOINT_POSTURE_REGULARIZATION_SOURCE = "shared_whole_body_ik_joint_regularization"
PHASE_START_POSTURE_HOLD_KEYPOINTS = ("left_hand", "right_hand")
GROUNDED_DEFAULT_POSE_RECOVERY_MODE = (
    "phase_start_xy_yaw_grounded_shared_dof_v1"
)
PHASE_START_POSTURE_HOLD_JOINTS = {
    "left_hand": (
        "left_shoulder_pitch_joint",
        "left_shoulder_roll_joint",
        "left_shoulder_yaw_joint",
        "left_elbow_joint",
        "left_wrist_roll_joint",
        "left_wrist_pitch_joint",
        "left_wrist_yaw_joint",
    ),
    "right_hand": (
        "right_shoulder_pitch_joint",
        "right_shoulder_roll_joint",
        "right_shoulder_yaw_joint",
        "right_elbow_joint",
        "right_wrist_roll_joint",
        "right_wrist_pitch_joint",
        "right_wrist_yaw_joint",
    ),
}


def validate_phase_start_posture_holds(
    value: Any, *, context: str
) -> list[str]:
    """Validate hands whose arm joints stay at the Phase-entry posture."""

    if value is None:
        return []
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"{context} must be a list")
    holds = [str(item) for item in value]
    if len(holds) != len(set(holds)):
        raise ValueError(f"{context} must not contain duplicates")
    unknown = sorted(set(holds) - set(PHASE_START_POSTURE_HOLD_KEYPOINTS))
    if unknown:
        raise ValueError(f"{context} contains unsupported hand keypoints: {unknown}")
    return [name for name in PHASE_START_POSTURE_HOLD_KEYPOINTS if name in holds]


def validate_joint_posture_prior(value: Any, *, context: str) -> dict[str, Any] | None:
    """Validate an optional soft IK nominal; it is never a joint reference."""

    if value is None or value == {"enabled": False}:
        return None
    if not isinstance(value, dict):
        raise ValueError(f"{context} must be a mapping")
    enabled = bool(value.get("enabled", True))
    if not enabled:
        return None
    representation = str(value.get("representation", ""))
    if representation not in {
        JOINT_POSTURE_PRIOR_RELATIVE,
        JOINT_POSTURE_PRIOR_ABSOLUTE,
    }:
        raise ValueError(f"{context} has unsupported representation {representation!r}")
    names = list(value.get("joint_names", []))
    if names != list(VLA_PICKER_DOF_NAMES):
        raise ValueError(f"{context} joint_names must match the shared 29-DoF order")
    vector_key = "delta_rad" if representation == JOINT_POSTURE_PRIOR_RELATIVE else "target_full_dof"
    vector = np.asarray(value.get(vector_key, []), dtype=np.float64)
    if vector.shape != (len(VLA_PICKER_DOF_NAMES),) or not np.isfinite(vector).all():
        raise ValueError(f"{context}.{vector_key} must be a finite 29-vector")
    if value.get("soft_constraint_only") is not True:
        raise ValueError(f"{context} must be a soft constraint")
    if value.get("regularization_source") != JOINT_POSTURE_REGULARIZATION_SOURCE:
        raise ValueError(f"{context} cannot define task-local regularization gains")
    return {
        "enabled": True,
        "representation": representation,
        "joint_names": list(VLA_PICKER_DOF_NAMES),
        vector_key: vector.tolist(),
        "soft_constraint_only": True,
        "regularization_source": JOINT_POSTURE_REGULARIZATION_SOURCE,
    }


def phase_allows_body_pose_editing(phase: dict[str, Any]) -> bool:
    return str(phase.get("phase_type", "spatial_motion")) not in (
        HAND_ONLY_PHASE_TYPES
    )
CONTROL_HZ = 50
_SHARED_POSE_ROOT = Path(os.environ.get("HUSCALE_IK_SHARED_DIR", REPO_ROOT / "data/g1_interactive_ik_projects/shared"))
AUTO_ROUTE_DEFAULT_POSE_PATH = _SHARED_POSE_ROOT / "manual_route_default_pose_g1.json"
GLOBAL_KEYPOINT_BINDING_LIBRARY_PATH = (
    _SHARED_POSE_ROOT / "global_object_keypoint_bindings_g1.json"
)
GLOBAL_KEYPOINT_BINDING_LIBRARY_SCHEMA = "g1_global_object_keypoint_bindings_v1"
OBJECT_RIGID_FRAME_VERSION = "mjcf_body_world_pose_v2"
ASSET_BASE_LINK_FRAME_KIND = "asset_base_rigid_frame_v1"
KIMODO_SRC = Path(os.environ.get("KIMODO_SRC", str(REPO_ROOT / "assets/kinematics")))
DEFAULT_OPERATION_HANDOFF_DURATION_S = 1.0
KEYPOINT_ORDER = (
    "pelvis",
    "left_hand",
    "right_hand",
    "head",
    "left_foot",
    "right_foot",
)
FOOT_KEYPOINTS = ("left_foot", "right_foot")
FOOT_BODY_NAMES = {
    "left_foot": "left_ankle_roll_link",
    "right_foot": "right_ankle_roll_link",
}
DEFAULT_BINDINGS = {
    "pelvis": {"kind": "body", "name": "pelvis", "editable": True},
    "left_hand": {
        "kind": "mesh_geom",
        "name": "left_hand_palm_link",
        "editable": True,
        "side": "left",
        "palm_normal_local": [0.0, -1.0, 0.0],
    },
    "right_hand": {
        "kind": "mesh_geom",
        "name": "right_hand_palm_link",
        "editable": True,
        "side": "right",
        "palm_normal_local": [0.0, -1.0, 0.0],
    },
    # The public G1 MJCF has no head body: the head mesh is rigidly attached to
    # torso_link. Binding the mesh geom gives the visible head center/frame.
    "head": {"kind": "mesh_geom", "name": "head_link", "editable": True},
    "left_foot": {
        "kind": "body",
        "name": "left_ankle_roll_link",
        "editable": True,
    },
    "right_foot": {
        "kind": "body",
        "name": "right_ankle_roll_link",
        "editable": True,
    },
}
INTERACTION_SITE_KEYWORDS = (
    "grasp",
    "handle",
    "contact",
    "target",
    "press",
    "place",
    "lever",
    "drawer",
    "bottle",
    "drop",
    "pedal",
    "foot",
    "top",
    "center",
    "lid",
)
INTERACTIVE_OBJECT_TYPES = {
    "bottle",
    "box",
    "placement_target",
    "container",
    "trash_can",
    "trashcan",
    "drawer",
    "drawer_handle",
    "door",
    "door_handle",
    "lever",
    "button",
    "tool",
}
UPPER_BODY_CONTROLLED_JOINTS = (
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
)


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def spatial_plan_fingerprint(project: dict[str, Any]) -> str:
    """Hash every input that can change the dense 50 Hz IK reference."""

    phases = []
    for phase in project.get("timeline", {}).get("keyframes", []):
        poses = {}
        for keypoint, pose in phase.get("poses", {}).items():
            constrained = bool(pose.get("constrained", False))
            poses[str(keypoint)] = (
                {
                    "constrained": True,
                    "position": pose.get("position"),
                    "quaternion_wxyz": pose.get("quaternion_wxyz"),
                    "orientation_enabled": bool(
                        pose.get("orientation_enabled", False)
                    ),
                    "link_enabled": bool(pose.get("link_enabled", False)),
                    "linked_object_name": pose.get("linked_object_name", ""),
                    "link_relative_position": pose.get(
                        "link_relative_position", []
                    ),
                    "link_relative_quaternion_wxyz": pose.get(
                        "link_relative_quaternion_wxyz", []
                    ),
                }
                if constrained
                else {"constrained": False}
            )
        phases.append(
            {
                "time_s": phase.get("time_s"),
                "duration_s": phase.get("duration_s"),
                "phase_type": phase.get("phase_type"),
                "poses": poses,
                "hands": phase.get("hands", {}),
                "joint_posture_prior": phase.get("joint_posture_prior"),
                "phase_start_posture_holds": phase.get(
                    "phase_start_posture_holds", []
                ),
                "default_pose_recovery_mode": phase.get(
                    "default_pose_recovery_mode"
                ),
                "body_heading_reference": phase.get("body_heading_reference"),
            }
        )
    payload = {
        "robot": {
            "interaction_start": project.get("robot", {}).get(
                "interaction_start", {}
            ),
            "default_full_dof": project.get("robot", {}).get(
                "default_full_dof", []
            ),
            "auto_route_default_full_dof": project.get("robot", {}).get(
                "auto_route_default_full_dof", []
            ),
            "operation_initial_handoff_duration_s": project.get(
                "robot", {}
            ).get("operation_initial_handoff_duration_s", 0.0),
            "keypoint_bindings": project.get("robot", {}).get(
                "keypoint_bindings", {}
            ),
        },
        "timeline": {
            "fps": project.get("timeline", {}).get("fps", CONTROL_HZ),
            "keyframes": phases,
        },
        "solver": project.get("solver", {}),
        "object_frames": project.get("object_frames", []),
    }
    encoded = json.dumps(
        _jsonable(payload), sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def normalize_wxyz(value: Any) -> np.ndarray:
    quat = np.asarray(value, dtype=np.float64).reshape(4)
    norm = float(np.linalg.norm(quat))
    if norm < 1.0e-12:
        raise ValueError("Quaternion cannot be zero")
    quat /= norm
    if quat[0] < 0.0:
        quat *= -1.0
    return quat


def matrix_to_wxyz(matrix: np.ndarray) -> np.ndarray:
    xyzw = Rotation.from_matrix(np.asarray(matrix).reshape(3, 3)).as_quat()
    return normalize_wxyz(xyzw[[3, 0, 1, 2]])


def wxyz_to_matrix(quat: Any) -> np.ndarray:
    wxyz = normalize_wxyz(quat)
    return Rotation.from_quat(wxyz[[1, 2, 3, 0]]).as_matrix()


def yaw_from_wxyz(quat: Any) -> float:
    matrix = wxyz_to_matrix(quat)
    return float(math.atan2(matrix[1, 0], matrix[0, 0]))


def yaw_wxyz(yaw: float) -> np.ndarray:
    return np.asarray(
        [math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw)],
        dtype=np.float64,
    )


def interaction_start_quaternion_wxyz(project: dict[str, Any]) -> np.ndarray:
    """Return the complete operation-start root orientation when available.

    Authoring projects historically store only ``yaw_rad``. Frozen-time
    runtime replans additionally carry the exact active reference quaternion
    so a compensation transition cannot discard the terminal pelvis
    roll/pitch on its first solved frame.
    """

    root = project["robot"]["interaction_start"]
    explicit = root.get("quaternion_wxyz")
    if explicit is not None:
        return normalize_wxyz(explicit)
    return yaw_wxyz(float(root["yaw_rad"]))


def quintic(values: np.ndarray) -> np.ndarray:
    amount = np.asarray(values, dtype=np.float64)
    return amount**3 * (amount * (amount * 6.0 - 15.0) + 10.0)


def _named_joint_qpos_address(model: mujoco.MjModel, name: str) -> int:
    joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
    if joint_id < 0:
        raise ValueError(f"MJCF is missing joint {name!r}")
    return int(model.jnt_qposadr[joint_id])


def _free_joint_address(model: mujoco.MjModel) -> int:
    for joint_id in range(int(model.njnt)):
        if int(model.jnt_type[joint_id]) == int(mujoco.mjtJoint.mjJNT_FREE):
            return int(model.jnt_qposadr[joint_id])
    raise ValueError("Scene has no robot free joint")


def _free_joint_dof_address(model: mujoco.MjModel) -> int:
    for joint_id in range(int(model.njnt)):
        if int(model.jnt_type[joint_id]) == int(mujoco.mjtJoint.mjJNT_FREE):
            return int(model.jnt_dofadr[joint_id])
    raise ValueError("Scene has no robot free joint")


def apply_reference(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    *,
    root_position: Any,
    root_quaternion_wxyz: Any,
    full_dof: Any,
) -> None:
    data.qpos[:] = model.qpos0
    data.qvel[:] = 0.0
    root_adr = _free_joint_address(model)
    data.qpos[root_adr : root_adr + 3] = np.asarray(root_position, dtype=np.float64)
    data.qpos[root_adr + 3 : root_adr + 7] = normalize_wxyz(
        root_quaternion_wxyz
    )
    full = np.asarray(full_dof, dtype=np.float64).reshape(
        len(VLA_PICKER_DOF_NAMES)
    )
    for name, value in zip(VLA_PICKER_DOF_NAMES, full):
        data.qpos[_named_joint_qpos_address(model, name)] = float(value)
    mujoco.mj_forward(model, data)


def full_dof_from_qpos(model: mujoco.MjModel, qpos: np.ndarray) -> np.ndarray:
    return np.asarray(
        [qpos[_named_joint_qpos_address(model, name)] for name in VLA_PICKER_DOF_NAMES],
        dtype=np.float64,
    )


def _project_rotation_matrices(matrices: Any) -> np.ndarray:
    """Project saved Auto Route matrices onto SO(3) before conversion."""

    source = np.asarray(matrices, dtype=np.float64)
    if source.ndim != 3 or source.shape[1:] != (3, 3):
        raise ValueError(
            f"Auto Route default local_joints_rot must be Jx3x3, got {source.shape}"
        )
    projected = np.empty_like(source)
    for index, matrix in enumerate(source):
        if not np.isfinite(matrix).all():
            raise ValueError(
                f"Auto Route default joint rotation {index} contains non-finite values"
            )
        u, _singular_values, vt = np.linalg.svd(matrix)
        rotation = u @ vt
        if float(np.linalg.det(rotation)) < 0.0:
            u[:, -1] *= -1.0
            rotation = u @ vt
        projected[index] = rotation
    return projected


def _auto_route_pose_source_sha256(payload: dict[str, Any]) -> str:
    """Fingerprint only the fields that define the saved skeletal pose."""

    source = {
        "local_joints_rot": payload.get("local_joints_rot"),
        "skeleton_bone_order_names": payload.get(
            "skeleton_bone_order_names"
        ),
    }
    encoded = json.dumps(
        source,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _cached_auto_route_default_full_dof(
    payload: dict[str, Any],
) -> np.ndarray | None:
    """Return a verified explicit-DoF cache, or None for legacy assets.

    The digest binds the cache to the authoritative skeleton matrices.  This
    keeps normal editor startup independent of Kimodo/Torch while ensuring an
    externally edited or stale JSON falls back to the original converter.
    """

    shared = payload.get("shared_default_pose")
    if not isinstance(shared, dict):
        return None
    cache = shared.get("mujoco_dof_cache")
    if not isinstance(cache, dict):
        return None
    if cache.get("schema") != "g1_mujoco_29dof_cache_v1":
        return None
    if cache.get("source_sha256") != _auto_route_pose_source_sha256(payload):
        return None
    if list(cache.get("dof_order", [])) != list(VLA_PICKER_DOF_NAMES):
        return None
    values = np.asarray(cache.get("values", []), dtype=np.float64)
    if values.shape != (len(VLA_PICKER_DOF_NAMES),) or not np.isfinite(
        values
    ).all():
        return None
    return values


def load_auto_route_default_full_dof(
    default_pose_path: Path = AUTO_ROUTE_DEFAULT_POSE_PATH,
    *,
    _allow_cache: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Read the current Auto Route pose asset in explicit MuJoCo 29-DoF order."""

    resolved = Path(default_pose_path).expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(
            f"Auto Route default pose is missing: {resolved}"
        )
    payload = json.loads(resolved.read_text(encoding="utf-8"))
    if payload.get("schema") == "huscale_mujoco_default_pose_v1":
        values = np.asarray(payload.get("values"), dtype=np.float64)
        if (payload.get("dof_order") != list(VLA_PICKER_DOF_NAMES)
                or values.shape != (len(VLA_PICKER_DOF_NAMES),) or not np.isfinite(values).all()):
            raise ValueError(f"Invalid MuJoCo default pose: {resolved}")
        return values, {"type": "auto_route_default_pose_json", "path": str(resolved),
                        "conversion": "native_mujoco_29dof", "saved_unix_time": payload.get("saved_unix_time")}
    cached = (
        _cached_auto_route_default_full_dof(payload) if _allow_cache else None
    )
    if cached is not None:
        return cached.copy(), {
            "type": "auto_route_default_pose_json",
            "path": str(resolved),
            "saved_unix_time": payload.get("saved_unix_time"),
            "model_name": payload.get("model_name"),
            "conversion": "verified_explicit_mujoco_29dof_cache_v1",
            "cache_hit": True,
            "source_sha256": _auto_route_pose_source_sha256(payload),
            "mapped_skeleton_names": [
                name.replace("_joint", "_skel")
                for name in VLA_PICKER_DOF_NAMES
            ],
        }

    if not KIMODO_SRC.is_dir():
        raise FileNotFoundError(
            f"Kimodo pose converter source is missing: {KIMODO_SRC}"
        )
    if str(KIMODO_SRC) not in sys.path:
        sys.path.insert(0, str(KIMODO_SRC))

    import torch
    from kimodo.exports.mujoco import MujocoQposConverter
    from kimodo.skeleton import G1Skeleton34

    local = _project_rotation_matrices(payload.get("local_joints_rot"))
    saved_names = [
        str(name) for name in payload.get("skeleton_bone_order_names", [])
    ]
    skeleton = G1Skeleton34()
    skeleton_names = list(skeleton.bone_order_names)
    if saved_names:
        if len(saved_names) != len(local):
            raise ValueError(
                "Auto Route default skeleton names and rotations have different lengths"
            )
        by_name = {name: local[index] for index, name in enumerate(saved_names)}
        missing = [name for name in skeleton_names if name not in by_name]
        if missing:
            raise ValueError(
                f"Auto Route default pose is missing skeleton joints: {missing}"
            )
        local = np.stack([by_name[name] for name in skeleton_names], axis=0)
    if len(local) != int(skeleton.nbjoints):
        raise ValueError(
            f"Auto Route default has {len(local)} skeleton joints, expected {skeleton.nbjoints}"
        )

    converter = MujocoQposConverter(skeleton)
    local_tensor = torch.tensor(local, dtype=torch.float32).reshape(
        1, 1, int(skeleton.nbjoints), 3, 3
    )
    root_tensor = torch.zeros((1, 1, 3), dtype=torch.float32)
    qpos = (
        converter.to_qpos(
            local_tensor, root_tensor, mujoco_rest_zero=True
        )[0, 0]
        .detach()
        .cpu()
        .numpy()
    )
    converter_names = list(converter._mujoco_joint_including_root_list[1:])
    converter_dof = np.asarray(qpos[7:], dtype=np.float64)
    values = []
    mapped_names = []
    for dof_name in VLA_PICKER_DOF_NAMES:
        skeleton_name = dof_name.replace("_joint", "_skel")
        if skeleton_name not in converter_names:
            raise KeyError(
                f"Cannot map {dof_name} from Auto Route default pose {resolved}"
            )
        mapped_names.append(skeleton_name)
        values.append(float(converter_dof[converter_names.index(skeleton_name)]))
    full_dof = np.asarray(values, dtype=np.float64)
    if full_dof.shape != (len(VLA_PICKER_DOF_NAMES),):
        raise ValueError(f"Converted Auto Route DoF has shape {full_dof.shape}")
    return full_dof, {
        "type": "auto_route_default_pose_json",
        "path": str(resolved),
        "saved_unix_time": payload.get("saved_unix_time"),
        "model_name": payload.get("model_name"),
        "conversion": "G1Skeleton34/MujocoQposConverter.to_qpos(mujoco_rest_zero=True)",
        "cache_hit": False,
        "source_sha256": _auto_route_pose_source_sha256(payload),
        "mapped_skeleton_names": mapped_names,
    }


def save_shared_auto_route_default_full_dof(
    project: dict[str, Any],
    full_dof: Any | None = None,
    *,
    model: mujoco.MjModel | None = None,
    default_pose_path: Path | None = None,
) -> dict[str, Any]:
    """Atomically persist one 29-DoF pose shared by Auto Route and IK.

    The JSON schema stays identical to Auto Route's own saved pose. The file is
    round-trip loaded before replacement, then both project fields are refreshed
    from disk so no project-local operation-pose override remains.
    """

    robot = project["robot"]
    path = Path(
        default_pose_path
        if default_pose_path is not None
        else robot.get(
            "auto_route_default_pose_path", AUTO_ROUTE_DEFAULT_POSE_PATH
        )
    ).expanduser().resolve()
    values = np.asarray(
        robot["default_full_dof"] if full_dof is None else full_dof,
        dtype=np.float64,
    ).reshape(len(VLA_PICKER_DOF_NAMES))
    if not np.isfinite(values).all():
        raise ValueError("Shared default pose contains non-finite joint values")
    if model is None:
        model = mujoco.MjModel.from_xml_path(str(project["scene"]["mjcf_path"]))
    clipped = values.copy()
    for index, name in enumerate(VLA_PICKER_DOF_NAMES):
        joint_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_JOINT, name
        )
        if joint_id < 0:
            raise ValueError(f"Scene MJCF is missing joint {name!r}")
        if bool(model.jnt_limited[joint_id]):
            lower, upper = (float(v) for v in model.jnt_range[joint_id])
            clipped[index] = float(np.clip(clipped[index], lower, upper))

    if os.environ.get("HUSCALE_IK_SHARED_DIR") or not (KIMODO_SRC / "kimodo").is_dir():
        # SONIC and MuJoCo only need the named joint values. Do not require a
        # legacy skeleton converter or mislabel unconverted rotations.
        from scripts.g1_shared_binding_sync import atomic_project_write
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_project_write({"schema": "huscale_mujoco_default_pose_v1",
                              "dof_order": list(VLA_PICKER_DOF_NAMES),
                              "values": clipped.tolist(), "saved_unix_time": time.time()}, path)
        persisted, metadata = load_auto_route_default_full_dof(path)
        robot.update(auto_route_default_pose_path=str(path), auto_route_default_full_dof=persisted.tolist(),
                     auto_route_default_pose_metadata=metadata, default_full_dof=persisted.tolist(),
                     operation_initial_pose_edited=False, default_pose_source="shared_auto_route_default_pose")
        project.pop("solution", None)
        return {"path": str(path), "full_dof": persisted.tolist(),
                "inverse_projection_max_joint_error_rad": 0.0,
                "reload_max_joint_error_rad": float(np.max(np.abs(persisted - clipped)))}

    if not KIMODO_SRC.is_dir():
        raise FileNotFoundError(
            f"Kimodo pose converter source is missing: {KIMODO_SRC}"
        )
    if str(KIMODO_SRC) not in sys.path:
        sys.path.insert(0, str(KIMODO_SRC))
    import torch
    from kimodo.exports.mujoco import MujocoQposConverter
    from kimodo.skeleton import G1Skeleton34

    skeleton = G1Skeleton34()
    converter = MujocoQposConverter(skeleton)
    by_skeleton_name = {
        name.replace("_joint", "_skel"): float(value)
        for name, value in zip(VLA_PICKER_DOF_NAMES, clipped, strict=True)
    }
    converter_names = list(converter._mujoco_joint_including_root_list[1:])
    missing = [name for name in converter_names if name not in by_skeleton_name]
    if missing:
        raise KeyError(f"Shared default pose cannot map converter joints: {missing}")
    target = torch.tensor(
        [[[by_skeleton_name[name] for name in converter_names]]],
        dtype=torch.float32,
    )
    angles = target + converter._rest_dofs.reshape(1, 1, -1)
    template = (
        torch.eye(3, dtype=torch.float32)
        .reshape(1, 1, 1, 3, 3)
        .repeat(1, 1, int(skeleton.nbjoints), 1, 1)
    )

    def export_mujoco_dof(local_rot_mats: torch.Tensor) -> torch.Tensor:
        offsets = converter._rot_offsets_f2q.to(dtype=local_rot_mats.dtype)
        local_f2q = torch.matmul(offsets, local_rot_mats)
        indices = converter._mujoco_indices_to_kimodo_indices
        hinge_rotations = local_f2q[:, :, indices, :, :]
        axes = converter._mujoco_joint_axis_values_f2q_space.to(
            dtype=local_rot_mats.dtype
        )
        raw = converter._local_rots_to_joint_dofs_axis_angle(
            hinge_rotations, axes
        )
        return raw - converter._rest_dofs.reshape(1, 1, -1)

    def authoritative_mujoco_dof(
        local_rot_mats: torch.Tensor,
    ) -> torch.Tensor:
        """Use the exact public conversion path used again during reload."""

        root_positions = torch.zeros(
            (local_rot_mats.shape[0], local_rot_mats.shape[1], 3),
            dtype=local_rot_mats.dtype,
            device=local_rot_mats.device,
        )
        return converter.to_qpos(
            local_rot_mats,
            root_positions,
            mujoco_rest_zero=True,
        )[..., 7:]

    # The shoulder axes are not axis aligned in converter space. Fixed-point
    # inversion matches the authoritative Auto Route -> MuJoCo projection.
    # Raised, retracted arm poses exercise larger coupled shoulder rotations
    # than the former near-zero default and need more than twelve iterations
    # to round-trip through Kimodo's skeleton representation.  Iterate to a
    # numerical tolerance while retaining a finite hard bound.
    inverse_projection_iterations = 0
    for iteration in range(128):
        local = converter._joint_dofs_to_local_rot_mats(
            angles,
            template,
            torch.device("cpu"),
            torch.float32,
            use_relative=False,
        )
        projection_error = target - authoritative_mujoco_dof(local)
        inverse_projection_iterations = iteration + 1
        if float(torch.max(torch.abs(projection_error)).item()) <= 1.0e-7:
            break
        angles = angles + projection_error
    local = converter._joint_dofs_to_local_rot_mats(
        angles,
        template,
        torch.device("cpu"),
        torch.float32,
        use_relative=False,
    )
    roundtrip_error = float(
        torch.max(
            torch.abs(authoritative_mujoco_dof(local) - target)
        ).item()
    )
    if roundtrip_error > 1.0e-5:
        raise RuntimeError(
            "Shared default pose inverse projection error "
            f"{roundtrip_error:.8f} rad"
        )
    local_np = local[0, 0].detach().cpu().numpy().astype(np.float32)
    local_np[int(skeleton.root_idx)] = np.eye(3, dtype=np.float32)

    previous: dict[str, Any] = {}
    if path.is_file():
        loaded = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            previous = loaded
    root_y = float(previous.get("root_y", 0.765))
    root_kimodo = torch.tensor([[0.0, root_y, 0.0]], dtype=torch.float32)
    global_rot, joints_pos, _ = skeleton.fk(
        torch.tensor(local_np)[None], root_kimodo
    )
    hands: dict[str, Any] = {}
    for logical_name, skeleton_name in (
        ("LeftHand", "left_hand_roll_skel"),
        ("RightHand", "right_hand_roll_skel"),
    ):
        hand_index = int(skeleton.bone_order_names.index(skeleton_name))
        quaternion_xyzw = Rotation.from_matrix(
            global_rot[0, hand_index].detach().cpu().numpy()
        ).as_quat()
        hands[logical_name] = {
            "skeleton_joint_name": skeleton_name,
            "position": joints_pos[
                0, hand_index
            ].detach().cpu().numpy().astype(float).tolist(),
            "quaternion_wxyz": [
                float(quaternion_xyzw[3]),
                float(quaternion_xyzw[0]),
                float(quaternion_xyzw[1]),
                float(quaternion_xyzw[2]),
            ],
        }
    payload = {
        "frame_idx": 0,
        "terminal_hand": str(previous.get("terminal_hand", "RightHand")),
        "root_y": root_y,
        "root_2d": [0.0, 0.0],
        "local_joints_rot": local_np.astype(float).tolist(),
        "hands": hands,
        "skeleton_nbjoints": int(skeleton.nbjoints),
        "skeleton_bone_order_names": list(skeleton.bone_order_names),
        "saved_unix_time": float(time.time()),
        "model_name": str(previous.get("model_name", "kimodo-g1-rp")),
        "shared_default_pose": {
            "saved_by": "g1_interactive_ik_planner",
            "mujoco_dof_order": list(VLA_PICKER_DOF_NAMES),
            "inverse_projection_iterations": inverse_projection_iterations,
            "inverse_projection_max_joint_error_rad": roundtrip_error,
        },
    }
    payload["shared_default_pose"]["mujoco_dof_cache"] = {
        "schema": "g1_mujoco_29dof_cache_v1",
        "source_sha256": _auto_route_pose_source_sha256(payload),
        "dof_order": list(VLA_PICKER_DOF_NAMES),
        "values": clipped.astype(float).tolist(),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    target_mode = (path.stat().st_mode & 0o777) if path.is_file() else 0o644
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            json.dump(payload, handle, ensure_ascii=True, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
            temporary_path = Path(handle.name)
        os.chmod(temporary_path, target_mode)
        verified, _temporary_metadata = load_auto_route_default_full_dof(
            temporary_path, _allow_cache=False
        )
        max_reload_error = float(np.max(np.abs(verified - clipped)))
        if max_reload_error > 1.0e-5:
            maximum_error_index = int(np.argmax(np.abs(verified - clipped)))
            raise RuntimeError(
                "Shared default pose reload error "
                f"{max_reload_error:.8f} rad at "
                f"{VLA_PICKER_DOF_NAMES[maximum_error_index]}: "
                f"requested={clipped[maximum_error_index]:.8f}, "
                f"reloaded={verified[maximum_error_index]:.8f}"
            )
        os.replace(temporary_path, path)
        temporary_path = None
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()

    persisted, metadata = load_auto_route_default_full_dof(path)
    robot["auto_route_default_pose_path"] = str(path)
    robot["auto_route_default_full_dof"] = persisted.tolist()
    robot["auto_route_default_pose_metadata"] = metadata
    robot["default_full_dof"] = persisted.tolist()
    robot["operation_initial_pose_edited"] = False
    robot["default_pose_source"] = "shared_auto_route_default_pose"
    project.pop("solution", None)
    return {
        "path": str(path),
        "full_dof": persisted.tolist(),
        "inverse_projection_max_joint_error_rad": roundtrip_error,
        "reload_max_joint_error_rad": float(
            np.max(np.abs(persisted - clipped))
        ),
    }


def operation_initial_pose_handoff_duration_s(project: dict[str, Any]) -> float:
    robot = project.get("robot", {})
    source = np.asarray(
        robot.get("auto_route_default_full_dof", []), dtype=np.float64
    )
    target = np.asarray(robot.get("default_full_dof", []), dtype=np.float64)
    if source.shape != target.shape or source.shape != (
        len(VLA_PICKER_DOF_NAMES),
    ):
        return 0.0
    if np.allclose(source, target, atol=1.0e-8, rtol=0.0):
        return 0.0
    return max(
        0.02,
        float(
            robot.get(
                "operation_initial_handoff_duration_s",
                DEFAULT_OPERATION_HANDOFF_DURATION_S,
            )
        ),
    )


def set_operation_initial_full_dof(
    project: dict[str, Any], full_dof: Any, *, model: mujoco.MjModel | None = None
) -> np.ndarray:
    """Set the editable full-body operation pose with MuJoCo hinge limits."""

    values = np.asarray(full_dof, dtype=np.float64).reshape(
        len(VLA_PICKER_DOF_NAMES)
    )
    if not np.isfinite(values).all():
        raise ValueError("Operation initial pose contains non-finite joint values")
    if model is None:
        model = mujoco.MjModel.from_xml_path(str(project["scene"]["mjcf_path"]))
    clipped = values.copy()
    for index, name in enumerate(VLA_PICKER_DOF_NAMES):
        joint_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_JOINT, name
        )
        if joint_id < 0:
            raise ValueError(f"Scene MJCF is missing joint {name!r}")
        if bool(model.jnt_limited[joint_id]):
            lower, upper = (float(v) for v in model.jnt_range[joint_id])
            clipped[index] = float(np.clip(clipped[index], lower, upper))
    robot = project["robot"]
    robot["default_full_dof"] = clipped.tolist()
    source = np.asarray(
        robot["auto_route_default_full_dof"], dtype=np.float64
    )
    edited = not np.allclose(clipped, source, atol=1.0e-8, rtol=0.0)
    robot["operation_initial_pose_edited"] = bool(edited)
    robot["default_pose_source"] = (
        "user_edited_from_auto_route_default"
        if edited
        else "auto_route_default_pose"
    )
    project.pop("solution", None)
    return clipped


def ensure_auto_route_initial_pose_contract(
    project: dict[str, Any], *, reset_operation_pose: bool = False
) -> None:
    """Refresh the immutable handoff source from the current Auto Route asset."""

    robot = project.setdefault("robot", {})
    path = Path(
        robot.get("auto_route_default_pose_path", AUTO_ROUTE_DEFAULT_POSE_PATH)
    )
    source, metadata = load_auto_route_default_full_dof(path)
    legacy_editor = robot.get("initial_pose_editor")
    legacy_edited = bool(
        isinstance(legacy_editor, dict) and legacy_editor.get("edited", False)
    )
    explicitly_edited = bool(
        robot.get("operation_initial_pose_edited", legacy_edited)
    )
    current_target = np.asarray(
        robot.get("default_full_dof", source), dtype=np.float64
    )
    preserve_target = (
        explicitly_edited
        and not reset_operation_pose
        and current_target.shape == source.shape
        and np.isfinite(current_target).all()
    )
    robot["auto_route_default_pose_path"] = str(path.expanduser().resolve())
    robot["auto_route_default_full_dof"] = source.tolist()
    robot["auto_route_default_pose_metadata"] = metadata
    robot.setdefault(
        "operation_initial_handoff_duration_s",
        DEFAULT_OPERATION_HANDOFF_DURATION_S,
    )
    robot.pop("initial_pose_editor", None)
    if preserve_target:
        set_operation_initial_full_dof(project, current_target)
    else:
        robot["default_full_dof"] = source.tolist()
        robot["operation_initial_pose_edited"] = False
        robot["default_pose_source"] = "auto_route_default_pose"
        project.pop("solution", None)


def reset_to_auto_route_default_pose(project: dict[str, Any]) -> None:
    ensure_auto_route_initial_pose_contract(project, reset_operation_pose=True)


def frame_pose(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    binding: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    kind = str(binding["kind"])
    name = str(binding["name"])
    if kind == "site":
        frame_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, name)
        if frame_id < 0:
            raise ValueError(f"MJCF is missing site {name!r}")
        position = np.asarray(data.site_xpos[frame_id], dtype=np.float64).copy()
        rotation = np.asarray(data.site_xmat[frame_id], dtype=np.float64).reshape(3, 3)
        local_position = np.asarray(binding.get("local_position", [0, 0, 0]), dtype=np.float64)
        return position + rotation @ local_position, matrix_to_wxyz(rotation)
    if kind == "body":
        frame_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        if frame_id < 0:
            raise ValueError(f"MJCF is missing body {name!r}")
        position = np.asarray(data.xpos[frame_id], dtype=np.float64).copy()
        rotation = np.asarray(data.xmat[frame_id], dtype=np.float64).reshape(3, 3)
        local_position = np.asarray(binding.get("local_position", [0, 0, 0]), dtype=np.float64)
        return position + rotation @ local_position, matrix_to_wxyz(rotation)
    if kind == "mesh_geom":
        geom_id = -1
        for candidate_id in range(int(model.ngeom)):
            if int(model.geom_type[candidate_id]) != int(mujoco.mjtGeom.mjGEOM_MESH):
                continue
            mesh_id = int(model.geom_dataid[candidate_id])
            mesh_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_MESH, mesh_id)
            if mesh_name == name:
                geom_id = candidate_id
                break
        if geom_id < 0:
            raise ValueError(f"MJCF is missing mesh geom {name!r}")
        position = np.asarray(data.geom_xpos[geom_id], dtype=np.float64).copy()
        rotation = np.asarray(data.geom_xmat[geom_id], dtype=np.float64).reshape(3, 3)
        local_position = np.asarray(binding.get("local_position", [0, 0, 0]), dtype=np.float64)
        return position + rotation @ local_position, matrix_to_wxyz(rotation)
    raise ValueError(f"Unsupported frame kind {kind!r}")


def _binding_body_id(
    model: mujoco.MjModel, binding: dict[str, Any]
) -> int:
    """Resolve a keypoint binding to the MuJoCo body carrying its frame."""

    kind = str(binding["kind"])
    name = str(binding["name"])
    if kind == "site":
        frame_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_SITE, name
        )
        if frame_id < 0:
            raise ValueError(f"MJCF is missing site {name!r}")
        return int(model.site_bodyid[frame_id])
    if kind == "body":
        frame_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_BODY, name
        )
        if frame_id < 0:
            raise ValueError(f"MJCF is missing body {name!r}")
        return int(frame_id)
    if kind == "mesh_geom":
        for geom_id in range(int(model.ngeom)):
            if int(model.geom_type[geom_id]) != int(
                mujoco.mjtGeom.mjGEOM_MESH
            ):
                continue
            mesh_id = int(model.geom_dataid[geom_id])
            mesh_name = mujoco.mj_id2name(
                model, mujoco.mjtObj.mjOBJ_MESH, mesh_id
            )
            if mesh_name == name:
                return int(model.geom_bodyid[geom_id])
        raise ValueError(f"MJCF is missing mesh geom {name!r}")
    raise ValueError(f"Unsupported frame kind {kind!r}")


def _relative_frame_to_wrist(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    side: str,
    binding: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    wrist_id = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_BODY, f"{side}_wrist_yaw_link"
    )
    if wrist_id < 0:
        raise ValueError(f"MJCF is missing {side}_wrist_yaw_link")
    wrist_position = np.asarray(data.xpos[wrist_id], dtype=np.float64)
    wrist_rotation = np.asarray(data.xmat[wrist_id], dtype=np.float64).reshape(3, 3)
    position, quaternion = frame_pose(model, data, binding)
    return (
        wrist_rotation.T @ (position - wrist_position),
        wrist_rotation.T @ wxyz_to_matrix(quaternion),
    )


def hand_keypoint_frame_conversion(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    side: str,
) -> dict[str, np.ndarray]:
    """Return legacy virtual-site and physical-palm transforms from the wrist."""

    legacy_position, legacy_rotation = _relative_frame_to_wrist(
        model,
        data,
        side,
        {"kind": "site", "name": f"{side}_gripper_center"},
    )
    palm_position, palm_rotation = _relative_frame_to_wrist(
        model,
        data,
        side,
        {"kind": "mesh_geom", "name": f"{side}_hand_palm_link"},
    )
    return {
        "legacy_position": legacy_position,
        "legacy_rotation": legacy_rotation,
        "palm_position": palm_position,
        "palm_rotation": palm_rotation,
        "legacy_target_to_palm_rotation": legacy_rotation.T @ palm_rotation,
    }


def legacy_gripper_point_to_physical_palm_local(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    side: str,
    point_local: Any,
) -> np.ndarray:
    geometry = hand_keypoint_frame_conversion(model, data, side)
    point_wrist = geometry["legacy_position"] + geometry["legacy_rotation"] @ np.asarray(
        point_local, dtype=np.float64
    ).reshape(3)
    return geometry["palm_rotation"].T @ (
        point_wrist - geometry["palm_position"]
    )


def physical_palm_quaternion_from_legacy_target(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    side: str,
    legacy_quaternion_wxyz: Any,
) -> np.ndarray:
    geometry = hand_keypoint_frame_conversion(model, data, side)
    return matrix_to_wxyz(
        wxyz_to_matrix(legacy_quaternion_wxyz)
        @ geometry["legacy_target_to_palm_rotation"]
    )


def keyframe_reference_state(
    project: dict[str, Any], keyframe_index: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the best known terminal state for a phase in the authoring UI.

    A phase owns an end pose. If that phase has not been preview-solved yet,
    its displayed robot remains at the latest solved preceding terminal instead
    of jumping back to the operation default pose.
    """

    display_index = int(keyframe_index)
    phases = project.get("timeline", {}).get("keyframes", [])
    while (
        display_index > 0
        and display_index < len(phases)
        and not phase_allows_body_pose_editing(phases[display_index])
    ):
        display_index -= 1

    root = project["robot"]["interaction_start"]
    root_position = np.asarray(root["position"], dtype=np.float64)
    root_quaternion = interaction_start_quaternion_wxyz(project)
    full_dof = np.asarray(project["robot"]["default_full_dof"], dtype=np.float64)
    solution = project.get("solution", {})
    solved_dof = np.asarray(solution.get("solved_full_dof", []), dtype=np.float64)
    solved_root_positions = np.asarray(
        solution.get("solved_root_positions", []), dtype=np.float64
    )
    solved_root_quaternions = np.asarray(
        solution.get("solved_root_quaternions_wxyz", []), dtype=np.float64
    )
    if solved_dof.ndim == 2 and len(solved_dof) > 0:
        full_dof = solved_dof[min(display_index, len(solved_dof) - 1)]
    if (
        solved_root_positions.ndim == 2
        and len(solved_root_positions) > 0
    ):
        root_position = solved_root_positions[
            min(display_index, len(solved_root_positions) - 1)
        ]
    if (
        solved_root_quaternions.ndim == 2
        and len(solved_root_quaternions) > 0
    ):
        root_quaternion = normalize_wxyz(
            solved_root_quaternions[
                min(display_index, len(solved_root_quaternions) - 1)
            ]
        )
    return root_position.copy(), root_quaternion.copy(), full_dof.copy()


def phase_start_reference_state(
    project: dict[str, Any], phase_index: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the state from which a phase endpoint is authored.

    Phase zero starts at the configured operation pose. Every later phase
    starts at the preceding phase terminal. This is an authoring/preview
    contract only; rollout still solves Cartesian phase endpoints just in time.
    """

    index = int(phase_index)
    if index <= 0:
        root = project["robot"]["interaction_start"]
        return (
            np.asarray(root["position"], dtype=np.float64).copy(),
            interaction_start_quaternion_wxyz(project),
            np.asarray(
                project["robot"]["default_full_dof"], dtype=np.float64
            ).copy(),
        )
    return keyframe_reference_state(project, index - 1)


def retain_preview_solution_through_phase(
    project: dict[str, Any], phase_index: int
) -> int:
    """Retain a solved UI prefix while discarding changed downstream ends."""

    solution = project.get("solution")
    requested_count = max(0, int(phase_index) + 1)
    if (
        not isinstance(solution, dict)
        or requested_count == 0
        or bool(solution.get("sampled_cartesian_keypoints_at_50hz", False))
    ):
        project.pop("solution", None)
        return 0
    records = solution.get("records", [])
    available_count = len(records) if isinstance(records, list) else 0
    keep_count = min(requested_count, available_count)
    if keep_count <= 0:
        project.pop("solution", None)
        return 0
    for field in (
        "records",
        "solved_full_dof",
        "solved_root_positions",
        "solved_root_quaternions_wxyz",
        "phase_start_full_dof",
        "phase_start_root_positions",
        "phase_start_root_quaternions_wxyz",
    ):
        values = solution.get(field)
        if isinstance(values, list):
            solution[field] = values[:keep_count]
    retained_records = solution["records"]
    solution["maximum_position_error_m"] = max(
        float(record.get("position_error_m", 0.0))
        for record in retained_records
    )
    solution["maximum_rotation_error_deg"] = max(
        float(record.get("rotation_error_deg", 0.0))
        for record in retained_records
    )
    solution["valid_through_phase_index"] = keep_count - 1
    solution["authoring_prefix_only"] = True
    # The whole-plan fingerprint is invalid after a structural/endpoint edit.
    # UI feedback for the retained prefix uses valid_through_phase_index.
    solution["input_fingerprint"] = ""
    return keep_count


def invalidate_preview_solution_from_phase(
    project: dict[str, Any], phase_index: int
) -> int:
    """Invalidate one changed phase and every phase after it."""

    return retain_preview_solution_through_phase(project, int(phase_index) - 1)


def synchronize_unconstrained_keypoint_poses(
    project: dict[str, Any],
    *,
    model: mujoco.MjModel | None = None,
    data: mujoco.MjData | None = None,
    keyframe_indices: Iterable[int] | None = None,
) -> int:
    """Attach unedited UI keypoints to the FK pose of the displayed robot.

    Authored/constrained targets are never changed.  This keeps sparse IK
    semantics while preventing unused handles from remaining at the scene's
    old initial root after the interaction stance or the live IK solution moves.
    """

    from scripts.g1_interactive_ik_scene_assets import (
        apply_object_frame_poses_to_mujoco,
    )

    if model is None:
        model = mujoco.MjModel.from_xml_path(str(project["scene"]["mjcf_path"]))
    if data is None:
        data = mujoco.MjData(model)
    indices = (
        range(len(project["timeline"]["keyframes"]))
        if keyframe_indices is None
        else keyframe_indices
    )
    bindings = project["robot"]["keypoint_bindings"]
    updated = 0
    for keyframe_index in indices:
        index = int(keyframe_index)
        if not phase_allows_body_pose_editing(
            project["timeline"]["keyframes"][index]
        ):
            # Open/close phases own only the gripper state. Their stored body
            # endpoint is an explicit copy of the adjacent predecessor and must
            # not be rewritten from a global/default FK fallback.
            continue
        root_position, root_quaternion, full_dof = keyframe_reference_state(
            project, index
        )
        apply_reference(
            model,
            data,
            root_position=root_position,
            root_quaternion_wxyz=root_quaternion,
            full_dof=full_dof,
        )
        poses = project["timeline"]["keyframes"][index]["poses"]
        for keypoint in KEYPOINT_ORDER:
            pose = poses[keypoint]
            if bool(pose.get("constrained", False)):
                continue
            position, quaternion = frame_pose(model, data, bindings[keypoint])
            pose["position"] = position.tolist()
            pose["quaternion_wxyz"] = quaternion.tolist()
            updated += 1
    # The FK loop above calls ``apply_reference()``, which restores all free
    # scene bodies to model.qpos0.  Keep a caller-provided preview state aligned
    # with the project's Task-global authored asset poses before returning.
    apply_object_frame_poses_to_mujoco(model, data, project["object_frames"])
    return updated


def _metadata_root(metadata: dict[str, Any]) -> tuple[np.ndarray, np.ndarray] | None:
    root = metadata.get("robot_state", {}).get("root", {})
    if not isinstance(root, dict) or "position" not in root:
        return None
    position = np.asarray(root["position"], dtype=np.float64).reshape(3)
    quaternion = normalize_wxyz(root.get("quaternion", [1.0, 0.0, 0.0, 0.0]))
    return position, quaternion


def _metadata_object_frames(metadata: dict[str, Any]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    objects = metadata.get("scene_graph", {}).get("objects", [])
    if not isinstance(objects, list):
        return result
    for item in objects:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name", f"object_{len(result)}"))
        object_pose = item.get("pose") or {}
        if not isinstance(object_pose, dict) or "position" not in object_pose:
            continue
        object_position = np.asarray(object_pose["position"], dtype=np.float64).reshape(3)
        object_quaternion = normalize_wxyz(
            object_pose.get("quaternion", [1.0, 0.0, 0.0, 0.0])
        )
        object_rotation = wxyz_to_matrix(object_quaternion)
        grasp_pose = item.get("grasp_pose")
        object_type = str(item.get("type", "")).strip().lower()
        semantic = "origin"
        target_position = object_position
        target_quaternion = object_quaternion
        is_placement = (
            "place" in object_type
            or "container" in object_type
            or "placement" in item
        )
        if is_placement:
            semantic = "place"
        elif isinstance(grasp_pose, dict) and (
            "position" in grasp_pose or "grasp_position" in grasp_pose
        ):
            semantic = "grasp"
            local_position = np.asarray(
                grasp_pose.get("position", grasp_pose.get("grasp_position")),
                dtype=np.float64,
            ).reshape(3)
            grasp_quaternion = normalize_wxyz(
                grasp_pose.get("quaternion", [1.0, 0.0, 0.0, 0.0])
            )
            if str(grasp_pose.get("frame", "world")).lower() == "object":
                target_position = object_position + object_rotation @ local_position
                target_quaternion = matrix_to_wxyz(
                    object_rotation @ wxyz_to_matrix(grasp_quaternion)
                )
            else:
                target_position = local_position
                target_quaternion = grasp_quaternion
        else:
            if object_type not in INTERACTIVE_OBJECT_TYPES and not any(
                key in item for key in ("placement", "interaction", "interactive")
            ):
                continue
        result.append(
            {
                "name": f"object:{name}:{semantic}",
                "source": "scene_metadata",
                "object_name": name,
                "semantic": semantic,
                "position": target_position.tolist(),
                "quaternion_wxyz": target_quaternion.tolist(),
            }
        )
    return result


def discover_interaction_frames(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    metadata: dict[str, Any],
) -> list[dict[str, Any]]:
    frames = _metadata_object_frames(metadata)
    seen = {str(item["name"]) for item in frames}
    robot_root_body_id = -1
    for joint_id in range(int(model.njnt)):
        if int(model.jnt_type[joint_id]) == int(mujoco.mjtJoint.mjJNT_FREE):
            robot_root_body_id = int(model.jnt_bodyid[joint_id])
            break

    def is_robot_body(body_id: int) -> bool:
        while body_id > 0:
            if body_id == robot_root_body_id:
                return True
            body_id = int(model.body_parentid[body_id])
        return False

    for site_id in range(int(model.nsite)):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_SITE, site_id)
        if not name or not any(word in name.lower() for word in INTERACTION_SITE_KEYWORDS):
            continue
        if is_robot_body(int(model.site_bodyid[site_id])):
            continue
        key = f"site:{name}"
        if key in seen:
            continue
        site_body_id = int(model.site_bodyid[site_id])
        asset_root_body_id = site_body_id
        while int(model.body_parentid[asset_root_body_id]) > 0:
            asset_root_body_id = int(model.body_parentid[asset_root_body_id])
        asset_root_name = (
            mujoco.mj_id2name(
                model, mujoco.mjtObj.mjOBJ_BODY, asset_root_body_id
            )
            or ""
        )
        site_frame = {
            "name": key,
            "source": "mjcf_site",
            "site_name": name,
            "object_name": asset_root_name,
            "position": np.asarray(data.site_xpos[site_id], dtype=np.float64).tolist(),
            "quaternion_wxyz": matrix_to_wxyz(data.site_xmat[site_id]).tolist(),
        }
        site_position = np.asarray(site_frame["position"], dtype=np.float64)
        nearby = next(
            (
                index
                for index, frame in enumerate(frames)
                if float(
                    np.linalg.norm(
                        np.asarray(frame["position"], dtype=np.float64) - site_position
                    )
                )
                <= 0.035
            ),
            None,
        )
        if nearby is None:
            frames.append(site_frame)
        else:
            # The MJCF site is the executable scene calibration. Preserve the
            # metadata semantic/object name, but replace the duplicate target
            # pose and identifier by the authoritative site.
            inherited = frames[nearby]
            site_frame["object_name"] = inherited.get("object_name")
            site_frame["semantic"] = inherited.get("semantic")
            frames[nearby] = site_frame
        seen.add(key)
    if not frames:
        frames.append(
            {
                "name": "manual:interaction_target",
                "source": "manual",
                "position": [0.6, 0.0, 1.0],
                "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0],
            }
        )
    return frames


def discover_object_frames(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    metadata: dict[str, Any],
) -> list[dict[str, Any]]:
    """Discover canonical object rigid frames, separate from interaction sites."""

    objects = metadata.get("scene_graph", {}).get("objects", [])
    result: list[dict[str, Any]] = []
    robot_bodies: set[int] = set()
    robot_root = next(
        (
            int(model.jnt_bodyid[joint_id])
            for joint_id in range(int(model.njnt))
            if int(model.jnt_type[joint_id]) == int(mujoco.mjtJoint.mjJNT_FREE)
        ),
        -1,
    )
    for body_id in range(1, int(model.nbody)):
        current = body_id
        while current > 0:
            if current == robot_root:
                robot_bodies.add(body_id)
                break
            current = int(model.body_parentid[current])

    def tokens(value: str) -> set[str]:
        return {
            token
            for token in str(value).lower().replace("-", "_").split("_")
            if token not in {"scene", "target", "drop", "open", "object"}
        }

    body_names = {
        body_id: (
            mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body_id) or ""
        )
        for body_id in range(1, int(model.nbody))
        if body_id not in robot_bodies
    }
    for item in objects if isinstance(objects, list) else []:
        if not isinstance(item, dict):
            continue
        pose = item.get("pose") or {}
        if not isinstance(pose, dict) or "position" not in pose:
            continue
        name = str(item.get("name", f"object_{len(result)}"))
        position = np.asarray(pose["position"], dtype=np.float64).reshape(3)
        quaternion = normalize_wxyz(
            pose.get("quaternion", [1.0, 0.0, 0.0, 0.0])
        )
        name_tokens = tokens(name)
        scored = sorted(
            (
                (len(name_tokens & tokens(body_name)), body_id, body_name)
                for body_id, body_name in body_names.items()
            ),
            reverse=True,
        )
        body_name: str | None = None
        pose_source = "scene_metadata"
        if scored and scored[0][0] > 0:
            _score, body_id, candidate_name = scored[0]
            # A body origin is usable as the rigid-frame source only if it is
            # actually colocated with the metadata object origin. Some fixed
            # task assets author world-space geom offsets under body=(0,0,0).
            if float(np.linalg.norm(data.xpos[body_id] - position)) <= 0.20:
                body_name = candidate_name
                pose_source = "mjcf_body"
                # A link declared in an MJCF body frame must use the body's
                # actual world pose.  Metadata may intentionally describe a
                # semantic grasp point offset from the free-body origin; it is
                # not interchangeable with T_world_body.
                position = np.asarray(data.xpos[body_id], dtype=np.float64).copy()
                quaternion = normalize_wxyz(data.xquat[body_id])
        result.append(
            {
                "name": name,
                "object_type": str(item.get("type", "object")),
                "position": position.tolist(),
                "quaternion_wxyz": quaternion.tolist(),
                "pose_source": pose_source,
                "mjcf_body_name": body_name,
            }
        )
    represented_bodies = {
        str(item.get("mjcf_body_name"))
        for item in result
        if item.get("mjcf_body_name")
    }
    # Tasks 1--7 do not all have scene metadata. Their asset roots are direct
    # world children, whereas the complete G1 hierarchy is rooted at pelvis.
    # Expose each non-robot asset root as an editable rigid frame so the same
    # binding UI works for built-in and imported custom MJCF scenes.
    for body_id in range(1, int(model.nbody)):
        if int(model.body_parentid[body_id]) != 0 or body_id == robot_root:
            continue
        body_name = body_names.get(body_id, "")
        if not body_name or body_name in represented_bodies:
            continue
        result.append(
            {
                "name": body_name,
                "object_type": "mjcf_asset_root",
                "position": np.asarray(data.xpos[body_id], dtype=np.float64).tolist(),
                "quaternion_wxyz": np.asarray(
                    data.xquat[body_id], dtype=np.float64
                ).tolist(),
                "pose_source": "mjcf_body",
                "mjcf_body_name": body_name,
                "pose_editable": True,
            }
        )
        represented_bodies.add(body_name)
    if not result:
        result.append(
            {
                "name": "manual_object",
                "object_type": "object",
                "position": [0.6, 0.0, 1.0],
                "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0],
                "pose_source": "manual",
                "mjcf_body_name": None,
                "pose_editable": True,
            }
        )
    return result


def create_project(
    *,
    scene_mjcf_path: Path,
    scene_metadata_path: Path | None,
    project_path: Path,
) -> dict[str, Any]:
    from scripts.g1_interactive_ik_scene_assets import (
        annotate_object_frame_permissions,
    )
    from scripts.g1_interactive_ik_solver import (
        _foot_bottom_z_by_keypoint,
        _foot_geom_ids_by_keypoint,
        _horizontal_ground_height_m,
    )

    scene_mjcf_path = scene_mjcf_path.expanduser().resolve()
    if not scene_mjcf_path.is_file():
        raise FileNotFoundError(scene_mjcf_path)
    metadata: dict[str, Any] = {}
    if scene_metadata_path is not None:
        scene_metadata_path = scene_metadata_path.expanduser().resolve()
        if scene_metadata_path.is_file():
            metadata = json.loads(scene_metadata_path.read_text(encoding="utf-8"))
    model = mujoco.MjModel.from_xml_path(str(scene_mjcf_path))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    root_adr = _free_joint_address(model)
    initial_root_position = np.asarray(model.qpos0[root_adr : root_adr + 3], dtype=np.float64)
    initial_root_quaternion = normalize_wxyz(model.qpos0[root_adr + 3 : root_adr + 7])
    metadata_root = _metadata_root(metadata)
    if metadata_root is not None:
        initial_root_position, initial_root_quaternion = metadata_root
    default_dof, auto_route_pose_metadata = load_auto_route_default_full_dof()
    apply_reference(
        model,
        data,
        root_position=initial_root_position,
        root_quaternion_wxyz=initial_root_quaternion,
        full_dof=default_dof,
    )
    initial_ground_height_m, _initial_ground_source = (
        _horizontal_ground_height_m(model, data)
    )
    initial_foot_bottoms = _foot_bottom_z_by_keypoint(
        model, data, _foot_geom_ids_by_keypoint(model)
    )
    initial_root_ground_lift_m = max(
        0.0,
        initial_ground_height_m
        + 0.002
        - min(initial_foot_bottoms.values()),
    )
    if initial_root_ground_lift_m > 0.0:
        initial_root_position = initial_root_position.copy()
        initial_root_position[2] += initial_root_ground_lift_m
        apply_reference(
            model,
            data,
            root_position=initial_root_position,
            root_quaternion_wxyz=initial_root_quaternion,
            full_dof=default_dof,
        )
    bindings = copy.deepcopy(DEFAULT_BINDINGS)
    poses: dict[str, Any] = {}
    for keypoint in KEYPOINT_ORDER:
        position, quaternion = frame_pose(model, data, bindings[keypoint])
        poses[keypoint] = {
            "position": position.tolist(),
            "quaternion_wxyz": quaternion.tolist(),
            "orientation_enabled": keypoint
            in {"left_hand", "right_hand", *FOOT_KEYPOINTS},
            "constrained": False,
        }
    keyframes = []
    for label, duration_s, phase_type in (
        ("ready", DEFAULT_PHASE_DURATION_S, "spatial_motion"),
        ("interact", DEFAULT_PHASE_DURATION_S, "spatial_motion"),
        ("hold", DEFAULT_PHASE_DURATION_S, "hold"),
    ):
        keyframes.append(
            {
                "label": label,
                "time_s": 0.0,
                "duration_s": duration_s,
                "phase_type": phase_type,
                "poses": copy.deepcopy(poses),
                "hands": {"left": "open", "right": "open"},
                "linked_interaction_frame": "",
                "linked_object_name": "",
                "runtime_compensation": copy.deepcopy(
                    DEFAULT_RUNTIME_COMPENSATION
                ),
            }
        )
    frames = discover_interaction_frames(model, data, metadata)
    object_frames = annotate_object_frame_permissions(
        model, discover_object_frames(model, data, metadata)
    )
    legacy_gripper_sites_available = all(
        mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_SITE, f"{side}_gripper_center"
        )
        >= 0
        for side in ("left", "right")
    )
    if legacy_gripper_sites_available:
        default_palm_points = {
            side: legacy_gripper_point_to_physical_palm_local(
                model,
                data,
                side,
                [0.0, -0.055 if side == "right" else 0.055, 0.0],
            ).tolist()
            for side in ("left", "right")
        }
        target_orientation_corrections = {
            side: matrix_to_wxyz(
                hand_keypoint_frame_conversion(model, data, side)[
                    "legacy_target_to_palm_rotation"
                ]
            ).tolist()
            for side in ("left", "right")
        }
        grasp_profile_source = "legacy_gripper_sites_converted_to_physical_palm"
    else:
        # Fresh built-in/custom scenes need no legacy-site migration. Their
        # six editable keypoints already use the physical palm mesh frame.
        default_palm_points = {
            side: [0.0, 0.0, 0.0] for side in ("left", "right")
        }
        target_orientation_corrections = {
            side: [1.0, 0.0, 0.0, 0.0] for side in ("left", "right")
        }
        grasp_profile_source = "native_physical_palm_frame"
    project = {
        "schema": SCHEMA,
        "project_path": str(project_path.expanduser().resolve()),
        "scene": {
            "mjcf_path": str(scene_mjcf_path),
            "metadata_path": None if scene_metadata_path is None else str(scene_metadata_path),
            "object_rigid_frame_version": OBJECT_RIGID_FRAME_VERSION,
        },
        "robot": {
            "initial_root_position": initial_root_position.tolist(),
            "initial_root_quaternion_wxyz": initial_root_quaternion.tolist(),
            "initial_root_ground_lift_m": initial_root_ground_lift_m,
            "interaction_start": {
                "position": initial_root_position.tolist(),
                "yaw_rad": yaw_from_wxyz(initial_root_quaternion),
            },
            "default_full_dof": default_dof.tolist(),
            "default_pose_source": "auto_route_default_pose",
            "auto_route_default_pose_path": str(
                AUTO_ROUTE_DEFAULT_POSE_PATH.resolve()
            ),
            "auto_route_default_full_dof": default_dof.tolist(),
            "auto_route_default_pose_metadata": auto_route_pose_metadata,
            "operation_initial_pose_edited": False,
            "operation_initial_handoff_duration_s": (
                DEFAULT_OPERATION_HANDOFF_DURATION_S
            ),
            "keypoint_bindings": bindings,
            "hand_keypoint_frame": "physical_palm_mesh_symmetric_v1",
            "legacy_target_to_hand_keypoint_quaternion_wxyz_by_hand": (
                target_orientation_corrections
            ),
            "grasp_profile_source": grasp_profile_source,
        },
        "interaction_frames": frames,
        "object_frames": object_frames,
        "selected_interaction_frame": str(frames[0]["name"]),
        "grasp_match": {
            "hand": "right",
            "palm_point_local_m": default_palm_points["right"],
            "palm_point_local_m_by_hand": default_palm_points,
            "point_frame": "physical_palm_mesh_symmetric_v1",
            "object_radius_m": 0.035,
            "task_offset_world_m": [0.0, 0.0, 0.0],
        },
        "timeline": {
            "fps": CONTROL_HZ,
            "default_phase_duration_s": DEFAULT_PHASE_DURATION_S,
            "duration_defaults_version": PHASE_DURATION_DEFAULTS_VERSION,
            "keyframes": keyframes,
        },
        "task_timeline": {
            "schema": TASK_TIMELINE_SCHEMA,
            "active_segment_id": "",
            "segments": [],
        },
        "solver": {
            "mode": "full_body_sparse_keypoints",
            "position_weight": 12.0,
            "rotation_weight": 1.6,
            "joint_regularization": 0.10,
            "lower_body_regularization": 0.65,
            "root_position_regularization": 2.5,
            "root_rotation_regularization": 1.2,
            "max_waist_yaw_rad": 0.35,
            "max_waist_roll_rad": 0.08,
            "max_waist_pitch_rad": 0.25,
            "max_nfev": 320,
            "position_gate_m": 0.025,
            "rotation_gate_deg": 12.0,
            "foot_ground_clearance_m": 0.002,
            "foot_ground_penetration_tolerance_m": 0.0005,
            "foot_ground_residual_weight": 120.0,
            "foot_position_weight": 40.0,
            "foot_tilt_weight": 8.0,
            "foot_yaw_limit_deg": 15.0,
            "foot_yaw_limit_weight": 8.0,
        },
        "outputs": {
            "directory": str(project_path.expanduser().resolve().parent / "outputs")
        },
    }
    for keyframe in project["timeline"]["keyframes"]:
        keyframe["linked_interaction_frame"] = str(frames[0]["name"])
        keyframe["linked_object_name"] = str(object_frames[0]["name"])
    ensure_phase_schema(project)
    ensure_task_segment_schema(project)
    return project


def save_project(project: dict[str, Any], path: Path | None = None) -> Path:
    from scripts.g1_shared_binding_sync import atomic_project_write, project_save_context
    with project_save_context(project):
        ensure_phase_schema(project)
        ensure_task_segment_schema(project)
        sync_active_task_segment(project)
        output = Path(path or project["project_path"]).expanduser().resolve()
        project["project_path"] = str(output)
        atomic_project_write(project, output)
    return output


def ensure_object_frames(project: dict[str, Any]) -> None:
    if project.get("object_frames"):
        return
    refresh_object_frames_from_scene(project)


def refresh_object_frames_from_scene(project: dict[str, Any]) -> None:
    """Reload rigid poses and migrate legacy metadata-as-body bindings.

    Shared templates own their canonical object-relative SE(3), so their
    relative transform is retained and the world preview is rebuilt in the
    corrected body frame.  Independently authored links own their world-space
    endpoint during this one-time frame-convention migration, so their
    relative transform is rebased to keep that endpoint unchanged.
    """

    from scripts.g1_interactive_ik_scene_assets import (
        annotate_object_frame_permissions,
        load_global_keypoint_binding_library,
    )

    old_frames = {
        str(frame.get("name", "")): copy.deepcopy(frame)
        for frame in project.get("object_frames", [])
        if isinstance(frame, dict)
    }
    old_version = str(
        project.setdefault("scene", {}).get("object_rigid_frame_version", "")
    )
    # A current-version project owns its authored world-space object poses.
    # Rediscovery is only a missing-data/legacy-frame migration.  In
    # particular, never replace a saved layout from the source MJCF merely
    # because the editor was restarted.
    if old_frames and old_version == OBJECT_RIGID_FRAME_VERSION:
        return

    metadata: dict[str, Any] = {}
    metadata_path = project.get("scene", {}).get("metadata_path")
    if metadata_path and Path(metadata_path).is_file():
        metadata = json.loads(Path(metadata_path).read_text(encoding="utf-8"))
    model = mujoco.MjModel.from_xml_path(str(project["scene"]["mjcf_path"]))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    discovered = discover_object_frames(model, data, metadata)
    project["object_frames"] = annotate_object_frame_permissions(
        model, discovered
    )
    project["scene"]["object_rigid_frame_version"] = OBJECT_RIGID_FRAME_VERSION
    if not old_frames or old_version == OBJECT_RIGID_FRAME_VERSION:
        return

    new_frames = {str(frame.get("name", "")): frame for frame in discovered}
    changed_names = {
        name
        for name, old in old_frames.items()
        if name in new_frames
        and (
            float(
                np.linalg.norm(
                    np.asarray(old.get("position", [0.0, 0.0, 0.0]), dtype=np.float64)
                    - np.asarray(new_frames[name]["position"], dtype=np.float64)
                )
            )
            > 1e-7
            or abs(
                float(
                    np.dot(
                        normalize_wxyz(old.get("quaternion_wxyz", [1.0, 0.0, 0.0, 0.0])),
                        normalize_wxyz(new_frames[name]["quaternion_wxyz"]),
                    )
                )
            )
            < 1.0 - 1e-10
        )
    }
    if not changed_names:
        return

    global_records = {
        str(record.get("binding_id", "")): record
        for record in load_global_keypoint_binding_library()["records"]
    }
    timelines: list[dict[str, Any]] = []
    if isinstance(project.get("timeline"), dict):
        timelines.append(project["timeline"])
    for segment in project.get("task_timeline", {}).get("segments", []):
        if (
            isinstance(segment, dict)
            and str(segment.get("segment_type")) == "ik"
            and isinstance(segment.get("timeline"), dict)
        ):
            timelines.append(segment["timeline"])

    seen_timelines: set[int] = set()
    for timeline in timelines:
        if id(timeline) in seen_timelines:
            continue
        seen_timelines.add(id(timeline))
        for phase in timeline.get("keyframes", []):
            for keypoint, pose in phase.get("poses", {}).items():
                if not isinstance(pose, dict) or not bool(pose.get("link_enabled", False)):
                    continue
                object_name = str(
                    pose.get("linked_object_name", phase.get("linked_object_name", ""))
                )
                if object_name not in changed_names:
                    continue
                new_object = new_frames[object_name]
                object_position = np.asarray(new_object["position"], dtype=np.float64)
                object_rotation = wxyz_to_matrix(new_object["quaternion_wxyz"])
                global_record = global_records.get(str(pose.get("global_binding_id", "")))
                if (
                    global_record is not None
                    and str(global_record.get("keypoint", "")) == str(keypoint)
                ):
                    relative_position = np.asarray(
                        global_record["relative_position"], dtype=np.float64
                    )
                    relative_rotation = wxyz_to_matrix(
                        global_record["relative_quaternion_wxyz"]
                    )
                    pose["link_relative_position"] = relative_position.tolist()
                    pose["link_relative_quaternion_wxyz"] = matrix_to_wxyz(
                        relative_rotation
                    ).tolist()
                    pose["position"] = (
                        object_position + object_rotation @ relative_position
                    ).tolist()
                    pose["quaternion_wxyz"] = matrix_to_wxyz(
                        object_rotation @ relative_rotation
                    ).tolist()
                else:
                    world_position = np.asarray(pose["position"], dtype=np.float64)
                    world_rotation = wxyz_to_matrix(pose["quaternion_wxyz"])
                    pose["link_relative_position"] = (
                        object_rotation.T @ (world_position - object_position)
                    ).tolist()
                    pose["link_relative_quaternion_wxyz"] = matrix_to_wxyz(
                        object_rotation.T @ world_rotation
                    ).tolist()


def ensure_physical_symmetric_hand_keypoints(project: dict[str, Any]) -> bool:
    """Migrate editable hand targets from virtual grasp sites to real palms."""

    from scripts.g1_interactive_ik_scene_assets import (
        update_keypoint_object_link_from_world,
    )

    robot = project.setdefault("robot", {})
    if robot.get("hand_keypoint_frame") == "physical_palm_mesh_symmetric_v1":
        return False
    model = mujoco.MjModel.from_xml_path(str(project["scene"]["mjcf_path"]))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    bindings = robot.setdefault("keypoint_bindings", copy.deepcopy(DEFAULT_BINDINGS))
    converted_sides: list[str] = []
    for side in ("left", "right"):
        keypoint = f"{side}_hand"
        binding = bindings.get(keypoint, {})
        if str(binding.get("kind")) != "site" or str(binding.get("name")) != (
            f"{side}_gripper_center"
        ):
            continue
        geometry = hand_keypoint_frame_conversion(model, data, side)
        for phase in project.get("timeline", {}).get("keyframes", []):
            pose = phase.get("poses", {}).get(keypoint)
            if not isinstance(pose, dict):
                continue
            legacy_world_rotation = wxyz_to_matrix(pose["quaternion_wxyz"])
            wrist_world_rotation = (
                legacy_world_rotation @ geometry["legacy_rotation"].T
            )
            legacy_world_position = np.asarray(
                pose["position"], dtype=np.float64
            )
            wrist_world_position = legacy_world_position - (
                wrist_world_rotation @ geometry["legacy_position"]
            )
            pose["position"] = (
                wrist_world_position
                + wrist_world_rotation @ geometry["palm_position"]
            ).tolist()
            pose["quaternion_wxyz"] = matrix_to_wxyz(
                wrist_world_rotation @ geometry["palm_rotation"]
            ).tolist()
        bindings[keypoint] = copy.deepcopy(DEFAULT_BINDINGS[keypoint])
        converted_sides.append(side)

    corrections = {}
    for side in ("left", "right"):
        corrections[side] = matrix_to_wxyz(
            hand_keypoint_frame_conversion(model, data, side)[
                "legacy_target_to_palm_rotation"
            ]
        ).tolist()
    robot["legacy_target_to_hand_keypoint_quaternion_wxyz_by_hand"] = corrections
    robot["hand_keypoint_frame"] = "physical_palm_mesh_symmetric_v1"

    grasp = project.setdefault("grasp_match", {})
    if converted_sides and grasp.get("point_frame") != "physical_palm_mesh_symmetric_v1":
        for field in (
            "palm_point_local_m_by_hand",
            "closed_palm_point_local_m_by_hand",
        ):
            values = grasp.get(field)
            if not isinstance(values, dict):
                continue
            for side in converted_sides:
                if side in values:
                    values[side] = legacy_gripper_point_to_physical_palm_local(
                        model, data, side, values[side]
                    ).tolist()
        active_hand = str(grasp.get("hand", "right"))
        if isinstance(grasp.get("palm_point_local_m_by_hand"), dict):
            grasp["palm_point_local_m"] = copy.deepcopy(
                grasp["palm_point_local_m_by_hand"][active_hand]
            )
        if isinstance(grasp.get("closed_palm_point_local_m_by_hand"), dict):
            grasp["closed_palm_point_local_m"] = copy.deepcopy(
                grasp["closed_palm_point_local_m_by_hand"][active_hand]
            )
        grasp["point_frame"] = "physical_palm_mesh_symmetric_v1"

    if converted_sides:
        project.pop("solution", None)
        for phase_index, phase in enumerate(
            project.get("timeline", {}).get("keyframes", [])
        ):
            for side in converted_sides:
                keypoint = f"{side}_hand"
                pose = phase.get("poses", {}).get(keypoint, {})
                if bool(pose.get("link_enabled", False)):
                    update_keypoint_object_link_from_world(
                        project, phase_index, keypoint
                    )
    return bool(converted_sides)


def ensure_phase_schema(project: dict[str, Any]) -> None:
    """Migrate phase duration, action type, object links, and rollout metadata."""

    from scripts.g1_interactive_ik_scene_assets import object_binding_base_frame

    timeline = project.setdefault("timeline", {})
    keyframes = timeline.get("keyframes", [])
    if not keyframes:
        return
    # One-time migration. Once the version marker exists, later user-edited
    # durations remain authoritative and are never reset by schema refreshes.
    if timeline.get("duration_defaults_version") != PHASE_DURATION_DEFAULTS_VERSION:
        for keyframe in keyframes:
            keyframe["duration_s"] = DEFAULT_PHASE_DURATION_S
        timeline["default_phase_duration_s"] = DEFAULT_PHASE_DURATION_S
        timeline["duration_defaults_version"] = PHASE_DURATION_DEFAULTS_VERSION
    ensure_object_frames(project)
    object_frames = project["object_frames"]
    default_object_name = str(object_frames[0]["name"])
    grasp = project.setdefault("grasp_match", {})
    active_hand = str(grasp.get("hand", "right"))
    if active_hand not in {"left", "right"}:
        active_hand = "right"
        grasp["hand"] = active_hand

    def ensure_bilateral_points(single_name: str, bilateral_name: str) -> None:
        points = grasp.get(bilateral_name)
        if not isinstance(points, dict):
            active = np.asarray(
                grasp.get(single_name, [0.0, -0.055, 0.0]),
                dtype=np.float64,
            ).reshape(3)
            points = {active_hand: active.tolist()}
        source_hand = "right" if "right" in points else "left"
        source = np.asarray(points[source_hand], dtype=np.float64).reshape(3)
        other_hand = "left" if source_hand == "right" else "right"
        points.setdefault(
            other_hand,
            (source * np.asarray([1.0, -1.0, 1.0])).tolist(),
        )
        grasp[bilateral_name] = {
            "right": np.asarray(points["right"], dtype=np.float64).reshape(3).tolist(),
            "left": np.asarray(points["left"], dtype=np.float64).reshape(3).tolist(),
        }

    ensure_bilateral_points("palm_point_local_m", "palm_point_local_m_by_hand")
    if "closed_palm_point_local_m" in grasp or "closed_palm_point_local_m_by_hand" in grasp:
        ensure_bilateral_points(
            "closed_palm_point_local_m",
            "closed_palm_point_local_m_by_hand",
        )
    grasp["palm_point_local_m"] = copy.deepcopy(
        grasp["palm_point_local_m_by_hand"][active_hand]
    )
    if "closed_palm_point_local_m_by_hand" in grasp:
        grasp["closed_palm_point_local_m"] = copy.deepcopy(
            grasp["closed_palm_point_local_m_by_hand"][active_hand]
        )
    original_times = [float(item.get("time_s", 0.0)) for item in keyframes]
    default_link = str(project.get("selected_interaction_frame", ""))
    for index, keyframe in enumerate(keyframes):
        if "duration_s" not in keyframe:
            if index + 1 < len(keyframes):
                duration = max(0.02, original_times[index + 1] - original_times[index])
            elif len(keyframes) > 1:
                duration = max(0.20, original_times[-1] - original_times[-2])
            else:
                duration = 0.50
            keyframe["duration_s"] = float(duration)
        if "phase_type" not in keyframe:
            label_text = str(keyframe.get("label", "")).lower()
            if any(word in label_text for word in ("close", "闭手", "闭合")):
                keyframe["phase_type"] = "close_hand"
            elif any(word in label_text for word in ("open", "张手", "释放")):
                keyframe["phase_type"] = "open_hand"
            elif any(word in label_text for word in ("hold", "保持", "静止")):
                keyframe["phase_type"] = "hold"
            else:
                keyframe["phase_type"] = "spatial_motion"
        if str(keyframe["phase_type"]) not in PHASE_TYPES:
            keyframe["phase_type"] = "spatial_motion"
        keyframe.setdefault("linked_interaction_frame", default_link)
        legacy_frame = next(
            (
                frame
                for frame in project.get("interaction_frames", [])
                if str(frame.get("name"))
                == str(keyframe.get("linked_interaction_frame", ""))
            ),
            {},
        )
        legacy_object_name = str(legacy_frame.get("object_name", ""))
        known_object_names = {str(item["name"]) for item in object_frames}
        keyframe.setdefault(
            "linked_object_name",
            legacy_object_name
            if legacy_object_name in known_object_names
            else default_object_name,
        )
        if str(keyframe["linked_object_name"]) not in known_object_names:
            keyframe["linked_object_name"] = default_object_name
        compensation = keyframe.setdefault("runtime_compensation", {})
        # Legacy projects used per-step distance and planning-wall-time caps.
        # Runtime compensation is now bounded only by an explicit attempt
        # count; the full measured Cartesian miss is applied each attempt.
        compensation.pop("max_replan_step_m", None)
        compensation.pop("max_replan_wall_time_s", None)
        legacy_attempts = int(compensation.pop("max_replan_attempts", 1))
        compensation.pop("position_gate_m", None)
        compensation.pop("rotation_gate_deg", None)
        compensation.setdefault("replan_attempts", max(1, legacy_attempts))
        # Projects written before explicit per-keypoint authorization coupled
        # `enabled=true` to the mere presence of any object link. Do not infer
        # new physical correction authority from those links.
        if "keypoints" not in compensation:
            compensation["keypoints"] = []
            compensation["enabled"] = False
        for name, value in DEFAULT_RUNTIME_COMPENSATION.items():
            compensation.setdefault(name, copy.deepcopy(value))
        selected_compensation_keypoints = [
            str(name) for name in compensation.get("keypoints", [])
        ]
        if (
            len(selected_compensation_keypoints)
            != len(set(selected_compensation_keypoints))
            or not set(selected_compensation_keypoints) <= set(KEYPOINT_ORDER)
        ):
            raise ValueError(
                f"timeline.keyframes[{index}].runtime_compensation.keypoints "
                "must contain unique editable keypoint names"
            )
        compensation["keypoints"] = [
            name for name in KEYPOINT_ORDER if name in selected_compensation_keypoints
        ]
        compensation["enabled"] = bool(compensation["keypoints"])
        if str(compensation.get("algorithm", "")).endswith(
            "current_reference_palm_compensation"
        ):
            compensation["algorithm"] = copy.deepcopy(
                DEFAULT_RUNTIME_COMPENSATION["algorithm"]
            )
        prior = validate_joint_posture_prior(
            keyframe.get("joint_posture_prior"),
            context=f"timeline.keyframes[{index}].joint_posture_prior",
        )
        if prior is None:
            keyframe.pop("joint_posture_prior", None)
        else:
            keyframe["joint_posture_prior"] = prior
        holds = validate_phase_start_posture_holds(
            keyframe.get("phase_start_posture_holds"),
            context=f"timeline.keyframes[{index}].phase_start_posture_holds",
        )
        keyframe["phase_start_posture_holds"] = holds
        if keyframe.get("body_heading_reference") is not None and (
            keyframe["body_heading_reference"] != "interaction_entry_v1"
            or keyframe.get("phase_type") != "spatial_motion"
        ):
            raise ValueError("Unsupported spatial body heading reference")
        recovery_mode = keyframe.get("default_pose_recovery_mode")
        if recovery_mode in (None, "", False):
            keyframe.pop("default_pose_recovery_mode", None)
        elif recovery_mode != GROUNDED_DEFAULT_POSE_RECOVERY_MODE:
            raise ValueError(
                "Unsupported default-pose recovery mode in timeline keyframe "
                f"{index}: {recovery_mode!r}"
            )
        elif prior is not None and prior["representation"] == JOINT_POSTURE_PRIOR_RELATIVE:
            # Legacy recovery phases stored a delta from an old solved entry.
            # Reusing that delta after the preceding IK changes no longer
            # returns to the shared default. The explicit recovery mode owns
            # an absolute shared target; ordinary relative posture priors keep
            # their original semantics.
            shared_default, _ = load_auto_route_default_full_dof(
                Path(project["robot"].get(
                    "auto_route_default_pose_path", AUTO_ROUTE_DEFAULT_POSE_PATH
                ))
            )
            keyframe["joint_posture_prior"] = {
                "enabled": True,
                "representation": JOINT_POSTURE_PRIOR_ABSOLUTE,
                "joint_names": list(VLA_PICKER_DOF_NAMES),
                "target_full_dof": shared_default.tolist(),
                "soft_constraint_only": True,
                "regularization_source": JOINT_POSTURE_REGULARIZATION_SOURCE,
            }
        for keypoint, pose in keyframe.get("poses", {}).items():
            pose.setdefault("link_enabled", False)
            if str(keypoint) in FOOT_KEYPOINTS:
                # This flag enables the shared foot orientation contract:
                # roll/pitch are constrained and in-plane yaw is bounded.
                # It does not mean yaw is locked to one exact value.
                pose["orientation_enabled"] = True
            pose.setdefault(
                "linked_object_name",
                str(keyframe.get("linked_object_name", default_object_name)),
            )
            if str(pose["linked_object_name"]) not in known_object_names:
                pose["linked_object_name"] = default_object_name
            pose.setdefault("link_relative_position", [0.0, 0.0, 0.0])
            pose.setdefault("link_relative_quaternion_wxyz", [1.0, 0.0, 0.0, 0.0])
            if bool(pose.get("link_enabled", False)):
                interaction_object_name = str(
                    pose.get(
                        "interaction_object_name", pose["linked_object_name"]
                    )
                )
                target = object_binding_base_frame(project, interaction_object_name)
                already_canonical = bool(
                    str(pose.get("link_frame_kind", ""))
                    == ASSET_BASE_LINK_FRAME_KIND
                    and str(pose.get("linked_object_name", ""))
                    == str(target["name"])
                )
                if already_canonical:
                    pose["binding_base_mjcf_body_name"] = target.get(
                        "mjcf_body_name"
                    )
                    continue
                object_position = np.asarray(
                    target["position"], dtype=np.float64
                )
                object_rotation = wxyz_to_matrix(
                    target["quaternion_wxyz"]
                )
                keypoint_position = np.asarray(pose["position"], dtype=np.float64)
                keypoint_rotation = wxyz_to_matrix(pose["quaternion_wxyz"])
                pose["link_relative_position"] = (
                    object_rotation.T @ (keypoint_position - object_position)
                ).tolist()
                pose["link_relative_quaternion_wxyz"] = matrix_to_wxyz(
                    object_rotation.T @ keypoint_rotation
                ).tolist()
                pose["interaction_object_name"] = interaction_object_name
                pose["linked_object_name"] = str(target["name"])
                pose["binding_base_mjcf_body_name"] = target.get(
                    "mjcf_body_name"
                )
                pose["link_frame_kind"] = ASSET_BASE_LINK_FRAME_KIND
        linked_keypoints = {
            str(keypoint)
            for keypoint, pose in keyframe.get("poses", {}).items()
            if bool(pose.get("link_enabled", False))
        }
        compensation["keypoints"] = [
            name
            for name in compensation.get("keypoints", [])
            if name in linked_keypoints
        ]
        compensation["enabled"] = bool(
            phase_allows_body_pose_editing(keyframe)
            and compensation["keypoints"]
        )
        if not phase_allows_body_pose_editing(keyframe):
            compensation["enabled"] = False
            compensation["keypoints"] = []
            keyframe["phase_start_posture_holds"] = []
            keyframe.pop("default_pose_recovery_mode", None)
            for pose in keyframe.get("poses", {}).values():
                pose["constrained"] = False
                pose["link_enabled"] = False
                pose["linked_object_name"] = ""
    recompute_phase_times(project)


def recompute_phase_times(project: dict[str, Any]) -> None:
    """Derive phase end times from editable per-phase durations."""

    elapsed = 0.0
    for keyframe in project.get("timeline", {}).get("keyframes", []):
        duration = max(0.02, float(keyframe.get("duration_s", 0.50)))
        keyframe["duration_s"] = duration
        elapsed += duration
        keyframe["time_s"] = float(elapsed)


def _segment_by_id(project: dict[str, Any], segment_id: str) -> dict[str, Any]:
    for segment in project["task_timeline"]["segments"]:
        if str(segment["segment_id"]) == str(segment_id):
            return segment
    raise KeyError(f"Unknown task segment: {segment_id}")


def current_task_segment(project: dict[str, Any]) -> dict[str, Any] | None:
    ensure_task_segment_schema(project)
    if not project["task_timeline"]["segments"]:
        return None
    return _segment_by_id(
        project, str(project["task_timeline"]["active_segment_id"])
    )


def task_segment_display_name(index: int, segment: dict[str, Any]) -> str:
    kind = "IK 操作段" if str(segment["segment_type"]) == "ik" else "SONIC 导航段"
    return f"{index + 1:02d}｜{kind}｜{segment['name']}"


def _next_segment_id(project: dict[str, Any], segment_type: str) -> str:
    used = {
        str(item.get("segment_id", ""))
        for item in project.get("task_timeline", {}).get("segments", [])
    }
    prefix = "ik" if str(segment_type) == "ik" else "sonic"
    index = 1
    while f"{prefix}_{index:03d}" in used:
        index += 1
    return f"{prefix}_{index:03d}"


def _default_sonic_navigation(
    project: dict[str, Any], *, goal_pose: dict[str, Any] | None = None
) -> dict[str, Any]:
    source = goal_pose or project["robot"]["interaction_start"]
    position = np.asarray(source["position"], dtype=np.float64).reshape(3)
    return {
        "planner": "sonic_target_velocity_v2_offline",
        "goal_root_position": position.tolist(),
        "goal_facing_yaw_rad": float(source["yaw_rad"]),
        "required_via_points_xy_m": [],
        "nominal_speed_m_s": 0.40,
        "start_pose_source": "previous_segment_terminal_reference",
        "global_route_source": "scene_collision_aware_route_planner",
        "reference_ownership": "sonic_navigation",
        "clear_ik_corrections_before_start": True,
        "offline_planning_freezes_simulation_time": True,
        "uses_sonic_online_controller": False,
    }


def _initial_sonic_start_pose(project: dict[str, Any]) -> dict[str, Any]:
    position = np.asarray(
        project["robot"]["initial_root_position"], dtype=np.float64
    ).reshape(3)
    yaw = yaw_from_wxyz(project["robot"]["initial_root_quaternion_wxyz"])
    return {
        "start_root_position": position.tolist(),
        "start_facing_yaw_rad": float(yaw),
        "start_pose_source": "authored_task_initial_root_pose",
    }


def _initial_sonic_segment(project: dict[str, Any]) -> dict[str, Any]:
    """Create the invariant first navigation segment for a fresh task."""

    navigation = _default_sonic_navigation(project)
    navigation.update(_initial_sonic_start_pose(project))
    return {
        "segment_id": "sonic_001",
        "segment_type": "sonic",
        "name": "SONIC 导航段 1",
        "navigation": navigation,
        "handoff_duration_s": DEFAULT_SEGMENT_HANDOFF_DURATION_S,
        "reference_ownership": "sonic_navigation",
    }


def _blank_ik_timeline(
    project: dict[str, Any], interaction_start: dict[str, Any]
) -> dict[str, Any]:
    view = copy.deepcopy(project)
    view["robot"]["interaction_start"] = copy.deepcopy(interaction_start)
    view.pop("solution", None)
    poses = _default_phase_endpoint_poses(view)
    phases = []
    for label, phase_type in (
        ("ready", "spatial_motion"),
        ("interact", "spatial_motion"),
        ("hold", "hold"),
    ):
        phases.append(
            {
                "label": label,
                "time_s": 0.0,
                "duration_s": DEFAULT_PHASE_DURATION_S,
                "phase_type": phase_type,
                "poses": copy.deepcopy(poses),
                "hands": {"left": "open", "right": "open"},
                "linked_interaction_frame": str(
                    project.get("selected_interaction_frame", "")
                ),
                "linked_object_name": str(
                    project.get("object_frames", [{}])[0].get("name", "")
                ),
                "runtime_compensation": copy.deepcopy(
                    DEFAULT_RUNTIME_COMPENSATION
                ),
                "phase_start_posture_holds": [],
            }
        )
    timeline = {
        "fps": CONTROL_HZ,
        "default_phase_duration_s": DEFAULT_PHASE_DURATION_S,
        "duration_defaults_version": PHASE_DURATION_DEFAULTS_VERSION,
        "keyframes": phases,
    }
    view["timeline"] = timeline
    ensure_phase_schema(view)
    return view["timeline"]


def ensure_task_segment_schema(project: dict[str, Any]) -> None:
    """Add the task-level IK/SONIC timeline without rewriting IK phase data."""

    interaction_names = {
        str(item.get("name", "")) for item in project.get("interaction_frames", [])
    }
    if (
        interaction_names
        and str(project.get("selected_interaction_frame", ""))
        not in interaction_names
    ):
        project["selected_interaction_frame"] = str(
            project["interaction_frames"][0]["name"]
        )

    timeline = project.get("task_timeline")
    if not isinstance(timeline, dict) or not isinstance(
        timeline.get("segments"), list
    ):
        first_sonic = _initial_sonic_segment(project)
        legacy_ik_id = "ik_001"
        project["task_timeline"] = {
            "schema": TASK_TIMELINE_SCHEMA,
            "active_segment_id": str(first_sonic["segment_id"]),
            "segments": [
                first_sonic,
                {
                    "segment_id": legacy_ik_id,
                    "segment_type": "ik",
                    "name": "IK 操作段 1",
                    "timeline": project["timeline"],
                    "interaction_start": copy.deepcopy(
                        project["robot"]["interaction_start"]
                    ),
                    "selected_interaction_frame": str(
                        project.get("selected_interaction_frame", "")
                    ),
                    "grasp_match": copy.deepcopy(project.get("grasp_match", {})),
                    "handoff_duration_s": DEFAULT_SEGMENT_HANDOFF_DURATION_S,
                    "reference_ownership": "manipulation_ik",
                }
            ],
        }
        return

    timeline["schema"] = TASK_TIMELINE_SCHEMA
    segments = timeline["segments"]
    if not segments:
        first = _initial_sonic_segment(project)
        segments.append(first)
        timeline["active_segment_id"] = str(first["segment_id"])
    seen: set[str] = set()
    for index, segment in enumerate(segments):
        segment_type = str(segment.get("segment_type", "ik"))
        if segment_type not in TASK_SEGMENT_TYPES:
            raise ValueError(f"Unsupported task segment type: {segment_type}")
        segment["segment_type"] = segment_type
        segment_id = str(segment.get("segment_id", "")).strip()
        if not segment_id or segment_id in seen:
            segment_id = _next_segment_id(project, segment_type)
        segment["segment_id"] = segment_id
        seen.add(segment_id)
        segment.setdefault(
            "name", f"{'IK 操作段' if segment_type == 'ik' else 'SONIC 导航段'} {index + 1}"
        )
        if segment_type == "ik":
            segment.setdefault(
                "handoff_duration_s", DEFAULT_SEGMENT_HANDOFF_DURATION_S
            )
            segment.setdefault("timeline", copy.deepcopy(project["timeline"]))
            segment.setdefault(
                "interaction_start",
                copy.deepcopy(project["robot"]["interaction_start"]),
            )
            segment.setdefault(
                "selected_interaction_frame",
                str(project.get("selected_interaction_frame", "")),
            )
            segment.setdefault("grasp_match", copy.deepcopy(project.get("grasp_match", {})))
            segment["reference_ownership"] = "manipulation_ik"
        else:
            segment.setdefault("navigation", _default_sonic_navigation(project))
            navigation = segment["navigation"]
            legacy_handoff = navigation.pop("handoff_duration_s", None)
            segment.setdefault(
                "handoff_duration_s",
                DEFAULT_SEGMENT_HANDOFF_DURATION_S
                if legacy_handoff is None
                else float(legacy_handoff),
            )
            navigation.pop("human_confirmed", None)
            navigation.pop("start_pose_edited", None)
            if index == 0:
                initial_start = _initial_sonic_start_pose(project)
                for key, value in initial_start.items():
                    navigation.setdefault(key, value)
                navigation["start_pose_source"] = (
                    "authored_task_initial_root_pose"
                )
            segment["reference_ownership"] = "sonic_navigation"

    active_id = str(timeline.get("active_segment_id", ""))
    if active_id not in seen:
        timeline["active_segment_id"] = str(segments[0]["segment_id"])


def sync_active_task_segment(project: dict[str, Any]) -> None:
    ensure_task_segment_schema(project)
    if not project["task_timeline"]["segments"]:
        return
    segment = _segment_by_id(
        project, str(project["task_timeline"]["active_segment_id"])
    )
    if str(segment["segment_type"]) != "ik":
        return
    segment["timeline"] = project["timeline"]
    segment["interaction_start"] = copy.deepcopy(
        project["robot"]["interaction_start"]
    )
    segment["selected_interaction_frame"] = str(
        project.get("selected_interaction_frame", "")
    )
    segment["grasp_match"] = copy.deepcopy(project.get("grasp_match", {}))
    if "solution" in project:
        segment["solution"] = project["solution"]
    else:
        segment.pop("solution", None)


def activate_task_segment(
    project: dict[str, Any], segment_id: str, *, sync_current: bool = True
) -> dict[str, Any]:
    from scripts.g1_interactive_ik_scene_assets import resolve_linked_keypoint_poses

    ensure_task_segment_schema(project)
    if sync_current:
        sync_active_task_segment(project)
    segment = _segment_by_id(project, segment_id)
    project["task_timeline"]["active_segment_id"] = str(segment["segment_id"])
    if str(segment["segment_type"]) == "ik":
        project["timeline"] = segment["timeline"]
        project["robot"]["interaction_start"] = copy.deepcopy(
            segment["interaction_start"]
        )
        project["selected_interaction_frame"] = str(
            segment["selected_interaction_frame"]
        )
        project["grasp_match"] = copy.deepcopy(segment["grasp_match"])
        if "solution" in segment:
            project["solution"] = segment["solution"]
        else:
            project.pop("solution", None)
        ensure_phase_schema(project)
        resolve_linked_keypoint_poses(project)
    else:
        project.pop("solution", None)
    return segment


def add_task_segment(
    project: dict[str, Any], segment_type: str, *, after_segment_id: str | None = None
) -> dict[str, Any]:
    ensure_task_segment_schema(project)
    sync_active_task_segment(project)
    if segment_type not in TASK_SEGMENT_TYPES:
        raise ValueError(f"Unsupported task segment type: {segment_type}")
    segments = project["task_timeline"]["segments"]
    if not segments and segment_type != "sonic":
        raise ValueError("任务时间线的第一段必须是 SONIC 导航段")
    if after_segment_id is None:
        insert_index = len(segments)
    else:
        insert_index = next(
            index + 1
            for index, item in enumerate(segments)
            if str(item["segment_id"]) == str(after_segment_id)
        )
    preceding = segments[insert_index - 1] if insert_index > 0 else None
    start = copy.deepcopy(project["robot"]["interaction_start"])
    if preceding and str(preceding["segment_type"]) == "sonic":
        nav = preceding["navigation"]
        start = {
            "position": copy.deepcopy(nav["goal_root_position"]),
            "yaw_rad": float(nav["goal_facing_yaw_rad"]),
        }
    segment_id = _next_segment_id(project, segment_type)
    count = 1 + sum(
        str(item["segment_type"]) == segment_type for item in segments
    )
    if segment_type == "ik":
        segment = {
            "segment_id": segment_id,
            "segment_type": "ik",
            "name": f"IK 操作段 {count}",
            "timeline": _blank_ik_timeline(project, start),
            "interaction_start": start,
            "selected_interaction_frame": str(
                project.get("selected_interaction_frame", "")
            ),
            "grasp_match": copy.deepcopy(project.get("grasp_match", {})),
            "handoff_duration_s": DEFAULT_SEGMENT_HANDOFF_DURATION_S,
            "reference_ownership": "manipulation_ik",
        }
    else:
        navigation = _default_sonic_navigation(project, goal_pose=start)
        navigation["start_pose_source"] = (
            "authored_task_initial_root_pose"
            if insert_index == 0
            else "previous_segment_terminal_reference"
        )
        if insert_index == 0:
            navigation.update(_initial_sonic_start_pose(project))
        segment = {
            "segment_id": segment_id,
            "segment_type": "sonic",
            "name": f"SONIC 导航段 {count}",
            "navigation": navigation,
            "handoff_duration_s": DEFAULT_SEGMENT_HANDOFF_DURATION_S,
            "reference_ownership": "sonic_navigation",
        }
    segments.insert(insert_index, segment)
    activate_task_segment(project, segment_id, sync_current=False)
    return segment


def delete_task_segment(project: dict[str, Any], segment_id: str) -> None:
    ensure_task_segment_schema(project)
    sync_active_task_segment(project)
    segments = project["task_timeline"]["segments"]
    target = _segment_by_id(project, segment_id)
    index = segments.index(target)
    if index == 0:
        raise ValueError("第一段 SONIC 导航是任务起点，不能删除；可直接重新设置其终点")
    del segments[index]
    if not segments:
        project["task_timeline"]["active_segment_id"] = ""
        project.pop("solution", None)
        return
    next_segment = segments[min(index, len(segments) - 1)]
    activate_task_segment(
        project, str(next_segment["segment_id"]), sync_current=False
    )


def move_task_segment(project: dict[str, Any], segment_id: str, offset: int) -> int:
    ensure_task_segment_schema(project)
    sync_active_task_segment(project)
    segments = project["task_timeline"]["segments"]
    current = next(
        index
        for index, item in enumerate(segments)
        if str(item["segment_id"]) == str(segment_id)
    )
    target = int(np.clip(current + int(offset), 0, len(segments) - 1))
    if target == 0 and str(segments[current]["segment_type"]) != "sonic":
        raise ValueError("第一段必须保持为 SONIC 导航段")
    if current == 0 and target != 0:
        raise ValueError("第一段 SONIC 导航不能移动到其他段之后")
    if target != current:
        segments.insert(target, segments.pop(current))
    return target


def _default_phase_endpoint_poses(
    project: dict[str, Any],
    *,
    model: mujoco.MjModel | None = None,
    data: mujoco.MjData | None = None,
) -> dict[str, dict[str, Any]]:
    """Build unconstrained keypoint endpoints at the shared default pose."""

    if model is None:
        model = mujoco.MjModel.from_xml_path(str(project["scene"]["mjcf_path"]))
    if data is None:
        data = mujoco.MjData(model)
    root_position, root_quaternion, full_dof = phase_start_reference_state(
        project, 0
    )
    apply_reference(
        model,
        data,
        root_position=root_position,
        root_quaternion_wxyz=root_quaternion,
        full_dof=full_dof,
    )
    result: dict[str, dict[str, Any]] = {}
    for keypoint in KEYPOINT_ORDER:
        position, quaternion = frame_pose(
            model, data, project["robot"]["keypoint_bindings"][keypoint]
        )
        result[keypoint] = {
            "position": position.tolist(),
            "quaternion_wxyz": quaternion.tolist(),
            "orientation_enabled": keypoint
            in {"left_hand", "right_hand", *FOOT_KEYPOINTS},
            "constrained": False,
            "link_enabled": False,
            "linked_object_name": "",
            "link_relative_position": [0.0, 0.0, 0.0],
            "link_relative_quaternion_wxyz": [1.0, 0.0, 0.0, 0.0],
        }
    return result


def insert_phase_from_predecessor(
    project: dict[str, Any],
    insert_index: int,
    *,
    label: str,
    model: mujoco.MjModel | None = None,
    data: mujoco.MjData | None = None,
) -> dict[str, Any]:
    """Insert a zero-motion phase endpoint initialized from its start state."""

    ensure_phase_schema(project)
    phases = project["timeline"]["keyframes"]
    index = int(np.clip(int(insert_index), 0, len(phases)))
    if index == 0:
        template = copy.deepcopy(phases[0])
        template["phase_type"] = "spatial_motion"
        template["poses"] = _default_phase_endpoint_poses(
            project, model=model, data=data
        )
        template["hands"] = {"left": "open", "right": "open"}
        start_source = "shared_default_pose"
    else:
        template = copy.deepcopy(phases[index - 1])
        start_source = f"phase_{index - 1}_terminal"
    template["label"] = str(label)
    template["duration_s"] = DEFAULT_PHASE_DURATION_S
    template["runtime_compensation"] = copy.deepcopy(
        template.get("runtime_compensation", DEFAULT_RUNTIME_COMPENSATION)
    )
    template["runtime_compensation"]["enabled"] = False
    template["runtime_compensation"]["keypoints"] = []
    phases.insert(index, template)
    recompute_phase_times(project)
    retained_count = retain_preview_solution_through_phase(project, index - 1)
    return {
        "index": index,
        "phase": template,
        "start_source": start_source,
        "retained_preview_phase_count": retained_count,
    }


def inherit_hand_only_phase_body_endpoint(
    project: dict[str, Any],
    phase_index: int,
    *,
    model: mujoco.MjModel | None = None,
    data: mujoco.MjData | None = None,
) -> None:
    """Make an open/close phase body endpoint equal its adjacent start."""

    index = int(phase_index)
    phases = project["timeline"]["keyframes"]
    if index < 0 or index >= len(phases):
        raise IndexError(index)
    phase = phases[index]
    if phase_allows_body_pose_editing(phase):
        return
    phase["poses"] = (
        _default_phase_endpoint_poses(project, model=model, data=data)
        if index == 0
        else copy.deepcopy(phases[index - 1]["poses"])
    )
    phase["runtime_compensation"]["enabled"] = False
    phase["runtime_compensation"]["keypoints"] = []
    phase["phase_start_posture_holds"] = []
    for pose in phase["poses"].values():
        pose["constrained"] = False
        pose["link_enabled"] = False
        pose["linked_object_name"] = ""




__all__ = ['POLICY_DOF_NAMES', 'VLA_PICKER_DOF_INDEX', 'VLA_PICKER_DOF_NAMES', 'WRIST_DOF_NAMES', 'REPO_ROOT', 'SCHEMA', 'TASK_TIMELINE_SCHEMA', 'TASK_SEGMENT_TYPES', 'DEFAULT_SEGMENT_HANDOFF_DURATION_S', 'PHASE_TYPES', 'HAND_ONLY_PHASE_TYPES', 'DEFAULT_PHASE_DURATION_S', 'PHASE_DURATION_DEFAULTS_VERSION', 'RUNTIME_MJCF_POSE_ROUNDTRIP_POSITION_TOLERANCE_M', 'RUNTIME_MJCF_POSE_ROUNDTRIP_ROTATION_TOLERANCE_DEG', 'DEFAULT_RUNTIME_COMPENSATION', 'JOINT_POSTURE_PRIOR_RELATIVE', 'JOINT_POSTURE_PRIOR_ABSOLUTE', 'JOINT_POSTURE_REGULARIZATION_SOURCE', 'PHASE_START_POSTURE_HOLD_KEYPOINTS', 'PHASE_START_POSTURE_HOLD_JOINTS', 'GROUNDED_DEFAULT_POSE_RECOVERY_MODE', 'validate_joint_posture_prior', 'validate_phase_start_posture_holds', 'phase_allows_body_pose_editing', 'CONTROL_HZ', 'AUTO_ROUTE_DEFAULT_POSE_PATH', 'GLOBAL_KEYPOINT_BINDING_LIBRARY_PATH', 'GLOBAL_KEYPOINT_BINDING_LIBRARY_SCHEMA', 'OBJECT_RIGID_FRAME_VERSION', 'ASSET_BASE_LINK_FRAME_KIND', 'KIMODO_SRC', 'DEFAULT_OPERATION_HANDOFF_DURATION_S', 'KEYPOINT_ORDER', 'FOOT_KEYPOINTS', 'FOOT_BODY_NAMES', 'DEFAULT_BINDINGS', 'INTERACTION_SITE_KEYWORDS', 'INTERACTIVE_OBJECT_TYPES', 'UPPER_BODY_CONTROLLED_JOINTS', '_jsonable', 'spatial_plan_fingerprint', 'normalize_wxyz', 'matrix_to_wxyz', 'wxyz_to_matrix', 'yaw_from_wxyz', 'yaw_wxyz', 'interaction_start_quaternion_wxyz', 'quintic', '_named_joint_qpos_address', '_free_joint_address', '_free_joint_dof_address', 'apply_reference', 'full_dof_from_qpos', '_project_rotation_matrices', '_auto_route_pose_source_sha256', '_cached_auto_route_default_full_dof', 'load_auto_route_default_full_dof', 'save_shared_auto_route_default_full_dof', 'operation_initial_pose_handoff_duration_s', 'set_operation_initial_full_dof', 'ensure_auto_route_initial_pose_contract', 'reset_to_auto_route_default_pose', 'frame_pose', '_binding_body_id', '_relative_frame_to_wrist', 'hand_keypoint_frame_conversion', 'legacy_gripper_point_to_physical_palm_local', 'physical_palm_quaternion_from_legacy_target', 'keyframe_reference_state', 'phase_start_reference_state', 'retain_preview_solution_through_phase', 'invalidate_preview_solution_from_phase', 'synchronize_unconstrained_keypoint_poses', '_metadata_root', '_metadata_object_frames', 'discover_interaction_frames', 'discover_object_frames', 'create_project', 'save_project', 'ensure_object_frames', 'refresh_object_frames_from_scene', 'ensure_physical_symmetric_hand_keypoints', 'ensure_phase_schema', 'recompute_phase_times', '_segment_by_id', 'current_task_segment', 'task_segment_display_name', '_next_segment_id', '_default_sonic_navigation', '_initial_sonic_start_pose', '_blank_ik_timeline', 'ensure_task_segment_schema', 'sync_active_task_segment', 'activate_task_segment', 'add_task_segment', 'delete_task_segment', 'move_task_segment', '_default_phase_endpoint_poses', 'insert_phase_from_predecessor', 'inherit_hand_only_phase_body_endpoint']
