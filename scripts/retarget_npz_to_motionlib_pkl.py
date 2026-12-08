#!/usr/bin/env python
"""Convert retarget IK output (.npz pickle) to a motionlib-compatible pkl.

This bridges:
  retarget output:  {framerate, base_position, base_orientation, joint_position}
to:
  motionlib pkl:    {motion_key: {pose_aa, root_trans_offset, root_rot, dof, fps, contact_mask}}

The output pose_aa is VLA Adam Pro Picker compatible: 32 real MJCF bodies plus
5 zero-rotation virtual bodies matching robot.motion.extend_config.
"""

import argparse
import json
import math
import pickle
import xml.etree.ElementTree as ET
from pathlib import Path

import joblib
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as sRot


VLA_PICKER_BODY_NAMES = (
    "pelvis",
    "hipPitchLeft",
    "hipRollLeft",
    "thighLeft",
    "shinLeft",
    "anklePitchLeft",
    "toeLeft",
    "hipPitchRight",
    "hipRollRight",
    "thighRight",
    "shinRight",
    "anklePitchRight",
    "toeRight",
    "waistRoll_link",
    "waistPitch_link",
    "torso",
    "neckYaw_link",
    "neckPitch_link",
    "shoulderPitchLeft",
    "shoulderRollLeft",
    "shoulderYawLeft",
    "elbowLeft",
    "wristYawLeft",
    "wristPitchLeft",
    "wristRollLeft",
    "shoulderPitchRight",
    "shoulderRollRight",
    "shoulderYawRight",
    "elbowRight",
    "wristYawRight",
    "wristPitchRight",
    "wristRollRight",
)

VLA_PICKER_DOF_NAMES = (
    "hipPitch_Left",
    "hipRoll_Left",
    "hipYaw_Left",
    "kneePitch_Left",
    "anklePitch_Left",
    "ankleRoll_Left",
    "hipPitch_Right",
    "hipRoll_Right",
    "hipYaw_Right",
    "kneePitch_Right",
    "anklePitch_Right",
    "ankleRoll_Right",
    "waistRoll",
    "waistPitch",
    "waistYaw",
    "neckYaw",
    "neckPitch",
    "shoulderPitch_Left",
    "shoulderRoll_Left",
    "shoulderYaw_Left",
    "elbow_Left",
    "wristYaw_Left",
    "wristPitch_Left",
    "wristRoll_Left",
    "shoulderPitch_Right",
    "shoulderRoll_Right",
    "shoulderYaw_Right",
    "elbow_Right",
    "wristYaw_Right",
    "wristPitch_Right",
    "wristRoll_Right",
)

ADAM_PICKER_23DOF_DOF_NAMES = tuple(
    name
    for name in VLA_PICKER_DOF_NAMES
    if name
    not in {
        "neckYaw",
        "neckPitch",
        "wristYaw_Left",
        "wristPitch_Left",
        "wristRoll_Left",
        "wristYaw_Right",
        "wristPitch_Right",
        "wristRoll_Right",
    }
)

VLA_EXTEND_BODY_NAMES = (
    "left_hand",
    "right_hand",
    "head_link",
    "left_toeend",
    "right_toeend",
)

TERMINAL_HAND_ROTATION_MODE_TOKEN = "terminal_hand_rotation"
RIGHT_TERMINAL_ALIGNMENT_JOINT_NAMES = (
    "waistRoll",
    "waistPitch",
    "waistYaw",
    "shoulderPitch_Right",
    "shoulderRoll_Right",
    "shoulderYaw_Right",
    "elbow_Right",
    "wristYaw_Right",
    "wristPitch_Right",
    "wristRoll_Right",
)
RIGHT_TERMINAL_ALIGNMENT_JOINT_LIMIT_OVERRIDES = {
    "waistRoll": (-0.005, 0.005),
    "waistPitch": (-0.45, 0.45),
}
RIGHT_TERMINAL_ALIGNMENT_RAMP_FRAMES = 24
RIGHT_TERMINAL_ALIGNMENT_POSITION_WEIGHT = 12.0
RIGHT_TERMINAL_ALIGNMENT_ROTATION_WEIGHT = 1.6
RIGHT_TERMINAL_ALIGNMENT_REGULARIZATION = 0.04

# Backward-compatible aliases for older debug imports.
RIGHT_WRIST_ALIGNMENT_JOINT_NAMES = ("wristYaw_Right", "wristPitch_Right", "wristRoll_Right")
RIGHT_WRIST_ALIGNMENT_RAMP_FRAMES = RIGHT_TERMINAL_ALIGNMENT_RAMP_FRAMES
RIGHT_WRIST_ALIGNMENT_POSITION_WEIGHT = RIGHT_TERMINAL_ALIGNMENT_POSITION_WEIGHT
RIGHT_WRIST_ALIGNMENT_ROTATION_WEIGHT = RIGHT_TERMINAL_ALIGNMENT_ROTATION_WEIGHT
RIGHT_WRIST_ALIGNMENT_REGULARIZATION = RIGHT_TERMINAL_ALIGNMENT_REGULARIZATION

GROUND_FOOT_BODY_NAMES = (
    "anklePitchLeft",
    "toeLeft",
    "anklePitchRight",
    "toeRight",
)


def quat_wxyz_to_matrix(quat_wxyz: list[float] | tuple[float, ...] | np.ndarray) -> np.ndarray:
    quat = np.asarray(quat_wxyz, dtype=np.float64).reshape(-1)
    if quat.shape[0] < 4 or not np.isfinite(quat[:4]).all():
        raise ValueError(f"Invalid quaternion_wxyz: {quat_wxyz!r}")
    quat = quat[:4]
    norm = float(np.linalg.norm(quat))
    if norm < 1e-12:
        raise ValueError(f"Degenerate quaternion_wxyz: {quat_wxyz!r}")
    quat = quat / norm
    return sRot.from_quat([quat[1], quat[2], quat[3], quat[0]]).as_matrix()


def rotation_error_vector(target_rot: np.ndarray, actual_rot: np.ndarray) -> np.ndarray:
    return (sRot.from_matrix(target_rot) * sRot.from_matrix(actual_rot).inv()).as_rotvec()


def smoothstep(alpha: float) -> float:
    alpha = float(np.clip(alpha, 0.0, 1.0))
    return alpha * alpha * (3.0 - 2.0 * alpha)


def load_mujoco_model_with_site(mjcf_path: Path, site_name: str):
    import mujoco

    candidates = [mjcf_path.resolve()]
    asset_runtime = (
        Path(__file__).resolve().parents[1]
        / "humanoidverse/asset_zoo/robots/adam_pro_picker/adam_pro_omnipicker.xml"
    ).resolve()
    if asset_runtime not in candidates:
        candidates.append(asset_runtime)
    sibling_runtime = mjcf_path.with_name("adam_pro_omnipicker.xml").resolve()
    if sibling_runtime not in candidates:
        candidates.append(sibling_runtime)

    last_model = None
    for candidate in candidates:
        if not candidate.is_file():
            continue
        model = mujoco.MjModel.from_xml_path(str(candidate))
        site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site_name)
        if site_id >= 0:
            return model, candidate, int(site_id)
        last_model = model
    if last_model is not None:
        return last_model, candidates[0], -1
    raise FileNotFoundError(f"No MuJoCo XML candidate found for {mjcf_path}")


def resolve_motion_mjcf_path(path: str | Path) -> Path:
    """Resolve legacy robot-relative MJCF paths used by older retarget scripts."""

    candidate = Path(path)
    if candidate.is_absolute():
        return candidate.resolve()
    repo_root = Path(__file__).resolve().parents[1]
    candidates = (
        repo_root / candidate,
        repo_root / "humanoidverse" / "data" / "robots" / candidate,
    )
    for resolved in candidates:
        if resolved.is_file():
            return resolved.resolve()
    return (repo_root / candidate).resolve()


def grounding_mjcf_candidates(mjcf_path: Path, grounding_mjcf_path: Path | None = None) -> list[Path]:
    repo_root = Path(__file__).resolve().parents[1]
    if grounding_mjcf_path is not None:
        return [grounding_mjcf_path.resolve()]

    resolved = mjcf_path.resolve()
    names: list[str] = []
    if resolved.name.endswith("_motion.xml"):
        stem = resolved.name[: -len("_motion.xml")]
        names.extend([f"{stem}_gripper.xml", f"{stem}.xml"])
        if stem.endswith("_23dof"):
            base_stem = stem[: -len("_23dof")]
            names.extend([f"{base_stem}_gripper.xml", f"{base_stem}.xml"])
    names.append(resolved.name)

    parent_dirs = [
        resolved.parent,
        repo_root / "humanoidverse" / "data" / "robots" / "adam_pro_picker",
        repo_root / "adam_pro_picker",
        repo_root / "humanoidverse" / "asset_zoo" / "robots" / "adam_pro_picker",
    ]
    candidates: list[Path] = []
    for name in names:
        for parent_dir in parent_dirs:
            candidate = (parent_dir / name).resolve()
            if candidate not in candidates:
                candidates.append(candidate)
    return candidates


def load_contact_mask(contact_source: Path, target_len: int) -> np.ndarray:
    """Load foot contacts from Kimodo NPZ or a compatible raw PKL and collapse to [left, right]."""
    suffix = contact_source.suffix.lower()
    if suffix == ".npz":
        with np.load(contact_source, allow_pickle=False) as data:
            if "foot_contacts" not in data.files:
                raise ValueError(f"'foot_contacts' not found in {contact_source}")
            fc = np.asarray(data["foot_contacts"])
    else:
        raw = joblib.load(contact_source)
        if "foot_contacts" not in raw:
            raise ValueError(f"'foot_contacts' not found in {contact_source}")
        fc = np.asarray(raw["foot_contacts"])

    if fc.ndim == 3:
        fc = fc[0]
    if fc.ndim != 2:
        raise ValueError(f"Expected 2D or 3D foot_contacts, got shape {fc.shape}")

    fc_bool = fc.astype(bool)
    if fc_bool.shape[1] == 4:
        left = np.logical_or(fc_bool[:, 0], fc_bool[:, 1])
        right = np.logical_or(fc_bool[:, 2], fc_bool[:, 3])
    elif fc_bool.shape[1] == 6:
        left = np.logical_or.reduce(fc_bool[:, 0:3], axis=1)
        right = np.logical_or.reduce(fc_bool[:, 3:6], axis=1)
    else:
        raise ValueError(
            f"Unsupported foot_contacts width {fc_bool.shape[1]} in {contact_source}; expected 4 or 6"
        )

    contact_full = np.stack([left, right], axis=1).astype(np.float64)
    if contact_full.shape[0] >= target_len:
        return contact_full[-target_len:]
    pad = np.ones((target_len - contact_full.shape[0], 2), dtype=np.float64)
    return np.concatenate([contact_full, pad], axis=0)


def load_joint_id_mapping(joint_id_txt: Path) -> list[str]:
    """Parse joint_id.txt -> ordered joint names matching retarget joint_position columns."""
    names_by_id = {}
    with open(joint_id_txt, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            jid_str, jname = line.split(maxsplit=1)
            names_by_id[int(jid_str)] = jname
    if not names_by_id:
        raise ValueError(f"Empty joint_id.txt: {joint_id_txt}")
    return [names_by_id[i] for i in range(max(names_by_id.keys()) + 1)]


def load_constraints_initial_root_xy_offset(constraints_path: Path | None) -> np.ndarray | None:
    """Read the local-to-scene XY offset from Manual Route constraints.

    Kimodo direct outputs store root translation in the editor-local ground plane.
    For those constraints, `editor_origin_scene_position` is the offset that moves
    local qpos/root coordinates into scene space. `initial_root_scene_position`
    already includes the first local root and would double-shift the motion.
    """
    if constraints_path is None:
        return None
    constraints_path = constraints_path.resolve()
    if not constraints_path.is_file():
        return None
    try:
        constraints = json.loads(constraints_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(constraints, list):
        return None
    for item in constraints:
        if not isinstance(item, dict):
            continue
        source = item.get("source")
        if not isinstance(source, dict) or not bool(source.get("manual_route")):
            continue
        if str(source.get("coordinate_mode", "")).strip() == "kimodo_local_ground_plane":
            offset_keys = ("editor_origin_scene_position", "initial_root_scene_position")
        else:
            offset_keys = ("initial_root_scene_position", "editor_origin_scene_position")
        for key in offset_keys:
            value = source.get(key)
            if value is None:
                continue
            try:
                offset = np.asarray(value, dtype=np.float32).reshape(-1)
            except Exception:
                continue
            if offset.shape[0] >= 2 and np.isfinite(offset[:2]).all():
                return offset[:2].astype(np.float32)
        root_path = source.get("root_path_scene_xy")
        if isinstance(root_path, list) and root_path:
            try:
                offset = np.asarray(root_path[0], dtype=np.float32).reshape(-1)
            except Exception:
                continue
            if offset.shape[0] >= 2 and np.isfinite(offset[:2]).all():
                return offset[:2].astype(np.float32)
    return None


def load_scene_root_xy_offset(
    scene_metadata: Path | None,
    constraints_path: Path | None = None,
) -> np.ndarray:
    """Read the scene-space robot root xy offset used to place local motions."""
    constraints_offset = load_constraints_initial_root_xy_offset(constraints_path)
    if constraints_offset is not None:
        return constraints_offset
    if scene_metadata is None:
        return np.zeros(2, dtype=np.float32)
    metadata = json.loads(scene_metadata.read_text())
    root_pos = metadata["robot_state"]["root"]["position"]
    return np.asarray(root_pos[:2], dtype=np.float32)


def load_terminal_wrist_alignment_targets(constraints_path: Path | None) -> list[dict]:
    if constraints_path is None:
        return []
    constraints_path = constraints_path.resolve()
    if not constraints_path.is_file():
        return []
    try:
        constraints = json.loads(constraints_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    if not isinstance(constraints, list):
        return []

    targets: list[dict] = []
    seen: set[tuple[str, tuple[int, ...]]] = set()
    for item in constraints:
        if not isinstance(item, dict):
            continue
        item_type = str(item.get("type", "")).strip().lower()
        if item_type not in {"left-hand", "right-hand", "fullbody"}:
            continue
        source = item.get("source")
        if not isinstance(source, dict) or not bool(source.get("manual_route")):
            continue
        terminal_ik = source.get("manual_route_terminal_ik")
        if not isinstance(terminal_ik, dict):
            continue
        mode = str(source.get("manual_route_constraint_mode", ""))
        constraint_type = str(terminal_ik.get("constraint_type", ""))
        if (
            TERMINAL_HAND_ROTATION_MODE_TOKEN not in mode
            and "terminal_ik" not in mode
            and "terminal_ik" not in constraint_type
        ):
            continue
        hand_side = str(terminal_ik.get("hand_side", "")).strip().lower()
        if hand_side not in {"left", "right"}:
            if item_type == "right-hand":
                hand_side = "right"
            elif item_type == "left-hand":
                hand_side = "left"
            else:
                continue
        if item_type == "fullbody":
            frames_raw = (
                source.get("manual_route_terminal_fullbody_constraint_frames")
                or source.get("manual_route_terminal_rotation_constraint_frames")
                or terminal_ik.get("frame_indices")
                or item.get("frame_indices")
                or []
            )
        else:
            frames_raw = (
                source.get("manual_route_terminal_rotation_constraint_frames")
                or terminal_ik.get("frame_indices")
                or item.get("frame_indices")
                or []
            )
        frames: list[int] = []
        for frame in frames_raw:
            try:
                frames.append(int(frame))
            except (TypeError, ValueError):
                continue
        frames = sorted(set(frames))
        target_pos = terminal_ik.get("grasp_center_position_scene")
        target_quat = terminal_ik.get("grasp_center_quaternion_scene_wxyz")
        if not frames or target_pos is None or target_quat is None:
            continue
        try:
            target_pos_np = np.asarray(target_pos, dtype=np.float64).reshape(3)
            target_rot_np = quat_wxyz_to_matrix(target_quat)
        except (TypeError, ValueError):
            continue
        key = (hand_side, tuple(frames))
        if key in seen:
            continue
        seen.add(key)
        targets.append(
            {
                "hand_side": hand_side,
                "frames": frames,
                "target_position": target_pos_np,
                "target_rotation": target_rot_np,
                "constraints_path": str(constraints_path),
            }
        )
    return targets


def apply_terminal_wrist_alignment(
    *,
    joint_position: np.ndarray,
    base_position: np.ndarray,
    base_orientation_rpy: np.ndarray,
    joint_names_in_input: list[str],
    terminal_constraints: Path | None,
    mjcf_path: Path,
    verbose: bool = True,
) -> list[dict]:
    """Patch terminal right arm/waist joints so the gripper center reaches grasp.

    Kimodo constrains the SOMA ``RightHand`` frame exactly, but the BVH retarget step can
    leave the Adam tool a few centimeters/degrees away from the calibrated gripper-center
    frame.  This post-retarget pass solves only the final waist + right-arm deltas at a
    fixed root and ramps them in over the terminal reach segment.
    """

    targets = load_terminal_wrist_alignment_targets(terminal_constraints)
    if not targets:
        return []
    summaries: list[dict] = []
    name_to_col = {name: idx for idx, name in enumerate(joint_names_in_input)}

    for target in targets:
        if target["hand_side"] != "right":
            continue
        missing = [name for name in RIGHT_TERMINAL_ALIGNMENT_JOINT_NAMES if name not in name_to_col]
        if missing:
            if verbose:
                print(f"[motionlib] terminal grasp IK skipped; missing joints {missing}")
            continue
        alignment_cols = np.asarray(
            [name_to_col[name] for name in RIGHT_TERMINAL_ALIGNMENT_JOINT_NAMES],
            dtype=np.int64,
        )
        source_frames = sorted(set(int(frame) for frame in target["frames"] if int(frame) >= 0))
        if not source_frames:
            continue
        target_len = int(joint_position.shape[0])
        max_source_frame = max(source_frames)
        if max_source_frame >= target_len and max_source_frame > 0 and target_len > 1:
            frame_scale = float(target_len - 1) / float(max_source_frame)
            frames = [int(np.clip(round(frame * frame_scale), 0, target_len - 1)) for frame in source_frames]
        else:
            frame_scale = 1.0
            frames = [int(frame) for frame in source_frames]
        frames = sorted(set(frame for frame in frames if 0 <= int(frame) < target_len))
        if not frames:
            continue

        import mujoco

        model, alignment_mjcf_path, center_site_id = load_mujoco_model_with_site(
            mjcf_path,
            "right_gripper_center",
        )
        data = mujoco.MjData(model)
        if center_site_id < 0:
            if verbose:
                print("[motionlib] terminal wrist alignment skipped; site 'right_gripper_center' not found")
            continue
        qpos_addr: dict[str, int] = {}
        for name in joint_names_in_input:
            joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
            if joint_id >= 0:
                qpos_addr[name] = int(model.jnt_qposadr[joint_id])
        missing_model_joints = [name for name in RIGHT_TERMINAL_ALIGNMENT_JOINT_NAMES if name not in qpos_addr]
        if missing_model_joints:
            if verbose:
                print(f"[motionlib] terminal grasp IK skipped; MJCF missing joints {missing_model_joints}")
            continue
        target_rot = np.asarray(target["target_rotation"], dtype=np.float64).reshape(3, 3)
        target_pos = np.asarray(target["target_position"], dtype=np.float64).reshape(3)
        lower = []
        upper = []
        for name in RIGHT_TERMINAL_ALIGNMENT_JOINT_NAMES:
            joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
            if joint_id >= 0 and bool(model.jnt_limited[joint_id]):
                joint_lower = float(model.jnt_range[joint_id, 0])
                joint_upper = float(model.jnt_range[joint_id, 1])
            else:
                joint_lower = -np.inf
                joint_upper = np.inf
            if name in RIGHT_TERMINAL_ALIGNMENT_JOINT_LIMIT_OVERRIDES:
                override_lower, override_upper = RIGHT_TERMINAL_ALIGNMENT_JOINT_LIMIT_OVERRIDES[name]
                joint_lower = max(joint_lower, float(override_lower))
                joint_upper = min(joint_upper, float(override_upper))
            lower.append(joint_lower)
            upper.append(joint_upper)
        lower = np.asarray(lower, dtype=np.float64)
        upper = np.asarray(upper, dtype=np.float64)
        original_alignment = joint_position[:, alignment_cols].astype(np.float64, copy=True)
        solved_delta_by_frame: dict[int, np.ndarray] = {}
        frame_summaries: list[dict] = []

        def pose_for_frame(frame_idx: int, alignment_values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            data.qpos[:] = model.qpos0
            data.qvel[:] = 0.0
            data.qpos[:3] = base_position[frame_idx]
            root_quat_xyzw = sRot.from_euler("xyz", base_orientation_rpy[frame_idx]).as_quat()
            data.qpos[3:7] = [
                float(root_quat_xyzw[3]),
                float(root_quat_xyzw[0]),
                float(root_quat_xyzw[1]),
                float(root_quat_xyzw[2]),
            ]
            for col, name in enumerate(joint_names_in_input):
                addr = qpos_addr.get(name)
                if addr is not None:
                    data.qpos[addr] = float(joint_position[frame_idx, col])
            for value, name in zip(alignment_values, RIGHT_TERMINAL_ALIGNMENT_JOINT_NAMES):
                data.qpos[qpos_addr[name]] = float(value)
            mujoco.mj_forward(model, data)
            center_pos = np.asarray(data.site_xpos[center_site_id], dtype=np.float64).copy()
            center_rot = np.asarray(data.site_xmat[center_site_id], dtype=np.float64).reshape(3, 3).copy()
            return center_pos, center_rot

        final_frame = int(frames[-1])
        for frame_idx in frames:
            original = original_alignment[frame_idx].copy()
            before_pos, before_rot = pose_for_frame(frame_idx, original)
            position_anchor = target_pos if frame_idx == final_frame else before_pos.copy()

            def residual(x: np.ndarray) -> np.ndarray:
                pos, rot = pose_for_frame(frame_idx, x)
                return np.concatenate(
                    [
                        RIGHT_WRIST_ALIGNMENT_ROTATION_WEIGHT * rotation_error_vector(target_rot, rot),
                        RIGHT_WRIST_ALIGNMENT_POSITION_WEIGHT * (pos - position_anchor),
                        RIGHT_WRIST_ALIGNMENT_REGULARIZATION * (x - original),
                    ]
                )

            result = least_squares(
                residual,
                np.clip(original, lower + 1e-6, upper - 1e-6),
                bounds=(lower, upper),
                max_nfev=100,
                xtol=1e-10,
                ftol=1e-10,
                gtol=1e-10,
            )
            solved = np.clip(result.x, lower, upper)
            after_pos, after_rot = pose_for_frame(frame_idx, solved)
            solved_delta_by_frame[frame_idx] = solved - original
            frame_summaries.append(
                {
                    "frame": int(frame_idx),
                    "rotation_error_before_deg": float(np.linalg.norm(rotation_error_vector(target_rot, before_rot)) * 180.0 / np.pi),
                    "rotation_error_after_deg": float(np.linalg.norm(rotation_error_vector(target_rot, after_rot)) * 180.0 / np.pi),
                    "position_error_before_m": float(np.linalg.norm(before_pos - target_pos)) if frame_idx == final_frame else None,
                    "position_error_after_m": float(np.linalg.norm(after_pos - target_pos)) if frame_idx == final_frame else None,
                    "alignment_joint_names": list(RIGHT_TERMINAL_ALIGNMENT_JOINT_NAMES),
                    "alignment_delta_rad": [float(v) for v in solved_delta_by_frame[frame_idx]],
                    "wrist_delta_rad": [
                        float(solved_delta_by_frame[frame_idx][RIGHT_TERMINAL_ALIGNMENT_JOINT_NAMES.index(name)])
                        for name in RIGHT_WRIST_ALIGNMENT_JOINT_NAMES
                    ],
                    "success": bool(result.success),
                }
            )

        if not solved_delta_by_frame:
            continue

        anchor_frames = sorted(solved_delta_by_frame)
        ramp_start = max(0, int(anchor_frames[0]) - RIGHT_TERMINAL_ALIGNMENT_RAMP_FRAMES)
        for frame_idx in range(ramp_start, int(joint_position.shape[0])):
            if frame_idx <= anchor_frames[0]:
                denom = max(1, anchor_frames[0] - ramp_start)
                alpha = smoothstep((frame_idx - ramp_start) / float(denom))
                delta = alpha * solved_delta_by_frame[anchor_frames[0]]
            elif frame_idx >= anchor_frames[-1]:
                delta = solved_delta_by_frame[anchor_frames[-1]]
            else:
                next_anchor = next(anchor for anchor in anchor_frames if anchor >= frame_idx)
                prev_anchor = max(anchor for anchor in anchor_frames if anchor <= frame_idx)
                if next_anchor == prev_anchor:
                    delta = solved_delta_by_frame[prev_anchor]
                else:
                    alpha = smoothstep((frame_idx - prev_anchor) / float(next_anchor - prev_anchor))
                    delta = (
                        (1.0 - alpha) * solved_delta_by_frame[prev_anchor]
                        + alpha * solved_delta_by_frame[next_anchor]
                    )
            joint_position[frame_idx, alignment_cols] = np.clip(
                original_alignment[frame_idx] + delta,
                lower,
                upper,
            )

        final_pos, final_rot = pose_for_frame(final_frame, joint_position[final_frame, alignment_cols])
        summary = {
            "hand_side": "right",
            "alignment_joint_names": list(RIGHT_TERMINAL_ALIGNMENT_JOINT_NAMES),
            "source_frames": [int(frame) for frame in source_frames],
            "frames": [int(frame) for frame in frames],
            "frame_scale": float(frame_scale),
            "ramp_start_frame": int(ramp_start),
            "final_rotation_error_deg": float(np.linalg.norm(rotation_error_vector(target_rot, final_rot)) * 180.0 / np.pi),
            "final_position_error_m": float(np.linalg.norm(final_pos - target_pos)),
            "frame_summaries": frame_summaries,
        }
        summaries.append(summary)
        if verbose:
            print(
                "[motionlib] terminal right grasp IK alignment "
                f"frames={frames}, ramp_start={ramp_start}, xml={alignment_mjcf_path.name}, "
                f"final_rot_error={summary['final_rotation_error_deg']:.3f}deg, "
                f"final_pos_error={summary['final_position_error_m']:.4f}m"
            )

    return summaries


def parse_motion_mjcf(mjcf_path: Path):
    """Read body order, body->joint mapping, joint axes, and motor order from MJCF."""
    tree = ET.parse(mjcf_path)
    root = tree.getroot()
    worldbody = root.find("worldbody")
    if worldbody is None:
        raise ValueError(f"worldbody not found in {mjcf_path}")
    body_root = worldbody.find("body")
    if body_root is None:
        raise ValueError(f"root body not found in {mjcf_path}")

    body_names: list[str] = []
    body_to_joint: dict[str, str] = {}
    joint_axes: dict[str, np.ndarray] = {}

    def visit_body(xml_body):
        body_name = xml_body.attrib["name"]
        body_names.append(body_name)

        joints = xml_body.findall("joint")
        if joints:
            # Skip freejoint roots if present; keep the last non-free joint.
            for joint in joints:
                jtype = joint.attrib.get("type", "")
                if jtype == "free":
                    continue
                joint_name = joint.attrib["name"]
                body_to_joint[body_name] = joint_name
                axis = np.fromstring(joint.attrib.get("axis", "0 0 0"), dtype=np.float32, sep=" ")
                joint_axes[joint_name] = axis

        for child in xml_body.findall("body"):
            visit_body(child)

    visit_body(body_root)

    actuator = root.find("actuator")
    if actuator is None:
        raise ValueError(f"actuator block not found in {mjcf_path}")
    motor_names = [motor.attrib["name"] for motor in actuator]
    return body_names, body_to_joint, joint_axes, motor_names


def validate_vla_picker_layout(body_names: list[str], motor_names: list[str]) -> None:
    """Fail fast when the converter is pointed at a non-VLA picker MJCF."""
    if tuple(body_names) != VLA_PICKER_BODY_NAMES:
        raise ValueError(
            "MJCF body order does not match vla adam_pro_picker. "
            f"Expected {len(VLA_PICKER_BODY_NAMES)} bodies, got {len(body_names)}."
        )
    valid_motor_orders = {
        VLA_PICKER_DOF_NAMES,
        ADAM_PICKER_23DOF_DOF_NAMES,
    }
    if tuple(motor_names) not in valid_motor_orders:
        raise ValueError(
            "MJCF motor order does not match vla adam_pro_picker. "
            f"Expected {len(VLA_PICKER_DOF_NAMES)} or {len(ADAM_PICKER_23DOF_DOF_NAMES)} motors, "
            f"got {len(motor_names)}."
        )


def reorder_dofs(joint_position: np.ndarray, joint_names_in_input: list[str], motor_names: list[str]) -> np.ndarray:
    """Reorder retarget joint_position columns into the MJCF actuator order."""
    name_to_col = {name: idx for idx, name in enumerate(joint_names_in_input)}
    missing = [name for name in motor_names if name not in name_to_col]
    if missing:
        raise ValueError(f"Missing joints from joint_id mapping: {missing}")
    return np.stack([joint_position[:, name_to_col[name]] for name in motor_names], axis=1).astype(np.float32)


def _collect_body_descendants(model, root_body_ids: set[int]) -> set[int]:
    body_ids: set[int] = set()
    for body_id in range(1, int(model.nbody)):
        current = body_id
        while current > 0:
            if current in root_body_ids:
                body_ids.add(body_id)
                break
            current = int(model.body_parentid[current])
    return body_ids


def find_foot_geom_ids(
    model,
    foot_body_names: tuple[str, ...] = GROUND_FOOT_BODY_NAMES,
    *,
    collidable_only: bool = True,
) -> np.ndarray:
    import mujoco

    root_body_ids = {
        int(body_id)
        for body_name in foot_body_names
        if (body_id := mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)) >= 0
    }
    foot_body_ids = _collect_body_descendants(model, root_body_ids)
    geom_ids = [
        int(geom_id)
        for geom_id in range(int(model.ngeom))
        if int(model.geom_bodyid[geom_id]) in foot_body_ids
    ]
    if collidable_only:
        geom_ids = [
            geom_id
            for geom_id in geom_ids
            if int(model.geom_contype[geom_id]) != 0 or int(model.geom_conaffinity[geom_id]) != 0
        ]
    if not geom_ids:
        raise ValueError(
            "Could not find foot geoms for grounding. "
            f"Requested foot bodies: {list(foot_body_names)}"
        )
    return np.asarray(geom_ids, dtype=np.int32)


def get_control_qpos_addresses(model, motor_names: list[str]) -> np.ndarray:
    import mujoco

    qpos_addrs: list[int] = []
    missing: list[str] = []
    for joint_name in motor_names:
        joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
        if joint_id < 0:
            missing.append(joint_name)
            continue
        qpos_addrs.append(int(model.jnt_qposadr[joint_id]))
    if missing:
        raise ValueError(f"MJCF missing joints required for grounding: {missing}")
    return np.asarray(qpos_addrs, dtype=np.int32)


def _geom_mesh_vertices(model, geom_id: int) -> np.ndarray | None:
    mesh_id = int(model.geom_dataid[int(geom_id)])
    if mesh_id < 0:
        return None
    vert_adr = int(model.mesh_vertadr[mesh_id])
    vert_num = int(model.mesh_vertnum[mesh_id])
    if vert_num <= 0:
        return None
    return np.asarray(model.mesh_vert[vert_adr : vert_adr + vert_num], dtype=np.float64)


def _geom_aabb_bottom_z(model, data, geom_id: int) -> float:
    geom_id = int(geom_id)
    row_z = np.asarray(data.geom_xmat[geom_id], dtype=np.float64).reshape(3, 3)[2, :]
    center = np.asarray(model.geom_aabb[geom_id, :3], dtype=np.float64)
    extent = np.asarray(model.geom_aabb[geom_id, 3:6], dtype=np.float64)
    return float(data.geom_xpos[geom_id, 2] + np.dot(row_z, center) - np.dot(np.abs(row_z), extent))


def geom_world_bottom_z(
    model,
    data,
    geom_id: int,
    mesh_vertices_by_geom: dict[int, np.ndarray] | None = None,
) -> float:
    """Return the actual world-space bottom z for common MuJoCo geom types.

    ``geom_rbound`` is a bounding sphere radius; using it for feet can lift the
    actual sole by more than 10cm. This function projects the real primitive or
    mesh geometry onto world z.
    """

    import mujoco

    geom_id = int(geom_id)
    geom_type = int(model.geom_type[geom_id])
    pos_z = float(data.geom_xpos[geom_id, 2])
    mat = np.asarray(data.geom_xmat[geom_id], dtype=np.float64).reshape(3, 3)
    row_z = mat[2, :]
    size = np.asarray(model.geom_size[geom_id], dtype=np.float64)

    if geom_type == int(mujoco.mjtGeom.mjGEOM_SPHERE):
        return float(pos_z - size[0])
    if geom_type == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
        axis_z = abs(float(row_z[2]))
        return float(pos_z - (axis_z * size[1] + size[0]))
    if geom_type == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
        axis_z = abs(float(row_z[2]))
        radial_z = float(size[0]) * math.sqrt(max(0.0, 1.0 - axis_z * axis_z))
        return float(pos_z - (axis_z * size[1] + radial_z))
    if geom_type == int(mujoco.mjtGeom.mjGEOM_BOX):
        return float(pos_z - np.dot(np.abs(row_z), size[:3]))
    if geom_type == int(mujoco.mjtGeom.mjGEOM_ELLIPSOID):
        return float(pos_z - np.linalg.norm(row_z * size[:3]))
    if geom_type == int(mujoco.mjtGeom.mjGEOM_MESH):
        vertices = None if mesh_vertices_by_geom is None else mesh_vertices_by_geom.get(geom_id)
        if vertices is None:
            vertices = _geom_mesh_vertices(model, geom_id)
        if vertices is not None:
            return float(pos_z + np.min(vertices @ row_z))
    return _geom_aabb_bottom_z(model, data, geom_id)


def load_grounding_mujoco_model(mjcf_path: Path, motor_names: list[str], grounding_mjcf_path: Path | None = None):
    import mujoco

    errors: list[str] = []
    for candidate in grounding_mjcf_candidates(mjcf_path, grounding_mjcf_path):
        if not candidate.is_file():
            errors.append(f"{candidate}: missing")
            continue
        try:
            model = mujoco.MjModel.from_xml_path(str(candidate))
            foot_geom_ids = find_foot_geom_ids(model)
            qpos_addrs = get_control_qpos_addresses(model, motor_names)
        except Exception as exc:
            errors.append(f"{candidate}: {exc}")
            continue
        return model, candidate, foot_geom_ids, qpos_addrs
    details = "; ".join(errors) if errors else "no candidates"
    raise FileNotFoundError(f"No valid MuJoCo XML found for foot grounding from {mjcf_path}: {details}")


def ground_motion_feet_to_floor(
    *,
    base_position: np.ndarray,
    base_orientation_rpy: np.ndarray,
    dof_in_motor_order: np.ndarray,
    motor_names: list[str],
    mjcf_path: Path,
    grounding_mjcf_path: Path | None = None,
    clearance_m: float = 0.002,
    lift_only: bool = False,
) -> dict:
    """Shift root z so retargeted Adam foot geometry does not penetrate the floor.

    Retarget IK solves link targets but does not enforce MuJoCo collision geometry
    contact. The generated Adam motions can therefore look as if knees are not
    shortening the pelvis-to-ankle distance because the feet are below z=0. This
    pass preserves all joint angles and only changes root height per frame.
    """

    if base_position.shape[0] == 0:
        return {}
    if base_position.shape[0] != base_orientation_rpy.shape[0] or base_position.shape[0] != dof_in_motor_order.shape[0]:
        raise ValueError(
            "Grounding inputs must have matching frame counts: "
            f"base_position={base_position.shape}, base_orientation={base_orientation_rpy.shape}, "
            f"dof={dof_in_motor_order.shape}"
        )

    import mujoco

    model, resolved_grounding_mjcf_path, foot_geom_ids, qpos_addrs = load_grounding_mujoco_model(
        mjcf_path,
        motor_names,
        grounding_mjcf_path,
    )
    data = mujoco.MjData(model)
    mesh_vertices_by_geom = {
        int(geom_id): vertices
        for geom_id in foot_geom_ids
        if (vertices := _geom_mesh_vertices(model, int(geom_id))) is not None
    }
    T = int(base_position.shape[0])
    foot_bottom_before = np.zeros(T, dtype=np.float64)
    shifts = np.zeros(T, dtype=np.float64)
    root_z_before = base_position[:, 2].astype(np.float64, copy=True)

    for frame_idx in range(T):
        data.qpos[:] = model.qpos0
        data.qvel[:] = 0.0
        data.qpos[:3] = base_position[frame_idx]
        root_quat_xyzw = sRot.from_euler("xyz", base_orientation_rpy[frame_idx]).as_quat()
        data.qpos[3:7] = [
            float(root_quat_xyzw[3]),
            float(root_quat_xyzw[0]),
            float(root_quat_xyzw[1]),
            float(root_quat_xyzw[2]),
        ]
        data.qpos[qpos_addrs] = dof_in_motor_order[frame_idx]
        mujoco.mj_forward(model, data)
        foot_bottom = min(
            geom_world_bottom_z(model, data, int(geom_id), mesh_vertices_by_geom)
            for geom_id in foot_geom_ids
        )
        foot_bottom_before[frame_idx] = foot_bottom
        shift = float(clearance_m) - foot_bottom
        if lift_only:
            shift = max(0.0, shift)
        shifts[frame_idx] = shift

    foot_bottom_after = foot_bottom_before + shifts
    base_position[:, 2] = (base_position[:, 2].astype(np.float64) + shifts).astype(base_position.dtype)
    return {
        "enabled": True,
        "frames": T,
        "mjcf_path": str(resolved_grounding_mjcf_path),
        "bottom_method": "exact_geom",
        "foot_geom_count": int(foot_geom_ids.shape[0]),
        "clearance_m": float(clearance_m),
        "lift_only": bool(lift_only),
        "foot_bottom_min_before_m": float(np.min(foot_bottom_before)),
        "foot_bottom_max_before_m": float(np.max(foot_bottom_before)),
        "foot_bottom_min_after_m": float(np.min(foot_bottom_after)),
        "foot_bottom_max_after_m": float(np.max(foot_bottom_after)),
        "shift_min_m": float(np.min(shifts)),
        "shift_max_m": float(np.max(shifts)),
        "root_z_min_before_m": float(np.min(root_z_before)),
        "root_z_max_before_m": float(np.max(root_z_before)),
        "root_z_min_after_m": float(np.min(base_position[:, 2])),
        "root_z_max_after_m": float(np.max(base_position[:, 2])),
    }


def summarize_leg_motion(dof_in_motor_order: np.ndarray, motor_names: list[str]) -> dict:
    summary: dict[str, dict[str, float]] = {}
    name_to_col = {name: idx for idx, name in enumerate(motor_names)}
    for joint_name in (
        "hipPitch_Left",
        "kneePitch_Left",
        "anklePitch_Left",
        "hipPitch_Right",
        "kneePitch_Right",
        "anklePitch_Right",
    ):
        col = name_to_col.get(joint_name)
        if col is None:
            continue
        values = dof_in_motor_order[:, col].astype(np.float64)
        summary[joint_name] = {
            "min_rad": float(np.min(values)),
            "max_rad": float(np.max(values)),
            "range_rad": float(np.max(values) - np.min(values)),
        }
    return summary


def build_pose_aa(
    base_rpy_xyz: np.ndarray,
    dof_in_motor_order: np.ndarray,
    body_names: list[str],
    body_to_joint: dict[str, str],
    joint_axes: dict[str, np.ndarray],
    motor_names: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Build (T, num_bodies, 3) local axis-angle and root quaternion XYZW."""
    T = base_rpy_xyz.shape[0]
    num_bodies = len(body_names)
    pose_aa = np.zeros((T, num_bodies, 3), dtype=np.float32)

    root_rot = sRot.from_euler("xyz", base_rpy_xyz).as_quat().astype(np.float32)  # xyzw
    pose_aa[:, 0, :] = sRot.from_quat(root_rot).as_rotvec().astype(np.float32)

    motor_index = {name: idx for idx, name in enumerate(motor_names)}
    for body_idx, body_name in enumerate(body_names[1:], start=1):
        joint_name = body_to_joint.get(body_name)
        if not joint_name:
            continue
        if joint_name not in motor_index:
            continue
        axis = joint_axes[joint_name]
        pose_aa[:, body_idx, :] = dof_in_motor_order[:, motor_index[joint_name], None] * axis[None, :]

    return pose_aa, root_rot


def append_vla_extend_pose_aa(pose_aa: np.ndarray) -> np.ndarray:
    """Append zero local rotations for vla robot.motion.extend_config bodies."""
    if pose_aa.ndim != 3 or pose_aa.shape[-1] != 3:
        raise ValueError(f"Expected pose_aa shape (T, J, 3), got {pose_aa.shape}")
    extend_pose = np.zeros((pose_aa.shape[0], len(VLA_EXTEND_BODY_NAMES), 3), dtype=pose_aa.dtype)
    return np.concatenate([pose_aa, extend_pose], axis=1)


def convert_retarget_npz_to_motionlib_pkl(
    npz_path: Path,
    *,
    joint_id_txt: Path,
    mjcf_path: Path,
    contact_source: Path | None,
    scene_metadata: Path | None,
    terminal_constraints: Path | None = None,
    ground_feet: bool = True,
    grounding_mjcf_path: Path | None = None,
    foot_ground_clearance_m: float = 0.002,
    ground_feet_lift_only: bool = False,
    motion_key: str,
    output_path: Path,
    verbose: bool = True,
) -> Path:
    npz_path = npz_path.resolve()
    if not npz_path.exists():
        raise FileNotFoundError(f"retarget output not found: {npz_path}")
    joint_id_txt = joint_id_txt.resolve()
    if not joint_id_txt.exists():
        raise FileNotFoundError(f"joint_id.txt not found: {joint_id_txt}")
    mjcf_path = mjcf_path.resolve()
    if not mjcf_path.exists():
        raise FileNotFoundError(f"MJCF not found: {mjcf_path}")
    output_path = output_path.resolve()

    with open(npz_path, "rb") as f:
        data = pickle.load(f)

    fps = int(data["framerate"])
    base_pos = np.asarray(data["base_position"], dtype=np.float32)
    base_rpy = np.asarray(data["base_orientation"], dtype=np.float32)
    joint_position = np.asarray(data["joint_position"], dtype=np.float32)
    T = base_pos.shape[0]
    scene_root_xy_offset = load_scene_root_xy_offset(
        scene_metadata.resolve() if scene_metadata else None,
        terminal_constraints.resolve() if terminal_constraints else None,
    )
    base_pos[:, :2] += scene_root_xy_offset[None, :]

    joint_names_in_input = load_joint_id_mapping(joint_id_txt)
    if len(joint_names_in_input) != joint_position.shape[1]:
        raise ValueError(
            f"joint_id.txt has {len(joint_names_in_input)} joints but joint_position has {joint_position.shape[1]}"
        )

    body_names, body_to_joint, joint_axes, motor_names = parse_motion_mjcf(mjcf_path)
    validate_vla_picker_layout(body_names, motor_names)
    dof = reorder_dofs(joint_position, joint_names_in_input, motor_names)
    grounding_summary = {}
    if ground_feet:
        grounding_summary = ground_motion_feet_to_floor(
            base_position=base_pos,
            base_orientation_rpy=base_rpy,
            dof_in_motor_order=dof,
            motor_names=list(motor_names),
            mjcf_path=mjcf_path,
            grounding_mjcf_path=grounding_mjcf_path,
            clearance_m=foot_ground_clearance_m,
            lift_only=ground_feet_lift_only,
        )
    leg_motion_summary = summarize_leg_motion(dof, list(motor_names))
    apply_terminal_wrist_alignment(
        joint_position=dof,
        base_position=base_pos,
        base_orientation_rpy=base_rpy,
        joint_names_in_input=list(motor_names),
        terminal_constraints=terminal_constraints,
        mjcf_path=mjcf_path,
        verbose=verbose,
    )
    pose_aa, root_rot = build_pose_aa(base_rpy, dof, body_names, body_to_joint, joint_axes, motor_names)
    pose_aa = append_vla_extend_pose_aa(pose_aa)

    if contact_source:
        contact_mask = load_contact_mask(contact_source.resolve(), T)
    else:
        contact_mask = np.ones((T, 2), dtype=np.float64)

    motion = {
        "pose_aa": pose_aa.astype(np.float32),
        "root_trans_offset": base_pos.astype(np.float32),
        "root_rot": root_rot.astype(np.float32),
        "dof": dof.astype(np.float32),
        "fps": fps,
        "contact_mask": contact_mask.astype(np.float64),
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({motion_key: motion}, output_path, compress=3)

    if verbose:
        print(f"Saved motionlib pkl: {output_path}")
        print(f"  motion_key       : {motion_key}")
        print(f"  fps              : {fps}")
        print(f"  frames           : {T}")
        print(f"  pose_aa          : {pose_aa.shape}")
        print(f"  dof              : {dof.shape}")
        print(f"  root_trans_offset: {base_pos.shape}")
        print(f"  scene_root_xy_offset: {scene_root_xy_offset.tolist()}")
        print(f"  root_rot         : {root_rot.shape}")
        if grounding_summary:
            print(
                "  foot_grounding   : "
                f"xml={Path(grounding_summary['mjcf_path']).name}, "
                f"method={grounding_summary.get('bottom_method', 'unknown')}, "
                f"bottom_before=[{grounding_summary['foot_bottom_min_before_m']:.4f}, "
                f"{grounding_summary['foot_bottom_max_before_m']:.4f}]m, "
                f"bottom_after=[{grounding_summary['foot_bottom_min_after_m']:.4f}, "
                f"{grounding_summary['foot_bottom_max_after_m']:.4f}]m, "
                f"shift=[{grounding_summary['shift_min_m']:.4f}, "
                f"{grounding_summary['shift_max_m']:.4f}]m, "
                f"root_z_after=[{grounding_summary['root_z_min_after_m']:.4f}, "
                f"{grounding_summary['root_z_max_after_m']:.4f}]m"
            )
        if leg_motion_summary:
            knee_l = leg_motion_summary.get("kneePitch_Left", {})
            knee_r = leg_motion_summary.get("kneePitch_Right", {})
            print(
                "  leg_motion       : "
                f"knee_range_left={knee_l.get('range_rad', 0.0):.4f}rad, "
                f"knee_range_right={knee_r.get('range_rad', 0.0):.4f}rad"
            )
        print(f"  contact_mask     : {contact_mask.shape}")
        print(f"  body_count       : {pose_aa.shape[1]} ({len(body_names)} real + {len(VLA_EXTEND_BODY_NAMES)} extend)")
        print(f"  extend_bodies    : {list(VLA_EXTEND_BODY_NAMES)}")
        print(f"  motor_count      : {len(motor_names)}")

    return output_path


def main():
    parser = argparse.ArgumentParser(description="Convert retarget npz pickle to motionlib-compatible pkl")
    parser.add_argument("npz", help="Path to retarget output .npz (pickle)")
    parser.add_argument("--joint_id_txt", default=None, help="Path to joint_id.txt (default: alongside npz)")
    parser.add_argument(
        "--mjcf",
        default="adam_pro_picker/adam_pro_omnipicker_motion.xml",
        help="Robot MJCF used by motionlib (default: adam_pro_picker/adam_pro_omnipicker_motion.xml)",
    )
    parser.add_argument("--contact_source", default=None, help="Optional Kimodo .npz or compatible raw .pkl for foot contacts")
    parser.add_argument(
        "--scene-metadata",
        default=None,
        help="Optional scene_metadata.json; robot root xy is added back to local retarget root positions",
    )
    parser.add_argument(
        "--terminal-constraints",
        default=None,
        help="Optional generated constraints JSON used to align terminal gripper-center wrist posture",
    )
    parser.add_argument(
        "--no-ground-feet",
        action="store_true",
        help="Disable final MuJoCo-geometry foot grounding before saving motionlib pkl",
    )
    parser.add_argument(
        "--foot-ground-clearance-m",
        type=float,
        default=0.002,
        help="Target minimum foot-geometry clearance above z=0 after grounding",
    )
    parser.add_argument(
        "--grounding-mjcf",
        default=None,
        help=(
            "Optional MJCF used only for foot-grounding geometry. "
            "Defaults to the Adam gripper/control XML when available."
        ),
    )
    parser.add_argument(
        "--ground-feet-lift-only",
        action="store_true",
        help="Only lift penetrating feet; do not lower frames where all foot geometry is above clearance",
    )
    parser.add_argument("--motion_key", default="constrained_motion", help="Outer dict key in the saved pkl")
    parser.add_argument("-o", "--output", default=None, help="Output pkl path")
    args = parser.parse_args()

    npz_path = Path(args.npz).resolve()
    if not npz_path.exists():
        raise FileNotFoundError(f"retarget output not found: {npz_path}")
    joint_id_txt = Path(args.joint_id_txt).resolve() if args.joint_id_txt else npz_path.parent / "joint_id.txt"
    if not joint_id_txt.exists():
        raise FileNotFoundError(f"joint_id.txt not found: {joint_id_txt}")
    mjcf_path = resolve_motion_mjcf_path(args.mjcf)
    out_path = Path(args.output).resolve() if args.output else npz_path.with_suffix(".pkl")
    convert_retarget_npz_to_motionlib_pkl(
        npz_path,
        joint_id_txt=joint_id_txt,
        mjcf_path=mjcf_path,
        contact_source=Path(args.contact_source).resolve() if args.contact_source else None,
        scene_metadata=Path(args.scene_metadata).resolve() if args.scene_metadata else None,
        terminal_constraints=Path(args.terminal_constraints).resolve() if args.terminal_constraints else None,
        ground_feet=not args.no_ground_feet,
        grounding_mjcf_path=resolve_motion_mjcf_path(args.grounding_mjcf) if args.grounding_mjcf else None,
        foot_ground_clearance_m=args.foot_ground_clearance_m,
        ground_feet_lift_only=args.ground_feet_lift_only,
        motion_key=args.motion_key,
        output_path=out_path,
    )


if __name__ == "__main__":
    main()
