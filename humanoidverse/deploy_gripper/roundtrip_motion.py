"""Motion-file operations shared by round-trip collection tasks."""

from pathlib import Path
from typing import Any

import joblib
import numpy as np
from scipy.spatial.transform import Rotation as sRot, Slerp


def wrap_to_pi_float(angles: float):
    angles %= 2 * np.pi
    angles -= 2 * np.pi * (angles > np.pi)
    return angles


def prepend_static_motion_hold(
    motion_file: str | Path,
    *,
    hold_frames: int,
    motion_key: str = "constrained_motion",
) -> dict[str, Any]:
    """Prepend exact frame-zero copies without changing the authored route."""

    motion_path = Path(motion_file)
    bundle = joblib.load(motion_path)
    if not isinstance(bundle, dict) or motion_key not in bundle:
        raise ValueError(f"invalid motion bundle for start hold: {motion_path}")
    motion = bundle[motion_key]
    frame_count = int(np.asarray(motion["dof"]).shape[0])
    count = max(0, int(hold_frames))
    if count == 0:
        return {
            "motion_file": str(motion_path),
            "prepended_hold_frames": 0,
            "original_frames": frame_count,
            "total_frames": frame_count,
        }
    modified_fields: list[str] = []
    for key in (
        "pose_aa",
        "root_trans_offset",
        "root_rot",
        "dof",
        "contact_mask",
        "extra_dof",
    ):
        if key not in motion:
            continue
        values = np.asarray(motion[key])
        if values.ndim < 1 or int(values.shape[0]) != frame_count:
            raise ValueError(
                f"motion field {key!r} is not frame-aligned: "
                f"shape={values.shape}, frames={frame_count}"
            )
        motion[key] = np.concatenate(
            [np.repeat(values[:1], count, axis=0), values], axis=0
        )
        modified_fields.append(key)
    joblib.dump(bundle, motion_path)
    return {
        "motion_file": str(motion_path),
        "prepended_hold_frames": count,
        "original_frames": frame_count,
        "total_frames": frame_count + count,
        "modified_fields": modified_fields,
        "authored_route_unchanged": True,
    }


def build_terminal_hold_motion_seed(
    source_motion_file: str | Path,
    output_file: str | Path,
    *,
    hold_frames: int,
    motion_key: str = "constrained_motion",
) -> dict[str, Any]:
    """Build a stationary motion from exact copies of a source terminal frame.

    This is used when a manipulation phase starts at the already-achieved
    navigation endpoint and must not schedule another locomotion segment.  It
    only authors a reference file; no simulator or object state is modified.
    """

    source_path = Path(source_motion_file)
    output_path = Path(output_file)
    bundle = joblib.load(source_path)
    if not isinstance(bundle, dict) or motion_key not in bundle:
        raise ValueError(f"invalid motion bundle for terminal hold: {source_path}")
    motion = bundle[motion_key]
    frame_count = int(np.asarray(motion["dof"]).shape[0])
    count = max(1, int(hold_frames))
    repeated_fields: list[str] = []
    for key, value in list(motion.items()):
        values = np.asarray(value)
        if values.ndim < 1 or int(values.shape[0]) != frame_count:
            continue
        motion[key] = np.repeat(values[-1:], count, axis=0)
        repeated_fields.append(str(key))

    root_position = np.asarray(motion["root_trans_offset"], dtype=np.float64)
    root_rotation = np.asarray(motion["root_rot"], dtype=np.float64)
    if root_position.shape != (count, 3) or root_rotation.shape != (count, 4):
        raise ValueError(
            "terminal hold requires frame-aligned root XYZ/XYZW fields: "
            f"root={root_position.shape}, rotation={root_rotation.shape}"
        )
    norms = np.linalg.norm(root_rotation, axis=1)
    if not np.all(np.isfinite(norms)) or np.any(norms < 1.0e-8):
        raise ValueError("terminal hold contains invalid root quaternions")
    motion["root_rot"] = (
        root_rotation / norms[:, None]
    ).astype(np.asarray(motion["root_rot"]).dtype, copy=False)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, output_path, compress=3)
    return {
        "source_motion_file": str(source_path),
        "motion_file": str(output_path),
        "source_terminal_frame": frame_count - 1,
        "frames": count,
        "fps": int(motion.get("fps", 50)),
        "repeated_fields": repeated_fields,
        "root_translation_span_m": float(
            np.linalg.norm(np.ptp(root_position, axis=0))
        ),
        "root_rotation_constant": bool(
            np.allclose(root_rotation, root_rotation[:1], atol=1.0e-8)
        ),
        "physical_state_modified": False,
        "runtime_compensation": False,
    }


def truncate_motion_at_frame(
    motion_file: str | Path,
    *,
    end_frame: int,
    hold_frames: int = 0,
    terminal_blend_frames: int = 0,
    mjcf_path: str | Path | None = None,
    motion_key: str = "constrained_motion",
) -> dict[str, Any]:
    """End an Auto Route at a fixed pose with an optional C2-smooth approach.

    The endpoint and geometric route are preserved.  When requested, the last
    part of the terminal straight is reparameterized between its existing
    start and endpoint so root, whole-body joints, and wrist targets arrive
    with zero velocity before the static hold.  This avoids a hard final-frame
    pose jump being exposed to a future-reference tracking policy.
    """

    motion_path = Path(motion_file)
    bundle = joblib.load(motion_path)
    if not isinstance(bundle, dict) or motion_key not in bundle:
        raise ValueError(f"invalid motion bundle for truncation: {motion_path}")
    motion = bundle[motion_key]
    frame_count = int(np.asarray(motion["dof"]).shape[0])
    terminal = int(end_frame)
    if not 0 <= terminal < frame_count:
        raise ValueError(
            f"invalid truncation endpoint {terminal} for {frame_count} frames"
        )
    retained = terminal + 1
    hold_count = max(0, int(hold_frames))
    blend_count = min(max(0, int(terminal_blend_frames)), retained)
    max_dof_delta_before = 0.0
    max_dof_delta_after = 0.0
    if "dof" in motion:
        dof_before = np.asarray(motion["dof"][:retained], dtype=np.float64)
        if dof_before.shape[0] > 1:
            max_dof_delta_before = float(
                np.linalg.norm(np.diff(dof_before, axis=0), axis=1).max()
            )
    if blend_count >= 3:
        blend_start = retained - blend_count
        alpha = np.linspace(0.0, 1.0, blend_count, dtype=np.float64)
        # Quintic smootherstep is C2 at both ends.
        alpha = alpha**3 * (alpha * (alpha * 6.0 - 15.0) + 10.0)
        for key in ("root_trans_offset", "dof", "extra_dof"):
            if key not in motion:
                continue
            values = np.asarray(motion[key])
            if values.ndim < 2 or int(values.shape[0]) != frame_count:
                continue
            smoothed = np.array(values, copy=True)
            start = np.asarray(values[blend_start], dtype=np.float64)
            end = np.asarray(values[terminal], dtype=np.float64)
            smoothed[blend_start:retained] = (
                (1.0 - alpha[:, None]) * start[None, :]
                + alpha[:, None] * end[None, :]
            ).astype(values.dtype, copy=False)
            motion[key] = smoothed
        if "root_rot" in motion:
            rotations = np.asarray(motion["root_rot"])
            if rotations.shape == (frame_count, 4):
                smoothed_rotations = np.array(rotations, copy=True)
                endpoints = sRot.from_quat(
                    np.stack(
                        [rotations[blend_start], rotations[terminal]], axis=0
                    ).astype(np.float64)
                )
                smoothed_rotations[blend_start:retained] = Slerp(
                    [0.0, 1.0], endpoints
                )(alpha).as_quat().astype(rotations.dtype, copy=False)
                motion["root_rot"] = smoothed_rotations
        if mjcf_path is not None and "pose_aa" in motion:
            from scripts.append_grasp_ik_motion_segment import (
                _build_pose_aa_from_root_and_dof,
            )

            pose_dtype = np.asarray(motion["pose_aa"]).dtype
            motion["pose_aa"] = _build_pose_aa_from_root_and_dof(
                root_rot_xyzw=np.asarray(motion["root_rot"], dtype=np.float64),
                dof=np.asarray(motion["dof"], dtype=np.float32),
                mjcf_path=Path(mjcf_path),
            ).astype(pose_dtype, copy=False)
    modified_fields: list[str] = []
    for key, value in list(motion.items()):
        values = np.asarray(value)
        if values.ndim < 1 or int(values.shape[0]) != frame_count:
            continue
        clipped = values[:retained]
        if hold_count:
            clipped = np.concatenate(
                [clipped, np.repeat(clipped[-1:], hold_count, axis=0)], axis=0
            )
        motion[key] = clipped
        modified_fields.append(str(key))
    if "dof" in motion:
        dof_after = np.asarray(motion["dof"][:retained], dtype=np.float64)
        if dof_after.shape[0] > 1:
            max_dof_delta_after = float(
                np.linalg.norm(np.diff(dof_after, axis=0), axis=1).max()
            )
    joblib.dump(bundle, motion_path, compress=3)
    return {
        "motion_file": str(motion_path),
        "original_frames": frame_count,
        "retained_generated_frames": retained,
        "discarded_generated_frames": frame_count - retained,
        "appended_hold_frames": hold_count,
        "terminal_blend_frames": blend_count,
        "terminal_blend_c2_smootherstep": bool(blend_count >= 3),
        "max_dof_step_before": max_dof_delta_before,
        "max_dof_step_after": max_dof_delta_after,
        "total_frames": retained + hold_count,
        "modified_fields": modified_fields,
        "auto_route_geometry_unchanged": True,
    }


def build_live_state_motion_seed(
    source_motion_file: str | Path,
    output_file: str | Path,
    *,
    root_position: Any,
    root_quaternion_xyzw: Any,
    policy_dof: Any,
    extra_dof_by_name: dict[str, float],
    mjcf_path: str | Path,
    policy_dof_names: list[str] | tuple[str, ...] | None = None,
    preserve_source_policy_dof_names: list[str] | tuple[str, ...] = (),
    motion_key: str = "constrained_motion",
) -> dict[str, Any]:
    """Create a one-frame motion at the measured robot root and joint state.

    Selected policy joints may retain the source reference instead of copying
    the instantaneous measured state. This keeps a segment switch continuous
    when the body is still correcting a tracking residual; it changes only the
    next motion reference and never writes the physical simulator state.
    """

    source_path = Path(source_motion_file)
    output_path = Path(output_file)
    bundle = joblib.load(source_path)
    if not isinstance(bundle, dict) or motion_key not in bundle:
        raise ValueError(f"invalid source motion bundle: {source_path}")
    motion = bundle[motion_key]
    frame_count = int(np.asarray(motion["dof"]).shape[0])
    for key, value in list(motion.items()):
        values = np.asarray(value)
        if values.ndim >= 1 and int(values.shape[0]) == frame_count:
            motion[key] = values[-1:].copy()

    source_policy_dof = np.asarray(motion["dof"])[0].copy()

    root_position_np = np.asarray(root_position, dtype=np.float64)
    root_quaternion_np = np.asarray(root_quaternion_xyzw, dtype=np.float64)
    policy_dof_np = np.asarray(policy_dof, dtype=np.float64)
    if root_position_np.shape != (3,) or root_quaternion_np.shape != (4,):
        raise ValueError("live motion seed requires root XYZ and XYZW quaternion")
    if policy_dof_np.shape != np.asarray(motion["dof"])[0].shape:
        raise ValueError(
            "live policy DoF shape mismatch: "
            f"{policy_dof_np.shape} != {np.asarray(motion['dof'])[0].shape}"
        )
    root_quaternion_np /= float(np.linalg.norm(root_quaternion_np))
    motion["root_trans_offset"][0] = root_position_np.astype(
        np.asarray(motion["root_trans_offset"]).dtype
    )
    motion["root_rot"][0] = root_quaternion_np.astype(
        np.asarray(motion["root_rot"]).dtype
    )
    seed_policy_dof = policy_dof_np.copy()
    preserved_names = [str(name) for name in preserve_source_policy_dof_names]
    if preserved_names:
        resolved_policy_names = [str(name) for name in (policy_dof_names or ())]
        if len(resolved_policy_names) != len(seed_policy_dof):
            raise ValueError(
                "policy_dof_names must match policy_dof when preserving source "
                f"references: names={len(resolved_policy_names)}, "
                f"dof={len(seed_policy_dof)}"
            )
        policy_index = {
            name: index for index, name in enumerate(resolved_policy_names)
        }
        missing_preserved = [
            name for name in preserved_names if name not in policy_index
        ]
        if missing_preserved:
            raise KeyError(
                f"source-reference policy joints are unavailable: {missing_preserved}"
            )
        for name in preserved_names:
            index = policy_index[name]
            seed_policy_dof[index] = float(source_policy_dof[index])
    motion["dof"][0] = seed_policy_dof.astype(np.asarray(motion["dof"]).dtype)
    extra_names = [str(name) for name in motion.get("extra_dof_names", [])]
    if "extra_dof" in motion:
        missing = [name for name in extra_names if name not in extra_dof_by_name]
        if missing:
            raise ValueError(f"live motion seed is missing extra DoFs: {missing}")
        motion["extra_dof"][0] = np.asarray(
            [extra_dof_by_name[name] for name in extra_names],
            dtype=np.asarray(motion["extra_dof"]).dtype,
        )
    if "pose_aa" in motion:
        from scripts.append_grasp_ik_motion_segment import (
            _build_pose_aa_from_root_and_dof,
        )

        motion["pose_aa"] = _build_pose_aa_from_root_and_dof(
            root_rot_xyzw=np.asarray(motion["root_rot"], dtype=np.float64),
            dof=np.asarray(motion["dof"], dtype=np.float32),
            mjcf_path=Path(mjcf_path),
        ).astype(np.asarray(motion["pose_aa"]).dtype, copy=False)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, output_path, compress=3)
    return {
        "source_motion_file": str(source_path),
        "motion_file": str(output_path),
        "frames": 1,
        "root_position": root_position_np.tolist(),
        "root_quaternion_xyzw": root_quaternion_np.tolist(),
        "physical_state_modified": False,
        "preserved_source_policy_dof_names": preserved_names,
        "runtime_compensation": False,
    }


def retime_motion_prefix(
    motion_file: str | Path,
    *,
    source_end_frame: int,
    target_frames: int,
    mjcf_path: str | Path | None = None,
    motion_key: str = "constrained_motion",
) -> dict[str, Any]:
    """Time-stretch a motion prefix while preserving its path and endpoint."""

    motion_path = Path(motion_file)
    bundle = joblib.load(motion_path)
    if not isinstance(bundle, dict) or motion_key not in bundle:
        raise ValueError(f"invalid motion bundle for prefix retiming: {motion_path}")
    motion = bundle[motion_key]
    frame_count = int(np.asarray(motion["dof"]).shape[0])
    source_count = int(source_end_frame) + 1
    target_count = int(target_frames)
    if not 2 <= source_count <= frame_count:
        raise ValueError(
            f"invalid retiming prefix: end={source_end_frame}, frames={frame_count}"
        )
    if target_count < source_count:
        raise ValueError(
            f"prefix retiming may only slow the route: source={source_count}, target={target_count}"
        )
    if target_count == source_count:
        return {
            "motion_file": str(motion_path),
            "source_prefix_frames": source_count,
            "target_prefix_frames": target_count,
            "retimed_prefix_end_frame": source_count - 1,
            "total_frames": frame_count,
        }

    source_times = np.linspace(0.0, 1.0, source_count, dtype=np.float64)
    target_times = np.linspace(0.0, 1.0, target_count, dtype=np.float64)

    def linear_prefix(values: np.ndarray) -> np.ndarray:
        flat = np.asarray(values[:source_count], dtype=np.float64).reshape(source_count, -1)
        out = np.empty((target_count, flat.shape[1]), dtype=np.float64)
        for column in range(flat.shape[1]):
            out[:, column] = np.interp(target_times, source_times, flat[:, column])
        return out.reshape((target_count,) + values.shape[1:]).astype(values.dtype)

    modified_fields: list[str] = []
    for key in ("root_trans_offset", "dof", "extra_dof"):
        if key not in motion:
            continue
        values = np.asarray(motion[key])
        if values.ndim < 1 or int(values.shape[0]) != frame_count:
            raise ValueError(
                f"motion field {key!r} is not frame-aligned: "
                f"shape={values.shape}, frames={frame_count}"
            )
        motion[key] = np.concatenate(
            [linear_prefix(values), values[source_count:]], axis=0
        )
        modified_fields.append(key)

    root_rot = np.asarray(motion["root_rot"])
    if root_rot.shape != (frame_count, 4):
        raise ValueError(f"invalid root rotations for prefix retiming: {root_rot.shape}")
    retimed_root_rot = Slerp(
        source_times,
        sRot.from_quat(np.asarray(root_rot[:source_count], dtype=np.float64)),
    )(target_times).as_quat().astype(root_rot.dtype)
    motion["root_rot"] = np.concatenate(
        [retimed_root_rot, root_rot[source_count:]], axis=0
    )
    modified_fields.append("root_rot")

    if "contact_mask" in motion:
        contact_mask = np.asarray(motion["contact_mask"])
        source_indices = np.rint(
            np.linspace(0, source_count - 1, target_count)
        ).astype(np.int64)
        motion["contact_mask"] = np.concatenate(
            [contact_mask[source_indices], contact_mask[source_count:]], axis=0
        )
        modified_fields.append("contact_mask")

    if "pose_aa" in motion:
        if mjcf_path is None:
            raise ValueError("mjcf_path is required to rebuild pose_aa after retiming")
        from scripts.append_grasp_ik_motion_segment import (
            _build_pose_aa_from_root_and_dof,
        )

        pose_dtype = np.asarray(motion["pose_aa"]).dtype
        motion["pose_aa"] = _build_pose_aa_from_root_and_dof(
            root_rot_xyzw=np.asarray(motion["root_rot"], dtype=np.float64),
            dof=np.asarray(motion["dof"], dtype=np.float32),
            mjcf_path=Path(mjcf_path),
        ).astype(pose_dtype, copy=False)
        modified_fields.append("pose_aa")

    new_total = frame_count + target_count - source_count
    for key in modified_fields:
        if int(np.asarray(motion[key]).shape[0]) != new_total:
            raise ValueError(
                f"retimed motion field {key!r} has inconsistent length: "
                f"{np.asarray(motion[key]).shape[0]} != {new_total}"
            )
    joblib.dump(bundle, motion_path, compress=3)
    return {
        "motion_file": str(motion_path),
        "source_prefix_frames": source_count,
        "target_prefix_frames": target_count,
        "retimed_prefix_end_frame": target_count - 1,
        "original_frames": frame_count,
        "total_frames": new_total,
        "modified_fields": modified_fields,
        "path_endpoint_unchanged": True,
        "auto_route_geometry_unchanged": True,
    }


def load_locked_carry_pose_dof_targets(
    carry_pose_motion_file: str | Path,
    *,
    policy_dof_names: list[str],
    policy_dof_start_index: int = 12,
    carry_pose_frame: int = -1,
    motion_key: str = "constrained_motion",
) -> dict[str, float]:
    """Load the exact upper-body/wrist targets used by carry-pose locking."""

    carry_path = Path(carry_pose_motion_file)
    bundle = joblib.load(carry_path)
    if not isinstance(bundle, dict) or motion_key not in bundle:
        raise ValueError(f"invalid executed carry-pose motion: {carry_path}")
    motion = bundle[motion_key]
    policy_dof = np.asarray(motion["dof"])
    policy_names = [str(name) for name in policy_dof_names]
    start_index = int(policy_dof_start_index)
    if policy_dof.ndim != 2 or policy_dof.shape[1] != len(policy_names):
        raise ValueError(
            "carry-pose policy DoF/name mismatch: "
            f"dof={policy_dof.shape}, names={len(policy_names)}"
        )
    if not 0 <= start_index < len(policy_names):
        raise ValueError(
            f"invalid carry-pose policy start index {start_index} for "
            f"{len(policy_names)} DoFs"
        )
    frame_index = int(carry_pose_frame)
    if frame_index < 0:
        frame_index += int(policy_dof.shape[0])
    if not 0 <= frame_index < int(policy_dof.shape[0]):
        raise ValueError(
            f"invalid executed carry-pose frame: {carry_pose_frame} for "
            f"{policy_dof.shape[0]} frames"
        )

    targets = {
        name: float(value)
        for name, value in zip(
            policy_names[start_index:],
            policy_dof[frame_index, start_index:],
            strict=True,
        )
    }
    extra_dof = np.asarray(motion.get("extra_dof", np.zeros((policy_dof.shape[0], 0))))
    extra_names = [str(name) for name in motion.get("extra_dof_names", [])]
    if extra_dof.ndim != 2 or extra_dof.shape[0] != policy_dof.shape[0]:
        raise ValueError(f"invalid carry-pose extra DoFs: {extra_dof.shape}")
    if extra_dof.shape[1] != len(extra_names):
        raise ValueError(
            "carry-pose extra DoF/name mismatch: "
            f"dof={extra_dof.shape}, names={len(extra_names)}"
        )
    targets.update(
        {
            name: float(value)
            for name, value in zip(
                extra_names,
                extra_dof[frame_index],
                strict=True,
            )
        }
    )
    return targets


def lock_motion_prefix_carry_pose(
    motion_file: str | Path,
    *,
    end_frame: int,
    policy_dof_start_index: int = 12,
    carry_pose_motion_file: str | Path | None = None,
    carry_pose_frame: int = -1,
    mjcf_path: str | Path,
    motion_key: str = "constrained_motion",
) -> dict[str, Any]:
    """Keep the executed recovery pose fixed during locomotion."""

    motion_path = Path(motion_file)
    bundle = joblib.load(motion_path)
    if not isinstance(bundle, dict) or motion_key not in bundle:
        raise ValueError(f"invalid motion bundle for carry-pose lock: {motion_path}")
    motion = bundle[motion_key]
    dof = np.asarray(motion["dof"])
    frame_count = int(dof.shape[0])
    count = int(end_frame) + 1
    start_index = int(policy_dof_start_index)
    if not 1 <= count <= frame_count:
        raise ValueError(f"invalid carry-pose prefix: end={end_frame}, frames={frame_count}")
    if dof.ndim != 2 or not 0 <= start_index < dof.shape[1]:
        raise ValueError(f"invalid policy DoFs for carry-pose lock: {dof.shape}")

    carry_path = (
        motion_path
        if carry_pose_motion_file is None
        else Path(carry_pose_motion_file)
    )
    carry_bundle = bundle if carry_path == motion_path else joblib.load(carry_path)
    if not isinstance(carry_bundle, dict) or motion_key not in carry_bundle:
        raise ValueError(f"invalid executed carry-pose motion: {carry_path}")
    carry_motion = carry_bundle[motion_key]
    carry_dof = np.asarray(carry_motion["dof"])
    carry_index = int(carry_pose_frame)
    if carry_dof.ndim != 2 or carry_dof.shape[1] != dof.shape[1]:
        raise ValueError(
            "carry-pose policy DoFs do not match route: "
            f"carry={carry_dof.shape}, route={dof.shape}"
        )
    if carry_index < 0:
        carry_index += int(carry_dof.shape[0])
    if not 0 <= carry_index < int(carry_dof.shape[0]):
        raise ValueError(
            f"invalid executed carry-pose frame: {carry_pose_frame} for "
            f"{carry_dof.shape[0]} frames"
        )
    carry_policy_pose = np.asarray(
        carry_dof[carry_index, start_index:], dtype=dof.dtype
    )

    original_policy_max_delta = float(
        np.linalg.norm(dof[:count, start_index:] - carry_policy_pose, axis=1).max()
    )
    route_start_policy_delta = float(
        np.linalg.norm(dof[0, start_index:] - carry_policy_pose)
    )
    locked_dof = np.array(dof, copy=True)
    locked_dof[:count, start_index:] = carry_policy_pose
    motion["dof"] = locked_dof

    extra_dof = np.asarray(motion.get("extra_dof", np.zeros((frame_count, 0))))
    if extra_dof.ndim != 2 or extra_dof.shape[0] != frame_count:
        raise ValueError(f"invalid extra DoFs for carry-pose lock: {extra_dof.shape}")
    original_extra_max_delta = 0.0
    route_start_extra_delta = 0.0
    if extra_dof.shape[1]:
        carry_extra = np.asarray(carry_motion.get("extra_dof"))
        if carry_extra.ndim != 2 or not 0 <= carry_index < carry_extra.shape[0]:
            raise ValueError(f"invalid executed carry-pose extra DoFs: {carry_extra.shape}")
        route_extra_names = [str(name) for name in motion.get("extra_dof_names", [])]
        carry_extra_names = [
            str(name) for name in carry_motion.get("extra_dof_names", [])
        ]
        if route_extra_names and carry_extra_names:
            carry_extra_by_name = {
                name: float(value)
                for name, value in zip(
                    carry_extra_names, carry_extra[carry_index], strict=True
                )
            }
            missing_names = [
                name for name in route_extra_names if name not in carry_extra_by_name
            ]
            if missing_names:
                raise ValueError(
                    f"executed carry pose is missing wrist DoFs: {missing_names}"
                )
            carry_extra_pose = np.asarray(
                [carry_extra_by_name[name] for name in route_extra_names],
                dtype=extra_dof.dtype,
            )
        elif carry_extra.shape[1] == extra_dof.shape[1]:
            carry_extra_pose = np.asarray(
                carry_extra[carry_index], dtype=extra_dof.dtype
            )
        else:
            raise ValueError(
                "carry-pose extra DoFs do not match route: "
                f"carry={carry_extra.shape}, route={extra_dof.shape}"
            )
        original_extra_max_delta = float(
            np.linalg.norm(extra_dof[:count] - carry_extra_pose, axis=1).max()
        )
        route_start_extra_delta = float(
            np.linalg.norm(extra_dof[0] - carry_extra_pose)
        )
        locked_extra = np.array(extra_dof, copy=True)
        locked_extra[:count] = carry_extra_pose
        motion["extra_dof"] = locked_extra

    from scripts.append_grasp_ik_motion_segment import _build_pose_aa_from_root_and_dof

    pose_dtype = np.asarray(motion["pose_aa"]).dtype
    motion["pose_aa"] = _build_pose_aa_from_root_and_dof(
        root_rot_xyzw=np.asarray(motion["root_rot"], dtype=np.float64),
        dof=np.asarray(motion["dof"], dtype=np.float32),
        mjcf_path=Path(mjcf_path),
    ).astype(pose_dtype, copy=False)
    joblib.dump(bundle, motion_path, compress=3)
    return {
        "motion_file": str(motion_path),
        "locked_prefix_frames": count,
        "policy_dof_start_index": start_index,
        "locked_policy_dof_count": int(dof.shape[1] - start_index),
        "locked_extra_dof_count": int(extra_dof.shape[1]),
        "carry_pose_motion_file": str(carry_path),
        "carry_pose_frame": carry_index,
        "route_start_policy_delta_l2": route_start_policy_delta,
        "route_start_extra_delta_l2": route_start_extra_delta,
        "original_policy_max_delta_l2": original_policy_max_delta,
        "original_extra_max_delta_l2": original_extra_max_delta,
        "root_and_leg_motion_unchanged": True,
        "auto_route_geometry_unchanged": True,
    }


def smooth_motion_root_start_seam(
    motion_file: str | Path,
    *,
    desired_root_xy: list[float] | tuple[float, float] | np.ndarray,
    desired_root_yaw_rad: float,
    blend_frames: int,
    mjcf_path: str | Path | None = None,
    upper_body_dof_start_index: int = 12,
) -> dict[str, Any]:
    """Smooth a generated carry start without changing its route path end."""

    motion_path = Path(motion_file)
    bundle = joblib.load(motion_path)
    if not isinstance(bundle, dict) or not bundle:
        raise ValueError(f"invalid motion bundle for root seam smoothing: {motion_path}")
    motion_key = (
        "constrained_motion" if "constrained_motion" in bundle else next(iter(bundle))
    )
    motion = bundle[motion_key]
    roots = np.asarray(motion["root_trans_offset"])
    root_quats = np.asarray(motion["root_rot"])
    if roots.ndim != 2 or roots.shape[1] != 3:
        raise ValueError(f"invalid root positions for seam smoothing: {roots.shape}")
    if root_quats.shape != (roots.shape[0], 4):
        raise ValueError(f"invalid root rotations for seam smoothing: {root_quats.shape}")

    desired_xy = np.asarray(desired_root_xy, dtype=np.float64).reshape(2)
    original_xy = np.asarray(roots[0, :2], dtype=np.float64)
    xy_delta = desired_xy - original_xy
    original_yaw = float(
        sRot.from_quat(np.asarray(root_quats[0], dtype=np.float64))
        .as_euler("xyz", degrees=False)[2]
    )
    yaw_delta = float(wrap_to_pi_float(float(desired_root_yaw_rad) - original_yaw))
    count = min(max(2, int(blend_frames)), int(roots.shape[0]))
    weights = 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, count)))

    smoothed_roots = np.array(roots, copy=True)
    smoothed_roots[:count, :2] += weights[:, None] * xy_delta[None, :]
    smoothed_quats = np.array(root_quats, copy=True)
    source_rotations = sRot.from_quat(
        np.asarray(smoothed_quats[:count], dtype=np.float64)
    )
    yaw_corrections = sRot.from_euler("z", (weights * yaw_delta)[:, None])
    smoothed_quats[:count] = (yaw_corrections * source_rotations).as_quat().astype(
        smoothed_quats.dtype,
        copy=False,
    )
    dof = np.asarray(motion["dof"])
    if dof.ndim != 2 or not 0 <= int(upper_body_dof_start_index) < dof.shape[1]:
        raise ValueError(f"invalid motion DoFs for seam smoothing: {dof.shape}")
    alpha = 1.0 - weights
    smoothed_dof = np.array(dof, copy=True)
    upper_start = int(upper_body_dof_start_index)
    smoothed_dof[:count, upper_start:] = (
        dof[0, upper_start:][None, :]
        + alpha[:, None]
        * (dof[:count, upper_start:] - dof[0, upper_start:][None, :])
    )
    extra_dof = np.asarray(motion.get("extra_dof", np.zeros((dof.shape[0], 0))))
    if extra_dof.ndim != 2 or extra_dof.shape[0] != dof.shape[0]:
        raise ValueError(f"invalid extra DoFs for seam smoothing: {extra_dof.shape}")
    smoothed_extra_dof = np.array(extra_dof, copy=True)
    if extra_dof.shape[1]:
        smoothed_extra_dof[:count] = (
            extra_dof[0][None, :]
            + alpha[:, None] * (extra_dof[:count] - extra_dof[0][None, :])
        )
    motion["root_trans_offset"] = smoothed_roots.astype(roots.dtype, copy=False)
    motion["root_rot"] = smoothed_quats
    motion["dof"] = smoothed_dof.astype(dof.dtype, copy=False)
    if extra_dof.shape[1]:
        motion["extra_dof"] = smoothed_extra_dof.astype(extra_dof.dtype, copy=False)
    if mjcf_path is not None:
        from scripts.append_grasp_ik_motion_segment import (
            _build_pose_aa_from_root_and_dof,
        )

        motion["pose_aa"] = _build_pose_aa_from_root_and_dof(
            root_rot_xyzw=np.asarray(smoothed_quats, dtype=np.float64),
            dof=np.asarray(smoothed_dof, dtype=np.float32),
            mjcf_path=Path(mjcf_path),
        ).astype(np.asarray(motion["pose_aa"]).dtype, copy=False)
    joblib.dump(bundle, motion_path, compress=3)
    return {
        "motion_file": str(motion_path),
        "motion_key": str(motion_key),
        "blend_frames": count,
        "original_root_xy": original_xy.tolist(),
        "desired_root_xy": desired_xy.tolist(),
        "xy_correction_m": xy_delta.tolist(),
        "xy_correction_norm_m": float(np.linalg.norm(xy_delta)),
        "original_root_yaw_rad": original_yaw,
        "desired_root_yaw_rad": float(desired_root_yaw_rad),
        "yaw_correction_deg": float(np.degrees(yaw_delta)),
        "upper_body_dof_start_index": upper_start,
        "upper_body_start_smoothed": True,
        "terminal_route_unchanged": True,
    }
