#!/usr/bin/env python3
"""Append a smooth whole-body IK grasp segment to a motionlib pkl."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

import joblib
import numpy as np
from scipy.spatial.transform import Rotation as R
from scipy.spatial.transform import Slerp


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.retarget_npz_to_motionlib_pkl import (  # noqa: E402
    VLA_EXTEND_BODY_NAMES,
    append_vla_extend_pose_aa,
    parse_motion_mjcf,
    validate_vla_picker_layout,
)
from scripts.solve_grasp_root_ik import (  # noqa: E402
    CONTROLLED_IK_JOINTS,
    VLA_PICKER_DOF_INDEX,
    refine_grasp_ik_at_fixed_root as refine_adam_grasp_ik_at_fixed_root,
)
from scripts.solve_grasp_root_ik_g1 import (  # noqa: E402
    refine_grasp_ik_at_fixed_root as refine_g1_grasp_ik_at_fixed_root,
)


def _smoothstep(alpha: np.ndarray) -> np.ndarray:
    """C2 quintic smootherstep used by every MotionLib phase seam."""

    alpha = np.clip(alpha.astype(np.float64), 0.0, 1.0)
    return alpha**3 * (alpha * (alpha * 6.0 - 15.0) + 10.0)


def _quat_angle_deg_xyzw(left: np.ndarray, right: np.ndarray) -> float:
    left_normalized = _normalize_quat_xyzw(left)
    right_normalized = _normalize_quat_xyzw(right)
    cosine = float(np.clip(abs(np.dot(left_normalized, right_normalized)), 0.0, 1.0))
    return float(np.degrees(2.0 * np.arccos(cosine)))


def _normalize_quat_xyzw(quat: np.ndarray) -> np.ndarray:
    quat = np.asarray(quat, dtype=np.float64)
    norm = float(np.linalg.norm(quat))
    if norm < 1e-12:
        raise ValueError(f"Invalid zero quaternion: {quat}")
    return quat / norm


def _merge_ik_controlled_joints_with_motion_end(
    start_dof: np.ndarray,
    ik_target_dof: np.ndarray,
) -> np.ndarray:
    merged = np.asarray(start_dof, dtype=np.float64).copy()
    target = np.asarray(ik_target_dof, dtype=np.float64)
    if merged.shape != target.shape:
        raise ValueError(f"Shape mismatch while merging dof: {merged.shape} vs {target.shape}")
    for joint_name in CONTROLLED_IK_JOINTS:
        dof_idx = VLA_PICKER_DOF_INDEX[joint_name]
        merged[dof_idx] = float(target[dof_idx])
    return merged


def _build_pose_aa_from_root_and_dof(
    *,
    root_rot_xyzw: np.ndarray,
    dof: np.ndarray,
    mjcf_path: Path,
) -> np.ndarray:
    body_names, body_to_joint, joint_axes, motor_names = parse_motion_mjcf(mjcf_path)
    try:
        validate_vla_picker_layout(body_names, motor_names)
    except ValueError:
        from scripts.g1_csv_to_motionlib_pkl import (
            build_g1_pose_aa,
            resolve_g1_extend_body_names,
            validate_g1_layout,
        )

        validate_g1_layout(body_names, motor_names)
        return build_g1_pose_aa(
            dof,
            body_names,
            body_to_joint,
            joint_axes,
            motor_names,
            root_rot_xyzw,
            resolve_g1_extend_body_names(body_names),
        )
    if dof.shape[1] != len(motor_names):
        raise ValueError(f"Expected {len(motor_names)} dofs, got {dof.shape[1]}")

    pose_aa = np.zeros((dof.shape[0], len(body_names), 3), dtype=np.float32)
    pose_aa[:, 0, :] = R.from_quat(root_rot_xyzw).as_rotvec().astype(np.float32)
    motor_index = {name: idx for idx, name in enumerate(motor_names)}
    for body_idx, body_name in enumerate(body_names[1:], start=1):
        joint_name = body_to_joint.get(body_name)
        if not joint_name or joint_name not in motor_index:
            continue
        axis = np.asarray(joint_axes[joint_name], dtype=np.float32)
        pose_aa[:, body_idx, :] = dof[:, motor_index[joint_name], None] * axis[None, :]
    return append_vla_extend_pose_aa(pose_aa)


def append_grasp_ik_motion_segment(
    motion_pkl: str | Path,
    ik_result: dict[str, Any],
    *,
    mjcf_path: str | Path,
    output_path: str | Path | None = None,
    motion_key: str = "constrained_motion",
    interp_frames: int = 90,
    hold_frames: int = 30,
    refine_at_fixed_root: bool = True,
    truncate_to_frame: int | None = None,
    retain_last_frame_only: bool = False,
    lock_prefix_joint_names_to_first_frame: Sequence[str] = (),
    lock_target_root_to_motion_end: bool = False,
) -> dict[str, Any]:
    """Append frames that interpolate from the current motion end to IK grasp qpos."""

    motion_pkl = Path(motion_pkl).resolve()
    output = Path(output_path).resolve() if output_path is not None else motion_pkl
    mjcf_path = Path(mjcf_path).resolve()
    interp_frames = max(1, int(interp_frames))
    hold_frames = max(0, int(hold_frames))

    bundle = joblib.load(motion_pkl)
    if motion_key not in bundle:
        if len(bundle) != 1:
            raise KeyError(f"motion_key {motion_key!r} not found in {motion_pkl}; keys={list(bundle)}")
        motion_key = next(iter(bundle))
    motion = bundle[motion_key]

    root_trans = np.asarray(motion["root_trans_offset"], dtype=np.float32)
    root_rot = np.asarray(motion["root_rot"], dtype=np.float32)
    dof = np.asarray(motion["dof"], dtype=np.float32)
    pose_aa = np.asarray(motion["pose_aa"], dtype=np.float32)
    contact_mask = np.asarray(motion.get("contact_mask", np.ones((len(dof), 2))), dtype=np.float64)
    extra_dof = np.asarray(motion.get("extra_dof", np.empty((len(dof), 0))), dtype=np.float32)
    extra_dof_names = [str(name) for name in motion.get("extra_dof_names", [])]
    fps = int(motion["fps"])
    generated_frames = int(root_trans.shape[0])
    if retain_last_frame_only:
        root_trans = root_trans[-1:]
        root_rot = root_rot[-1:]
        dof = dof[-1:]
        pose_aa = pose_aa[-1:]
        contact_mask = contact_mask[-1:]
        extra_dof = extra_dof[-1:]
    if truncate_to_frame is not None:
        if retain_last_frame_only:
            raise ValueError("retain_last_frame_only and truncate_to_frame are mutually exclusive")
        retained_frames = int(np.clip(int(truncate_to_frame) + 1, 1, generated_frames))
        root_trans = root_trans[:retained_frames]
        root_rot = root_rot[:retained_frames]
        dof = dof[:retained_frames]
        pose_aa = pose_aa[:retained_frames]
        contact_mask = contact_mask[:retained_frames]
        extra_dof = extra_dof[:retained_frames]

    _, _, _, motion_dof_names = parse_motion_mjcf(mjcf_path)
    motion_dof_names = [str(name) for name in motion_dof_names]
    motion_dof_index = {
        joint_name: joint_index
        for joint_index, joint_name in enumerate(motion_dof_names)
    }
    extra_dof_index = {
        joint_name: joint_index
        for joint_index, joint_name in enumerate(extra_dof_names)
    }
    locked_prefix_joint_names = [
        str(name) for name in lock_prefix_joint_names_to_first_frame
    ]
    if locked_prefix_joint_names:
        missing_locked_names = [
            name
            for name in locked_prefix_joint_names
            if name not in motion_dof_index and name not in extra_dof_index
        ]
        if missing_locked_names:
            raise ValueError(
                "prefix-locked joints cannot be mapped into the motion: "
                f"{missing_locked_names}"
            )
        for joint_name in locked_prefix_joint_names:
            if joint_name in motion_dof_index:
                joint_index = motion_dof_index[joint_name]
                dof[:, joint_index] = dof[0, joint_index]
            else:
                joint_index = extra_dof_index[joint_name]
                extra_dof[:, joint_index] = extra_dof[0, joint_index]
        # pose_aa stores the policy-body joints; rebuild it after locking the
        # retained Auto Route prefix.  Six wrist joints remain in extra_dof and
        # are tracked by the runtime's direct wrist reference.
        pose_aa = _build_pose_aa_from_root_and_dof(
            root_rot_xyzw=root_rot,
            dof=dof,
            mjcf_path=mjcf_path,
        ).astype(np.float32)

    target_root = np.asarray(ik_result["root_position"], dtype=np.float64)
    target_root_rot = _normalize_quat_xyzw(np.asarray(ik_result["root_quaternion_xyzw"], dtype=np.float64))
    ik_target_dof = np.asarray(ik_result["dof"], dtype=np.float64)

    start_root = root_trans[-1].astype(np.float64)
    start_root_rot = _normalize_quat_xyzw(root_rot[-1].astype(np.float64))
    start_dof = dof[-1].astype(np.float64)
    start_extra_dof = extra_dof[-1].astype(np.float64) if extra_dof.shape[1] else np.empty(0, dtype=np.float64)
    if lock_target_root_to_motion_end:
        target_root = start_root.copy()
        target_root_rot = start_root_rot.copy()

    target_dof = start_dof.copy()
    target_extra_dof = start_extra_dof.copy()
    refined_ik_summary: dict[str, Any] | None = None
    if refine_at_fixed_root and (
        "target_gripper_center_position" in ik_result
        and "target_quaternion_wxyz" in ik_result
        and "root_yaw_rad" in ik_result
    ):
        is_g1_ik = str(ik_result.get("gripper_side", "")).strip().lower() in {
            "left",
            "right",
        }
        refine_kwargs = dict(
            root_position=target_root,
            root_yaw_rad=float(ik_result["root_yaw_rad"]),
            target_site_position=ik_result["target_gripper_center_position"],
            target_quaternion_wxyz=ik_result["target_quaternion_wxyz"],
            target_site_name=str(ik_result.get("site_name", "right_gripper_center")),
            max_waist_roll_rad=float(ik_result.get("max_waist_roll_rad", 0.005)),
            max_waist_pitch_rad=float(ik_result.get("max_waist_pitch_rad", 0.45)),
        )
        if is_g1_ik:
            ik_dof_names = [str(name) for name in ik_result.get("dof_names", [])]
            base_full_dof = np.zeros(len(ik_dof_names), dtype=np.float64)
            for target_index, joint_name in enumerate(ik_dof_names):
                if joint_name in motion_dof_index:
                    base_full_dof[target_index] = start_dof[motion_dof_index[joint_name]]
                elif joint_name in extra_dof_index:
                    base_full_dof[target_index] = start_extra_dof[extra_dof_index[joint_name]]
                else:
                    raise ValueError(
                        f"G1 fixed-root refinement cannot map joint {joint_name!r}"
                    )
            refine_kwargs.update(
                {
                    "base_dof": base_full_dof,
                    "root_quaternion_xyzw": target_root_rot,
                    "gripper_side": str(ik_result["gripper_side"]),
                }
            )
            refined_ik_summary = refine_g1_grasp_ik_at_fixed_root(**refine_kwargs)
            refined_full_dof = np.asarray(refined_ik_summary["dof"], dtype=np.float64)
            if refined_full_dof.shape != base_full_dof.shape:
                raise ValueError(
                    "G1 fixed-root refinement returned an unexpected DoF shape: "
                    f"{refined_full_dof.shape} != {base_full_dof.shape}"
                )
            for source_index, joint_name in enumerate(ik_dof_names):
                if joint_name in motion_dof_index:
                    target_dof[motion_dof_index[joint_name]] = refined_full_dof[source_index]
                elif joint_name in extra_dof_index:
                    target_extra_dof[extra_dof_index[joint_name]] = refined_full_dof[source_index]
        else:
            refine_kwargs["base_dof"] = start_dof
            refined_ik_summary = refine_adam_grasp_ik_at_fixed_root(**refine_kwargs)
            target_dof = np.asarray(refined_ik_summary["dof"], dtype=np.float64)
    else:
        ik_dof_names = [str(name) for name in ik_result.get("dof_names", [])]
        controlled_names = {
            str(name) for name in ik_result.get("controlled_ik_joints", ik_dof_names)
        }
        if ik_dof_names and len(ik_dof_names) == int(ik_target_dof.shape[0]):
            for source_idx, joint_name in enumerate(ik_dof_names):
                if controlled_names and joint_name not in controlled_names:
                    continue
                if joint_name in motion_dof_index:
                    target_dof[motion_dof_index[joint_name]] = float(ik_target_dof[source_idx])
                elif joint_name in extra_dof_index:
                    target_extra_dof[extra_dof_index[joint_name]] = float(ik_target_dof[source_idx])
        elif ik_target_dof.shape == start_dof.shape:
            target_dof = _merge_ik_controlled_joints_with_motion_end(start_dof, ik_target_dof)
        else:
            raise ValueError(
                f"IK dof shape {ik_target_dof.shape} cannot map to motion dof width {dof.shape[1]}"
            )
    interp_alpha = _smoothstep(np.linspace(1.0 / interp_frames, 1.0, interp_frames, dtype=np.float64))
    if hold_frames > 0:
        alpha = np.concatenate([interp_alpha, np.ones(hold_frames, dtype=np.float64)])
    else:
        alpha = interp_alpha

    append_root = (1.0 - alpha[:, None]) * start_root[None, :] + alpha[:, None] * target_root[None, :]
    append_dof = (1.0 - alpha[:, None]) * start_dof[None, :] + alpha[:, None] * target_dof[None, :]
    append_extra_dof = (
        (1.0 - alpha[:, None]) * start_extra_dof[None, :]
        + alpha[:, None] * target_extra_dof[None, :]
    )

    slerp = Slerp(
        [0.0, 1.0],
        R.from_quat(np.stack([start_root_rot, target_root_rot], axis=0)),
    )
    append_root_rot = slerp(alpha).as_quat()
    append_pose_aa = _build_pose_aa_from_root_and_dof(
        root_rot_xyzw=append_root_rot,
        dof=append_dof.astype(np.float32),
        mjcf_path=mjcf_path,
    )
    append_contact = np.ones((len(alpha), contact_mask.shape[1]), dtype=np.float64)

    motion["root_trans_offset"] = np.concatenate([root_trans, append_root.astype(np.float32)], axis=0)
    motion["root_rot"] = np.concatenate([root_rot, append_root_rot.astype(np.float32)], axis=0)
    motion["dof"] = np.concatenate([dof, append_dof.astype(np.float32)], axis=0)
    motion["pose_aa"] = np.concatenate([pose_aa, append_pose_aa.astype(np.float32)], axis=0)
    motion["contact_mask"] = np.concatenate([contact_mask, append_contact], axis=0)
    if extra_dof.shape[1]:
        motion["extra_dof"] = np.concatenate(
            [extra_dof, append_extra_dof.astype(np.float32)],
            axis=0,
        )
    motion["fps"] = fps
    bundle[motion_key] = motion

    seam_index = int(root_trans.shape[0] - 1)
    first_interp_index = seam_index + 1
    replacement_start_root_jump_m = 0.0
    replacement_start_root_rotation_jump_deg = 0.0
    replacement_start_dof_jump_max_rad = 0.0
    replacement_start_extra_dof_jump_max_rad = 0.0
    if retain_last_frame_only:
        source_bundle = joblib.load(motion_pkl)
        source_motion = source_bundle[motion_key]
        source_root = np.asarray(source_motion["root_trans_offset"][-1], dtype=np.float64)
        source_root_rot = np.asarray(source_motion["root_rot"][-1], dtype=np.float64)
        source_dof = np.asarray(source_motion["dof"][-1], dtype=np.float64)
        source_extra_dof = np.asarray(
            source_motion.get("extra_dof", np.empty((len(source_motion["dof"]), 0)))[-1],
            dtype=np.float64,
        )
        replacement_start_root_jump_m = float(
            np.linalg.norm(np.asarray(motion["root_trans_offset"][0]) - source_root)
        )
        replacement_start_root_rotation_jump_deg = _quat_angle_deg_xyzw(
            np.asarray(motion["root_rot"][0]), source_root_rot
        )
        replacement_start_dof_jump_max_rad = float(
            np.max(np.abs(np.asarray(motion["dof"][0]) - source_dof), initial=0.0)
        )
        replacement_start_extra_dof_jump_max_rad = float(
            np.max(
                np.abs(np.asarray(motion.get("extra_dof", np.empty((1, 0)))[0]) - source_extra_dof),
                initial=0.0,
            )
        )
    first_step_root_m = float(
        np.linalg.norm(
            np.asarray(motion["root_trans_offset"][first_interp_index], dtype=np.float64)
            - np.asarray(motion["root_trans_offset"][seam_index], dtype=np.float64)
        )
    )
    first_step_root_rotation_deg = _quat_angle_deg_xyzw(
        np.asarray(motion["root_rot"][seam_index]),
        np.asarray(motion["root_rot"][first_interp_index]),
    )
    first_step_dof_max_rad = float(
        np.max(
            np.abs(
                np.asarray(motion["dof"][first_interp_index], dtype=np.float64)
                - np.asarray(motion["dof"][seam_index], dtype=np.float64)
            ),
            initial=0.0,
        )
    )
    first_step_extra_dof_max_rad = float(
        np.max(
            np.abs(
                np.asarray(motion.get("extra_dof", np.empty((len(motion["dof"]), 0)))[first_interp_index], dtype=np.float64)
                - np.asarray(motion.get("extra_dof", np.empty((len(motion["dof"]), 0)))[seam_index], dtype=np.float64)
            ),
            initial=0.0,
        )
    )
    seam_validation = {
        "passed": bool(
            replacement_start_root_jump_m <= 1.0e-6
            and replacement_start_root_rotation_jump_deg <= 1.0e-4
            and replacement_start_dof_jump_max_rad <= 1.0e-6
            and replacement_start_extra_dof_jump_max_rad <= 1.0e-6
        ),
        "interpolation": "quintic_smootherstep_c2",
        "quaternion_interpolation": "slerp_with_quintic_time_parameter",
        "source_reference_endpoint_is_output_frame_zero": bool(retain_last_frame_only),
        "replacement_start_root_jump_m": replacement_start_root_jump_m,
        "replacement_start_root_rotation_jump_deg": replacement_start_root_rotation_jump_deg,
        "replacement_start_dof_jump_max_rad": replacement_start_dof_jump_max_rad,
        "replacement_start_extra_dof_jump_max_rad": replacement_start_extra_dof_jump_max_rad,
        "first_interpolation_step_root_m": first_step_root_m,
        "first_interpolation_step_root_rotation_deg": first_step_root_rotation_deg,
        "first_interpolation_step_dof_max_rad": first_step_dof_max_rad,
        "first_interpolation_step_extra_dof_max_rad": first_step_extra_dof_max_rad,
    }
    if not seam_validation["passed"]:
        raise ValueError(f"MotionLib reference seam validation failed: {seam_validation}")

    output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, output, compress=3)

    root_delta = target_root - start_root
    dof_delta = target_dof - start_dof
    summary = {
        "motion_pkl": str(output),
        "motion_key": motion_key,
        "original_frames": generated_frames,
        "retained_generated_frames": int(root_trans.shape[0]),
        "retained_last_frame_only": bool(retain_last_frame_only),
        "appended_interp_frames": interp_frames,
        "appended_hold_frames": hold_frames,
        "total_frames": int(motion["root_trans_offset"].shape[0]),
        "fps": fps,
        "target_root_position": target_root.tolist(),
        "start_root_position": start_root.tolist(),
        "root_delta_xy_m": float(np.linalg.norm(root_delta[:2])),
        "root_delta_xyz_m": float(np.linalg.norm(root_delta)),
        "dof_delta_l2": float(np.linalg.norm(dof_delta)),
        "ik_position_error_m": float(ik_result.get("position_error_m", float("nan"))),
        "ik_rotation_error_deg": float(ik_result.get("rotation_error_deg", float("nan"))),
        "ik_min_controlled_joint_margin_rad": float(
            ik_result.get("min_controlled_joint_margin_rad", float("nan"))
        ),
        "refined_from_motion_end": bool(refined_ik_summary is not None),
        "mapped_extra_dof_names": extra_dof_names,
        "preserve_uncontrolled_motion_end_dofs": True,
        "locked_prefix_joint_names": locked_prefix_joint_names,
        "locked_prefix_frames": int(root_trans.shape[0]),
        "target_root_locked_to_motion_end": bool(lock_target_root_to_motion_end),
        "seam_validation": seam_validation,
    }
    if refined_ik_summary is not None:
        summary.update(
            {
                "refined_ik_position_error_m": float(refined_ik_summary["position_error_m"]),
                "refined_ik_rotation_error_deg": float(refined_ik_summary["rotation_error_deg"]),
                "refined_ik_min_controlled_joint_margin_rad": float(
                    refined_ik_summary["min_controlled_joint_margin_rad"]
                ),
                "refined_ik_waist_roll_rad": float(refined_ik_summary["waist_roll_rad"]),
                "refined_ik_waist_pitch_rad": float(refined_ik_summary["waist_pitch_rad"]),
            }
        )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("motion_pkl")
    parser.add_argument("--ik-json", required=True)
    parser.add_argument("--mjcf", default="adam_pro_picker/adam_pro_omnipicker_motion.xml")
    parser.add_argument("--output", default=None)
    parser.add_argument("--motion-key", default="constrained_motion")
    parser.add_argument("--interp-frames", type=int, default=90)
    parser.add_argument("--hold-frames", type=int, default=30)
    args = parser.parse_args()

    ik_result = json.loads(Path(args.ik_json).read_text(encoding="utf-8"))
    summary = append_grasp_ik_motion_segment(
        args.motion_pkl,
        ik_result,
        mjcf_path=args.mjcf,
        output_path=args.output,
        motion_key=args.motion_key,
        interp_frames=args.interp_frames,
        hold_frames=args.hold_frames,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
