#!/usr/bin/env python3
"""Fail-closed validation for the isolated G1 low-level v2 deployment path."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Any, Sequence

from omegaconf import OmegaConf

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_V2_CHECKPOINT = REPO_ROOT / "models/tracker/model_14490.onnx"

from humanoidverse.utils.g1_receding_horizon_v2_contract import (
    contract_for_tracker_horizon,
    validate_control_dt,
    validate_training_config,
)
from humanoidverse.utils.g1_ankle_hardware import uses_configured_native_ankle_caps

from humanoidverse.utils.g1_ankle_hardware import ANKLE_EFFORT_NM
from humanoidverse.deploy_gripper.g1_mujoco_runtime_contract import (
    DIGUA_PREVIEW_MUJOCO_CONTRACT,
    DIGUA_PREVIEW_RUNTIME_PROFILE,
)


TRAINING_ALIGNED_ROLLOUT_PROFILE = DIGUA_PREVIEW_RUNTIME_PROFILE
TRAINING_ALIGNED_SIM_FPS = int(DIGUA_PREVIEW_MUJOCO_CONTRACT["sim_fps"])
TRAINING_ALIGNED_CONTROL_DECIMATION = int(
    DIGUA_PREVIEW_MUJOCO_CONTRACT["control_decimation"]
)
DIGUA_PHYSICS_PREVIEW_DISABLE_NATIVECCD = bool(
    DIGUA_PREVIEW_MUJOCO_CONTRACT["nativeccd_disabled"]
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_training_config(checkpoint: Path) -> Path:
    candidates = (
        checkpoint.parent / "config.yaml",
        checkpoint.parent.parent / "config.yaml",
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(
        f"No training config.yaml found beside v2 checkpoint {checkpoint}"
    )


def _concrete_shape(shape: Sequence[object]) -> list[int | str]:
    return [int(dim) if isinstance(dim, int) else str(dim) for dim in shape]


def inspect_onnx_inputs(onnx_path: Path) -> dict[str, list[int | str]]:
    try:
        import onnxruntime as ort
    except ImportError as exc:  # pragma: no cover - dependency failure path
        raise RuntimeError("onnxruntime is required to validate the v2 ONNX") from exc

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    return {item.name: _concrete_shape(item.shape) for item in session.get_inputs()}


def validate_onnx_inputs(
    actual: dict[str, list[int | str]], tracker_horizon: int
) -> None:
    expected = contract_for_tracker_horizon(tracker_horizon).to_dict()["onnx_inputs"]
    if set(actual) != set(expected):
        raise ValueError(
            f"v2 ONNX input names are {sorted(actual)}; expected {sorted(expected)}"
        )
    for name, expected_shape in expected.items():
        actual_shape = actual[name]
        if len(actual_shape) != len(expected_shape):
            raise ValueError(
                f"{name} rank is {len(actual_shape)}; expected {len(expected_shape)}"
            )
        for axis, (got, want) in enumerate(zip(actual_shape, expected_shape)):
            if isinstance(got, int) and got != want:
                raise ValueError(
                    f"{name}[axis {axis}] is {got}; expected {want} for v2"
                )
            if not isinstance(got, int) and axis != 0:
                raise ValueError(
                    f"{name}[axis {axis}] is dynamic ({got!r}); v2 requires {want}"
                )


def inspect_onnx_outputs(checkpoint: Path) -> dict[str, list[int | str]]:
    try:
        import onnxruntime as ort
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("onnxruntime is required for v2 deployment") from exc
    session = ort.InferenceSession(
        str(checkpoint), providers=["CPUExecutionProvider"]
    )
    return {item.name: _concrete_shape(item.shape) for item in session.get_outputs()}


def validate_onnx_outputs(outputs: dict[str, list[int | str]]) -> None:
    if len(outputs) != 1:
        raise ValueError(f"v2 ONNX must have exactly one output; got {outputs}")
    shape = next(iter(outputs.values()))
    if len(shape) != 2 or not isinstance(shape[-1], int) or shape[-1] != 23:
        raise ValueError(
            f"v2 ONNX action output must have shape [B, 23]; got {shape}"
        )


def _validate_manifest(
    checkpoint: Path,
    manifest_path: Path,
    actual_inputs: dict[str, list[int | str]],
    expected_contract: dict[str, Any],
) -> dict[str, Any]:
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Missing v2 ABI manifest {manifest_path}; generate it with "
            "scripts/write_g1_lowlevel_receding_v2_manifest.py"
        )
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    if payload.get("contract") != expected_contract:
        raise ValueError("v2 ABI manifest contract does not match repository contract")
    if payload.get("onnx_file") != checkpoint.name:
        raise ValueError(
            f"v2 ABI manifest names {payload.get('onnx_file')!r}, "
            f"not {checkpoint.name!r}"
        )
    digest = _sha256(checkpoint)
    if payload.get("onnx_sha256") != digest:
        raise ValueError("v2 ONNX hash does not match its ABI manifest")
    if payload.get("validated_onnx_inputs") != actual_inputs:
        raise ValueError("v2 ONNX inputs changed after its ABI manifest was written")
    return payload


def validate_v2_deployment(
    checkpoint: Path,
    *,
    manifest_path: Path | None = None,
) -> dict[str, Any]:
    checkpoint = checkpoint.expanduser().resolve()
    if not checkpoint.is_file() or checkpoint.suffix.lower() != ".onnx":
        raise FileNotFoundError(f"Expected an exported v2 ONNX checkpoint: {checkpoint}")

    config_path = resolve_training_config(checkpoint)
    config = OmegaConf.load(config_path)
    validate_training_config(config)
    tracker_horizon = int(OmegaConf.select(config, "obs.future_ref_steps"))
    contract = contract_for_tracker_horizon(tracker_horizon)
    actor_type = str(OmegaConf.select(config, "algo.config.module_dict.actor.type"))
    if actor_type != "Transformer":
        raise ValueError(f"v2 deployment requires Transformer actor, got {actor_type!r}")
    fps = float(OmegaConf.select(config, "simulator.config.sim.fps"))
    decimation = int(
        OmegaConf.select(config, "simulator.config.sim.control_decimation")
    )
    validate_control_dt(decimation / fps)

    hardware_ankle_limits = bool(
        OmegaConf.select(config, "robot.control.hardware_ankle_limits", default=False)
    ) or uses_configured_native_ankle_caps(config.robot)

    actual_inputs = inspect_onnx_inputs(checkpoint)
    validate_onnx_inputs(actual_inputs, tracker_horizon)
    outputs = inspect_onnx_outputs(checkpoint)
    validate_onnx_outputs(outputs)
    effective_manifest = (
        manifest_path.expanduser().resolve()
        if manifest_path is not None
        else checkpoint.with_suffix(checkpoint.suffix + ".abi.json")
    )
    _validate_manifest(
        checkpoint,
        effective_manifest,
        actual_inputs,
        contract.to_dict(),
    )
    return {
        "lowlevel_policy_abi": contract.lowlevel_policy_abi,
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": _sha256(checkpoint),
        "config": str(config_path),
        "manifest": str(effective_manifest),
        "onnx_inputs": actual_inputs,
        "onnx_outputs": outputs,
        "reference_dt_s": contract.reference_dt_s,
        "tracker_window_horizon": contract.tracker_window_horizon,
        "tracker_window_includes_current": contract.tracker_window_includes_current,
        "tracker_reference_offsets_s": contract.to_dict()[
            "tracker_reference_offsets_s"
        ],
        "deployment_motion_time_advance": False,
        # Legacy flag now configures native actuator force caps only. It must
        # not re-enable the removed roll-target or duplicate torque clipping.
        "hardware_ankle_limits": hardware_ankle_limits,
        "hardware_ankle_contract": (
            {
                "roll_target_limit_rad": None,
                "native_position_target_limits_preserved": True,
                "extra_torque_clipping": False,
                "effort_limit_source": "native_actuator_forcerange",
                "roll_effort_limit_nm": ANKLE_EFFORT_NM["ankle_roll"],
                "pitch_effort_limit_nm": ANKLE_EFFORT_NM["ankle_pitch"],
                "policy_action_scale_source": "robot.dof_effort_limit_list",
            }
            if hardware_ankle_limits
            else None
        ),
        "simulation_rollout_contract": {
            "profile": TRAINING_ALIGNED_ROLLOUT_PROFILE,
            "sim_fps": TRAINING_ALIGNED_SIM_FPS,
            "control_decimation": TRAINING_ALIGNED_CONTROL_DECIMATION,
            "control_dt_s": (
                TRAINING_ALIGNED_CONTROL_DECIMATION
                / TRAINING_ALIGNED_SIM_FPS
            ),
            "hardware_ankle_limits_enabled": hardware_ankle_limits,
            "disable_nativeccd": DIGUA_PHYSICS_PREVIEW_DISABLE_NATIVECCD,
            "mujoco": dict(DIGUA_PREVIEW_MUJOCO_CONTRACT),
            "policy_control_gains_source": "checkpoint",
            "motion_time_advance_enabled": False,
            "lowlevel_ort_intra_op_threads": 8,
            "lowlevel_ort_inter_op_threads": 1,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()
    result = validate_v2_deployment(args.checkpoint, manifest_path=args.manifest)
    if not args.quiet:
        print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
