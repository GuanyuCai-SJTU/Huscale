"""Renderer-free MuJoCo trajectory capture for deterministic offline replay."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import json
import os
from pathlib import Path
import re
from typing import Any

import mujoco
import numpy as np


def _as_bool(value: object, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _config_value(cfg: object, dotted_path: str, default: object = None) -> object:
    current = cfg
    try:
        for key in dotted_path.split("."):
            if isinstance(current, dict):
                current = current[key]
            else:
                current = getattr(current, key)
        return current
    except (AttributeError, KeyError, TypeError):
        return default


def _safe_name(value: object, fallback: str = "mujoco") -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(value or "")).strip("_.-")
    return (cleaned or fallback)[:80]


@dataclass(frozen=True)
class ReplayArtifacts:
    trajectory_path: Path
    model_path: Path
    frame_count: int


class MujocoReplayRecorder:
    """Collect visual replay state without invoking a renderer in the control loop."""

    FORMAT_VERSION = 1

    def __init__(
        self,
        *,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        cfg: object,
        loaded_xml_path: str | Path,
    ) -> None:
        self.model = model
        self.data = data
        self.cfg = cfg
        self.loaded_xml_path = str(Path(loaded_xml_path).resolve())
        self.enabled = _as_bool(
            os.environ.get("MUJOCO_REPLAY_CAPTURE_ENABLED"),
            default=True,
        )
        self.output_path = self._resolve_output_path()
        self._finalized = False
        self._artifacts: ReplayArtifacts | None = None
        self._qpos: list[np.ndarray] = []
        self._reference_qpos: list[np.ndarray] = []
        self._qvel: list[np.ndarray] = []
        self._ctrl: list[np.ndarray] = []
        self._mocap_pos: list[np.ndarray] = []
        self._mocap_quat: list[np.ndarray] = []
        self._eq_active: list[np.ndarray] = []
        self._sim_time: list[float] = []
        self._control_step: list[int] = []
        self._reference_phase: list[float] = []
        self._stage: list[str] = []
        self._has_object: list[int] = []
        self._segment_attempt: list[int] = []
        self._reference_timing: list[list[float]] = []
        self._metadata_extensions: dict[str, Any] = {}

    def set_metadata_extension(self, key: str, value: Any) -> None:
        if self._finalized:
            return
        self._metadata_extensions[str(key)] = value

    def _resolve_output_path(self) -> Path:
        explicit = str(os.environ.get("MUJOCO_REPLAY_OUTPUT_PATH", "")).strip()
        if explicit:
            output_path = Path(explicit).expanduser()
            if not output_path.is_absolute():
                output_path = (Path.cwd() / output_path).resolve()
            return output_path.with_suffix(".npz")

        output_dir = Path(
            os.environ.get("MUJOCO_REPLAY_OUTPUT_DIR", "logs_eval/replays")
        ).expanduser()
        if not output_dir.is_absolute():
            output_dir = (Path.cwd() / output_dir).resolve()
        task_name = _safe_name(_config_value(self.cfg, "log_task_name", "mujoco"))
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        return output_dir / f"{task_name}_{timestamp}_{os.getpid()}.npz"

    @property
    def frame_count(self) -> int:
        return len(self._qpos)

    @property
    def finalized(self) -> bool:
        return self._finalized

    def capture(
        self,
        *,
        control_step: int,
        reference_phase: float,
        stage: str = "",
        has_object: bool = False,
        segment_attempt: int = 0,
        reference_qpos: np.ndarray | None = None,
        reference_timing: tuple[float, float, float, float] | None = None,
    ) -> None:
        if not self.enabled or self._finalized:
            return
        self._qpos.append(np.asarray(self.data.qpos, dtype=np.float32).copy())
        if reference_qpos is None:
            reference = np.full((self.model.nq,), np.nan, dtype=np.float32)
        else:
            reference = np.asarray(reference_qpos, dtype=np.float32).reshape(-1)
            if reference.shape != (self.model.nq,):
                raise ValueError(
                    "Reference qpos shape mismatch: "
                    f"got {reference.shape}, expected {(self.model.nq,)}"
                )
            reference = reference.copy()
        self._reference_qpos.append(reference)
        self._qvel.append(np.asarray(self.data.qvel, dtype=np.float32).copy())
        self._ctrl.append(np.asarray(self.data.ctrl, dtype=np.float32).copy())
        self._mocap_pos.append(np.asarray(self.data.mocap_pos, dtype=np.float32).copy())
        self._mocap_quat.append(np.asarray(self.data.mocap_quat, dtype=np.float32).copy())
        eq_active = getattr(self.data, "eq_active", np.zeros((self.model.neq,), dtype=np.uint8))
        self._eq_active.append(np.asarray(eq_active, dtype=np.uint8).copy())
        self._sim_time.append(float(self.data.time))
        self._control_step.append(int(control_step))
        self._reference_phase.append(float(reference_phase))
        self._stage.append(str(stage or "")[:96])
        self._has_object.append(int(bool(has_object)))
        self._segment_attempt.append(int(segment_attempt))
        self._reference_timing.append(
            list(reference_timing) if reference_timing is not None else [float("nan")] * 4
        )

    def _metadata(self, *, success: bool | None, reason: str) -> dict[str, Any]:
        camera = {
            key: float(_config_value(self.cfg, f"deploy.camera.{key}", default))
            for key, default in (
                ("lookat_x", 0.45),
                ("lookat_y", 0.0),
                ("lookat_z", 0.85),
                ("distance", 3.5),
                ("azimuth", 145.0),
                ("elevation", -12.0),
            )
        }
        metadata = {
            "format": "humanoidverse_mujoco_replay",
            "format_version": self.FORMAT_VERSION,
            "created_at": datetime.now().astimezone().isoformat(),
            "loaded_xml_path": self.loaded_xml_path,
            "model_file": self.output_path.with_suffix(".mjb").name,
            "scene_metadata_path": str(os.environ.get("SCENE_METADATA_PATH", "")),
            "task_name": str(_config_value(self.cfg, "log_task_name", "")),
            "control_dt": float(_config_value(self.cfg, "deploy.ctrl_dt", 0.02)),
            "nq": int(self.model.nq),
            "nv": int(self.model.nv),
            "nu": int(self.model.nu),
            "nmocap": int(self.model.nmocap),
            "neq": int(self.model.neq),
            "frame_count": self.frame_count,
            "success": success,
            "reason": str(reason),
            "camera": camera,
            "reference_timing_columns": [
                "display_reference_time_s", "policy_current_reference_time_s",
                "policy_reference_time_s", "policy_observation_sim_time_s",
            ],
            "lowlevel_policy_abi": _config_value(self.cfg, "obs.lowlevel_policy_abi", "legacy"),
            "motion_time_advance_enabled": _as_bool(
                _config_value(self.cfg, "domain_rand.motion_time_advance", False)
            ),
        }
        metadata.update(self._metadata_extensions)
        return metadata

    def finalize(
        self,
        *,
        success: bool | None = None,
        reason: str = "runtime_exit",
    ) -> ReplayArtifacts | None:
        if not self.enabled:
            return None
        if self._finalized:
            return self._artifacts
        if not self._qpos:
            self.capture(
                control_step=0,
                reference_phase=0.0,
                stage="initial",
                    has_object=False,
                    segment_attempt=0,
            )

        output_path = self.output_path
        model_path = output_path.with_suffix(".mjb")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        token = f".{os.getpid()}.part"
        trajectory_temp = output_path.with_name(output_path.name + token)
        model_temp = model_path.with_name(model_path.name + token)
        metadata = self._metadata(success=success, reason=reason)

        try:
            mujoco.mj_saveModel(self.model, str(model_temp), None)
            with trajectory_temp.open("wb") as stream:
                np.savez_compressed(
                    stream,
                    metadata_json=np.asarray(json.dumps(metadata, sort_keys=True)),
                    qpos=np.stack(self._qpos),
                    reference_qpos=np.stack(self._reference_qpos),
                    qvel=np.stack(self._qvel),
                    ctrl=np.stack(self._ctrl),
                    mocap_pos=np.stack(self._mocap_pos),
                    mocap_quat=np.stack(self._mocap_quat),
                    eq_active=np.stack(self._eq_active),
                    sim_time=np.asarray(self._sim_time, dtype=np.float64),
                    control_step=np.asarray(self._control_step, dtype=np.int64),
                    reference_phase=np.asarray(self._reference_phase, dtype=np.float32),
                    reference_timing=np.asarray(self._reference_timing, dtype=np.float64),
                    stage=np.asarray(self._stage, dtype="U96"),
                    has_object=np.asarray(self._has_object, dtype=np.uint8),
                    segment_attempt=np.asarray(
                        self._segment_attempt, dtype=np.int16
                    ),
                )
            os.replace(model_temp, model_path)
            os.replace(trajectory_temp, output_path)
        except Exception:
            for temporary_path in (trajectory_temp, model_temp):
                try:
                    temporary_path.unlink()
                except FileNotFoundError:
                    pass
            raise

        self._finalized = True
        self._artifacts = ReplayArtifacts(output_path, model_path, self.frame_count)
        return self._artifacts
