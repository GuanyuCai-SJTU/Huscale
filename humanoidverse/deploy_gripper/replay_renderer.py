"""Offline video rendering for trajectories produced by ``mujoco_replay``."""

from __future__ import annotations

from dataclasses import dataclass
import copy
import json
import os
from pathlib import Path
from typing import Any
import warnings
import xml.etree.ElementTree as ET

if (backend := os.environ.setdefault("MUJOCO_GL", "egl")) in ("egl", "osmesa"):
    os.environ.setdefault("PYOPENGL_PLATFORM", backend)

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont


EGO_CAMERA_NAME = "groot_ego_view"


@dataclass(frozen=True)
class ReplayRenderResult:
    input_path: Path
    output_path: Path
    source_frames: int
    rendered_frames: int
    fps: int
    width: int
    height: int
    duration_s: float
    success: bool | None


def _read_capture(capture_path: Path) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    with np.load(capture_path, allow_pickle=False) as payload:
        metadata = json.loads(str(payload["metadata_json"].item()))
        arrays = {name: payload[name].copy() for name in payload.files if name != "metadata_json"}
    if metadata.get("format") != "humanoidverse_mujoco_replay":
        raise ValueError(f"Unsupported replay format in {capture_path}")
    if int(metadata.get("format_version", -1)) != 1:
        raise ValueError(f"Unsupported replay version: {metadata.get('format_version')}")
    return metadata, arrays


def _resolve_model_path(capture_path: Path, metadata: dict[str, Any]) -> Path:
    model_file = str(metadata.get("model_file", "")).strip()
    model_path = capture_path.with_suffix(".mjb") if not model_file else capture_path.parent / model_file
    if not model_path.is_file():
        raise FileNotFoundError(f"Replay model not found: {model_path}")
    return model_path


def _load_replay_model(
    capture_path: Path,
    metadata: dict[str, Any],
    *,
    require_ego_camera: bool,
) -> mujoco.MjModel:
    """Load the recorded model and add a visual-only G1 ego camera if needed."""

    model = mujoco.MjModel.from_binary_path(
        str(_resolve_model_path(capture_path, metadata))
    )
    if not require_ego_camera or mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_CAMERA, EGO_CAMERA_NAME
    ) >= 0:
        return model
    source_xml = Path(str(metadata.get("loaded_xml_path", ""))).expanduser()
    if not source_xml.is_file():
        warnings.warn(
            "Replay has no ego camera and its source XML is unavailable; "
            "the right panel will fall back to a second third-person view."
        )
        return model
    try:
        root = ET.parse(source_xml).getroot()
        torso = next(
            body
            for body in root.iter("body")
            if body.attrib.get("name") == "torso_link"
        )
        for existing in list(torso.findall(f"camera[@name='{EGO_CAMERA_NAME}']")):
            torso.remove(existing)
        ET.SubElement(
            torso,
            "camera",
            {
                "name": EGO_CAMERA_NAME,
                "pos": "0.05 0 0.38",
                "xyaxes": "0 -1 0 0.258819 0 0.965926",
                "fovy": "90",
            },
        )
        augmented = mujoco.MjModel.from_xml_string(
            ET.tostring(root, encoding="unicode")
        )
        if (augmented.nq, augmented.nv, augmented.nu) != (
            model.nq,
            model.nv,
            model.nu,
        ):
            raise ValueError("augmented replay model changed the physics ABI")
        return augmented
    except Exception as exc:
        warnings.warn(
            f"Could not add the visual-only ego camera ({exc}); the right "
            "panel will fall back to a second third-person view."
        )
        return model


def _font(size: int) -> ImageFont.ImageFont:
    try:
        return ImageFont.truetype("DejaVuSans-Bold.ttf", size)
    except OSError:
        return ImageFont.load_default()


def _overlay_frame(
    frame: np.ndarray,
    *,
    task_name: str,
    stage: str,
    has_object: bool,
    sim_time: float,
    success: bool | None,
    is_last: bool,
    has_reference_ghost: bool,
) -> np.ndarray:
    image = Image.fromarray(frame)
    draw = ImageDraw.Draw(image, "RGBA")
    font = _font(max(13, min(frame.shape[:2]) // 28))
    small_font = _font(max(11, min(frame.shape[:2]) // 36))
    draw.rectangle((0, 0, frame.shape[1], 64), fill=(0, 0, 0, 155))
    title = task_name or "G1 MuJoCo replay"
    draw.text((14, 8), title, font=font, fill=(255, 255, 255, 255))
    status = f"stage={stage or 'runtime'}  object={'yes' if has_object else 'no'}  t={sim_time:.2f}s"
    draw.text((14, 37), status, font=small_font, fill=(220, 232, 245, 255))
    if has_reference_ghost:
        legend = "ACTUAL: solid white  |  REF: translucent cyan"
        bbox = draw.textbbox((0, 0), legend, font=small_font)
        legend_width = bbox[2] - bbox[0]
        legend_x = max(14, frame.shape[1] - legend_width - 18)
        draw.text(
            (legend_x, 37),
            legend,
            font=small_font,
            fill=(105, 230, 255, 255),
        )
    if is_last and success is not None:
        label = "SUCCESS" if success else "FAILED"
        color = (44, 205, 112, 225) if success else (230, 70, 70, 225)
        bbox = draw.textbbox((0, 0), label, font=font)
        text_width = bbox[2] - bbox[0]
        draw.rounded_rectangle(
            (frame.shape[1] - text_width - 38, 10, frame.shape[1] - 12, 48),
            radius=8,
            fill=color,
        )
        draw.text(
            (frame.shape[1] - text_width - 25, 15),
            label,
            font=font,
            fill=(255, 255, 255, 255),
        )
    return np.asarray(image)


def _overlay_view_labels(
    frame: np.ndarray,
    *,
    left_label: str,
    right_label: str,
) -> np.ndarray:
    """Label the two panels without obscuring the task-status overlay."""
    image = Image.fromarray(frame)
    draw = ImageDraw.Draw(image, "RGBA")
    font = _font(max(11, min(frame.shape[:2]) // 36))
    split_x = frame.shape[1] // 2
    for x, label in ((12, left_label), (split_x + 12, right_label)):
        bbox = draw.textbbox((0, 0), label, font=font)
        width = bbox[2] - bbox[0]
        draw.rounded_rectangle(
            (x - 5, frame.shape[0] - 34, x + width + 7, frame.shape[0] - 8),
            radius=5,
            fill=(0, 0, 0, 145),
        )
        draw.text((x, frame.shape[0] - 31), label, font=font, fill=(255, 255, 255, 255))
    return np.asarray(image)


def _sample_indices(sim_time: np.ndarray, *, fps: int, speed: float) -> np.ndarray:
    if sim_time.size <= 1:
        return np.zeros((1,), dtype=np.int64)
    relative_time = np.maximum.accumulate(sim_time.astype(np.float64) - float(sim_time[0]))
    duration = float(relative_time[-1]) / speed
    output_time = np.arange(0.0, duration + 0.5 / fps, 1.0 / fps, dtype=np.float64)
    source_time = output_time * speed
    right = np.searchsorted(relative_time, source_time, side="left")
    right = np.clip(right, 0, relative_time.size - 1)
    left = np.maximum(0, right - 1)
    choose_left = np.abs(relative_time[left] - source_time) <= np.abs(relative_time[right] - source_time)
    return np.where(choose_left, left, right).astype(np.int64)


def _robot_body_ids(model: mujoco.MjModel) -> set[int]:
    """Return the pelvis subtree so a reference ghost never duplicates task assets."""

    pelvis_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    if pelvis_id < 0:
        return set(range(1, int(model.nbody)))
    result: set[int] = set()
    for body_id in range(1, int(model.nbody)):
        ancestor = body_id
        while ancestor > 0:
            if ancestor == pelvis_id:
                result.add(body_id)
                break
            ancestor = int(model.body_parentid[ancestor])
    return result


def _make_reference_ghost(
    model: mujoco.MjModel,
    *,
    rgba: tuple[float, float, float, float] = (0.0, 0.82, 1.0, 0.34),
) -> tuple[mujoco.MjModel, mujoco.MjData, mujoco.MjvOption, mujoco.MjvPerturb]:
    ghost_model = copy.deepcopy(model)
    robot_body_ids = _robot_body_ids(ghost_model)
    for geom_id in range(int(ghost_model.ngeom)):
        body_id = int(ghost_model.geom_bodyid[geom_id])
        ghost_model.geom_rgba[geom_id] = (
            np.asarray(rgba, dtype=np.float32)
            if body_id in robot_body_ids
            else np.zeros((4,), dtype=np.float32)
        )
    return (
        ghost_model,
        mujoco.MjData(ghost_model),
        mujoco.MjvOption(),
        mujoco.MjvPerturb(),
    )


def _append_reference_ghost(
    scene: mujoco.MjvScene,
    *,
    reference_qpos: np.ndarray,
    ghost_model: mujoco.MjModel,
    ghost_data: mujoco.MjData,
    ghost_option: mujoco.MjvOption,
    ghost_perturb: mujoco.MjvPerturb,
) -> bool:
    qpos = np.asarray(reference_qpos, dtype=np.float64).reshape(-1)
    if qpos.shape != ghost_data.qpos.shape or not np.isfinite(qpos).all():
        return False
    ghost_data.qpos[:] = qpos
    mujoco.mj_forward(ghost_model, ghost_data)
    mujoco.mjv_addGeoms(
        ghost_model,
        ghost_data,
        ghost_option,
        ghost_perturb,
        mujoco.mjtCatBit.mjCAT_DYNAMIC.value,
        scene,
    )
    return True


def render_replay(
    capture_path: str | Path,
    output_path: str | Path,
    *,
    fps: int = 20,
    width: int = 960,
    height: int = 540,
    speed: float = 1.0,
    dynamic_camera: bool = True,
    overlay: bool = True,
    max_frames: int | None = None,
    start_frame: int = 0,
    end_frame: int | None = None,
    camera_azimuth: float | None = None,
    camera_azimuth_after: float | None = None,
    camera_switch_x: float = 1.0,
    camera_elevation: float | None = None,
    camera_distance: float | None = None,
    camera_follow_heading_offset_deg: float | None = None,
    camera_lookahead_m: float = 0.35,
    camera_target_body: str | None = None,
    dual_view: bool = False,
    secondary_camera_name: str | None = None,
    secondary_camera_azimuth: float = 35.0,
    secondary_camera_azimuth_after: float | None = None,
    secondary_camera_elevation: float | None = None,
    secondary_camera_distance: float | None = None,
    reference_ghost: bool = False,
) -> ReplayRenderResult:
    capture_path = Path(capture_path).expanduser().resolve()
    output_path = Path(output_path).expanduser().resolve()
    if fps <= 0 or width <= 0 or height <= 0 or speed <= 0:
        raise ValueError("fps, width, height, and speed must be positive")
    if camera_follow_heading_offset_deg is not None and not np.isfinite(
        camera_follow_heading_offset_deg
    ):
        raise ValueError("camera_follow_heading_offset_deg must be finite")
    if not np.isfinite(camera_lookahead_m) or camera_lookahead_m < 0.0:
        raise ValueError("camera_lookahead_m must be finite and non-negative")
    width -= width % 2
    height -= height % 2
    if dual_view and width < 4:
        raise ValueError("dual-view output width must be at least 4 pixels")
    if dual_view:
        width -= width % 4
    metadata, arrays = _read_capture(capture_path)
    qpos = arrays["qpos"]
    reference_qpos = arrays.get("reference_qpos")
    qvel = arrays["qvel"]
    ctrl = arrays["ctrl"]
    sim_time = arrays["sim_time"]
    if qpos.ndim != 2 or qpos.shape[0] == 0:
        raise ValueError("Replay contains no qpos frames")
    if reference_ghost:
        if reference_qpos is None:
            raise ValueError(
                "Reference ghost requested but replay has no reference_qpos frames"
            )
        if reference_qpos.shape != qpos.shape:
            raise ValueError(
                "Replay reference_qpos shape mismatch: "
                f"got {reference_qpos.shape}, expected {qpos.shape}"
            )
    frame_start = max(0, int(start_frame))
    frame_end = qpos.shape[0] if end_frame is None else min(
        qpos.shape[0], int(end_frame)
    )
    if frame_start >= frame_end:
        raise ValueError(
            f"Empty replay render range: [{frame_start}, {frame_end})"
        )
    requested_secondary = (secondary_camera_name or "").strip()
    model = _load_replay_model(
        capture_path,
        metadata,
        require_ego_camera=(dual_view and requested_secondary.lower() == "auto"),
    )
    requested_target_body = str(camera_target_body or "").strip()
    target_body_id = -1
    if requested_target_body:
        target_body_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_BODY, requested_target_body
        )
        if target_body_id < 0:
            raise ValueError(
                f"Replay model has no camera target body {requested_target_body!r}"
            )
    if qpos.shape[1] != model.nq or qvel.shape[1] != model.nv or ctrl.shape[1] != model.nu:
        raise ValueError(
            f"Replay/model shape mismatch: qpos={qpos.shape}, qvel={qvel.shape}, "
            f"ctrl={ctrl.shape}, model={(model.nq, model.nv, model.nu)}"
        )

    # Compiled scenes often retain MuJoCo's small default offscreen buffer.
    # Offline export is allowed to enlarge this visual-only capacity because
    # physics has already finished and all replay state comes from the capture.
    panel_width = width // 2 if dual_view else width
    panel_width -= panel_width % 2
    model.vis.global_.offwidth = max(int(model.vis.global_.offwidth), int(panel_width))
    model.vis.global_.offheight = max(int(model.vis.global_.offheight), int(height))

    indices = (
        _sample_indices(
            sim_time[frame_start:frame_end], fps=fps, speed=speed
        )
        + frame_start
    )
    if max_frames is not None:
        indices = indices[: max(1, int(max_frames))]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, height=height, width=panel_width)
    ghost = _make_reference_ghost(model) if reference_ghost else None
    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultFreeCamera(model, camera)
    camera_cfg = metadata.get("camera", {})
    base_lookat = np.asarray(
        [
            float(camera_cfg.get("lookat_x", 0.45)),
            float(camera_cfg.get("lookat_y", 0.0)),
            float(camera_cfg.get("lookat_z", 0.85)),
        ],
        dtype=np.float64,
    )
    camera.distance = float(
        camera_cfg.get("distance", 3.5)
        if camera_distance is None
        else camera_distance
    )
    camera.azimuth = float(
        camera_cfg.get("azimuth", 145.0)
        if camera_azimuth is None
        else camera_azimuth
    )
    camera.elevation = float(
        camera_cfg.get("elevation", -12.0)
        if camera_elevation is None
        else camera_elevation
    )
    secondary_camera = mujoco.MjvCamera()
    mujoco.mjv_defaultFreeCamera(model, secondary_camera)
    secondary_camera.distance = float(
        camera.distance if secondary_camera_distance is None else secondary_camera_distance
    )
    secondary_camera.azimuth = float(secondary_camera_azimuth)
    secondary_camera.elevation = float(
        camera.elevation
        if secondary_camera_elevation is None
        else secondary_camera_elevation
    )
    requested_secondary_name = requested_secondary
    if requested_secondary_name.lower() == "auto":
        requested_secondary_name = (
            EGO_CAMERA_NAME
            if mujoco.mj_name2id(
                model, mujoco.mjtObj.mjOBJ_CAMERA, EGO_CAMERA_NAME
            )
            >= 0
            else ""
        )
    if requested_secondary_name and mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_CAMERA, requested_secondary_name
    ) < 0:
        raise ValueError(
            f"Replay model has no camera named {requested_secondary_name!r}"
        )
    stages = arrays.get("stage", np.full((qpos.shape[0],), "", dtype="U1"))
    has_object = arrays.get("has_object", np.zeros((qpos.shape[0],), dtype=np.uint8))
    success = metadata.get("success")
    writer = imageio.get_writer(
        str(output_path),
        fps=fps,
        codec="libx264",
        quality=8,
        macro_block_size=2,
        ffmpeg_params=["-pix_fmt", "yuv420p", "-movflags", "+faststart"],
    )
    smoothed_follow_yaw_rad: float | None = None
    try:
        for output_index, source_index in enumerate(indices.tolist()):
            data.qpos[:] = qpos[source_index]
            data.qvel[:] = qvel[source_index]
            data.ctrl[:] = ctrl[source_index]
            if model.nmocap:
                data.mocap_pos[:] = arrays["mocap_pos"][source_index]
                data.mocap_quat[:] = arrays["mocap_quat"][source_index]
            if model.neq and hasattr(data, "eq_active"):
                data.eq_active[:] = arrays["eq_active"][source_index]
            data.time = float(sim_time[source_index])
            mujoco.mj_forward(model, data)
            camera.lookat[:] = base_lookat
            secondary_camera.lookat[:] = base_lookat
            if target_body_id >= 0:
                # Visual-only tracking camera for manipulation diagnostics.
                # The replay state and reference are never modified.
                camera.lookat[:] = data.xpos[target_body_id]
                secondary_camera.lookat[:] = data.xpos[target_body_id]
            elif dynamic_camera and model.nq >= 3:
                # Follow the floating base so long-range collection tasks stay
                # in frame from pickup through navigation and placement.
                # When requested, keep the primary view at a smooth robot-
                # relative rear-quarter angle instead of a fixed world angle.
                root_yaw_rad = float(
                    np.arctan2(
                        2.0
                        * (
                            float(data.qpos[3]) * float(data.qpos[6])
                            + float(data.qpos[4]) * float(data.qpos[5])
                        ),
                        1.0
                        - 2.0
                        * (
                            float(data.qpos[5]) ** 2
                            + float(data.qpos[6]) ** 2
                        ),
                    )
                ) if model.nq >= 7 else 0.0
                lookahead_x = float(camera_lookahead_m) * float(np.cos(root_yaw_rad))
                lookahead_y = float(camera_lookahead_m) * float(np.sin(root_yaw_rad))
                camera.lookat[0] = float(data.qpos[0] + lookahead_x)
                camera.lookat[1] = float(data.qpos[1] + lookahead_y)
                secondary_camera.lookat[0] = float(data.qpos[0] + lookahead_x)
                secondary_camera.lookat[1] = float(data.qpos[1] + lookahead_y)
                if camera_follow_heading_offset_deg is not None:
                    if smoothed_follow_yaw_rad is None:
                        smoothed_follow_yaw_rad = root_yaw_rad
                    else:
                        yaw_delta = float(
                            np.arctan2(
                                np.sin(root_yaw_rad - smoothed_follow_yaw_rad),
                                np.cos(root_yaw_rad - smoothed_follow_yaw_rad),
                            )
                        )
                        smoothed_follow_yaw_rad += 0.12 * yaw_delta
                    camera.azimuth = float(
                        np.degrees(smoothed_follow_yaw_rad)
                        + camera_follow_heading_offset_deg
                    )
                elif camera_azimuth_after is not None:
                    camera.azimuth = float(
                        camera_azimuth_after
                        if float(data.qpos[0]) >= float(camera_switch_x)
                        else (
                            camera_cfg.get("azimuth", 145.0)
                            if camera_azimuth is None
                            else camera_azimuth
                        )
                    )
                if secondary_camera_azimuth_after is not None:
                    secondary_camera.azimuth = float(
                        secondary_camera_azimuth_after
                        if float(data.qpos[0]) >= float(camera_switch_x)
                        else secondary_camera_azimuth
                    )
            renderer.update_scene(data, camera=camera)
            has_reference_ghost = False
            if ghost is not None:
                has_reference_ghost = _append_reference_ghost(
                    renderer.scene,
                    reference_qpos=reference_qpos[source_index],
                    ghost_model=ghost[0],
                    ghost_data=ghost[1],
                    ghost_option=ghost[2],
                    ghost_perturb=ghost[3],
                )
            frame = np.asarray(renderer.render(), dtype=np.uint8).copy()
            if dual_view:
                renderer.update_scene(
                    data,
                    camera=(
                        requested_secondary_name
                        if requested_secondary_name
                        else secondary_camera
                    ),
                )
                secondary_frame = np.asarray(renderer.render(), dtype=np.uint8).copy()
                frame = np.concatenate((frame, secondary_frame), axis=1)
            if overlay:
                frame = _overlay_frame(
                    frame,
                    task_name=str(metadata.get("task_name", "")),
                    stage=str(stages[source_index]),
                    has_object=bool(has_object[source_index]),
                    sim_time=float(sim_time[source_index] - sim_time[0]),
                    success=success,
                    is_last=output_index == len(indices) - 1,
                    has_reference_ghost=has_reference_ghost,
                )
                if dual_view:
                    frame = _overlay_view_labels(
                        frame,
                        left_label=(
                            "FOLLOW: ACTUAL + REF"
                            if has_reference_ghost
                            else "FOLLOW VIEW A"
                        ),
                        right_label=(
                            "EGO: ACTUAL"
                            if requested_secondary_name == EGO_CAMERA_NAME or str(requested_secondary_name).startswith("real_deploy_isaac_")
                            else "FOLLOW VIEW B"
                        ),
                    )
            writer.append_data(frame)
    finally:
        writer.close()
        renderer.close()

    duration_s = len(indices) / float(fps)
    return ReplayRenderResult(
        input_path=capture_path,
        output_path=output_path,
        source_frames=int(qpos.shape[0]),
        rendered_frames=int(len(indices)),
        fps=int(fps),
        width=int(width),
        height=int(height),
        duration_s=float(duration_s),
        success=success,
    )
