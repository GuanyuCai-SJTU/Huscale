#!/usr/bin/env python3
"""Render synchronized ego RGB from the exact recorded MuJoCo replay.

This separates physical rollout from rendering. Select an OpenGL backend per shard.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import tempfile
import time
from typing import Any

from scripts import check_runtime as runtime


def _export_rgb_video(attempt: Path, images: np.ndarray, metadata: dict[str, Any]) -> None:
    if os.environ.get('G1_RGB_EXPORT_MP4') != '1':
        return
    import imageio.v2 as imageio
    destination = attempt / 'ego_rgb.mp4'
    fd, name = tempfile.mkstemp(prefix='.ego_rgb_', suffix='.mp4', dir=attempt)
    os.close(fd)
    temporary = Path(name)
    try:
        with imageio.get_writer(
            str(temporary), fps=50, codec='libx264', quality=None,
            macro_block_size=1, pixelformat='yuv420p',
            ffmpeg_params=['-crf', '23', '-preset', 'veryfast', '-maxrate', '2M',
                           '-bufsize', '4M', '-movflags', '+faststart', '-threads', '1'],
        ) as writer:
            for frame in images:
                writer.append_data(frame)
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()
    metadata.update(ego_rgb_video='ego_rgb.mp4', ego_rgb_video_fps=50,
                    ego_rgb_video_frames=int(len(images)),
                    ego_rgb_video_role='playable_preview_training_rgb_stays_lossless_npz')


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", delete=False
    ) as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
        temporary = Path(handle.name)
    os.replace(temporary, path)


def _rollout_pair(attempt: Path) -> tuple[Path, Path]:
    metadata_paths = sorted((attempt / "rollout").glob("*.json"))
    if len(metadata_paths) != 1:
        raise RuntimeError(
            f"Expected exactly one rollout metadata file in {attempt}, got {len(metadata_paths)}"
        )
    metadata_path = metadata_paths[0]
    rollout_path = metadata_path.with_suffix(".npz")
    if not rollout_path.is_file():
        raise FileNotFoundError(rollout_path)
    return metadata_path, rollout_path


def _frame_valid(frame: np.ndarray) -> tuple[bool, str]:
    import numpy as np
    if frame.ndim != 3 or frame.shape[-1] != 3 or frame.dtype != np.uint8:
        return False, f"shape/dtype={frame.shape}/{frame.dtype}"
    pixels = frame.astype(np.float32, copy=False)
    mean = float(pixels.mean())
    if mean < 1.0:
        return False, f"near-black mean={mean:.3f}"
    total_variation = float(
        np.abs(pixels[:, 1:] - pixels[:, :-1]).mean()
        + np.abs(pixels[1:] - pixels[:-1]).mean()
    )
    if total_variation > 50.0:
        return False, f"readback corruption tv={total_variation:.2f}"
    return True, f"mean={mean:.2f},tv={total_variation:.2f}"


def _already_augmented(metadata: dict[str, Any], rollout_path: Path, *, width=None, height=None) -> bool:
    if metadata.get("contains_real_ego_rgb") is not True:
        return False
    if (width is not None or height is not None) and metadata.get("rgb_storage_codec") != "npz_zip_lzma_lossless":
        return False
    try:
        import numpy as np
        with np.load(rollout_path, allow_pickle=False) as archive:
            images = archive["image_ego_view"]
            return (
                images.ndim == 4
                and images.shape[-1] == 3
                and images.dtype == np.uint8
                and int(images.shape[0]) == int(metadata.get("num_steps", -1))
                and (width is None or images.shape[2] == width)
                and (height is None or images.shape[1] == height)
            )
    except (OSError, KeyError, ValueError):
        return False


def render_attempt(attempt: Path, *, width: int, height: int, retries: int) -> dict[str, Any]:
    import mujoco
    import numpy as np
    from scripts.lossless_training_npz import save_training_npz
    attempt = attempt.resolve()
    metadata_path, rollout_path = _rollout_pair(attempt)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if _already_augmented(metadata, rollout_path, width=width, height=height):
        if os.environ.get('G1_RGB_EXPORT_MP4') == '1' and not (attempt / 'ego_rgb.mp4').is_file():
            with np.load(rollout_path, allow_pickle=False) as archive:
                _export_rgb_video(attempt, archive['image_ego_view'], metadata)
            _atomic_json(metadata_path, metadata)
        return {"attempt": str(attempt), "status": "skipped_existing"}

    replay_path = attempt / "actual_replay.npz"
    model_path = attempt / "actual_replay.mjb"
    if not replay_path.is_file() or not model_path.is_file():
        raise FileNotFoundError(f"Missing actual replay pair in {attempt}")
    num_steps = int(metadata.get("num_steps", 0))
    if num_steps <= 0:
        raise ValueError(f"Invalid num_steps={num_steps} in {metadata_path}")

    with np.load(replay_path, allow_pickle=False) as replay:
        qpos = np.asarray(replay["qpos"][:num_steps], dtype=np.float64)
        sim_time = (
            np.asarray(replay["sim_time"][:num_steps], dtype=np.float64)
            if "sim_time" in replay.files
            else None
        )
        mocap_pos = (
            np.asarray(replay["mocap_pos"][:num_steps], dtype=np.float64)
            if "mocap_pos" in replay.files
            else None
        )
        mocap_quat = (
            np.asarray(replay["mocap_quat"][:num_steps], dtype=np.float64)
            if "mocap_quat" in replay.files
            else None
        )
    if qpos.shape[0] != num_steps:
        raise ValueError(f"Replay has {qpos.shape[0]} qpos rows, expected {num_steps}")

    model = mujoco.MjModel.from_binary_path(str(model_path))
    data = mujoco.MjData(model)
    if qpos.shape[1] != model.nq:
        raise ValueError(f"Replay qpos width {qpos.shape[1]} != model.nq {model.nq}")
    images = np.empty((num_steps, height, width, 3), dtype=np.uint8)
    bad_frame_retries = 0
    render_started = time.monotonic()
    with mujoco.Renderer(model, height=height, width=width) as renderer:
        for index in range(num_steps):
            data.qpos[:] = qpos[index]
            if sim_time is not None:
                data.time = float(sim_time[index])
            if model.nmocap and mocap_pos is not None and mocap_quat is not None:
                data.mocap_pos[:] = mocap_pos[index]
                data.mocap_quat[:] = mocap_quat[index]
            mujoco.mj_forward(model, data)
            last_reason = "render did not run"
            for attempt_index in range(retries + 1):
                renderer.update_scene(data, camera="groot_ego_view")
                frame = np.asarray(renderer.render(), dtype=np.uint8).copy()
                valid, last_reason = _frame_valid(frame)
                if valid:
                    images[index] = frame
                    bad_frame_retries += attempt_index
                    break
            else:
                raise RuntimeError(f"Invalid RGB at frame {index}: {last_reason}")
            if (index + 1) % 250 == 0 or index + 1 == num_steps:
                print(json.dumps({'attempt': str(attempt), 'stage': 'native_rgb_render',
                                  'rendered_frames': index + 1, 'total_frames': num_steps,
                                  'elapsed_s': round(time.monotonic() - render_started, 3)}), flush=True)

    native_render_s = time.monotonic() - render_started
    _export_rgb_video(attempt, images, metadata)

    with np.load(rollout_path, allow_pickle=False) as archive:
        arrays = {key: np.asarray(archive[key]) for key in archive.files if key != "image_ego_view"}
    for key, value in arrays.items():
        if value.ndim and int(value.shape[0]) != num_steps:
            raise ValueError(f"Rollout field {key} has {value.shape[0]} rows, expected {num_steps}")
    arrays["image_ego_view"] = images
    compression_started = time.monotonic()
    print(json.dumps({'attempt': str(attempt), 'stage': 'lossless_npz_compression',
                      'num_steps': num_steps, 'native_render_s': native_render_s}), flush=True)
    with tempfile.NamedTemporaryFile(
        mode="w+b", dir=rollout_path.parent, prefix=f".{rollout_path.name}.", delete=False
    ) as handle:
        save_training_npz(handle, arrays)
        temporary_rollout = Path(handle.name)
    os.replace(temporary_rollout, rollout_path)
    compression_s = time.monotonic() - compression_started

    shape = [num_steps, height, width, 3]
    metadata.update(
        {
            "contains_real_ego_rgb": True,
            "recording_mode": "offline_actual_replay_ego_rgb",
            "inline_ego_render_enabled": False,
            "offline_render_required": False,
            "ego_camera_name": "groot_ego_view",
            "rgb_storage_codec": "npz_zip_lzma_lossless",
            "rgb_camera_count": 1,
            "ego_rgb_render_provenance": {
                "schema": "g1_offline_actual_replay_ego_rgb_v1",
                "rendered_at": datetime.now().astimezone().isoformat(),
                "model_source": str(model_path),
                "state_source": str(replay_path),
                "alignment": "rollout_frame_i_equals_actual_replay_qpos_i",
                "width": width,
                "height": height,
                "bad_frame_retries": bad_frame_retries,
            },
        }
    )
    for field_name in ("fields", "array_shapes"):
        fields = metadata.get(field_name)
        if isinstance(fields, dict):
            fields["image_ego_view"] = shape
    _atomic_json(metadata_path, metadata)
    return {
        "attempt": str(attempt),
        "status": "augmented",
        "num_steps": num_steps,
        "image_shape": shape,
        "bad_frame_retries": bad_frame_retries,
        "native_render_s": native_render_s,
        "lossless_npz_compression_s": compression_s,
    }


def _manifest_attempts(manifest_path: Path) -> list[Path]:
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    rows = payload.get("results") or payload.get("jobs") or []
    attempts = []
    for row in rows:
        output_dir = row.get("output_dir")
        if (
            output_dir
            and row.get("verified_task_success") is True
            and Path(output_dir, "rollout").is_dir()
        ):
            attempts.append(Path(output_dir))
    return sorted(set(attempts))


def refresh_manifest(manifest_path: Path) -> dict[str, Any]:
    from scripts.collect_g1_interactive_task_rollouts import (
        _atomic_write_json,
        classify_attempt,
        summarize_batch_performance,
    )

    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    refreshed = []
    for row in payload.get("results", []):
        if row.get("verified_task_success") is not True:
            refreshed.append(dict(row))
            continue
        output_dir = Path(row["output_dir"])
        returncode = int(row.get("evidence", {}).get("returncode", 0))
        status, data_collected, evidence = classify_attempt(
            returncode=returncode, output_dir=output_dir, require_ego_rgb=True
        )
        updated = dict(row)
        updated.update(
            {
                "status": status,
                "data_collected": data_collected,
                "verified_task_success": status == "verified_success",
                "capture_ego_rgb": bool(evidence.get("contains_real_ego_rgb", False)),
                "evidence": evidence,
                "simulated_data_s": float(evidence.get("num_steps") or 0) / 50.0,
            }
        )
        refreshed.append(updated)
        _atomic_write_json(output_dir / "batch_attempt.json", updated)
    collected = [row for row in refreshed if row.get("data_collected") is True]
    verified = [row for row in refreshed if row.get("verified_task_success") is True]
    failed = [row for row in refreshed if row.get("data_collected") is not True]
    payload.update(
        {
            "status": "completed" if not failed else "partial" if collected else "failed",
            "capture_ego_rgb": True,
            "render_provider": "MuJoCo EGL GPU offline from exact actual replay",
            "gpu_workloads": sorted(set(payload.get("gpu_workloads", [])) | {"offline_ego_rgb_egl"}),
            "offline_ego_rgb_augmentation": {
                "schema": "g1_offline_actual_replay_ego_rgb_v1",
                "refreshed_at": datetime.now().astimezone().isoformat(),
            },
            "num_jobs": len(refreshed),
            "num_data_collected": len(collected),
            "num_verified_task_success": len(verified),
            "num_failed": len(failed),
            "results": sorted(refreshed, key=lambda row: int(row["index"])),
        }
    )
    payload["performance"] = summarize_batch_performance(
        payload["results"], elapsed_s=float(payload.get("elapsed_s", 0.0))
    )
    _atomic_write_json(manifest_path, payload)
    return {
        "manifest": str(manifest_path),
        "jobs": len(refreshed),
        "data_collected": len(collected),
        "verified_task_success": len(verified),
        "failed": len(failed),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--height", type=int, default=320)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--refresh-manifest", action="store_true")
    parser.add_argument("--gl", choices=runtime.BACKENDS, help="OpenGL backend; default auto")
    parser.add_argument("--cpu-render", action="store_true", help="Require software renderer")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    manifest = args.manifest.expanduser().resolve()
    if not manifest.is_file():
        return runtime.report_error(runtime.Issue('HS_INPUT', f'Batch manifest not found: {manifest}.',
                                                   'Use physics/batch_manifest.json from a collection run.'))
    if args.refresh_manifest:
        runtime.apply_render_env(runtime.configure_env(os.environ.copy(), 'disable'))
        print(json.dumps(refresh_manifest(manifest), ensure_ascii=False))
        return 0
    if args.width <= 0 or args.height <= 0 or args.retries < 0:
        raise ValueError("width/height must be positive and retries non-negative")
    if args.shard_count <= 0 or not 0 <= args.shard_index < args.shard_count:
        raise ValueError("Require 0 <= shard-index < shard-count")
    try:
        attempts = _manifest_attempts(manifest)
        if not attempts:
            raise runtime.RuntimeCheckError(runtime.Issue('HS_INPUT', 'No rollout directories found in this manifest.',
                                                          'Collect episodes first, or use a manifest whose paths exist in this checkout.'))
        runtime.require_base('rgb')
        report, env = runtime.select_renderer(runtime.requested_backend(args.gl), cpu_only=args.cpu_render)
        if env.get('G1_RGB_EXPORT_MP4') == '1':
            runtime.check_ffmpeg(env)
        runtime.apply_render_env(env)
        runtime.report_render(report)
    except runtime.RuntimeCheckError as error:
        return runtime.report_error(error)
    except (ValueError, OSError) as error:
        return runtime.report_error(runtime.Issue('HS_INPUT', f'Invalid batch manifest: {manifest}.',
                                                   'Use a complete, readable batch manifest from a collection run.', str(error)))
    selected = attempts[args.shard_index :: args.shard_count]
    failures = 0
    for attempt in selected:
        try:
            result = render_attempt(
                attempt, width=args.width, height=args.height, retries=args.retries
            )
        except Exception as exc:  # noqa: BLE001
            result = {"attempt": str(attempt), "status": "failed", "code": "HS_REPLAY", "error": str(exc),
                      "hint": "Keep the original replay, model and rollout files together. See " + runtime.DOC}
            failures += 1
        print(json.dumps(result, ensure_ascii=False), flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
