#!/usr/bin/env python3
"""Render a G1 MuJoCo state capture without running the controller."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import check_runtime as runtime


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path, help="Renderer-free .npz replay capture")
    parser.add_argument("--output", type=Path, default=None, help="Output MP4 path")
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--width", type=int, default=856)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--fixed-camera", action="store_true")
    parser.add_argument("--camera-azimuth", type=float, default=None)
    parser.add_argument("--camera-azimuth-after", type=float, default=None)
    parser.add_argument("--camera-switch-x", type=float, default=1.0)
    parser.add_argument("--camera-elevation", type=float, default=None)
    parser.add_argument("--camera-distance", type=float, default=None)
    parser.add_argument(
        "--camera-follow-heading-offset-deg",
        type=float,
        default=None,
        help=(
            "Keep the free camera at this azimuth offset from robot root yaw; "
            "with MuJoCo's free-camera convention, use about 45 or 315 degrees "
            "for a rear-quarter view."
        ),
    )
    parser.add_argument(
        "--camera-lookahead-m",
        type=float,
        default=0.35,
        help="Robot-heading-relative distance ahead of the root to center the view.",
    )
    parser.add_argument(
        "--camera-target-body",
        default=None,
        help="Track one named MuJoCo body with the free camera (visual-only).",
    )
    parser.add_argument(
        "--dual-view",
        action="store_true",
        help="Render two synchronized views side by side from the recorded state.",
    )
    parser.add_argument(
        "--secondary-camera-name",
        default=None,
        help="Named model camera for the right panel; use 'auto' for ego camera when present.",
    )
    parser.add_argument("--secondary-camera-azimuth", type=float, default=35.0)
    parser.add_argument("--secondary-camera-azimuth-after", type=float, default=None)
    parser.add_argument("--secondary-camera-elevation", type=float, default=None)
    parser.add_argument("--secondary-camera-distance", type=float, default=None)
    parser.add_argument("--no-overlay", action="store_true")
    parser.add_argument(
        "--reference-ghost",
        action="store_true",
        help="Overlay the exact per-frame tracked reference as a translucent cyan G1.",
    )
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--end-frame", type=int, default=None)
    parser.add_argument('--gl', choices=runtime.BACKENDS, help='OpenGL backend; default auto')
    parser.add_argument('--cpu-render', action='store_true', help='Require software renderer')
    args = parser.parse_args()
    output = args.output or args.capture.with_suffix(".mp4")
    try:
        if not args.capture.expanduser().is_file():
            raise runtime.RuntimeCheckError(runtime.Issue('HS_INPUT', f'Replay capture not found: {args.capture}.',
                                                          'Use actual_replay.npz from an attempt directory.'))
        runtime.require_base('replay', output=output.parent)
        report, env = runtime.select_renderer(runtime.requested_backend(args.gl), cpu_only=args.cpu_render)
        runtime.check_ffmpeg(env)
        runtime.report_render(report)
        runtime.apply_render_env(env)
        from humanoidverse.deploy_gripper.replay_renderer import render_replay
        result = render_replay(
            args.capture,
            output,
            fps=args.fps,
            width=args.width,
            height=args.height,
            speed=args.speed,
            dynamic_camera=not args.fixed_camera,
            overlay=not args.no_overlay,
            max_frames=args.max_frames,
            start_frame=args.start_frame,
            end_frame=args.end_frame,
            camera_azimuth=args.camera_azimuth,
            camera_azimuth_after=args.camera_azimuth_after,
            camera_switch_x=args.camera_switch_x,
            camera_elevation=args.camera_elevation,
            camera_distance=args.camera_distance,
            camera_follow_heading_offset_deg=args.camera_follow_heading_offset_deg,
            camera_lookahead_m=args.camera_lookahead_m,
            camera_target_body=args.camera_target_body,
            dual_view=args.dual_view,
            secondary_camera_name=args.secondary_camera_name,
            secondary_camera_azimuth=args.secondary_camera_azimuth,
            secondary_camera_azimuth_after=args.secondary_camera_azimuth_after,
            secondary_camera_elevation=args.secondary_camera_elevation,
            secondary_camera_distance=args.secondary_camera_distance,
            reference_ghost=args.reference_ghost,
        )
    except runtime.RuntimeCheckError as error:
        return runtime.report_error(error)
    except (OSError, ValueError, RuntimeError) as error:
        return runtime.report_error(runtime.Issue('HS_REPLAY', 'Cannot render the replay.',
                                                   'Keep the NPZ and matching MJB together and use the collection MuJoCo version.', str(error)))
    summary = asdict(result)
    summary["input_path"] = str(summary["input_path"])
    summary["output_path"] = str(summary["output_path"])
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
