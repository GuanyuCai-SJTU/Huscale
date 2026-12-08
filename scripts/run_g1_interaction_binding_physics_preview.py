#!/usr/bin/env python3
"""Compile or physically preview an interaction binding draft in MuJoCo."""

import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts import check_runtime as runtime


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--draft', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--compile-only', action='store_true')
    parser.add_argument('--scene-instance', type=Path)
    parser.add_argument('--phase-through')
    parser.add_argument('--omit-empty-hand-setup', action='store_true')
    parser.add_argument('--remove-world-body', action='append', default=[])
    parser.add_argument('--remove-scene-object', action='append', default=[])
    parser.add_argument('--clear-tables', action='store_true')
    parser.add_argument('--gpu', default=os.environ.get('G1_INTERACTION_PREVIEW_GPU', 'auto'),
                        help='auto, none (software rendering), or one EGL device ordinal')
    parser.add_argument('--gl', choices=runtime.BACKENDS)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--no-video', action='store_true', help='Record a replay without an OpenGL context')
    group.add_argument('--require-video', action='store_true', help='Fail if the MP4 cannot be produced')
    args = parser.parse_args()
    try:
        if not args.draft.expanduser().is_file():
            raise runtime.RuntimeCheckError(runtime.Issue('HS_INPUT', f'Binding draft not found: {args.draft}.',
                                                          'Save a binding draft from the editor and retry.'))
        if not args.compile_only and not args.no_video:
            requested = args.gl or os.environ.get('HUSCALE_PREVIEW_GL') or os.environ.get('HUSCALE_RENDER_BACKEND') or os.environ.get('MUJOCO_GL')
            args.gl = runtime.requested_backend('auto' if requested in (None, 'off', 'disable', 'disabled') else requested)
        planner = Path(os.environ.get('G1_SONIC_PLANNER_PATH', runtime.PLANNER)).expanduser().resolve()
        runtime.require_base('compile' if args.compile_only else 'preview', planner=planner,
                             output=args.output_dir or ROOT / 'logs_eval')
        egl_device = os.environ.get('MUJOCO_EGL_DEVICE_ID')
        runtime.configure_env(os.environ, 'disable')
        if egl_device:
            os.environ['MUJOCO_EGL_DEVICE_ID'] = egl_device
        from scripts._g1_binding_physics_preview import main as run_preview
        return run_preview(args)
    except runtime.RuntimeCheckError as error:
        failure = error.issue
    except (OSError, ValueError, RuntimeError) as error:
        failure = runtime.Issue('HS_PREVIEW_RUN', 'Could not compile or run the physics preview.',
                                'Check the binding draft, its referenced files, and physics_preview.log.', str(error))
    print(json.dumps({'ok': False, 'failure': runtime.asdict(failure)}), flush=True)
    return runtime.report_error(failure)


if __name__ == '__main__':
    raise SystemExit(main())
