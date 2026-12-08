#!/usr/bin/env python3
"""Run HuScale's calibrated references and 14490 tracker in MuJoCo."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET

from scripts import check_runtime as runtime

ROOT = Path(__file__).resolve().parent
TRACKER = ROOT / "models" / "tracker" / "model_14490.onnx"
SONIC = runtime.PLANNER
SONIC_SHA256 = runtime.PLANNER_SHA
sha256 = runtime.sha256
TASKS = json.loads((ROOT / "tasks" / "index.json").read_text(encoding="utf-8"))


def materialize(task: str, target: Path) -> Path:
    templates = ROOT / "tasks" / task
    target.mkdir(parents=True, exist_ok=True)

    def expand(s: str) -> str:
        return s.replace("@REPO@", ROOT.as_posix()).replace("@TASK@", target.as_posix())

    def rebase(x):
        if isinstance(x, str):
            return expand(x)
        if isinstance(x, list):
            return [rebase(y) for y in x]
        if isinstance(x, dict):
            return {k: rebase(v) for k, v in x.items()}
        return x

    for src in sorted(templates.rglob("*")):
        if not src.is_file():
            continue
        dest = target / src.relative_to(templates)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if src.suffix == ".xml":
            # Let the XML writer escape special characters in the checkout path.
            tree = ET.parse(src)
            for node in tree.iter():
                for key, s in node.attrib.items():
                    node.set(key, expand(s))
            tree.write(dest, encoding="unicode")
        elif src.suffix == ".json":
            data = rebase(json.loads(src.read_text(encoding="utf-8")))
            dest.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        elif src.suffix in {".yaml", ".yml"}:
            # Scene programs carry relocatable path tokens in YAML scalars.
            dest.write_text(expand(src.read_text(encoding="utf-8")), encoding="utf-8")
        else:
            raise ValueError(f"Unexpected task template: {src.relative_to(ROOT)}")
    return target / "generated_task.json"


def runtime_env(planner: Path, scratch: Path, render_env: dict[str, str],
                cuda_ik: dict[str, dict] | None = None) -> dict[str, str]:
    # Do not inherit older experiment overrides from a training/authoring shell.
    blocked = ("G1_", "GROOT_", "CGY_", "STAG_", "MOTION_", "URCI_")
    env = {k: v for k, v in render_env.items()
           if not k.startswith(blocked) and k not in ("PYTHONPATH", "HUSCALE_BATCH_CUDA_UUIDS")}
    env.update(
        PATH=str(Path(sys.executable).absolute().parent) + os.pathsep + env.get("PATH", ""),
        PYTHONPATH=str(ROOT), PYTHONNOUSERSITE="1", PYTHONUTF8="1",
        PYTHONDONTWRITEBYTECODE="1", CHECKPOINT_PATH=str(TRACKER),
        G1_GENERAL_LOWLEVEL_CHECKPOINT=str(TRACKER), G1_TRACKING_PYTHON=sys.executable,
        G1_SONIC_PLANNER_PATH=str(planner), G1_SONIC_PROVIDER="cpu",
        G1_IK_RESIDUAL_BACKEND="kinematics_batched",
        STAG_IK_RESIDUAL_BACKEND="kinematics_batched",
        STAG_DENSE_IK_JACOBIAN_MODE="colored_kinematic_finite_difference",
        G1_PHASE_DENSE_SEAM_BRIDGE="1", G1_SONIC_TERMINAL_DOUBLE_SUPPORT="true",
        G1_SONIC_USE_RUNTIME_SCENE_MJCF="1", G1_SONIC_STAND_HANDOFF_S="0.80",
        G1_SONIC_MAX_TERMINAL_SETTLE_S="8.00", G1_SONIC_TERMINAL_GROUND_CLEARANCE_M="0",
        G1_COLLECTION_REFERENCE_PITCH_BY_TASK_JSON='{"task1":8,"task2":8,"task3":8,"task4":8,"task5":9,"task6":8}',
        G1_COLLECTION_TRACKER_DISTURBANCE_JSON="", CGY_FINAL_REF_Z_OFFSET_M="0",
        STAG_REQUIRE_REF_FURNITURE_CLEARANCE="1", STAG_DISABLE_DEFAULT_TASK6_PAYLOAD="1",
        STAG_SKIP_OFFLINE_RGB_AUGMENTATION="1", MOTION_TIME_ADVANCE_ENABLED="false",
        GROOT_LOWLEVEL_ORT_INTRA_OP_THREADS="1", GROOT_LOWLEVEL_ORT_INTER_OP_THREADS="1",
        G1_SONIC_ORT_INTRA_OP_THREADS="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1", TMPDIR=str(scratch),
        XDG_CACHE_HOME=str(scratch / "cache"),
        G1_SCENE_BUILD_SHORT_TMP_ROOT=str(scratch),
        G1_PREPARE_SLOT_DIR=str(scratch / "slots"),
    )
    if cuda_ik:
        env.update(
            G1_PHASE_DENSE_IK_RESIDUAL_BACKEND="gpu_batched_jacobian",
            G1_IK_GPU_DEVICE="cuda:0",
            HUSCALE_BATCH_CUDA_UUIDS=json.dumps({index: report["uuid"] for index, report in cuda_ik.items()}),
            WARP_CACHE_PATH=runtime.warp_cache_path(render_env),
        )
    return env


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--task", choices=["all", *TASKS], default="all", help="Bundled scene and calibration")
    selection.add_argument("--target", action="append", type=Path, help="Custom HuScale task export, repeatable")
    parser.add_argument("--output", type=Path, help="New run directory")
    parser.add_argument("--planner", type=Path, default=SONIC, help="Official SONIC planner ONNX")
    parser.add_argument("--check-tracker", action="store_true", help="Validate the bundled ONNX/runtime ABI and exit")
    worker_count = parser.add_mutually_exclusive_group()
    worker_count.add_argument("--workers", type=int, help="Concurrent rollout attempts (CPU default: 1)")
    worker_count.add_argument("--workers-per-gpu", type=int, help="Concurrent rollout slots per selected GPU (CUDA default: 2)")
    parser.add_argument("--ik-backend", choices=("cpu", "cuda"), default="cpu",
                        help="CPU or CUDA-batched dense IK Jacobian")
    parser.add_argument("--gpus", help="Physical nvidia-smi indices, e.g. 0,1, or auto for one visible GPU")
    parser.add_argument("--attempts", type=int, default=1, help="Physical attempts per task export")
    parser.add_argument("--seed", type=int, help="Override bundled rollout seeds")
    parser.add_argument("--ego-rgb", action="store_true", help="Also capture synchronized 320x320 head-camera RGB")
    parser.add_argument("--gl", choices=runtime.BACKENDS, help="OpenGL backend for --ego-rgb; default auto")
    parser.add_argument("--cpu-render", action="store_true", help="Require CPU software graphics when capturing RGB")
    parser.add_argument("--timeout", type=int, default=900, help="Wall-clock seconds per attempt")
    parser.add_argument("--require-all", action="store_true", help="Fail unless every attempt passes physical acceptance")
    args = parser.parse_args()

    if args.check_tracker:
        try:
            runtime.require_base('tracker')
            from scripts.validate_g1_lowlevel_receding_v2_deployment import validate_v2_deployment
            print(json.dumps(validate_v2_deployment(TRACKER), indent=2))
        except runtime.RuntimeCheckError as error:
            return runtime.report_error(error)
        except Exception as error:
            return runtime.report_error(runtime.Issue('HS_TRACKER', 'Tracker ONNX or its ABI could not be validated.',
                                                       'Restore all three files under models/tracker from the same commit.', str(error)))
        return 0
    if args.output is None:
        parser.error("--output is required for collection")
    counts = [x for x in (args.workers, args.workers_per_gpu, args.attempts, args.timeout) if x is not None]
    if min(counts) < 1:
        parser.error("--workers, --workers-per-gpu, --attempts and --timeout must be positive")
    if args.ik_backend != "cuda" and (args.gpus is not None or args.workers_per_gpu is not None):
        parser.error("--gpus and --workers-per-gpu require --ik-backend cuda")
    planner = args.planner.expanduser().resolve()
    out = args.output.expanduser().resolve()
    if out.exists():
        return runtime.report_error(runtime.Issue('HS_OUTPUT', f'Output already exists: {out}.', 'Choose a new --output directory.'))
    try:
        runtime.require_base('collect', planner=planner, output=out)
        cuda_ik = runtime.check_cuda_ik(args.gpus or "auto") if args.ik_backend == "cuda" else {}
        if cuda_ik:
            print(f"[HuScale] Warp CUDA dense IK on GPU(s) {','.join(cuda_ik)}; MuJoCo and ONNX run on CPU.",
                  file=sys.stderr, flush=True)
        if args.ego_rgb:
            selection_report, runtime_graphics_env = runtime.select_renderer(runtime.requested_backend(args.gl), cpu_only=args.cpu_render)
            runtime.report_render(selection_report)
        else:
            runtime_graphics_env = runtime.configure_env(os.environ.copy(), 'disable')
            print(f'[HuScale] {"CUDA-batched" if cuda_ik else "CPU"} IK; OpenGL disabled.', file=sys.stderr)
        if args.target and not all(target.expanduser().is_file() for target in args.target):
            raise runtime.RuntimeCheckError(runtime.Issue('HS_INPUT', 'A --target file does not exist.', 'Use an existing calibration export JSON.'))
    except runtime.RuntimeCheckError as error:
        return runtime.report_error(error)
    try:
        out.mkdir(parents=True)
        scratch = out / "tmp"
        scratch.mkdir()
    except OSError as error:
        return runtime.report_error(runtime.Issue('HS_OUTPUT', f'Cannot create {out}.',
                                                   'Check the directory, filesystem quota and permissions.', str(error)))
    if args.target:
        targets = [p.expanduser().resolve(strict=True) for p in args.target]
        seeds = {}
    else:
        tasks = list(TASKS) if args.task == "all" else [args.task]
        targets = [materialize(task, out / "inputs" / task) for task in tasks]
        seeds = {str(path): TASKS[task]["seed"] for task, path in zip(tasks, targets)}
    env = runtime_env(planner, scratch, runtime_graphics_env, cuda_ik)
    gpu_args = ["--gpus", ",".join(cuda_ik), "--require-gpu"] if cuda_ik else ["--gpus", "none"]
    if cuda_ik and args.workers is None:
        worker_args = ["--workers-per-gpu", str(args.workers_per_gpu or 2)]
    else:
        worker_args = ["--workers", str(args.workers or 1)]
    cmd = [sys.executable, "-u", "-m", "scripts.collect_g1_interactive_task_rollouts_v2",
           *map(str, targets), "--checkpoint", str(TRACKER), "--planner", str(planner),
           *gpu_args, *worker_args, "--sonic-provider", "cpu", "--python", sys.executable,
           "--attempts", str(args.attempts),
           "--output-root", str(out), "--batch-name", "physics", "--render", "none",
           "--timeout-s", str(args.timeout), "--cpu-threads-per-worker", "1", "--seed",
           str(args.seed if args.seed is not None else 17000)]
    if args.ego_rgb:
        cmd += ["--capture-ego-rgb", "--ego-width", "320", "--ego-height", "320"]
    else:
        cmd.append("--no-capture-ego-rgb")
    if args.require_all:
        cmd.append("--require-verified-success")
    if seeds and args.seed is None:
        seed_file = out / "seeds.json"
        seed_file.write_text(json.dumps(seeds, indent=2) + "\n", encoding="utf-8")
        cmd += ["--source-seed-map", str(seed_file)]
    completed = subprocess.run(cmd, cwd=ROOT, env=env)
    if completed.returncode:
        runtime.report_error(runtime.Issue('HS_COLLECT_RUN', f'Collection exited with code {completed.returncode}.',
                                           'Check batch_manifest.json and each attempt log. A physical acceptance failure is not a system error.', str(out)))
    return completed.returncode


if __name__ == "__main__":
    raise SystemExit(main())
