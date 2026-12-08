#!/usr/bin/env python3
"""Batch runner for the isolated receding-horizon v2 physical rollout path."""

from __future__ import annotations

import os
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import collect_g1_interactive_task_rollouts as batch  # noqa: E402
from scripts.validate_g1_lowlevel_receding_v2_deployment import (  # noqa: E402
    DEFAULT_V2_CHECKPOINT,
    validate_v2_deployment,
)

V2_SINGLE_ROLLOUT = REPO_ROOT / "run_g1_interactive_task_rollout_v2.sh"


def _selected_checkpoint(argv: list[str]) -> Path:
    for index, value in enumerate(argv):
        if value == "--checkpoint":
            if index + 1 >= len(argv):
                raise ValueError("--checkpoint requires a path")
            return Path(argv[index + 1])
        if value.startswith("--checkpoint="):
            return Path(value.split("=", 1)[1])
    argv.extend(("--checkpoint", str(DEFAULT_V2_CHECKPOINT)))
    return DEFAULT_V2_CHECKPOINT


def main() -> int:
    checkpoint = _selected_checkpoint(sys.argv)
    summary = validate_v2_deployment(checkpoint)
    # The batch parent has just performed the complete fail-closed ABI, ONNX
    # shape, manifest, and SHA validation.  Pass that result only through this
    # process tree so thousands of short-lived workers do not all reload and
    # hash the same checkpoint on NAS.  Standalone rollout launches do not
    # receive these variables and retain the full validation path.
    os.environ.update(
        {
            "G1_LOWLEVEL_V2_PREVALIDATED_CHECKPOINT": summary["checkpoint"],
            "G1_LOWLEVEL_V2_PREVALIDATED_SHA256": summary["checkpoint_sha256"],
            "G1_LOWLEVEL_V2_PREVALIDATED_ABI": summary["lowlevel_policy_abi"],
            "G1_LOWLEVEL_V2_PREVALIDATED_HORIZON": str(
                summary["tracker_window_horizon"]
            ),
            "G1_LOWLEVEL_V2_PREVALIDATED_HARDWARE_ANKLE_LIMITS": (
                "true"
                if summary["simulation_rollout_contract"][
                    "hardware_ankle_limits_enabled"
                ]
                else "false"
            ),
            "G1_LOWLEVEL_V2_PREVALIDATED_ROLLOUT_PROFILE": summary[
                "simulation_rollout_contract"
            ]["profile"],
            "G1_LOWLEVEL_V2_PREVALIDATED_SIM_FPS": str(
                summary["simulation_rollout_contract"]["sim_fps"]
            ),
            "G1_LOWLEVEL_V2_PREVALIDATED_CONTROL_DECIMATION": str(
                summary["simulation_rollout_contract"]["control_decimation"]
            ),
            "G1_LOWLEVEL_V2_PREVALIDATED_DISABLE_NATIVECCD": (
                "true"
                if summary["simulation_rollout_contract"]["disable_nativeccd"]
                else "false"
            ),
        }
    )
    batch.SINGLE_ROLLOUT = V2_SINGLE_ROLLOUT
    print(
        "[batch-v2] validated "
        f"checkpoint={summary['checkpoint']} sha256={summary['checkpoint_sha256']}"
    )
    print(
        "[batch-v2] isolated_launcher="
        f"{V2_SINGLE_ROLLOUT} motion_time_advance=false"
    )
    return batch.main()


if __name__ == "__main__":
    raise SystemExit(main())
