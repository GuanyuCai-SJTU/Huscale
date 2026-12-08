#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
python_bin="${G1_TRACKING_PYTHON:-${PYTHON_BIN:-}}"
if [[ -z "$python_bin" ]]; then
    python_bin="$(command -v python3 || command -v python || true)"
fi

if [[ $# -ne 1 ]]; then
    echo "Usage: ./run_g1_interactive_task_rollout_v2.sh /absolute/path/task_or_export.json" >&2
    exit 2
fi
if [[ ! -x "$python_bin" ]]; then
    echo "Runtime Python is not executable: $python_bin" >&2
    exit 3
fi
checkpoint="${CHECKPOINT_PATH:-}"
if [[ -z "$checkpoint" ]]; then
    checkpoint="$(
        cd "$repo_root"
        "$python_bin" -c \
            'from scripts.validate_g1_lowlevel_receding_v2_deployment import DEFAULT_V2_CHECKPOINT; print(DEFAULT_V2_CHECKPOINT)'
    )"
fi

prevalidated_checkpoint="${G1_LOWLEVEL_V2_PREVALIDATED_CHECKPOINT:-}"
if [[ -n "$prevalidated_checkpoint" && "$checkpoint" == "$prevalidated_checkpoint" ]]; then
    lowlevel_policy_abi="${G1_LOWLEVEL_V2_PREVALIDATED_ABI:-}"
    tracker_window_horizon="${G1_LOWLEVEL_V2_PREVALIDATED_HORIZON:-}"
    prevalidated_sha256="${G1_LOWLEVEL_V2_PREVALIDATED_SHA256:-}"
    hardware_ankle_limits="${G1_LOWLEVEL_V2_PREVALIDATED_HARDWARE_ANKLE_LIMITS:-}"
    rollout_profile="${G1_LOWLEVEL_V2_PREVALIDATED_ROLLOUT_PROFILE:-}"
    simulation_fps="${G1_LOWLEVEL_V2_PREVALIDATED_SIM_FPS:-}"
    control_decimation="${G1_LOWLEVEL_V2_PREVALIDATED_CONTROL_DECIMATION:-}"
    disable_nativeccd="${G1_LOWLEVEL_V2_PREVALIDATED_DISABLE_NATIVECCD:-}"
    if [[ "$lowlevel_policy_abi" != "g1_spatial_receding_horizon_v2" \
        || ! "$tracker_window_horizon" =~ ^[1-9][0-9]*$ \
        || ! "$prevalidated_sha256" =~ ^[0-9a-f]{64}$ \
        || ! "$hardware_ankle_limits" =~ ^(true|false)$ \
        || ("$rollout_profile" != "g1_digua_bottle_preview_final_20260922_v1" \
            && "$rollout_profile" != "g1_digua_native_preview_final_20260922_v1") \
        || ! "$simulation_fps" =~ ^[1-9][0-9]*$ \
        || ! "$control_decimation" =~ ^[1-9][0-9]*$ \
        || ! "$disable_nativeccd" =~ ^(true|false)$ ]]; then
        echo "Incomplete inherited v2 validation contract" >&2
        exit 4
    fi
    validation_mode="inherited-parent-validation"
else
    validation_json="$(
        "$python_bin" "$repo_root/scripts/validate_g1_lowlevel_receding_v2_deployment.py" \
            "$checkpoint"
    )"
    readarray -t validated_contract < <(
        VALIDATION_JSON="$validation_json" "$python_bin" -c \
            'import json, os; d=json.loads(os.environ["VALIDATION_JSON"]); r=d["simulation_rollout_contract"]; print(d["lowlevel_policy_abi"]); print(d["tracker_window_horizon"]); print(str(bool(r["hardware_ankle_limits_enabled"])).lower()); print(r["profile"]); print(r["sim_fps"]); print(r["control_decimation"]); print(str(bool(r["disable_nativeccd"])).lower())'
    )
    lowlevel_policy_abi="${validated_contract[0]}"
    tracker_window_horizon="${validated_contract[1]}"
    hardware_ankle_limits="${validated_contract[2]}"
    rollout_profile="${validated_contract[3]}"
    simulation_fps="${validated_contract[4]}"
    control_decimation="${validated_contract[5]}"
    disable_nativeccd="${validated_contract[6]}"
    validation_mode="full-standalone-validation"
fi

# The checkpoint's training config keeps motion advance enabled for domain
# randomization. Physical deployment instead exposes the current-inclusive,
# dense sliding MotionLib window directly; no learned or resettable clock is
# supplied to the actor.
export CHECKPOINT_PATH="$checkpoint"
export MOTION_TIME_ADVANCE_ENABLED="false"
export G1_LOWLEVEL_POLICY_ABI_EXPECTED="$lowlevel_policy_abi"
export G1_TRACKING_PYTHON="$python_bin"
export G1_HARDWARE_ANKLE_LIMITS_ENABLED="$hardware_ankle_limits"
export G1_MUJOCO_SIM_FPS="$simulation_fps"
export G1_MUJOCO_CONTROL_DECIMATION="$control_decimation"
export G1_CONTACT_DISABLE_NATIVECCD="$disable_nativeccd"
export G1_MUJOCO_RUNTIME_PROFILE="$rollout_profile"
export POLICY_CONTROL_GAINS_SOURCE="checkpoint"
# The batch launcher assigns an explicit per-worker CPU budget.  Preserve that
# value when present so increasing GPU workers does not silently multiply an
# eight-thread ORT pool per rollout and exhaust the host before the GPU is
# saturated.  Standalone launches retain the historical 8/1 defaults.
export GROOT_LOWLEVEL_ORT_INTRA_OP_THREADS="${GROOT_LOWLEVEL_ORT_INTRA_OP_THREADS:-8}"
export GROOT_LOWLEVEL_ORT_INTER_OP_THREADS="${GROOT_LOWLEVEL_ORT_INTER_OP_THREADS:-1}"

echo "[interactive-task-v2] checkpoint=$checkpoint"
echo "[interactive-task-v2] ABI=$lowlevel_policy_abi window=current+[1..$((tracker_window_horizon - 1))]@20ms"
echo "[interactive-task-v2] validation=$validation_mode"
echo "[interactive-task-v2] hardware_ankle_limits=$hardware_ankle_limits"
echo "[interactive-task-v2] rollout_profile=$rollout_profile physics=${simulation_fps}Hz/${control_decimation} nativeccd_disabled=$disable_nativeccd"
exec bash "$repo_root/run_g1_interactive_task_rollout.sh" "$1"
