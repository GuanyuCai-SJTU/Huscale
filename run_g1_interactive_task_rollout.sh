#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$repo_root"

usage() {
    cat <<'EOF'
Usage:
  ./run_g1_interactive_task_rollout.sh /absolute/path/task_or_export.json

The only positional parameter may be task_composition_project.json or the
exported interactive_task_segments.json. A project is snapshotted into the
rollout output directory before execution. Optional machine settings:
  G1_SONIC_PLANNER_PATH   optional override for planner_sonic.onnx
  CHECKPOINT_PATH         defaults to the bundled tracker
  G1_INTERACTIVE_ROLLOUT_OUTPUT_DIR
  G1_SONIC_PROVIDER       auto|cpu|cuda
  G1_INTERACTIVE_RENDER_VIDEO  true|false (default: true)
  G1_INTERACTIVE_PARALLEL_VIDEO_RENDER true|false (default: false)
  G1_INTERACTIVE_VIDEO_FPS     default: 20
  G1_INTERACTIVE_CLOSEUP_DISTANCE default: 0.55 m
  MOTION_TIME_ADVANCE_ENABLED defaults to true for the legacy v1 tracker ABI

Bottle-contact projects default to 400 Hz MuJoCo physics with decimation 8;
the motion tracker and reference clock remain at 50 Hz.
EOF
}

if [[ $# -ne 1 ]]; then
    usage >&2
    exit 2
fi

python_bin="${G1_TRACKING_PYTHON:-$(command -v python3)}"
default_checkpoint="$repo_root/models/tracker/model_14490.onnx"
checkpoint="${CHECKPOINT_PATH:-$default_checkpoint}"
default_planner="$repo_root/models/sonic/planner_sonic.onnx"
planner="${G1_SONIC_PLANNER_PATH:-$default_planner}"
provider="${G1_SONIC_PROVIDER:-auto}"
if [[ ! -x "$python_bin" ]]; then
    echo "Runtime Python is not executable: $python_bin" >&2
    exit 3
fi
resolve_path() {
    "$python_bin" -c 'from pathlib import Path; import sys; print(Path(sys.argv[1]).expanduser().resolve())' "$1"
}
target="$(resolve_path "$1")"
checkpoint="$(resolve_path "$checkpoint")"
planner="$(resolve_path "$planner")"
for required in "$target" "$checkpoint" "$planner"; do
    if [[ ! -s "$required" ]]; then
        echo "Missing or empty required file: $required" >&2
        exit 3
    fi
done

if [[ -n "${G1_INTERACTIVE_ROLLOUT_OUTPUT_DIR:-}" ]]; then
    output_dir="$(resolve_path "$G1_INTERACTIVE_ROLLOUT_OUTPUT_DIR")"
else
    target_stem="$(basename "${target%.json}")"
    output_dir="$repo_root/logs_eval/interactive_task_rollout/${target_stem}_$(date +%Y%m%d_%H%M%S)"
fi
mkdir -p "$output_dir/runtime" "$output_dir/rollout"
manifest="$output_dir/prepared_task.json"

prepare_slots="${G1_PREPARE_MAX_CONCURRENCY_PER_GPU:-0}"
prepare_lock_fd=""
if [[ "$prepare_slots" =~ ^[1-9][0-9]*$ ]]; then
    prepare_slot_root="${G1_PREPARE_SLOT_DIR:?G1_PREPARE_SLOT_DIR is required when preparation concurrency is limited}"
    prepare_gpu_key="${CUDA_VISIBLE_DEVICES:-cpu}"
    prepare_gpu_key="${prepare_gpu_key//[^[:alnum:]_.-]/_}"
    mkdir -p "$prepare_slot_root"
    prepare_seed="${G1_PREPARE_SLOT_TICKET:-${G1_SONIC_RANDOM_SEED:-$$}}"
    [[ "$prepare_seed" =~ ^[0-9]+$ ]] || prepare_seed="$$"
    prepare_slot=$((prepare_seed % prepare_slots))
    exec {prepare_lock_fd}>"$prepare_slot_root/${prepare_gpu_key}.${prepare_slot}.lock"
    # Block in the kernel instead of having every waiting worker poll and fork
    # a sleep process. Sequential job seeds distribute waiters across slots.
    flock "$prepare_lock_fd"
elif [[ "$prepare_slots" != "0" ]]; then
    echo "G1_PREPARE_MAX_CONCURRENCY_PER_GPU must be a non-negative integer" >&2
    exit 3
fi

set +e
"$python_bin" scripts/prepare_g1_interactive_task_rollout.py \
    "$target" \
    --output-dir "$output_dir/runtime" \
    --planner "$planner" \
    --provider "$provider" \
    --manifest "$manifest"
prepare_status=$?
set -e
if [[ -n "$prepare_lock_fd" ]]; then
    flock -u "$prepare_lock_fd"
    exec {prepare_lock_fd}>&-
fi
if [[ "$prepare_status" -ne 0 ]]; then
    exit "$prepare_status"
fi

mapfile -t prepared < <(
    "$python_bin" -c '
import json, sys
p=json.load(open(sys.argv[1]))
for key in ("task_id", "scene_mjcf_path", "scene_metadata_path", "initial_motion_file", "task_plan_file", "initial_motion_duration_s", "physical_contact_profile", "target_object_name", "gripper_side", "mujoco_runtime_profile", "mujoco_runtime_profile_source"):
    print(p[key])
print(" ".join(str(p.get("language_prompt") or p["task_id"]).split()))
' "$manifest"
)
task_id="${prepared[0]}"
scene_xml="${prepared[1]}"
scene_metadata="${prepared[2]}"
motion_file="${prepared[3]}"
task_plan_file="${prepared[4]}"
initial_motion_duration_s="${prepared[5]}"
physical_contact_profile="${prepared[6]}"
target_object_name="${prepared[7]}"
gripper_side="${prepared[8]}"
mujoco_runtime_profile="${prepared[9]}"
mujoco_runtime_profile_source="${prepared[10]}"
for required in "$scene_xml" "$scene_metadata" "$motion_file"; do
    if [[ ! -s "$required" ]]; then
        echo "Prepared task references a missing file: $required" >&2
        exit 3
    fi
done

echo "[interactive-task] target=$target"
echo "[interactive-task] task_plan=$task_plan_file"
echo "[interactive-task] task=$task_id"
echo "[interactive-task] initial_motion=$motion_file"
echo "[interactive-task] initial_motion_duration_s=$initial_motion_duration_s"
echo "[interactive-task] output=$output_dir"
echo "[interactive-task] execution=ordered JIT SONIC/IK segments with frozen-time planning"
echo "[interactive-task] video=third-person + ego dual view (offline after physics)"

case "$physical_contact_profile" in
    g1_bottle_compliant_v2|g1_bottle_grasp_native_other_hand_v1)
        # Load collision, solver and physical finger-control defaults from one
        # shared source. Explicit caller values
        # remain authoritative through the module's ${VAR:-default} exports.
        bottle_profile_exports="$(
            "$python_bin" -m humanoidverse.deploy_gripper.bottle_grasp_profile --shell
        )"
        eval "$bottle_profile_exports"
        unset bottle_profile_exports
        export TARGET_OBJECT_NAME="$target_object_name"
        export GRIPPER_SIDE="$gripper_side"
        if [[ "$physical_contact_profile" == "g1_bottle_grasp_native_other_hand_v1" ]]; then
            export PICK_PLACE_NATIVE_HAND_CONTACT_ALL_SIDES=false
            if [[ "$gripper_side" == right ]]; then
                export G1_NATIVE_INTERACTION_HAND_SIDES=left
            else
                export G1_NATIVE_INTERACTION_HAND_SIDES=right
            fi
        fi
        ;;
    none) ;;
    *)
        echo "Unsupported physical contact profile: $physical_contact_profile" >&2
        exit 3
        ;;
esac
echo "[interactive-task] contact_profile=$physical_contact_profile object=$target_object_name hand=$gripper_side"
export G1_MUJOCO_RUNTIME_PROFILE="$mujoco_runtime_profile"
echo "[interactive-task] mujoco_runtime_profile=$mujoco_runtime_profile source=$mujoco_runtime_profile_source"

export MOTION_REQUEST_PYTHON="$python_bin"
export CONDA_PREFIX_OVERRIDE="$(dirname "$(dirname "$python_bin")")"
export MOTION_FILE="$motion_file"
export MOTION_LEN_SECONDS_OVERRIDE="$initial_motion_duration_s"
export CHECKPOINT_PATH="$checkpoint"
export G1_SONIC_PLANNER_PATH="$planner"
export G1_SONIC_PROVIDER="$provider"
export G1_INTERACTIVE_TASK_PLAN_FILE="$task_plan_file"
export G1_INTERACTIVE_TASK_RUNTIME_DIR="$output_dir/runtime"
export G1_MOTION_EMBEDDED_GRIPPER_REFERENCE_ENABLED="true"
export G1_POLICY_GAIN_PROFILE="beyondmimic"
export POLICY_CONTROL_GAINS_SOURCE="checkpoint"
export G1_ROBOT_CONFIG="${G1_ROBOT_CONFIG:-g1/g1_23dof_real_hand_task17_full_close}"
export G1_ROBOT_TYPE="${G1_ROBOT_TYPE:-g1_23dof_real_hand}"
export ACTUATOR_PROFILE_ROBOT_TYPE="${ACTUATOR_PROFILE_ROBOT_TYPE:-g1_23dof_real_hand}"
export G1_SCENE_ROBOT_PROFILE="${G1_SCENE_ROBOT_PROFILE:-g1_23dof_real_hand}"
export G1_RUNTIME_ASSET_ROOT="$(dirname "$scene_xml")"
export G1_RUNTIME_XML_FILE="$(basename "$scene_xml")"
export SCENE_METADATA_PATH="$scene_metadata"
export SCENE_METADATA_PRESERVE="true"
export ASSET_DIR="$repo_root/data/scene_manitwin_pantene/assets"
export USE_MOTION_SERVER="0"
export PICK_PLACE_USE_INITIAL_MOTION_FILE="true"
export ALIGN_SCENE_ROOT_TO_INITIAL_MOTION="false"

export PICK_PLACE_SEQUENCE_ENABLED="false"
export GRIPPER_SCHEDULE_ENABLED="false"
export GRASP_SCENE_ENABLED="false"
export PICK_PLACE_GRASP_CONSTRAINT_ENABLED="false"
export GRIPPER_SCHEDULE_GRASP_CONSTRAINT_ENABLED="false"
export PICK_PLACE_PALM_REPLAN_ENABLED="false"
export PICK_PLACE_PRE_RELEASE_PALM_REPLAN_ENABLED="false"
export G1_PHASE_KEYPOINT_FUNCTIONAL_PREGRASP_CLEARANCE_M="0.0"
unset G1_PHASE_KEYPOINT_FUNCTIONAL_FINAL_APPROACH_S
export TASK10_DRAWER_HANDLE_REPLAN_ENABLED="false"
export TASK18_LEVER_COMPENSATION_ENABLED="false"
export G1_INTERACTIVE_BINDING_COMPENSATION_ONLY="true"
unset G1_PHASE_KEYPOINT_PLAN_FILE

export GROOT_SPATIAL_VLA_CONTROL_ENABLED="false"
export GROOT_SPATIAL_POLICY_SERVER_ENABLED="false"
export GROOT_NATIVE_SONIC_CONTROL_ENABLED="false"
export G1_NATIVE_CONTROL_ENABLED="false"
# model_70000.onnx uses the legacy fixed-window tracker ABI it was trained
# with: motion-advance owns the fixed future chunk while control_counter marks
# the active row.  Feeding this checkpoint a 50 Hz receding window with a
# permanently-zero counter is an ABI mismatch and can make the unconstrained
# arm move opposite to the reference.  Keep an explicit override for v2
# receding-window diagnostics and future counter-free checkpoints.
export MOTION_TIME_ADVANCE_ENABLED="${MOTION_TIME_ADVANCE_ENABLED:-true}"
export WRIST_REFERENCE_PID_ENABLED="true"
export WRIST_REFERENCE_PID_WORLD_FRAME_TRACKING_ENABLED="false"
export WRIST_REFERENCE_PID_SITE_TRACKING_ENABLED="false"

export MUJOCO_RENDER="false"
export OFFSCREEN_VIDEO="false"
export RECORDING_ENABLED="false"
export WEB_UI_ENABLED="false"
export MOTION_REF_GHOST_ENABLED="false"
export MOTION_REF_POINTS_ENABLED="false"
export GRASP_POSE_VISUAL_ENABLED="false"
export MUJOCO_REPLAY_CAPTURE_ENABLED="true"
export MUJOCO_REPLAY_OUTPUT_PATH="$output_dir/actual_replay.npz"
export GROOT_SPATIAL_ROLLOUT_RECORD="${GROOT_SPATIAL_ROLLOUT_RECORD:-true}"
export GROOT_SPATIAL_ROLLOUT_DIR="$output_dir/rollout"
export GROOT_SPATIAL_ROLLOUT_TASK="${GROOT_SPATIAL_ROLLOUT_TASK:-${prepared[11]}}"
export GROOT_SPATIAL_ROLLOUT_EVERY_N_STEPS="1"
export GROOT_SPATIAL_ROLLOUT_MIN_STEPS="1"
export GROOT_SPATIAL_ROLLOUT_MAX_STEPS="${G1_INTERACTIVE_ROLLOUT_MAX_STEPS:-100000}"
export GROOT_SPATIAL_ROLLOUT_STOP_ON_MAX_STEPS="true"
export GROOT_SPATIAL_ROLLOUT_SUCCESS_ONLY="false"
export GROOT_SPATIAL_ROLLOUT_FLUSH_ON_SUCCESS="false"
export GROOT_SPATIAL_REQUIRE_EGO_IMAGE="${GROOT_SPATIAL_REQUIRE_EGO_IMAGE:-false}"
export GROOT_SPATIAL_REQUIRE_SCENE_OBJECT_STATE="false"
export G1_ROLLOUT_MAX_EPISODE_ATTEMPTS="1"
export PICK_PLACE_STOP_ON_AUTO_RESET="true"

set +e
bash "$repo_root/run_urci_g1_gripper_runtime.sh" 2>&1 | tee "$output_dir/runtime.log"
runtime_status=${PIPESTATUS[0]}
set -e

video_status=0
closeup_video_status=0
render_video="${G1_INTERACTIVE_RENDER_VIDEO:-true}"
case "${render_video,,}" in
    1|true|yes|on)
        if [[ -s "$output_dir/actual_replay.npz" ]]; then
            closeup_body="${gripper_side}_wrist_yaw_link"
            closeup_start_frame="$($python_bin -c 'import sys; print(max(0, int(round(float(sys.argv[1]) * 50.0))))' "$initial_motion_duration_s")"
            dual_view_command=(
                "$python_bin" scripts/render_g1_replay.py
                "$output_dir/actual_replay.npz" \
                --output "$output_dir/actual_third_person_ego.mp4" \
                --fps "${G1_INTERACTIVE_VIDEO_FPS:-20}" \
                --width "${G1_INTERACTIVE_VIDEO_WIDTH:-856}" \
                --height "${G1_INTERACTIVE_VIDEO_HEIGHT:-360}" \
                --camera-follow-heading-offset-deg "${G1_INTERACTIVE_THIRD_PERSON_HEADING_OFFSET_DEG:-45}" \
                --camera-lookahead-m "${G1_INTERACTIVE_THIRD_PERSON_LOOKAHEAD_M:-0.08}" \
                --camera-elevation "${G1_INTERACTIVE_THIRD_PERSON_ELEVATION:--15}" \
                --camera-distance "${G1_INTERACTIVE_THIRD_PERSON_DISTANCE:-3.8}" \
                --dual-view \
                --secondary-camera-name auto \
                --reference-ghost
            )
            closeup_command=(
                "$python_bin" scripts/render_g1_replay.py
                "$output_dir/actual_replay.npz" \
                --output "$output_dir/actual_${gripper_side}_hand_closeup_ref.mp4" \
                --fps "${G1_INTERACTIVE_VIDEO_FPS:-20}" \
                --width "${G1_INTERACTIVE_CLOSEUP_VIDEO_WIDTH:-640}" \
                --height "${G1_INTERACTIVE_CLOSEUP_VIDEO_HEIGHT:-480}" \
                --camera-target-body "$closeup_body" \
                --camera-distance "${G1_INTERACTIVE_CLOSEUP_DISTANCE:-0.55}" \
                --camera-azimuth "${G1_INTERACTIVE_CLOSEUP_AZIMUTH:-145}" \
                --camera-elevation "${G1_INTERACTIVE_CLOSEUP_ELEVATION:--12}" \
                --start-frame "$closeup_start_frame" \
                --no-overlay \
                --reference-ghost
            )
            parallel_render="${G1_INTERACTIVE_PARALLEL_VIDEO_RENDER:-false}"
            case "${parallel_render,,}" in
                1|true|yes|on)
                    echo "[interactive-task] rendering dual-view and hand close-up concurrently"
                    set +e
                    "${dual_view_command[@]}" >"$output_dir/render_dual_view.log" 2>&1 &
                    dual_view_pid=$!
                    "${closeup_command[@]}" >"$output_dir/render_hand_closeup.log" 2>&1 &
                    closeup_pid=$!
                    wait "$dual_view_pid"
                    video_status=$?
                    wait "$closeup_pid"
                    closeup_video_status=$?
                    set -e
                    cat "$output_dir/render_dual_view.log"
                    cat "$output_dir/render_hand_closeup.log"
                    ;;
                0|false|no|off)
                    set +e
                    "${dual_view_command[@]}"
                    video_status=$?
                    "${closeup_command[@]}"
                    closeup_video_status=$?
                    set -e
                    ;;
                *)
                    echo "Invalid G1_INTERACTIVE_PARALLEL_VIDEO_RENDER=$parallel_render (expected true or false)" >&2
                    video_status=2
                    closeup_video_status=2
                    ;;
            esac
            if [[ $video_status -ne 0 ]]; then
                echo "[interactive-task] WARNING: replay saved but video rendering failed" >&2
            fi
            if [[ $closeup_video_status -ne 0 ]]; then
                echo "[interactive-task] WARNING: hand close-up rendering failed" >&2
            fi
        else
            video_status=1
            echo "[interactive-task] WARNING: no replay capture is available for video rendering" >&2
        fi
        ;;
    0|false|no|off) ;;
    *)
        echo "Invalid G1_INTERACTIVE_RENDER_VIDEO=$render_video (expected true or false)" >&2
        video_status=2
        ;;
esac
echo "[interactive-task] rollout_dir=$output_dir/rollout"
echo "[interactive-task] replay=$output_dir/actual_replay.npz"
if [[ -s "$output_dir/actual_third_person_ego.mp4" ]]; then
    echo "[interactive-task] video=$output_dir/actual_third_person_ego.mp4"
fi
if [[ -s "$output_dir/actual_${gripper_side}_hand_closeup_ref.mp4" ]]; then
    echo "[interactive-task] hand_closeup=$output_dir/actual_${gripper_side}_hand_closeup_ref.mp4"
fi
if [[ $runtime_status -ne 0 ]]; then
    exit "$runtime_status"
fi
if [[ $video_status -ne 0 ]]; then
    exit "$video_status"
fi
exit "$closeup_video_status"
