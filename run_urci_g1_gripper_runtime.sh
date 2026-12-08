#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$repo_root"

# The lightweight Isaac rotation helpers are vendored in the repository rather
# than installed globally on the remote pixi environment.  Put their package
# root on PYTHONPATH so renderer-free rollouts do not depend on an external
# Isaac installation.
export PYTHONPATH="$repo_root/humanoidverse/isaac_utils:$repo_root${PYTHONPATH:+:$PYTHONPATH}"

export MANUAL_ROUTE_TERMINAL_HAND_TO_OBJECT_YAW_CLIP_DEG="${MANUAL_ROUTE_TERMINAL_HAND_TO_OBJECT_YAW_CLIP_DEG:-15.0}"
export MANUAL_ROUTE_TERMINAL_G1_MAX_HAND_POSITION_ERROR_M="${MANUAL_ROUTE_TERMINAL_G1_MAX_HAND_POSITION_ERROR_M:-0.030}"
export MANUAL_ROUTE_TERMINAL_G1_MAX_HAND_FORWARD_ERROR_DEG="${MANUAL_ROUTE_TERMINAL_G1_MAX_HAND_FORWARD_ERROR_DEG:-5.0}"
export AUTO_ROUTE_MIN_TURNING_RADIUS_M="${AUTO_ROUTE_MIN_TURNING_RADIUS_M:-0.25}"
export AUTO_ROUTE_TERMINAL_HEADING_SETTLE_M="${AUTO_ROUTE_TERMINAL_HEADING_SETTLE_M:-0.15}"
export G1_GRIPPER_CENTER_PALM_OFFSET_M="${G1_GRIPPER_CENTER_PALM_OFFSET_M:-0.0}"
export WEB_PICK_VIDEO_RECORDING_STEPS="${WEB_PICK_VIDEO_RECORDING_STEPS:-800}"
export WEB_PICK_VIDEO_RECORDING_FPS="${WEB_PICK_VIDEO_RECORDING_FPS:-30}"
export WEB_PICK_VIDEO_RECORDING_WIDTH="${WEB_PICK_VIDEO_RECORDING_WIDTH:-1920}"
export WEB_PICK_VIDEO_RECORDING_HEIGHT="${WEB_PICK_VIDEO_RECORDING_HEIGHT:-1080}"
export WEB_PICK_VIDEO_STOP_ON_GRASP="${WEB_PICK_VIDEO_STOP_ON_GRASP:-true}"
export WEB_PICK_VIDEO_POST_GRASP_HOLD_STEPS="${WEB_PICK_VIDEO_POST_GRASP_HOLD_STEPS:-45}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
case "$MUJOCO_GL" in
    egl|osmesa) export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-$MUJOCO_GL}" ;;
    glfw) unset PYOPENGL_PLATFORM ;;
esac

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
conda_env="${CONDA_ENV:-clot}"
conda_prefix="${CONDA_PREFIX_OVERRIDE:-${VLA_RUNTIME_PREFIX:-${CONDA_PREFIX:-$repo_root/.pixi/envs/clot}}}"
runtime_python="${MOTION_REQUEST_PYTHON:-}"
if [[ -n "$runtime_python" && -x "$runtime_python" ]]; then
    # Pixi environments are valid Python prefixes but are not necessarily
    # registered with the host's Conda installation.  The collector supplies
    # the exact interpreter, so use it through PATH and skip `conda run`.
    conda_run=()
    export PATH="$(dirname "$runtime_python"):$PATH"
else
    conda_run=(conda run --no-capture-output -n "$conda_env")
    if [[ -d "$conda_prefix" ]]; then
        conda_run=(conda run --no-capture-output -p "$conda_prefix")
    fi
fi
checkpoint="${CHECKPOINT_PATH:-$repo_root/models/tracker/model_14490.onnx}"
motion_file="${MOTION_FILE:?Set the prepared initial motion file}"
bootstrap_motion_file="$motion_file"
stand_bootstrap_motion_file="${INITIAL_STAND_MOTION_FILE:-data/kimodo_motions/g1/bootstrap_default_stand_23dof.pkl}"
if [[ -n "${G1_POLICY_GAIN_PROFILE:-}" ]]; then
    g1_policy_gain_profile="$G1_POLICY_GAIN_PROFILE"
elif [[ -n "${G1_ROBOT_CONFIG:-}" && "$G1_ROBOT_CONFIG" != *legacy_pd* ]]; then
    g1_policy_gain_profile="beyondmimic"
else
    # The bundled 20260720 checkpoint predates the BeyondMimic gain alignment.
    # Keep it on the PD gains recorded by its training config unless the caller
    # explicitly selects a newer policy profile/config.
    g1_policy_gain_profile="legacy"
fi
case "$g1_policy_gain_profile" in
    beyondmimic)
        default_g1_robot_config="g1/g1_23dof_gripper"
        ;;
    legacy)
        default_g1_robot_config="g1/g1_23dof_gripper_legacy_pd"
        ;;
    *)
        echo "[g1-runtime] unsupported G1_POLICY_GAIN_PROFILE=$g1_policy_gain_profile (expected beyondmimic or legacy)" >&2
        exit 2
        ;;
esac
g1_robot_config="${G1_ROBOT_CONFIG:-$default_g1_robot_config}"
g1_robot_type="${G1_ROBOT_TYPE:-g1_23dof_lock_wrist}"
motionlib_mjcf="${MOTIONLIB_MJCF:-humanoidverse/data/robots/g1/g1_23dof_lock_wrist_fitmotionONLY.xml}"
g1_default_stand_config="${G1_DEFAULT_STAND_CONFIG:-humanoidverse/config/robot/g1/g1_23dof_lock_wrist.yaml}"
runtime_asset_root="${G1_RUNTIME_ASSET_ROOT:-humanoidverse/asset_zoo/robots/unitree_g1}"
runtime_xml_file="${G1_RUNTIME_XML_FILE:-xmls/g1_with_hand.xml}"
scene_robot_profile="${G1_SCENE_ROBOT_PROFILE:-g1_23dof_gripper}"
gripper_side="${GRIPPER_SIDE:-right}"
case "${gripper_side,,}" in
    left|right)
        gripper_side="${gripper_side,,}"
        ;;
    *)
        echo "[g1-runtime] unsupported GRIPPER_SIDE=$gripper_side (expected left or right)" >&2
        exit 2
        ;;
esac
pick_place_keypoint_name="${PICK_PLACE_KEYPOINT_NAME:-${gripper_side}_hand_link}"
pick_place_current_site_name="${PICK_PLACE_CURRENT_SITE_NAME:-${gripper_side}_gripper_center}"
scene_runtime_root="${SCENE_RUNTIME_ROOT:-$repo_root/logs/runtime_scene_metadata}"
scene_source_dir="${SCENE_SOURCE_DIR:-$repo_root/data/scene_manitwin_pantene}"
if [[ -n "${SCENE_METADATA_PATH:-}" ]]; then
    scene_metadata="$SCENE_METADATA_PATH"
    scene_dir="$(dirname "$scene_metadata")"
else
    mkdir -p "$scene_runtime_root"
    scene_dir="$(mktemp -d "$scene_runtime_root/g1_pick_place_$(date +%Y%m%d_%H%M%S)_XXXXXX")"
    scene_metadata="$scene_dir/scene_metadata.json"
fi
asset_dir="${ASSET_DIR:-$scene_source_dir/assets}"
target_object_name="${TARGET_OBJECT_NAME:-pantene_bottle}"
target_table_name="${TARGET_TABLE_NAME:-}"
pick_table_name="${PICK_TABLE_NAME:-${target_table_name:-pick_table}}"
place_table_name="${PLACE_TABLE_NAME:-place_table}"
place_target_name="${PLACE_TARGET_NAME:-place_target}"
motion_prompt="${MOTION_PROMPT:-walk toward the bottle and stop with the ${gripper_side} wrist aligned for grasping}"
kimodo_motion_dir="${KIMODO_MOTION_DIR:-$(dirname "$motion_file")}"
use_motion_server="${USE_MOTION_SERVER:-1}"
motion_server_url="${MOTION_SERVER_URL:-http://127.0.0.1:18766/generate}"
bootstrap_motion_mode="${BOOTSTRAP_MOTION_MODE:-stand}"
actuator_profile_robot_type="${ACTUATOR_PROFILE_ROBOT_TYPE:-$g1_robot_type}"
web_ui_enabled="${WEB_UI_ENABLED:-false}"
web_ui_host="${WEB_UI_HOST:-0.0.0.0}"
web_ui_port="${WEB_UI_PORT:-8080}"
web_ui_label="${WEB_UI_LABEL:-URCI G1 Kimodo Planner}"
web_ui_verbose="${WEB_UI_VERBOSE:-true}"
web_ui_update_every_n_steps="${WEB_UI_UPDATE_EVERY_N_STEPS:-2}"
web_ui_auto_track_pick_after_generate="${WEB_UI_AUTO_TRACK_PICK_AFTER_GENERATE:-false}"
manual_route_default_pose_path="${WEB_UI_MANUAL_ROUTE_DEFAULT_POSE_PATH:-${MANUAL_ROUTE_DEFAULT_POSE_PATH:-}}"
# Data collection is renderer-free by default.  Every G1 rollout records the
# lightweight MuJoCo state stream and videos are reconstructed offline from
# that stream; interactive/offscreen rendering remains an explicit opt-in.
mujoco_render="${MUJOCO_RENDER:-false}"
offscreen_video="${OFFSCREEN_VIDEO:-false}"
offscreen_width="${OFFSCREEN_WIDTH:-1280}"
offscreen_height="${OFFSCREEN_HEIGHT:-720}"
motion_ref_points_enabled="${MOTION_REF_POINTS_ENABLED:-false}"
motion_ref_ghost_enabled="${MOTION_REF_GHOST_ENABLED:-true}"
motion_ref_ghost_alpha="${MOTION_REF_GHOST_ALPHA:-0.34}"
motion_ref_ghost_color="${MOTION_REF_GHOST_COLOR:-[0,210,255]}"
grasp_pose_visual_enabled="${GRASP_POSE_VISUAL_ENABLED:-false}"
phase_overlay_enabled="${PHASE_OVERLAY_ENABLED:-false}"
tracking_diagnostics_enabled="${TRACKING_DIAGNOSTICS_ENABLED:-false}"
tracking_diagnostics_interval_steps="${TRACKING_DIAGNOSTICS_INTERVAL_STEPS:-50}"
camera_lookat_x="${MUJOCO_CAMERA_LOOKAT_X:-}"
camera_lookat_y="${MUJOCO_CAMERA_LOOKAT_Y:-}"
camera_lookat_z="${MUJOCO_CAMERA_LOOKAT_Z:-}"
camera_distance="${MUJOCO_CAMERA_DISTANCE:-}"
camera_azimuth="${MUJOCO_CAMERA_AZIMUTH:-}"
camera_elevation="${MUJOCO_CAMERA_ELEVATION:-}"
camera_dynamic="${MUJOCO_CAMERA_DYNAMIC:-}"
# Keep policy timing coupled to the checkpoint config. These variables are
# optional diagnostic overrides, not duplicated defaults.
motion_time_advance_enabled="${MOTION_TIME_ADVANCE_ENABLED:-}"
motion_advance_support_s="${MOTION_ADVANCE_SUPPORT_S:-}"
motion_advance_sampling_mode="${MOTION_ADVANCE_SAMPLING_MODE:-}"
motion_advance_frequency_hz="${MOTION_ADVANCE_FREQUENCY_HZ:-}"
motion_advance_coverage_probability="${MOTION_ADVANCE_COVERAGE_PROBABILITY:-}"
motion_advance_latency_profile_json="${MOTION_ADVANCE_LATENCY_PROFILE_JSON:-}"
policy_control_gains_source="${POLICY_CONTROL_GAINS_SOURCE:-checkpoint}"
policy_ankle_roll_stiffness="${G1_POLICY_ANKLE_ROLL_STIFFNESS:-}"
policy_ankle_roll_damping="${G1_POLICY_ANKLE_ROLL_DAMPING:-}"
policy_hip_roll_damping="${G1_POLICY_HIP_ROLL_DAMPING:-}"
extra_control_hand_stiffness="${G1_EXTRA_CONTROL_HAND_STIFFNESS:-}"
extra_control_hand_damping="${G1_EXTRA_CONTROL_HAND_DAMPING:-}"
extra_control_effort_limit_list="${G1_EXTRA_CONTROL_EFFORT_LIMIT_LIST:-}"
extra_control_closed_effort_limit_list="${G1_EXTRA_CONTROL_CLOSED_EFFORT_LIMIT_LIST:-}"
mujoco_sim_fps="${G1_MUJOCO_SIM_FPS:-}"
mujoco_control_decimation="${G1_MUJOCO_CONTROL_DECIMATION:-}"
grasp_constraint_enabled="${PICK_PLACE_GRASP_CONSTRAINT_ENABLED:-true}"
grasp_finger_friction="${PICK_PLACE_FINGER_FRICTION:-[24.0,1.4,0.08]}"
grasp_g1_thumb_pad_profile="${PICK_PLACE_G1_THUMB_PAD_PROFILE:-legacy}"
manual_motion_approval="${PICK_PLACE_MANUAL_MOTION_APPROVAL:-false}"
defer_initial_request="${PICK_PLACE_DEFER_INITIAL_REQUEST:-false}"
defer_place_request="${PICK_PLACE_DEFER_PLACE_REQUEST:-false}"
pick_test_only="${PICK_PLACE_PICK_TEST_ONLY:-false}"
stop_on_pick_test_success="${PICK_PLACE_STOP_ON_PICK_TEST_SUCCESS:-false}"
pick_place_roundtrip_enabled="${PICK_PLACE_ROUNDTRIP_ENABLED:-false}"
pick_place_roundtrip_return_target_name="${PICK_PLACE_ROUNDTRIP_RETURN_TARGET_NAME:-return_target}"
pick_place_sequence_enabled="${PICK_PLACE_SEQUENCE_ENABLED:-true}"
grasp_scene_enabled="${GRASP_SCENE_ENABLED:-true}"
grasp_contact_preset="${GROOT_SPATIAL_GRASP_CONTACT_PRESET:-stable}"
gripper_schedule_enabled="${GRIPPER_SCHEDULE_ENABLED:-false}"
gripper_schedule_close_phase="${GRIPPER_SCHEDULE_CLOSE_PHASE:-0.88}"
gripper_schedule_left_close_phase="${GRIPPER_SCHEDULE_LEFT_CLOSE_PHASE:-$gripper_schedule_close_phase}"
gripper_schedule_right_close_phase="${GRIPPER_SCHEDULE_RIGHT_CLOSE_PHASE:-$gripper_schedule_close_phase}"
gripper_schedule_preclose_phase="${GRIPPER_SCHEDULE_PRECLOSE_PHASE:-null}"
gripper_schedule_preclose_release_phase="${GRIPPER_SCHEDULE_PRECLOSE_RELEASE_PHASE:-null}"
gripper_schedule_preclose_side="${GRIPPER_SCHEDULE_PRECLOSE_SIDE:-both}"
gripper_schedule_preclose_ramp_phase="${GRIPPER_SCHEDULE_PRECLOSE_RAMP_PHASE:-0.0}"
gripper_schedule_preclose_fraction="${GRIPPER_SCHEDULE_PRECLOSE_FRACTION:-0.0}"
gripper_schedule_preclose_proximal_fraction="${GRIPPER_SCHEDULE_PRECLOSE_PROXIMAL_FRACTION:-$gripper_schedule_preclose_fraction}"
gripper_schedule_preclose_distal_fraction="${GRIPPER_SCHEDULE_PRECLOSE_DISTAL_FRACTION:-$gripper_schedule_preclose_fraction}"
gripper_schedule_preclose_thumb_fraction="${GRIPPER_SCHEDULE_PRECLOSE_THUMB_FRACTION:-0.0}"
gripper_schedule_preclose_thumb_phase="${GRIPPER_SCHEDULE_PRECLOSE_THUMB_PHASE:-$gripper_schedule_preclose_phase}"
gripper_schedule_preclose_thumb_ramp_phase="${GRIPPER_SCHEDULE_PRECLOSE_THUMB_RAMP_PHASE:-$gripper_schedule_preclose_ramp_phase}"
gripper_schedule_preclose_thumb_0_fraction="${GRIPPER_SCHEDULE_PRECLOSE_THUMB_0_FRACTION:-$gripper_schedule_preclose_thumb_fraction}"
gripper_schedule_preclose_thumb_1_fraction="${GRIPPER_SCHEDULE_PRECLOSE_THUMB_1_FRACTION:-$gripper_schedule_preclose_thumb_fraction}"
gripper_schedule_preclose_thumb_2_fraction="${GRIPPER_SCHEDULE_PRECLOSE_THUMB_2_FRACTION:-$gripper_schedule_preclose_thumb_fraction}"
gripper_schedule_close_ramp_phase="${GRIPPER_SCHEDULE_CLOSE_RAMP_PHASE:-0.0}"
gripper_schedule_close_fraction="${GRIPPER_SCHEDULE_CLOSE_FRACTION:-1.0}"
gripper_schedule_left_close_fraction="${GRIPPER_SCHEDULE_LEFT_CLOSE_FRACTION:-$gripper_schedule_close_fraction}"
gripper_schedule_right_close_fraction="${GRIPPER_SCHEDULE_RIGHT_CLOSE_FRACTION:-$gripper_schedule_close_fraction}"
gripper_schedule_left_proximal_close_fraction="${GRIPPER_SCHEDULE_LEFT_PROXIMAL_CLOSE_FRACTION:-$gripper_schedule_left_close_fraction}"
gripper_schedule_right_proximal_close_fraction="${GRIPPER_SCHEDULE_RIGHT_PROXIMAL_CLOSE_FRACTION:-$gripper_schedule_right_close_fraction}"
gripper_schedule_left_distal_close_fraction="${GRIPPER_SCHEDULE_LEFT_DISTAL_CLOSE_FRACTION:-$gripper_schedule_left_close_fraction}"
gripper_schedule_right_distal_close_fraction="${GRIPPER_SCHEDULE_RIGHT_DISTAL_CLOSE_FRACTION:-$gripper_schedule_right_close_fraction}"
gripper_schedule_tighten_phase="${GRIPPER_SCHEDULE_TIGHTEN_PHASE:-null}"
gripper_schedule_tighten_ramp_phase="${GRIPPER_SCHEDULE_TIGHTEN_RAMP_PHASE:-0.0}"
gripper_schedule_tighten_start_fraction="${GRIPPER_SCHEDULE_TIGHTEN_START_FRACTION:-1.0}"
gripper_schedule_left_tighten_fraction="${GRIPPER_SCHEDULE_LEFT_TIGHTEN_FRACTION:-$gripper_schedule_left_close_fraction}"
gripper_schedule_right_tighten_fraction="${GRIPPER_SCHEDULE_RIGHT_TIGHTEN_FRACTION:-$gripper_schedule_right_close_fraction}"
gripper_schedule_thumb_close_fraction="${GRIPPER_SCHEDULE_THUMB_CLOSE_FRACTION:-1.0}"
gripper_schedule_left_thumb_close_fraction="${GRIPPER_SCHEDULE_LEFT_THUMB_CLOSE_FRACTION:-$gripper_schedule_thumb_close_fraction}"
gripper_schedule_right_thumb_close_fraction="${GRIPPER_SCHEDULE_RIGHT_THUMB_CLOSE_FRACTION:-$gripper_schedule_thumb_close_fraction}"
gripper_schedule_thumb_close_delay_fraction="${GRIPPER_SCHEDULE_THUMB_CLOSE_DELAY_FRACTION:-0.0}"
gripper_schedule_thumb_0_close_fraction="${GRIPPER_SCHEDULE_THUMB_0_CLOSE_FRACTION:-$gripper_schedule_thumb_close_fraction}"
gripper_schedule_thumb_1_close_fraction="${GRIPPER_SCHEDULE_THUMB_1_CLOSE_FRACTION:-$gripper_schedule_thumb_close_fraction}"
gripper_schedule_thumb_2_close_fraction="${GRIPPER_SCHEDULE_THUMB_2_CLOSE_FRACTION:-$gripper_schedule_thumb_close_fraction}"
gripper_schedule_release_phase="${GRIPPER_SCHEDULE_RELEASE_PHASE:-null}"
gripper_schedule_release_ramp_phase="${GRIPPER_SCHEDULE_RELEASE_RAMP_PHASE:-0.0}"
gripper_schedule_left_before="${GRIPPER_SCHEDULE_LEFT_BEFORE:-open}"
gripper_schedule_right_before="${GRIPPER_SCHEDULE_RIGHT_BEFORE:-open}"
gripper_schedule_left_after="${GRIPPER_SCHEDULE_LEFT_AFTER:-open}"
gripper_schedule_right_after="${GRIPPER_SCHEDULE_RIGHT_AFTER:-closed}"
gripper_schedule_left_after_release="${GRIPPER_SCHEDULE_LEFT_AFTER_RELEASE:-open}"
gripper_schedule_right_after_release="${GRIPPER_SCHEDULE_RIGHT_AFTER_RELEASE:-open}"
gripper_schedule_grasp_constraint_enabled="${GRIPPER_SCHEDULE_GRASP_CONSTRAINT_ENABLED:-false}"
gripper_schedule_grasp_constraint_object_name="${GRIPPER_SCHEDULE_GRASP_CONSTRAINT_OBJECT_NAME:-}"
gripper_schedule_grasp_constraint_side="${GRIPPER_SCHEDULE_GRASP_CONSTRAINT_SIDE:-right}"
gripper_schedule_grasp_constraint_current_site="${GRIPPER_SCHEDULE_GRASP_CONSTRAINT_CURRENT_SITE:-}"
gripper_schedule_grasp_constraint_target_site="${GRIPPER_SCHEDULE_GRASP_CONSTRAINT_TARGET_SITE:-}"
gripper_schedule_grasp_constraint_max_error_m="${GRIPPER_SCHEDULE_GRASP_CONSTRAINT_MAX_ERROR_M:-0.04}"
gripper_schedule_completion_enabled="${GRIPPER_SCHEDULE_COMPLETION_ENABLED:-false}"
gripper_schedule_completion_mode="${GRIPPER_SCHEDULE_COMPLETION_MODE:-table_place}"
gripper_schedule_completion_check_phase="${GRIPPER_SCHEDULE_COMPLETION_CHECK_PHASE:-0.95}"
gripper_schedule_completion_failure_phase="${GRIPPER_SCHEDULE_COMPLETION_FAILURE_PHASE:-0.999}"
gripper_schedule_completion_door_hinge_joint_name="${GRIPPER_SCHEDULE_COMPLETION_DOOR_HINGE_JOINT_NAME:-}"
gripper_schedule_completion_door_handle_joint_name="${GRIPPER_SCHEDULE_COMPLETION_DOOR_HANDLE_JOINT_NAME:-}"
gripper_schedule_completion_minimum_handle_angle_rad="${GRIPPER_SCHEDULE_COMPLETION_MINIMUM_HANDLE_ANGLE_RAD:-0.0}"
gripper_schedule_completion_minimum_door_angle_rad="${GRIPPER_SCHEDULE_COMPLETION_MINIMUM_DOOR_ANGLE_RAD:-0.0}"
gripper_schedule_completion_causal_handle_angle_rad="${GRIPPER_SCHEDULE_COMPLETION_CAUSAL_HANDLE_ANGLE_RAD:-0.0}"
gripper_schedule_completion_causal_door_open_angle_rad="${GRIPPER_SCHEDULE_COMPLETION_CAUSAL_DOOR_OPEN_ANGLE_RAD:-0.0}"
gripper_schedule_completion_maximum_causal_handle_phase="${GRIPPER_SCHEDULE_COMPLETION_MAXIMUM_CAUSAL_HANDLE_PHASE:-1000000.0}"
gripper_schedule_completion_maximum_causal_door_open_phase="${GRIPPER_SCHEDULE_COMPLETION_MAXIMUM_CAUSAL_DOOR_OPEN_PHASE:-1000000.0}"
gripper_schedule_completion_require_causal_left_fist_door_contact="${GRIPPER_SCHEDULE_COMPLETION_REQUIRE_CAUSAL_LEFT_FIST_DOOR_CONTACT:-false}"
gripper_schedule_completion_minimum_causal_fist_door_normal_force_n="${GRIPPER_SCHEDULE_COMPLETION_MINIMUM_CAUSAL_FIST_DOOR_NORMAL_FORCE_N:-0.0}"
gripper_schedule_completion_maximum_causal_fist_door_contact_phase="${GRIPPER_SCHEDULE_COMPLETION_MAXIMUM_CAUSAL_FIST_DOOR_CONTACT_PHASE:-1000000.0}"
gripper_schedule_completion_maximum_causal_fist_contact_to_door_open_time_s="${GRIPPER_SCHEDULE_COMPLETION_MAXIMUM_CAUSAL_FIST_CONTACT_TO_DOOR_OPEN_TIME_S:-1000000.0}"
gripper_schedule_completion_reject_non_fist_robot_door_contact_before_door_open="${GRIPPER_SCHEDULE_COMPLETION_REJECT_NON_FIST_ROBOT_DOOR_CONTACT_BEFORE_DOOR_OPEN:-false}"
gripper_schedule_completion_maximum_pre_handle_door_angle_rad="${GRIPPER_SCHEDULE_COMPLETION_MAXIMUM_PRE_HANDLE_DOOR_ANGLE_RAD:-1000000.0}"
gripper_schedule_completion_maximum_pre_handle_door_leaf_normal_force_n="${GRIPPER_SCHEDULE_COMPLETION_MAXIMUM_PRE_HANDLE_DOOR_LEAF_NORMAL_FORCE_N:-1000000.0}"
gripper_schedule_completion_minimum_final_root_x_m="${GRIPPER_SCHEDULE_COMPLETION_MINIMUM_FINAL_ROOT_X_M:--1000000.0}"
gripper_schedule_completion_maximum_final_abs_root_y_m="${GRIPPER_SCHEDULE_COMPLETION_MAXIMUM_FINAL_ABS_ROOT_Y_M:-1000000.0}"
gripper_schedule_completion_object_body_name="${GRIPPER_SCHEDULE_COMPLETION_OBJECT_BODY_NAME:-}"
gripper_schedule_completion_object_placement_mode="${GRIPPER_SCHEDULE_COMPLETION_OBJECT_PLACEMENT_MODE:-table_upright}"
gripper_schedule_completion_table_center_site="${GRIPPER_SCHEDULE_COMPLETION_TABLE_CENTER_SITE:-}"
gripper_schedule_completion_left_hand_site="${GRIPPER_SCHEDULE_COMPLETION_LEFT_HAND_SITE:-}"
gripper_schedule_completion_left_handle_site="${GRIPPER_SCHEDULE_COMPLETION_LEFT_HANDLE_SITE:-}"
gripper_schedule_completion_right_hand_site="${GRIPPER_SCHEDULE_COMPLETION_RIGHT_HAND_SITE:-}"
gripper_schedule_completion_right_handle_site="${GRIPPER_SCHEDULE_COMPLETION_RIGHT_HANDLE_SITE:-}"
gripper_schedule_completion_support_half_extents_xy_m="${GRIPPER_SCHEDULE_COMPLETION_SUPPORT_HALF_EXTENTS_XY_M:-[0.0,0.0]}"
gripper_schedule_completion_table_radius_m="${GRIPPER_SCHEDULE_COMPLETION_TABLE_RADIUS_M:-0.0}"
gripper_schedule_completion_table_radial_margin_m="${GRIPPER_SCHEDULE_COMPLETION_TABLE_RADIAL_MARGIN_M:-0.0}"
gripper_schedule_completion_max_bottom_height_error_m="${GRIPPER_SCHEDULE_COMPLETION_MAX_BOTTOM_HEIGHT_ERROR_M:-0.035}"
gripper_schedule_completion_max_upright_error_deg="${GRIPPER_SCHEDULE_COMPLETION_MAX_UPRIGHT_ERROR_DEG:-8.0}"
gripper_schedule_completion_max_linear_speed_m_s="${GRIPPER_SCHEDULE_COMPLETION_MAX_LINEAR_SPEED_M_S:-0.06}"
gripper_schedule_completion_max_angular_speed_rad_s="${GRIPPER_SCHEDULE_COMPLETION_MAX_ANGULAR_SPEED_RAD_S:-0.35}"
gripper_schedule_completion_required_stable_steps="${GRIPPER_SCHEDULE_COMPLETION_REQUIRED_STABLE_STEPS:-15}"
gripper_schedule_completion_stop_on_success="${GRIPPER_SCHEDULE_COMPLETION_STOP_ON_SUCCESS:-true}"
gripper_schedule_completion_stop_on_failure="${GRIPPER_SCHEDULE_COMPLETION_STOP_ON_FAILURE:-true}"
use_initial_motion_file="${PICK_PLACE_USE_INITIAL_MOTION_FILE:-false}"
if [[ "$use_motion_server" != "1" ]]; then
    use_initial_motion_file="${PICK_PLACE_USE_INITIAL_MOTION_FILE:-true}"
fi
approach_root_waypoints_scene_xy="${APPROACH_ROOT_WAYPOINTS_SCENE_XY:-null}"
approach_constraints_override_path="${APPROACH_CONSTRAINTS_OVERRIDE_PATH:-}"
approach_num_frames_override="${APPROACH_NUM_FRAMES_OVERRIDE:-null}"
approach_prompt_texts_json="${APPROACH_PROMPT_TEXTS_JSON:-null}"
approach_prompt_num_frames_json="${APPROACH_PROMPT_NUM_FRAMES_JSON:-null}"
align_scene_root_to_initial_motion="${ALIGN_SCENE_ROOT_TO_INITIAL_MOTION:-false}"
if [[ "$use_initial_motion_file" == "true" ]]; then
    align_scene_root_to_initial_motion="${ALIGN_SCENE_ROOT_TO_INITIAL_MOTION:-true}"
fi
hand_backoff="${HAND_BACKOFF:-0.30}"
approach_backoff="${APPROACH_BACKOFF:-0.00}"
hand_left_offset="${HAND_LEFT_OFFSET:-0.12}"
hand_height_offset="${HAND_HEIGHT_OFFSET:-0.00}"
robot_standoff="${ROBOT_STANDOFF:-0.32}"
approach_root_lowering="${APPROACH_ROOT_LOWERING:-0.00}"
approach_anchor_stride_frames="${APPROACH_ANCHOR_STRIDE_FRAMES:-30}"
ee_hold_anchor_count="${EE_HOLD_ANCHOR_COUNT:-3}"
root_mid_anchor_count="${ROOT_MID_ANCHOR_COUNT:-2}"
approach_final_hold_frames="${APPROACH_FINAL_HOLD_FRAMES:-20}"
right_hand_root_left_bias_m="${RIGHT_HAND_ROOT_LEFT_BIAS_M:-0.12}"
right_hand_object_pregrasp="${RIGHT_HAND_OBJECT_PREGRASP:-true}"
right_hand_table_clearance_m="${RIGHT_HAND_TABLE_CLEARANCE_M:-0.08}"
right_hand_root_object_backoff_m="${RIGHT_HAND_ROOT_OBJECT_BACKOFF_M:-0.55}"
right_hand_root_solve_from_grasp="${RIGHT_HAND_ROOT_SOLVE_FROM_GRASP:-true}"
right_hand_comfort_reach_offset="${RIGHT_HAND_COMFORT_REACH_OFFSET:-[0.46,-0.16,0.0]}"
right_hand_final_pose_mode="${RIGHT_HAND_FINAL_POSE_MODE:-grasp}"
place_right_hand_final_pose_mode="${PLACE_RIGHT_HAND_FINAL_POSE_MODE:-pregrasp}"
right_hand_rotation_mode="${RIGHT_HAND_ROTATION_MODE:-metadata}"
kimodo_walk_hand_pose="${KIMODO_WALK_HAND_POSE:-rest}"
kimodo_walk_hand_template="${KIMODO_WALK_HAND_TEMPLATE:-data/kimodo_motions/codex_mainchain_walk_hand_template_v1_constraints.json}"
constraint_style="${CONSTRAINT_STYLE:-demo-sparse}"
kimodo_seed="${KIMODO_SEED:-42}"
kimodo_text_cfg_weight="${KIMODO_TEXT_CFG_WEIGHT:-2.0}"
kimodo_constraint_cfg_weight="${KIMODO_CONSTRAINT_CFG_WEIGHT:-2.0}"
ik_grasp_root_enabled="${IK_GRASP_ROOT_ENABLED:-true}"
ik_grasp_append_enabled="${IK_GRASP_APPEND_ENABLED:-false}"
ik_grasp_kimodo_reach_hand="${IK_GRASP_KIMODO_REACH_HAND:-$gripper_side}"
ik_grasp_interpolation_frames="${IK_GRASP_INTERPOLATION_FRAMES:-90}"
ik_grasp_hold_frames="${IK_GRASP_HOLD_FRAMES:-30}"
ik_grasp_max_position_error_m="${IK_GRASP_MAX_POSITION_ERROR_M:-0.020}"
ik_grasp_max_rotation_error_deg="${IK_GRASP_MAX_ROTATION_ERROR_DEG:-5.0}"
ik_grasp_min_joint_margin_rad="${IK_GRASP_MIN_JOINT_MARGIN_RAD:-0.0}"
ik_root_table_clearance_m="${IK_ROOT_TABLE_CLEARANCE_M:-0.40}"
ik_min_root_table_clearance_m="${IK_MIN_ROOT_TABLE_CLEARANCE_M:-$ik_root_table_clearance_m}"
ik_max_yaw_facing_error_deg="${IK_MAX_YAW_FACING_ERROR_DEG:-25.0}"
ik_max_waist_roll_rad="${IK_MAX_WAIST_ROLL_RAD:-0.005}"
ik_max_waist_pitch_rad="${IK_MAX_WAIST_PITCH_RAD:-0.45}"
ik_max_root_lowering_m="${IK_MAX_ROOT_LOWERING_M:-0.16}"
stand_motion_prompt="${STAND_MOTION_PROMPT:-a person stands still}"
stand_motion_source="${STAND_MOTION_SOURCE:-default}"
stand_motion_regenerate="${STAND_MOTION_REGENERATE:-true}"
stand_motion_frames="${STAND_MOTION_FRAMES:-90}"
stand_motion_fps="${STAND_MOTION_FPS:-30}"
stand_motion_anchor_count="${STAND_MOTION_ANCHOR_COUNT:-10}"
stand_hand_pose="${STAND_HAND_POSE:-rest}"
bootstrap_stand_request_timeout_s="${BOOTSTRAP_STAND_REQUEST_TIMEOUT_S:-3600}"


int_or_default() {
    local value="$1"
    local default_value="$2"
    if [[ "$value" =~ ^-?[0-9]+$ ]]; then
        printf "%s" "$value"
    else
        printf "%s" "$default_value"
    fi
}

idle_frames="${IDLE_FRAMES:-45}"
walk_frames="${WALK_FRAMES:-120}"
pick_segment_min_frames="$(int_or_default "${PICK_SEGMENT_MIN_FRAMES:-50}" 50)"
pick_segment_max_frames="$(int_or_default "${PICK_SEGMENT_MAX_FRAMES:-200}" 200)"
if (( pick_segment_min_frames < 1 )); then
    pick_segment_min_frames=1
fi
if (( pick_segment_max_frames < pick_segment_min_frames )); then
    pick_segment_max_frames="$pick_segment_min_frames"
fi
approach_frames="$(int_or_default "${APPROACH_FRAMES:-${PICK_SEGMENT_FRAMES:-100}}" 100)"
if (( approach_frames < pick_segment_min_frames )); then
    approach_frames="$pick_segment_min_frames"
fi
if (( approach_frames > pick_segment_max_frames )); then
    approach_frames="$pick_segment_max_frames"
fi

post_grasp_steps="${POST_GRASP_STEPS:-500}"
post_place_steps="${POST_PLACE_STEPS:-500}"
post_lift_height_m="${POST_LIFT_HEIGHT_M:-0.10}"
export G1_PURE_MOTION_TRACKING_ONLY="${G1_PURE_MOTION_TRACKING_ONLY:-true}"
pre_grasp_align_steps="${PICK_PLACE_PRE_GRASP_ALIGN_STEPS:-0}"
place_motion_prompt="${PLACE_MOTION_PROMPT:-keep the bottle grasped, move to the second table, and stop with the ${gripper_side} wrist in a careful pre-place pose above the target spot}"
pick_place_close_joint_pid_enabled="${PICK_PLACE_CLOSE_JOINT_PID_ENABLED:-false}"
pick_place_close_joint_pid_joint_names="${PICK_PLACE_CLOSE_JOINT_PID_JOINT_NAMES:-[waist_roll_joint,waist_pitch_joint,waist_yaw_joint,${gripper_side}_shoulder_pitch_joint,${gripper_side}_shoulder_roll_joint,${gripper_side}_shoulder_yaw_joint,${gripper_side}_elbow_joint]}"
pick_place_close_joint_pid_kp="${PICK_PLACE_CLOSE_JOINT_PID_KP:-}"
pick_place_close_joint_pid_ki="${PICK_PLACE_CLOSE_JOINT_PID_KI:-}"
pick_place_close_joint_pid_kd="${PICK_PLACE_CLOSE_JOINT_PID_KD:-}"
pick_place_close_joint_pid_integral_limit="${PICK_PLACE_CLOSE_JOINT_PID_INTEGRAL_LIMIT:-0.15}"
pick_place_close_joint_pid_ramp_steps="${PICK_PLACE_CLOSE_JOINT_PID_RAMP_STEPS:-12}"
pick_place_close_joint_pid_active_stages="${PICK_PLACE_CLOSE_JOINT_PID_ACTIVE_STAGES:-[close_gripper]}"
pick_place_close_joint_pid_schedule_activation_phase="${PICK_PLACE_CLOSE_JOINT_PID_SCHEDULE_ACTIVATION_PHASE:-0.0}"
pick_place_close_joint_pid_target_offset="${PICK_PLACE_CLOSE_JOINT_PID_TARGET_OFFSET:-}"
pick_place_close_joint_pid_target_offset_activation_phase="${PICK_PLACE_CLOSE_JOINT_PID_TARGET_OFFSET_ACTIVATION_PHASE:-0.0}"
pick_place_close_joint_pid_target_offset_ramp_phase="${PICK_PLACE_CLOSE_JOINT_PID_TARGET_OFFSET_RAMP_PHASE:-0.0}"
wrist_reference_pid_enabled="${WRIST_REFERENCE_PID_ENABLED:-true}"
wrist_reference_pid_joint_names="${WRIST_REFERENCE_PID_JOINT_NAMES:-[left_wrist_roll_joint,left_wrist_pitch_joint,left_wrist_yaw_joint,right_wrist_roll_joint,right_wrist_pitch_joint,right_wrist_yaw_joint]}"
wrist_reference_pid_kp="${WRIST_REFERENCE_PID_KP:-}"
wrist_reference_pid_ki="${WRIST_REFERENCE_PID_KI:-}"
wrist_reference_pid_kd="${WRIST_REFERENCE_PID_KD:-}"
wrist_reference_pid_integral_limit="${WRIST_REFERENCE_PID_INTEGRAL_LIMIT:-0.45}"
wrist_reference_pid_active_stages="${WRIST_REFERENCE_PID_ACTIVE_STAGES:-[always]}"
wrist_reference_pid_ramp_steps="${WRIST_REFERENCE_PID_RAMP_STEPS:-1}"
wrist_reference_pid_world_frame_tracking_enabled="${WRIST_REFERENCE_PID_WORLD_FRAME_TRACKING_ENABLED:-false}"
wrist_reference_pid_site_tracking_enabled="${WRIST_REFERENCE_PID_SITE_TRACKING_ENABLED:-false}"
wrist_reference_pid_site_tracking_position_weight="${WRIST_REFERENCE_PID_SITE_TRACKING_POSITION_WEIGHT:-1.0}"
wrist_reference_pid_site_tracking_rotation_length_m="${WRIST_REFERENCE_PID_SITE_TRACKING_ROTATION_LENGTH_M:-0.12}"
wrist_reference_pid_site_tracking_iterations="${WRIST_REFERENCE_PID_SITE_TRACKING_ITERATIONS:-8}"
wrist_reference_pid_site_tracking_damping="${WRIST_REFERENCE_PID_SITE_TRACKING_DAMPING:-0.00025}"
wrist_reference_pid_site_tracking_max_solver_step_rad="${WRIST_REFERENCE_PID_SITE_TRACKING_MAX_SOLVER_STEP_RAD:-0.06}"
wrist_reference_pid_site_tracking_max_target_speed_rad_s="${WRIST_REFERENCE_PID_SITE_TRACKING_MAX_TARGET_SPEED_RAD_S:-0.75}"
wrist_reference_pid_site_tracking_pick_activation_phase="${WRIST_REFERENCE_PID_SITE_TRACKING_PICK_ACTIVATION_PHASE:-0.0}"
wrist_reference_pid_target_offset="${WRIST_REFERENCE_PID_TARGET_OFFSET:-}"
wrist_reference_pid_target_offset_activation_phase="${WRIST_REFERENCE_PID_TARGET_OFFSET_ACTIVATION_PHASE:-0.0}"
wrist_reference_pid_target_offset_ramp_phase="${WRIST_REFERENCE_PID_TARGET_OFFSET_RAMP_PHASE:-0.0}"
gripper_close_error_threshold_m="${GRIPPER_CLOSE_ERROR_THRESHOLD_M:-0.02}"
place_error_threshold_m="${PLACE_ERROR_THRESHOLD_M:-0.02}"
# G1's pelvis qpos height in this scene/XML tracks near zero (and can dip slightly
# negative) during normal bootstrap/walk motion, so keep the height guard lenient
# and rely on roll/pitch plus non-foot ground contact for real fall detection.
fall_reset_min_height_m="${FALL_RESET_MIN_HEIGHT_M:--0.25}"
fall_reset_max_abs_roll="${FALL_RESET_MAX_ABS_ROLL:-1.05}"
fall_reset_max_abs_pitch="${FALL_RESET_MAX_ABS_PITCH:-1.05}"
fall_reset_on_non_foot_ground_contact="${FALL_RESET_ON_NON_FOOT_GROUND_CONTACT:-True}"
pick_motion_warmup_duration_s="${PICK_MOTION_WARMUP_DURATION_S:-1.5}"
place_motion_warmup_duration_s="${PLACE_MOTION_WARMUP_DURATION_S:-0.8}"
pick_place_motion_start_stabilization_enabled="${PICK_PLACE_MOTION_START_STABILIZATION_ENABLED:-true}"
pick_place_motion_start_stabilization_min_steps="${PICK_PLACE_MOTION_START_STABILIZATION_MIN_STEPS:-60}"
pick_place_motion_start_stabilization_stable_steps="${PICK_PLACE_MOTION_START_STABILIZATION_STABLE_STEPS:-30}"
pick_place_motion_start_stabilization_max_steps="${PICK_PLACE_MOTION_START_STABILIZATION_MAX_STEPS:-500}"
pick_place_motion_start_stabilization_max_base_lin_vel="${PICK_PLACE_MOTION_START_STABILIZATION_MAX_BASE_LIN_VEL:-0.08}"
pick_place_motion_start_stabilization_max_base_ang_vel="${PICK_PLACE_MOTION_START_STABILIZATION_MAX_BASE_ANG_VEL:-0.20}"
pick_place_motion_start_stabilization_max_dof_vel="${PICK_PLACE_MOTION_START_STABILIZATION_MAX_DOF_VEL:-0.70}"
pick_place_motion_start_stabilization_max_roll_pitch="${PICK_PLACE_MOTION_START_STABILIZATION_MAX_ROLL_PITCH:-0.25}"
pick_place_motion_start_stabilization_min_height="${PICK_PLACE_MOTION_START_STABILIZATION_MIN_HEIGHT:--0.25}"
pick_place_motion_start_stabilization_max_dof_error="${PICK_PLACE_MOTION_START_STABILIZATION_MAX_DOF_ERROR:-0.22}"
pick_place_motion_start_stabilization_release_on_body_stable="${PICK_PLACE_MOTION_START_STABILIZATION_RELEASE_ON_BODY_STABLE:-false}"
pick_place_motion_start_stabilization_timeout_action="${PICK_PLACE_MOTION_START_STABILIZATION_TIMEOUT_ACTION:-continue}"
pick_place_motion_start_stabilization_log_interval_steps="${PICK_PLACE_MOTION_START_STABILIZATION_LOG_INTERVAL_STEPS:-50}"
pick_place_reset_to_motion_start_before_pick_tracking="${PICK_PLACE_RESET_TO_MOTION_START_BEFORE_PICK_TRACKING:-true}"
recording_steps="${RECORDING_STEPS:-null}"
recording_enabled="${RECORDING_ENABLED:-false}"
replay_capture_enabled="${MUJOCO_REPLAY_CAPTURE_ENABLED:-true}"
export MUJOCO_REPLAY_CAPTURE_ENABLED="$replay_capture_enabled"
recording_fps="${RECORDING_FPS:-25}"

if [[ -f "$conda_prefix/lib/libstdc++.so.6" ]]; then
    export LD_PRELOAD="$conda_prefix/lib/libstdc++.so.6${LD_PRELOAD:+:$LD_PRELOAD}"
fi

export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$repo_root/.cache}"
export TMPDIR="${TMPDIR:-$repo_root/.cache/tmp}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$XDG_CACHE_HOME/matplotlib}"
export MOTIONLIB_MJCF="$motionlib_mjcf"
mkdir -p "$XDG_CACHE_HOME" "$TMPDIR" "$MPLCONFIGDIR"

if [[ "${SCENE_METADATA_PRESERVE:-false}" != "true" || ! -s "$scene_metadata" || ! -s "$runtime_asset_root/$runtime_xml_file" ]]; then
    echo "The collector requires the prepared task MJCF and scene metadata." >&2
    exit 3
fi
echo "[scene] using prepared task MJCF and metadata: ${scene_metadata}"

if [[ "$use_motion_server" != "0" || ! -s "$motion_file" ]]; then
    echo "A compiled initial reference is required for data collection." >&2
    exit 3
fi
bootstrap_motion_file="$motion_file"

num_frames=$((idle_frames + walk_frames + approach_frames + approach_final_hold_frames))
idle_end_frame=$((idle_frames - 1))
walk_end_frame=$((num_frames - 1))
total_runtime_frames=$((num_frames + post_grasp_steps + idle_frames + walk_frames + approach_frames + approach_final_hold_frames + post_place_steps + 400))
motion_len_seconds="$(
    awk \
        -v total_frames="$total_runtime_frames" \
        'BEGIN {
            if (total_frames <= 1) {
                printf "0.000000"
            } else {
                printf "%.6f", (total_frames - 1) / 30.0
            }
        }'
)"
if [[ -n "${MOTION_LEN_SECONDS_OVERRIDE:-}" ]]; then
    motion_len_seconds="$MOTION_LEN_SECONDS_OVERRIDE"
fi
idle_end_phase="$(
    awk \
        -v end_frame="$idle_end_frame" \
        -v total_frames="$total_runtime_frames" \
        'BEGIN {
            if (total_frames <= 1) {
                printf "0.000000"
            } else {
                printf "%.6f", end_frame / (total_frames - 1)
            }
        }'
)"
walk_end_phase="$(
    awk \
        -v end_frame="$walk_end_frame" \
        -v total_frames="$total_runtime_frames" \
        'BEGIN {
            if (total_frames <= 1) {
                printf "0.000000"
            } else {
                printf "%.6f", end_frame / (total_frames - 1)
            }
        }'
)"
grasp_end_phase="0.45"
close_end_phase="0.62"
echo "[pick-place] first_motion_frames=${num_frames}, grasp_steps=${post_grasp_steps}, place_steps=${post_place_steps}"
echo "[pick-place] pick_segment_frames=${approach_frames} (range ${pick_segment_min_frames}-${pick_segment_max_frames})"
echo "[pick-place] motion_len_seconds=${motion_len_seconds}, close_error_threshold=${gripper_close_error_threshold_m}m, place_error_threshold=${place_error_threshold_m}m"
echo "[pick-place] pick HD video=${WEB_PICK_VIDEO_RECORDING_WIDTH}x${WEB_PICK_VIDEO_RECORDING_HEIGHT}@${WEB_PICK_VIDEO_RECORDING_FPS}fps for ${WEB_PICK_VIDEO_RECORDING_STEPS} control steps"
echo "[pick-place] recording_steps=${recording_steps}"
echo "[pick-place] closed-loop recording enabled=${recording_enabled}; dual_view=${MUJOCO_RECORDING_DUAL_VIEW:-false}"
echo "[g1-runtime] renderer-free replay capture=${replay_capture_enabled}; output=${MUJOCO_REPLAY_OUTPUT_PATH:-auto}"
echo "[g1-runtime] robot_config=${g1_robot_config}, policy_robot_type=${actuator_profile_robot_type}"
echo "[g1-runtime] gain_profile=${g1_policy_gain_profile}"
echo "[g1-runtime] policy gains source=${policy_control_gains_source}; robot profile=${g1_robot_config} supplies gripper runtime structure"
echo "[g1-runtime] policy roll-axis overrides: ankle_kp=${policy_ankle_roll_stiffness:-config}, ankle_kd=${policy_ankle_roll_damping:-config}, hip_kd=${policy_hip_roll_damping:-config}"
echo "[g1-runtime] wrist PID overrides: kp=${wrist_reference_pid_kp:-config} ki=${wrist_reference_pid_ki:-config} kd=${wrist_reference_pid_kd:-config}"
echo "[g1-runtime] close-joint PID overrides: kp=${pick_place_close_joint_pid_kp:-config} ki=${pick_place_close_joint_pid_ki:-config} kd=${pick_place_close_joint_pid_kd:-config}"
echo "[g1-runtime] runtime_xml=${runtime_asset_root}/${runtime_xml_file}"
echo "[g1-runtime] motionlib_mjcf=${motionlib_mjcf}"
echo "[g1-runtime] stand_bootstrap=${bootstrap_motion_file}, source=${stand_motion_source}, regenerate=${stand_motion_regenerate}"
echo "[g1-runtime] grasp_hand=${gripper_side}, keypoint=${pick_place_keypoint_name}, current_site=${pick_place_current_site_name}"
echo "[g1-runtime] motion_time_advance=${motion_time_advance_enabled:-checkpoint-config}, support=${motion_advance_support_s:-checkpoint-config}, sampling=${motion_advance_sampling_mode:-checkpoint-config}, frequency_hz=${motion_advance_frequency_hz:-checkpoint-config}, coverage=${motion_advance_coverage_probability:-checkpoint-config}, profile=${motion_advance_latency_profile_json:-checkpoint-config}"

# Optional gain overrides are appended only when the caller explicitly sets
# them. With no overrides, Hydra keeps the values from the selected robot and
# deploy configs, allowing the runtime to resolve the effective gains there.
hydra_gain_overrides=()
if [[ -n "$policy_ankle_roll_stiffness" ]]; then
    hydra_gain_overrides+=("++robot.control.stiffness.ankle_roll=$policy_ankle_roll_stiffness")
fi
if [[ -n "$policy_ankle_roll_damping" ]]; then
    hydra_gain_overrides+=("++robot.control.damping.ankle_roll=$policy_ankle_roll_damping")
fi
if [[ -n "$policy_hip_roll_damping" ]]; then
    hydra_gain_overrides+=("++robot.control.damping.hip_roll=$policy_hip_roll_damping")
fi
if [[ -n "$pick_place_close_joint_pid_kp" ]]; then
    hydra_gain_overrides+=("+deploy.pick_place_sequence.close_joint_pid.kp=$pick_place_close_joint_pid_kp")
fi
if [[ -n "$pick_place_close_joint_pid_ki" ]]; then
    hydra_gain_overrides+=("+deploy.pick_place_sequence.close_joint_pid.ki=$pick_place_close_joint_pid_ki")
fi
if [[ -n "$pick_place_close_joint_pid_kd" ]]; then
    hydra_gain_overrides+=("+deploy.pick_place_sequence.close_joint_pid.kd=$pick_place_close_joint_pid_kd")
fi
if [[ -n "$pick_place_close_joint_pid_target_offset" ]]; then
    hydra_gain_overrides+=("+deploy.pick_place_sequence.close_joint_pid.target_offset=$pick_place_close_joint_pid_target_offset")
fi
if [[ -n "$wrist_reference_pid_kp" ]]; then
    hydra_gain_overrides+=("+deploy.wrist_reference_pid.kp=$wrist_reference_pid_kp")
fi
if [[ -n "$wrist_reference_pid_ki" ]]; then
    hydra_gain_overrides+=("+deploy.wrist_reference_pid.ki=$wrist_reference_pid_ki")
fi
if [[ -n "$wrist_reference_pid_kd" ]]; then
    hydra_gain_overrides+=("+deploy.wrist_reference_pid.kd=$wrist_reference_pid_kd")
fi
if [[ -n "$wrist_reference_pid_target_offset" ]]; then
    hydra_gain_overrides+=("+deploy.wrist_reference_pid.target_offset=$wrist_reference_pid_target_offset")
fi

hydra_motion_advance_overrides=()
if [[ -n "$motion_time_advance_enabled" ]]; then
    hydra_motion_advance_overrides+=("+domain_rand.motion_time_advance=$motion_time_advance_enabled")
fi
if [[ -n "$motion_advance_sampling_mode" ]]; then
    hydra_motion_advance_overrides+=("+domain_rand.advance_sampling.mode=$motion_advance_sampling_mode")
fi
if [[ -n "$motion_advance_frequency_hz" ]]; then
    hydra_motion_advance_overrides+=("+domain_rand.advance_sampling.frequency_hz=$motion_advance_frequency_hz")
fi
if [[ -n "$motion_advance_support_s" ]]; then
    hydra_motion_advance_overrides+=("+domain_rand.advance_sampling.support_s=$motion_advance_support_s")
fi
if [[ -n "$motion_advance_coverage_probability" ]]; then
    hydra_motion_advance_overrides+=("+domain_rand.advance_sampling.coverage_probability=$motion_advance_coverage_probability")
fi
if [[ -n "$motion_advance_latency_profile_json" ]]; then
    hydra_motion_advance_overrides+=("+domain_rand.advance_sampling.latency_profile_json=$motion_advance_latency_profile_json")
fi

hydra_camera_overrides=()
if [[ -n "$camera_lookat_x" ]]; then
    hydra_camera_overrides+=("+deploy.camera.lookat_x=$camera_lookat_x")
fi
if [[ -n "$camera_lookat_y" ]]; then
    hydra_camera_overrides+=("+deploy.camera.lookat_y=$camera_lookat_y")
fi
if [[ -n "$camera_lookat_z" ]]; then
    hydra_camera_overrides+=("+deploy.camera.lookat_z=$camera_lookat_z")
fi
if [[ -n "$camera_distance" ]]; then
    hydra_camera_overrides+=("+deploy.camera.distance=$camera_distance")
fi
if [[ -n "$camera_azimuth" ]]; then
    hydra_camera_overrides+=("+deploy.camera.azimuth=$camera_azimuth")
fi
if [[ -n "$camera_elevation" ]]; then
    hydra_camera_overrides+=("+deploy.camera.elevation=$camera_elevation")
fi
if [[ -n "$camera_dynamic" ]]; then
    hydra_camera_overrides+=("+deploy.camera.dynamic=$camera_dynamic")
fi

hydra_gripper_strength_overrides=()
if [[ -n "$extra_control_hand_stiffness" ]]; then
    hydra_gripper_strength_overrides+=(
        "++robot.extra_control.stiffness.hand=$extra_control_hand_stiffness"
    )
fi
if [[ -n "$extra_control_hand_damping" ]]; then
    hydra_gripper_strength_overrides+=(
        "++robot.extra_control.damping.hand=$extra_control_hand_damping"
    )
fi
if [[ -n "$extra_control_effort_limit_list" ]]; then
    hydra_gripper_strength_overrides+=(
        "++robot.extra_control.effort_limit_list=$extra_control_effort_limit_list"
    )
fi
if [[ -n "$extra_control_closed_effort_limit_list" ]]; then
    hydra_gripper_strength_overrides+=(
        "++robot.extra_control.closed_effort_limit_list=$extra_control_closed_effort_limit_list"
    )
fi

hydra_sim_overrides=()
if [[ -n "$mujoco_sim_fps" ]]; then
    hydra_sim_overrides+=("simulator.config.sim.fps=$mujoco_sim_fps")
fi
if [[ -n "$mujoco_control_decimation" ]]; then
    hydra_sim_overrides+=(
        "simulator.config.sim.control_decimation=$mujoco_control_decimation"
    )
fi

HYDRA_FULL_ERROR=1 MUJOCO_GL="${MUJOCO_GL:-egl}" "${conda_run[@]}" \
python -u humanoidverse/urci_gripper.py \
+opt=record \
+simulator=mujoco \
    "hydra.run.dir=${G1_INTERACTIVE_TASK_RUNTIME_DIR:?}/hydra" \
    "eval_log_dir=${G1_INTERACTIVE_TASK_RUNTIME_DIR:?}/eval_logs" \
+robot="$g1_robot_config" \
robot.asset.robot_type="${actuator_profile_robot_type}" \
robot.asset.asset_root="${runtime_asset_root}" \
robot.asset.xml_file="${runtime_xml_file}" \
+checkpoint="$checkpoint" \
recording="${recording_enabled}" \
++robot.motion.motion_file="$bootstrap_motion_file" \
++obs.motion_len="$motion_len_seconds" \
"${hydra_motion_advance_overrides[@]}" \
"${hydra_gain_overrides[@]}" \
"${hydra_camera_overrides[@]}" \
"${hydra_gripper_strength_overrides[@]}" \
"${hydra_sim_overrides[@]}" \
+deploy.policy_control_gains_source="${policy_control_gains_source}" \
+deploy.render="${mujoco_render}" \
+deploy.offscreen_video="${offscreen_video}" \
+deploy.offscreen_width="${offscreen_width}" \
+deploy.offscreen_height="${offscreen_height}" \
+deploy.motion_ref.enabled="${motion_ref_points_enabled}" \
+deploy.motion_ref.ghost_enabled="${motion_ref_ghost_enabled}" \
+deploy.motion_ref.ghost_alpha="${motion_ref_ghost_alpha}" \
+deploy.motion_ref.ghost_color="${motion_ref_ghost_color}" \
+deploy.grasp_pose_visual.enabled="${grasp_pose_visual_enabled}" \
+deploy.tracking_diagnostics.enabled="${tracking_diagnostics_enabled}" \
+deploy.tracking_diagnostics.interval_steps="${tracking_diagnostics_interval_steps}" \
+deploy.recording_steps="${recording_steps}" \
+deploy.recording_fps="${recording_fps}" \
+deploy.gripper_state=open \
+deploy.motion_warmup.enabled=False \
+deploy.gripper_schedule.enabled="${gripper_schedule_enabled}" \
++deploy.gripper_schedule.close_phase="${gripper_schedule_close_phase}" \
++deploy.gripper_schedule.left_close_phase="${gripper_schedule_left_close_phase}" \
++deploy.gripper_schedule.right_close_phase="${gripper_schedule_right_close_phase}" \
++deploy.gripper_schedule.preclose_phase="${gripper_schedule_preclose_phase}" \
++deploy.gripper_schedule.preclose_release_phase="${gripper_schedule_preclose_release_phase}" \
++deploy.gripper_schedule.preclose_side="${gripper_schedule_preclose_side}" \
++deploy.gripper_schedule.preclose_ramp_phase="${gripper_schedule_preclose_ramp_phase}" \
++deploy.gripper_schedule.preclose_fraction="${gripper_schedule_preclose_fraction}" \
++deploy.gripper_schedule.preclose_proximal_fraction="${gripper_schedule_preclose_proximal_fraction}" \
++deploy.gripper_schedule.preclose_distal_fraction="${gripper_schedule_preclose_distal_fraction}" \
++deploy.gripper_schedule.preclose_thumb_fraction="${gripper_schedule_preclose_thumb_fraction}" \
++deploy.gripper_schedule.preclose_thumb_phase="${gripper_schedule_preclose_thumb_phase}" \
++deploy.gripper_schedule.preclose_thumb_ramp_phase="${gripper_schedule_preclose_thumb_ramp_phase}" \
++deploy.gripper_schedule.preclose_thumb_0_fraction="${gripper_schedule_preclose_thumb_0_fraction}" \
++deploy.gripper_schedule.preclose_thumb_1_fraction="${gripper_schedule_preclose_thumb_1_fraction}" \
++deploy.gripper_schedule.preclose_thumb_2_fraction="${gripper_schedule_preclose_thumb_2_fraction}" \
++deploy.gripper_schedule.close_ramp_phase="${gripper_schedule_close_ramp_phase}" \
++deploy.gripper_schedule.close_fraction="${gripper_schedule_close_fraction}" \
++deploy.gripper_schedule.left_close_fraction="${gripper_schedule_left_close_fraction}" \
++deploy.gripper_schedule.right_close_fraction="${gripper_schedule_right_close_fraction}" \
++deploy.gripper_schedule.left_proximal_close_fraction="${gripper_schedule_left_proximal_close_fraction}" \
++deploy.gripper_schedule.right_proximal_close_fraction="${gripper_schedule_right_proximal_close_fraction}" \
++deploy.gripper_schedule.left_distal_close_fraction="${gripper_schedule_left_distal_close_fraction}" \
++deploy.gripper_schedule.right_distal_close_fraction="${gripper_schedule_right_distal_close_fraction}" \
++deploy.gripper_schedule.tighten_phase="${gripper_schedule_tighten_phase}" \
++deploy.gripper_schedule.tighten_ramp_phase="${gripper_schedule_tighten_ramp_phase}" \
++deploy.gripper_schedule.tighten_start_fraction="${gripper_schedule_tighten_start_fraction}" \
++deploy.gripper_schedule.left_tighten_fraction="${gripper_schedule_left_tighten_fraction}" \
++deploy.gripper_schedule.right_tighten_fraction="${gripper_schedule_right_tighten_fraction}" \
++deploy.gripper_schedule.thumb_close_fraction="${gripper_schedule_thumb_close_fraction}" \
++deploy.gripper_schedule.left_thumb_close_fraction="${gripper_schedule_left_thumb_close_fraction}" \
++deploy.gripper_schedule.right_thumb_close_fraction="${gripper_schedule_right_thumb_close_fraction}" \
++deploy.gripper_schedule.thumb_close_delay_fraction="${gripper_schedule_thumb_close_delay_fraction}" \
++deploy.gripper_schedule.thumb_0_close_fraction="${gripper_schedule_thumb_0_close_fraction}" \
++deploy.gripper_schedule.thumb_1_close_fraction="${gripper_schedule_thumb_1_close_fraction}" \
++deploy.gripper_schedule.thumb_2_close_fraction="${gripper_schedule_thumb_2_close_fraction}" \
++deploy.gripper_schedule.release_phase="${gripper_schedule_release_phase}" \
++deploy.gripper_schedule.release_ramp_phase="${gripper_schedule_release_ramp_phase}" \
++deploy.gripper_schedule.left_before="${gripper_schedule_left_before}" \
++deploy.gripper_schedule.right_before="${gripper_schedule_right_before}" \
++deploy.gripper_schedule.left_after="${gripper_schedule_left_after}" \
++deploy.gripper_schedule.right_after="${gripper_schedule_right_after}" \
++deploy.gripper_schedule.left_after_release="${gripper_schedule_left_after_release}" \
++deploy.gripper_schedule.right_after_release="${gripper_schedule_right_after_release}" \
++deploy.gripper_schedule.grasp_constraint_enabled="${gripper_schedule_grasp_constraint_enabled}" \
++deploy.gripper_schedule.grasp_constraint_object_name="${gripper_schedule_grasp_constraint_object_name}" \
++deploy.gripper_schedule.grasp_constraint_side="${gripper_schedule_grasp_constraint_side}" \
++deploy.gripper_schedule.grasp_constraint_current_site="${gripper_schedule_grasp_constraint_current_site}" \
++deploy.gripper_schedule.grasp_constraint_target_site="${gripper_schedule_grasp_constraint_target_site}" \
++deploy.gripper_schedule.grasp_constraint_max_error_m="${gripper_schedule_grasp_constraint_max_error_m}" \
++deploy.gripper_schedule.completion.enabled="${gripper_schedule_completion_enabled}" \
++deploy.gripper_schedule.completion.mode="${gripper_schedule_completion_mode}" \
++deploy.gripper_schedule.completion.check_phase="${gripper_schedule_completion_check_phase}" \
++deploy.gripper_schedule.completion.failure_phase="${gripper_schedule_completion_failure_phase}" \
++deploy.gripper_schedule.completion.door_hinge_joint_name="${gripper_schedule_completion_door_hinge_joint_name}" \
++deploy.gripper_schedule.completion.door_handle_joint_name="${gripper_schedule_completion_door_handle_joint_name}" \
++deploy.gripper_schedule.completion.minimum_handle_angle_rad="${gripper_schedule_completion_minimum_handle_angle_rad}" \
++deploy.gripper_schedule.completion.minimum_door_angle_rad="${gripper_schedule_completion_minimum_door_angle_rad}" \
++deploy.gripper_schedule.completion.causal_handle_angle_rad="${gripper_schedule_completion_causal_handle_angle_rad}" \
++deploy.gripper_schedule.completion.causal_door_open_angle_rad="${gripper_schedule_completion_causal_door_open_angle_rad}" \
++deploy.gripper_schedule.completion.maximum_causal_handle_phase="${gripper_schedule_completion_maximum_causal_handle_phase}" \
++deploy.gripper_schedule.completion.maximum_causal_door_open_phase="${gripper_schedule_completion_maximum_causal_door_open_phase}" \
++deploy.gripper_schedule.completion.require_causal_left_fist_door_contact="${gripper_schedule_completion_require_causal_left_fist_door_contact}" \
++deploy.gripper_schedule.completion.minimum_causal_fist_door_normal_force_n="${gripper_schedule_completion_minimum_causal_fist_door_normal_force_n}" \
++deploy.gripper_schedule.completion.maximum_causal_fist_door_contact_phase="${gripper_schedule_completion_maximum_causal_fist_door_contact_phase}" \
++deploy.gripper_schedule.completion.maximum_causal_fist_contact_to_door_open_time_s="${gripper_schedule_completion_maximum_causal_fist_contact_to_door_open_time_s}" \
++deploy.gripper_schedule.completion.reject_non_fist_robot_door_contact_before_door_open="${gripper_schedule_completion_reject_non_fist_robot_door_contact_before_door_open}" \
++deploy.gripper_schedule.completion.maximum_pre_handle_door_angle_rad="${gripper_schedule_completion_maximum_pre_handle_door_angle_rad}" \
++deploy.gripper_schedule.completion.maximum_pre_handle_door_leaf_normal_force_n="${gripper_schedule_completion_maximum_pre_handle_door_leaf_normal_force_n}" \
++deploy.gripper_schedule.completion.minimum_final_root_x_m="${gripper_schedule_completion_minimum_final_root_x_m}" \
++deploy.gripper_schedule.completion.maximum_final_abs_root_y_m="${gripper_schedule_completion_maximum_final_abs_root_y_m}" \
++deploy.gripper_schedule.completion.object_body_name="${gripper_schedule_completion_object_body_name}" \
++deploy.gripper_schedule.completion.object_placement_mode="${gripper_schedule_completion_object_placement_mode}" \
++deploy.gripper_schedule.completion.table_center_site="${gripper_schedule_completion_table_center_site}" \
++deploy.gripper_schedule.completion.left_hand_site="${gripper_schedule_completion_left_hand_site}" \
++deploy.gripper_schedule.completion.left_handle_site="${gripper_schedule_completion_left_handle_site}" \
++deploy.gripper_schedule.completion.right_hand_site="${gripper_schedule_completion_right_hand_site}" \
++deploy.gripper_schedule.completion.right_handle_site="${gripper_schedule_completion_right_handle_site}" \
++deploy.gripper_schedule.completion.support_half_extents_xy_m="${gripper_schedule_completion_support_half_extents_xy_m}" \
++deploy.gripper_schedule.completion.table_radius_m="${gripper_schedule_completion_table_radius_m}" \
++deploy.gripper_schedule.completion.table_radial_margin_m="${gripper_schedule_completion_table_radial_margin_m}" \
++deploy.gripper_schedule.completion.max_bottom_height_error_m="${gripper_schedule_completion_max_bottom_height_error_m}" \
++deploy.gripper_schedule.completion.max_upright_error_deg="${gripper_schedule_completion_max_upright_error_deg}" \
++deploy.gripper_schedule.completion.max_linear_speed_m_s="${gripper_schedule_completion_max_linear_speed_m_s}" \
++deploy.gripper_schedule.completion.max_angular_speed_rad_s="${gripper_schedule_completion_max_angular_speed_rad_s}" \
++deploy.gripper_schedule.completion.required_stable_steps="${gripper_schedule_completion_required_stable_steps}" \
++deploy.gripper_schedule.completion.stop_on_success="${gripper_schedule_completion_stop_on_success}" \
++deploy.gripper_schedule.completion.stop_on_failure="${gripper_schedule_completion_stop_on_failure}" \
+deploy.gripper_state_machine.enabled=False \
+deploy.grasp_scene.enabled="${grasp_scene_enabled}" \
+deploy.grasp_scene.contact_preset="${grasp_contact_preset}" \
+deploy.grasp_scene.scene_metadata="$scene_metadata" \
+deploy.grasp_scene.grasp_weld_enabled="${grasp_constraint_enabled}" \
+deploy.grasp_scene.finger_friction="${grasp_finger_friction}" \
+deploy.grasp_scene.g1_thumb_pad_profile="${grasp_g1_thumb_pad_profile}" \
+deploy.post_motion_hand_sequence.enabled=False \
+deploy.pick_place_sequence.enabled="${pick_place_sequence_enabled}" \
+deploy.pick_place_sequence.keypoint_name="${pick_place_keypoint_name}" \
+deploy.pick_place_sequence.target_object_name="$target_object_name" \
+deploy.pick_place_sequence.place_target_name="$place_target_name" \
+deploy.pick_place_sequence.pick_table_name="$pick_table_name" \
+deploy.pick_place_sequence.place_table_name="$place_table_name" \
+deploy.pick_place_sequence.scene_metadata_path="$scene_metadata" \
+deploy.pick_place_sequence.motion_server_url="$motion_server_url" \
+deploy.pick_place_sequence.kimodo_motion_dir="$kimodo_motion_dir" \
+deploy.pick_place_sequence.approach_motion_prompt="'${motion_prompt}'" \
+deploy.pick_place_sequence.place_motion_prompt="'${place_motion_prompt}'" \
+deploy.pick_place_sequence.gripper_side="${gripper_side}" \
+deploy.pick_place_sequence.current_site_name="${pick_place_current_site_name}" \
+deploy.pick_place_sequence.grasp_steps="${post_grasp_steps}" \
+deploy.pick_place_sequence.place_steps="${post_place_steps}" \
+deploy.pick_place_sequence.pre_grasp_align_steps="${pre_grasp_align_steps}" \
+deploy.pick_place_sequence.reset_to_motion_start_before_pick_tracking="${pick_place_reset_to_motion_start_before_pick_tracking}" \
++deploy.pick_place_sequence.motion_start_stabilization.enabled="${pick_place_motion_start_stabilization_enabled}" \
++deploy.pick_place_sequence.motion_start_stabilization.min_steps="${pick_place_motion_start_stabilization_min_steps}" \
++deploy.pick_place_sequence.motion_start_stabilization.stable_steps="${pick_place_motion_start_stabilization_stable_steps}" \
++deploy.pick_place_sequence.motion_start_stabilization.max_steps="${pick_place_motion_start_stabilization_max_steps}" \
++deploy.pick_place_sequence.motion_start_stabilization.max_base_lin_vel="${pick_place_motion_start_stabilization_max_base_lin_vel}" \
++deploy.pick_place_sequence.motion_start_stabilization.max_base_ang_vel="${pick_place_motion_start_stabilization_max_base_ang_vel}" \
++deploy.pick_place_sequence.motion_start_stabilization.max_dof_vel="${pick_place_motion_start_stabilization_max_dof_vel}" \
++deploy.pick_place_sequence.motion_start_stabilization.max_roll_pitch="${pick_place_motion_start_stabilization_max_roll_pitch}" \
++deploy.pick_place_sequence.motion_start_stabilization.min_height="${pick_place_motion_start_stabilization_min_height}" \
++deploy.pick_place_sequence.motion_start_stabilization.max_dof_error="${pick_place_motion_start_stabilization_max_dof_error}" \
++deploy.pick_place_sequence.motion_start_stabilization.release_on_body_stable="${pick_place_motion_start_stabilization_release_on_body_stable}" \
++deploy.pick_place_sequence.motion_start_stabilization.timeout_action="${pick_place_motion_start_stabilization_timeout_action}" \
++deploy.pick_place_sequence.motion_start_stabilization.log_interval_steps="${pick_place_motion_start_stabilization_log_interval_steps}" \
+deploy.pick_place_sequence.close_joint_pid.enabled="${pick_place_close_joint_pid_enabled}" \
+deploy.pick_place_sequence.close_joint_pid.joint_names="${pick_place_close_joint_pid_joint_names}" \
+deploy.pick_place_sequence.close_joint_pid.integral_limit="${pick_place_close_joint_pid_integral_limit}" \
+deploy.pick_place_sequence.close_joint_pid.ramp_steps="${pick_place_close_joint_pid_ramp_steps}" \
++deploy.pick_place_sequence.close_joint_pid.active_stages="${pick_place_close_joint_pid_active_stages}" \
++deploy.pick_place_sequence.close_joint_pid.schedule_activation_phase="${pick_place_close_joint_pid_schedule_activation_phase}" \
++deploy.pick_place_sequence.close_joint_pid.target_offset_activation_phase="${pick_place_close_joint_pid_target_offset_activation_phase}" \
++deploy.pick_place_sequence.close_joint_pid.target_offset_ramp_phase="${pick_place_close_joint_pid_target_offset_ramp_phase}" \
++deploy.wrist_reference_pid.enabled="${wrist_reference_pid_enabled}" \
++deploy.wrist_reference_pid.joint_names="${wrist_reference_pid_joint_names}" \
++deploy.wrist_reference_pid.integral_limit="${wrist_reference_pid_integral_limit}" \
++deploy.wrist_reference_pid.active_stages="${wrist_reference_pid_active_stages}" \
++deploy.wrist_reference_pid.ramp_steps="${wrist_reference_pid_ramp_steps}" \
++deploy.wrist_reference_pid.world_frame_tracking_enabled="${wrist_reference_pid_world_frame_tracking_enabled}" \
++deploy.wrist_reference_pid.site_tracking_enabled="${wrist_reference_pid_site_tracking_enabled}" \
++deploy.wrist_reference_pid.site_tracking_position_weight="${wrist_reference_pid_site_tracking_position_weight}" \
++deploy.wrist_reference_pid.site_tracking_rotation_length_m="${wrist_reference_pid_site_tracking_rotation_length_m}" \
++deploy.wrist_reference_pid.site_tracking_iterations="${wrist_reference_pid_site_tracking_iterations}" \
++deploy.wrist_reference_pid.site_tracking_damping="${wrist_reference_pid_site_tracking_damping}" \
++deploy.wrist_reference_pid.site_tracking_max_solver_step_rad="${wrist_reference_pid_site_tracking_max_solver_step_rad}" \
++deploy.wrist_reference_pid.site_tracking_max_target_speed_rad_s="${wrist_reference_pid_site_tracking_max_target_speed_rad_s}" \
++deploy.wrist_reference_pid.site_tracking_pick_activation_phase="${wrist_reference_pid_site_tracking_pick_activation_phase}" \
++deploy.wrist_reference_pid.target_offset_activation_phase="${wrist_reference_pid_target_offset_activation_phase}" \
++deploy.wrist_reference_pid.target_offset_ramp_phase="${wrist_reference_pid_target_offset_ramp_phase}" \
+deploy.pick_place_sequence.close_error_threshold_m="${gripper_close_error_threshold_m}" \
+deploy.pick_place_sequence.place_error_threshold_m="${place_error_threshold_m}" \
+deploy.pick_place_sequence.lift_height_m="${post_lift_height_m}" \
+deploy.pick_place_sequence.approach_idle_frames="${idle_frames}" \
+deploy.pick_place_sequence.approach_walk_frames="${walk_frames}" \
+deploy.pick_place_sequence.approach_frames="${approach_frames}" \
+deploy.pick_place_sequence.place_idle_frames="${idle_frames}" \
+deploy.pick_place_sequence.place_walk_frames="${walk_frames}" \
+deploy.pick_place_sequence.place_frames="${approach_frames}" \
+deploy.pick_place_sequence.num_transition_frames="${NUM_TRANSITION_FRAMES:-5}" \
+deploy.pick_place_sequence.hand_backoff="${hand_backoff}" \
+deploy.pick_place_sequence.approach_backoff="${approach_backoff}" \
+deploy.pick_place_sequence.hand_left_offset="${hand_left_offset}" \
+deploy.pick_place_sequence.hand_height_offset="${hand_height_offset}" \
+deploy.pick_place_sequence.robot_standoff="${robot_standoff}" \
+deploy.pick_place_sequence.approach_root_lowering="${approach_root_lowering}" \
+deploy.pick_place_sequence.approach_anchor_stride_frames="${approach_anchor_stride_frames}" \
+deploy.pick_place_sequence.ee_hold_anchor_count="${ee_hold_anchor_count}" \
+deploy.pick_place_sequence.root_mid_anchor_count="${root_mid_anchor_count}" \
+deploy.pick_place_sequence.approach_final_hold_frames="${approach_final_hold_frames}" \
+deploy.pick_place_sequence.right_hand_root_left_bias_m="${right_hand_root_left_bias_m}" \
+deploy.pick_place_sequence.right_hand_object_pregrasp="${right_hand_object_pregrasp}" \
+deploy.pick_place_sequence.right_hand_table_clearance_m="${right_hand_table_clearance_m}" \
+deploy.pick_place_sequence.right_hand_root_object_backoff_m="${right_hand_root_object_backoff_m}" \
+deploy.pick_place_sequence.right_hand_root_solve_from_grasp="${right_hand_root_solve_from_grasp}" \
+deploy.pick_place_sequence.right_hand_comfort_reach_offset="${right_hand_comfort_reach_offset}" \
+deploy.pick_place_sequence.right_hand_final_pose_mode="${right_hand_final_pose_mode}" \
+deploy.pick_place_sequence.pick_right_hand_final_pose_mode="${right_hand_final_pose_mode}" \
+deploy.pick_place_sequence.place_right_hand_final_pose_mode="${place_right_hand_final_pose_mode}" \
+deploy.pick_place_sequence.right_hand_rotation_mode="${right_hand_rotation_mode}" \
+deploy.pick_place_sequence.kimodo_walk_hand_pose="${kimodo_walk_hand_pose}" \
+deploy.pick_place_sequence.kimodo_walk_hand_template="${kimodo_walk_hand_template}" \
+deploy.pick_place_sequence.ik_grasp_root_enabled="${ik_grasp_root_enabled}" \
+deploy.pick_place_sequence.ik_grasp_append_enabled="${ik_grasp_append_enabled}" \
+deploy.pick_place_sequence.ik_grasp_kimodo_reach_hand="${ik_grasp_kimodo_reach_hand}" \
+deploy.pick_place_sequence.ik_grasp_interpolation_frames="${ik_grasp_interpolation_frames}" \
+deploy.pick_place_sequence.ik_grasp_hold_frames="${ik_grasp_hold_frames}" \
+deploy.pick_place_sequence.ik_grasp_max_position_error_m="${ik_grasp_max_position_error_m}" \
+deploy.pick_place_sequence.ik_grasp_max_rotation_error_deg="${ik_grasp_max_rotation_error_deg}" \
+deploy.pick_place_sequence.ik_grasp_min_joint_margin_rad="${ik_grasp_min_joint_margin_rad}" \
+deploy.pick_place_sequence.ik_root_table_clearance_m="${ik_root_table_clearance_m}" \
+deploy.pick_place_sequence.ik_min_root_table_clearance_m="${ik_min_root_table_clearance_m}" \
+deploy.pick_place_sequence.ik_max_yaw_facing_error_deg="${ik_max_yaw_facing_error_deg}" \
+deploy.pick_place_sequence.ik_max_waist_roll_rad="${ik_max_waist_roll_rad}" \
+deploy.pick_place_sequence.ik_max_waist_pitch_rad="${ik_max_waist_pitch_rad}" \
+deploy.pick_place_sequence.ik_max_root_lowering_m="${ik_max_root_lowering_m}" \
+deploy.pick_place_sequence.constraint_style="${constraint_style}" \
+deploy.pick_place_sequence.kimodo_seed="${kimodo_seed}" \
+deploy.pick_place_sequence.kimodo_text_cfg_weight="${kimodo_text_cfg_weight}" \
+deploy.pick_place_sequence.kimodo_constraint_cfg_weight="${kimodo_constraint_cfg_weight}" \
+deploy.pick_place_sequence.manual_motion_approval="${manual_motion_approval}" \
+deploy.pick_place_sequence.defer_initial_request="${defer_initial_request}" \
+deploy.pick_place_sequence.defer_place_request="${defer_place_request}" \
+deploy.pick_place_sequence.pick_test_only="${pick_test_only}" \
+deploy.pick_place_sequence.stop_on_pick_test_success="${stop_on_pick_test_success}" \
+deploy.pick_place_sequence.roundtrip_enabled="${pick_place_roundtrip_enabled}" \
+deploy.pick_place_sequence.roundtrip_return_target_name="${pick_place_roundtrip_return_target_name}" \
+deploy.pick_place_sequence.use_initial_motion_file="${use_initial_motion_file}" \
+deploy.pick_place_sequence.initial_motion_file="$motion_file" \
++deploy.pick_place_sequence.approach_root_waypoints_scene_xy="${approach_root_waypoints_scene_xy}" \
++deploy.pick_place_sequence.approach_constraints_override_path="${approach_constraints_override_path}" \
++deploy.pick_place_sequence.approach_num_frames_override="${approach_num_frames_override}" \
++deploy.pick_place_sequence.approach_prompt_texts="${approach_prompt_texts_json}" \
++deploy.pick_place_sequence.approach_prompt_num_frames="${approach_prompt_num_frames_json}" \
+deploy.web_ui.enabled="${web_ui_enabled}" \
+deploy.web_ui.host="${web_ui_host}" \
+deploy.web_ui.port="${web_ui_port}" \
+deploy.web_ui.label="${web_ui_label}" \
+deploy.web_ui.verbose="${web_ui_verbose}" \
+deploy.web_ui.update_every_n_steps="${web_ui_update_every_n_steps}" \
+deploy.web_ui.auto_track_pick_after_generate="${web_ui_auto_track_pick_after_generate}" \
+deploy.web_ui.manual_route_default_pose_path="${manual_route_default_pose_path}" \
+deploy.phase_overlay.enabled="${phase_overlay_enabled}" \
+deploy.phase_overlay.idle_end_phase="${idle_end_phase}" \
+deploy.phase_overlay.approach_end_phase="${walk_end_phase}" \
+deploy.phase_overlay.grasp_end_phase="${grasp_end_phase}" \
+deploy.phase_overlay.close_end_phase="${close_end_phase}" \
+deploy.phase_overlay.lift_end_phase=1.0 \
+deploy.reference_overrides.enabled=False \
+deploy.fall_reset_max_abs_roll="${fall_reset_max_abs_roll}" \
+deploy.fall_reset_max_abs_pitch="${fall_reset_max_abs_pitch}" \
+deploy.fall_reset_on_non_foot_ground_contact="${fall_reset_on_non_foot_ground_contact}" \
+deploy.fall_reset_min_height="${fall_reset_min_height_m}"
