"""MotionRequest behavior for URCIRobot."""

import inspect

from humanoidverse.deploy_gripper.urcirobot_components.common import *
from humanoidverse.deploy_gripper.urcirobot_components.common import (
    _keypoint_target_point_role,
    _resolve_numeric_config_array,
)


class MotionRequestMixin:
    def _clone_motion_state_dict(self, motion_state: Optional[Dict[str, torch.Tensor]]) -> Optional[Dict[str, torch.Tensor]]:
        if motion_state is None:
            return None
        return {
            key: value.clone() if torch.is_tensor(value) else value
            for key, value in motion_state.items()
        }

    def _clone_reference_motion_snapshot(self, snapshot: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        if snapshot is None:
            return None
        cloned_snapshot: Dict[str, Any] = {}
        for key, value in snapshot.items():
            if isinstance(value, dict):
                cloned_snapshot[key] = self._clone_motion_state_dict(value)
            elif torch.is_tensor(value):
                cloned_snapshot[key] = value.clone()
            else:
                cloned_snapshot[key] = value
        return cloned_snapshot

    def _freeze_latest_reference_motion(self) -> bool:
        snapshot = self._latest_reference_motion_snapshot
        if snapshot is None:
            self._frozen_reference_motion = None
            return False
        self._frozen_reference_motion = self._clone_reference_motion_snapshot(snapshot)
        return True

    def _clear_frozen_reference_motion(self):
        self._frozen_reference_motion = None

    def _begin_reference_future_handoff(
        self,
        source_snapshot: Optional[Dict[str, Any]],
        *,
        duration_s: float,
    ) -> None:
        """C2-blend only the lookahead observation after a MotionLib switch.

        JIT Phase motions share their current frame exactly, but the old
        standalone MotionLib ended in a padded hold while the new one exposes
        an entire moving future window at once.  Blending those future
        references prevents an anticipatory policy-action impulse without
        altering the current MotionLib target or writing any robot state.
        """

        duration = max(0.0, float(duration_s))
        required = (
            "future_ref_body_pos_extend",
            "future_ref_body_pos_extend_advance",
            "future_global_key_rot",
        )
        if (
            duration <= 0.0
            or not isinstance(source_snapshot, dict)
            or any(source_snapshot.get(name) is None for name in required)
        ):
            self._reference_future_handoff = None
            return
        self._reference_future_handoff = {
            "source": self._clone_reference_motion_snapshot(source_snapshot),
            "duration_s": duration,
        }
        logger.info(
            "Armed C2 future-reference handoff for {:.3f}s; current MotionLib "
            "reference remains unchanged.",
            duration,
        )

    @staticmethod
    def _blend_future_tensor(
        source: Optional[torch.Tensor],
        target: Optional[torch.Tensor],
        alpha: float,
    ) -> Optional[torch.Tensor]:
        if target is None or source is None:
            return target
        source = source.to(dtype=target.dtype, device=target.device)
        # The observation builder stores body-position snapshots after its
        # `[steps, bodies]` axes have been flattened, while a freshly sampled
        # MotionLib window still has both axes.  They are the same ordered
        # tensor.  Restore the target layout instead of silently skipping the
        # phase-boundary blend just because the view shapes differ.
        if source.shape != target.shape:
            if source.numel() != target.numel():
                return target
            source = source.reshape_as(target)
        return source * (1.0 - float(alpha)) + target * float(alpha)

    def _apply_reference_future_handoff(
        self,
        *,
        future_ref_joint_pos: Optional[torch.Tensor],
        future_ref_joint_vel: Optional[torch.Tensor],
        future_ref_body_pos_extend: torch.Tensor,
        future_ref_body_pos_extend_advance: torch.Tensor,
        future_global_key_rot: torch.Tensor,
    ) -> tuple[
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        state = getattr(self, "_reference_future_handoff", None)
        if not isinstance(state, dict):
            return (
                future_ref_joint_pos,
                future_ref_joint_vel,
                future_ref_body_pos_extend,
                future_ref_body_pos_extend_advance,
                future_global_key_rot,
            )
        duration = max(float(state["duration_s"]), float(self.dt))
        raw_alpha = min(
            1.0,
            max(0.0, float(self._motion_tracking_timer) * float(self.dt) / duration),
        )
        alpha = quintic_reference_alpha(raw_alpha)
        source = state["source"]
        future_ref_joint_pos = self._blend_future_tensor(
            source.get("future_ref_joint_pos"), future_ref_joint_pos, alpha
        )
        future_ref_joint_vel = self._blend_future_tensor(
            source.get("future_ref_joint_vel"), future_ref_joint_vel, alpha
        )
        future_ref_body_pos_extend = self._blend_future_tensor(
            source.get("future_ref_body_pos_extend"),
            future_ref_body_pos_extend,
            alpha,
        )
        future_ref_body_pos_extend_advance = self._blend_future_tensor(
            source.get("future_ref_body_pos_extend_advance"),
            future_ref_body_pos_extend_advance,
            alpha,
        )
        source_rot = source.get("future_global_key_rot")
        if (
            torch.is_tensor(source_rot)
            and source_rot.shape == future_global_key_rot.shape
        ):
            source_rot = source_rot.to(
                dtype=future_global_key_rot.dtype,
                device=future_global_key_rot.device,
            )
            flat_source = source_rot.reshape(-1, 4)
            flat_target = future_global_key_rot.reshape(-1, 4)
            blend = torch.full(
                (flat_source.shape[0], 1),
                float(alpha),
                dtype=flat_target.dtype,
                device=flat_target.device,
            )
            future_global_key_rot = slerp(
                flat_source, flat_target, blend
            ).reshape_as(future_global_key_rot)
        if raw_alpha >= 1.0:
            self._reference_future_handoff = None
        return (
            future_ref_joint_pos,
            future_ref_joint_vel,
            future_ref_body_pos_extend,
            future_ref_body_pos_extend_advance,
            future_global_key_rot,
        )

    def _invalidate_motion_reference_cache(self):
        self._kick_motion_res_counter = -1
        self._kick_motion_res_counter_advance = -1
        self._kick_motion_res_counter_multistep = -1
        self._kick_motion_res_counter_multistep_advance = -1

    def _pick_place_motion_start_stabilization_active(self) -> bool:
        state = getattr(self, "_pick_place_sequence", None)
        if not getattr(self, "_pick_place_sequence_enabled", False) or not isinstance(state, dict):
            return False
        return bool(
            state.get("motion_start_stabilization_active", False)
            and state.get("stage") in {"stabilize_pick_motion", "stabilize_place_motion"}
        )

    def _pick_place_aligned_stand_reference_active(self) -> bool:
        state = getattr(self, "_pick_place_sequence", None)
        if not getattr(self, "_pick_place_sequence_enabled", False) or not isinstance(state, dict):
            return False
        if not bool(getattr(self, "_force_stand_reference", False)):
            return False
        aligned_motion_file = str(state.get("stand_pre_switch_aligned_motion_file", "") or "").strip()
        if not aligned_motion_file:
            return False
        active_motion_file = str(OmegaConf.select(self.cfg, "robot.motion.motion_file", default="") or "").strip()
        if not active_motion_file:
            return False
        try:
            return self._resolve_runtime_path(active_motion_file) == self._resolve_runtime_path(aligned_motion_file)
        except Exception:
            return False

    def _get_pick_place_first_frame_motion(self) -> Dict[str, torch.Tensor]:
        if self.motion_lib is None and len(getattr(self, "motion_libs", []) or []) > 0:
            self.motion_lib = self.motion_libs[0]
        if self.motion_lib is None:
            raise RuntimeError("Cannot hold generated motion frame 0 without an active motion_lib.")
        if getattr(self, "motion_ids", None) is None:
            self.motion_ids = self.motion_lib.sample_motions(n=1, start_idx=0, random_sample=False)
        if self._pick_place_first_frame_motion is None:
            motion_times = torch.tensor(0.0, dtype=torch.float32)
            frame0 = self.motion_lib.get_motion_state(self.motion_ids, motion_times)
            self._pick_place_first_frame_motion = {
                key: value.clone() if torch.is_tensor(value) else value
                for key, value in frame0.items()
            }
        return {
            key: value.clone() if torch.is_tensor(value) else value
            for key, value in self._pick_place_first_frame_motion.items()
        }

    def _get_pick_place_first_frame_motion_multistep(self) -> Dict[str, torch.Tensor]:
        frame0 = self._get_pick_place_first_frame_motion()
        future_steps = int(self.cfg.obs.future_ref_steps)
        return {
            key: value.unsqueeze(1).repeat(1, future_steps, *([1] * (value.dim() - 1)))
            if torch.is_tensor(value) and value.dim() >= 1
            else value
            for key, value in frame0.items()
        }

    def _store_latest_reference_motion_snapshot(
        self,
        *,
        ref_root_pos: Optional[torch.Tensor] = None,
        ref_root_rot: Optional[torch.Tensor] = None,
        ref_joint_pos: torch.Tensor,
        ref_joint_vel: torch.Tensor,
        ref_body_vel_extend: torch.Tensor,
        ref_body_pos_extend: torch.Tensor,
        ref_body_rot_extend: torch.Tensor,
        ref_body_pos_extend_advance: torch.Tensor,
        future_ref_joint_pos: Optional[torch.Tensor] = None,
        future_ref_joint_vel: Optional[torch.Tensor] = None,
        future_ref_body_pos_extend: Optional[torch.Tensor] = None,
        future_ref_body_pos_extend_advance: Optional[torch.Tensor] = None,
        future_global_key_rot: Optional[torch.Tensor] = None,
    ):
        snapshot: Dict[str, Any] = {
            "ref_joint_pos": ref_joint_pos.clone(),
            "ref_joint_vel": ref_joint_vel.clone(),
            "ref_body_vel_extend": ref_body_vel_extend.clone(),
            "ref_body_pos_extend": ref_body_pos_extend.clone(),
            "ref_body_rot_extend": ref_body_rot_extend.clone(),
            "ref_body_pos_extend_advance": ref_body_pos_extend_advance.clone(),
        }
        if ref_root_pos is not None:
            snapshot["ref_root_pos"] = ref_root_pos.clone()
        if ref_root_rot is not None:
            snapshot["ref_root_rot"] = ref_root_rot.clone()
        if future_ref_joint_pos is not None:
            snapshot["future_ref_joint_pos"] = future_ref_joint_pos.clone()
        if future_ref_joint_vel is not None:
            snapshot["future_ref_joint_vel"] = future_ref_joint_vel.clone()
        if future_ref_body_pos_extend is not None:
            snapshot["future_ref_body_pos_extend"] = future_ref_body_pos_extend.clone()
        if future_ref_body_pos_extend_advance is not None:
            snapshot["future_ref_body_pos_extend_advance"] = future_ref_body_pos_extend_advance.clone()
        if future_global_key_rot is not None:
            snapshot["future_global_key_rot"] = future_global_key_rot.clone()
        self._latest_reference_motion_snapshot = snapshot

    def _resolve_runtime_path(self, path_value: str | Path) -> Path:
        path = Path(path_value)
        if path.is_absolute():
            return path
        return (Path.cwd() / path).resolve()

    def _load_motion_lib_from_file(self, motion_file: str | Path) -> MotionLibRobot:
        motion_file = self._resolve_runtime_path(motion_file)
        m_cfg = DictConfig({
            "motion_file": str(motion_file),
            "asset": self.cfg.robot.motion.asset,
            "extend_config": self.cfg.robot.motion.extend_config,
        })
        current_motion_lib = getattr(self, "motion_lib", None)
        motion_lib_kwargs: Dict[str, Any] = {
            "num_envs": 1,
            "device": "cpu",
        }
        # ``shared_kinematics`` avoids rebuilding the robot parser when the
        # installed MotionLib supports it.  Older, otherwise compatible
        # deployments do not expose that optional keyword, so only pass it
        # when the active constructor explicitly accepts it.
        motion_lib_parameters = inspect.signature(MotionLibRobot).parameters
        if "shared_kinematics" in motion_lib_parameters:
            motion_lib_kwargs["shared_kinematics"] = current_motion_lib
        return MotionLibRobot(m_cfg, **motion_lib_kwargs)

    def _refresh_motion_lib_initial_state(self, *, force: bool = False) -> bool:
        if not force and not USE_MOTION_LIB_INIT:
            return False
        if self.motion_lib is None:
            return False
        motion_ids = getattr(self, "motion_ids", None)
        if motion_ids is None:
            motion_ids = self.motion_lib.sample_motions(n=1, start_idx=0, random_sample=False)
            self.motion_ids = motion_ids
        motion_times = torch.tensor(0.0, dtype=torch.float32)
        motion_res = self.motion_lib.get_motion_state(motion_ids, motion_times)
        ref_dof_pos = motion_res["dof_pos"]
        ref_dof_vel = motion_res["dof_vel"]
        self.root_init_pos = motion_res["root_pos"].cpu().numpy().flatten()
        self.root_init_rot = motion_res["root_rot"].cpu().numpy().flatten()
        self.dof_init_pos = ref_dof_pos.cpu().numpy().flatten()
        self.dof_init_vel = ref_dof_vel.cpu().numpy().flatten()
        self.root_init_vel = motion_res["root_vel"].cpu().numpy().flatten()
        self.root_init_ang_vel = motion_res["root_ang_vel"].cpu().numpy().flatten()
        for state_name, state_value in (
            ("root_init_pos", self.root_init_pos),
            ("root_init_rot", self.root_init_rot),
            ("dof_init_pos", self.dof_init_pos),
            ("dof_init_vel", self.dof_init_vel),
            ("root_init_vel", self.root_init_vel),
            ("root_init_ang_vel", self.root_init_ang_vel),
        ):
            if not np.isfinite(state_value).all():
                raise ValueError(f"Motion-lib initial state '{state_name}' contains non-finite values")
        root_quat_norm = float(np.linalg.norm(self.root_init_rot))
        if not np.isfinite(root_quat_norm) or root_quat_norm <= 1e-8:
            raise ValueError(f"Motion-lib initial root quaternion has invalid norm {root_quat_norm}")
        self.root_init_rot = self.root_init_rot / root_quat_norm
        adjust_initial_state = getattr(self, "_adjust_motion_lib_initial_state_for_reset", None)
        if callable(adjust_initial_state):
            adjust_initial_state()
        if hasattr(self, "ref_init_yaw"):
            self.ref_init_yaw[0] = wrap_to_pi_float(float(sRot.from_quat(self.root_init_rot).as_euler("xyz")[2]))
        if hasattr(self, "_update_wrist_reference_pid_targets"):
            self._update_wrist_reference_pid_targets(ref_dof_pos, ref_dof_vel, motion_res.get("rg_rot_t"))
        logger.info(
            "Refreshed motion-lib initial state: root_pos={}, root_yaw={:.4f}, dof_delta_norm={:.4f}",
            np.round(self.root_init_pos, 4).tolist(),
            float(self.ref_init_yaw[0]) if hasattr(self, "ref_init_yaw") else 0.0,
            float(np.linalg.norm(self.dof_init_pos - self.dof_init_pose)) if hasattr(self, "dof_init_pose") else 0.0,
        )
        return True

    def replace_active_motion(self, motion_file: str | Path):
        motion_file = self._resolve_runtime_path(motion_file)
        if (
            os.environ.get("G1_PROJECT_GENERATED_QPOS_TO_MJCF_LIMITS", "false")
            .strip()
            .lower()
            in {"1", "true", "yes", "on"}
        ):
            # Hydra may change the process working directory, in which case the
            # repository-level ``scripts`` namespace is no longer importable
            # even though this module itself was loaded from the checkout.
            repo_root = str(REPO_ROOT)
            if repo_root not in sys.path:
                sys.path.insert(0, repo_root)
            from scripts.g1_csv_to_motionlib_pkl import (
                project_motionlib_pkl_to_mjcf_limits,
            )

            projections = project_motionlib_pkl_to_mjcf_limits(
                Path(motion_file),
                Path(
                    os.environ.get(
                        "MOTIONLIB_MJCF",
                        "humanoidverse/data/robots/g1/"
                        "g1_23dof_lock_wrist_fitmotionONLY.xml",
                    )
                ),
            )
            if projections:
                logger.warning(
                    "Projected active generated motion into exact MJCF joint "
                    "limits before closed-loop tracking: {}",
                    projections,
                )
        logger.info(f"Replacing active motion with {motion_file}")
        self._reference_future_handoff = None
        if getattr(self, "_frozen_reference_motion", None) is not None:
            logger.info("Clearing frozen reference motion before loading the new motion.")
        self._clear_frozen_reference_motion()
        motion_lib = self._load_motion_lib_from_file(motion_file)
        self.motion_lib = motion_lib
        self._load_active_motion_extra_dof_reference(motion_file)
        self.motion_libs = [motion_lib]
        self.motion_ids = motion_lib.sample_motions(n=1, start_idx=0, random_sample=False)
        self.motion_length = motion_lib.get_motion_length(self.motion_ids)
        self.motion_dt = motion_lib._motion_dt[self.motion_ids]
        self.motion_len = float(self.motion_length[0].item()) if torch.is_tensor(self.motion_length) else float(self.motion_length)
        if hasattr(self, "_obs_cfg_obs") and isinstance(self._obs_cfg_obs, DictConfig):
            OmegaConf.set_struct(self._obs_cfg_obs, False)
            self._obs_cfg_obs.motion_file = str(motion_file)
            self._obs_cfg_obs.motion_len = self.motion_len
        self.cfg.robot.motion.motion_file = str(motion_file)
        self._motion_tracking_timer = 0
        self.timer = 0
        self.ref_motion_phase = 0.0
        self.ref_init_yaw[0] = self.rpy[2]
        self._stand_reference_motion = None
        self._pick_place_first_frame_motion = None
        self._reset_motion_advance_state()
        self._invalidate_motion_reference_cache()
        if "ref_motion_phase" in self.history_handler.history.keys():
            self.history_handler.history["ref_motion_phase"] *= 0

    def replace_active_motion_preserving_timeline(self, motion_file: str | Path):
        """Hot-load an equal-timeline reference without advancing/resetting sim.

        Frozen-time Cartesian replans use this path after authoring a corrected
        MotionLib suffix.  The physical state, policy history, phase, timers,
        gripper state, and completion monitors are deliberately untouched.
        """
        motion_file = self._resolve_runtime_path(motion_file)
        logger.info(
            "Hot-loading corrected motion while preserving active timeline: {}",
            motion_file,
        )
        previous_length_s = float(self.motion_len)
        motion_lib = self._load_motion_lib_from_file(motion_file)
        motion_ids = motion_lib.sample_motions(
            n=1, start_idx=0, random_sample=False
        )
        motion_length = motion_lib.get_motion_length(motion_ids)
        motion_len = (
            float(motion_length[0].item())
            if torch.is_tensor(motion_length)
            else float(motion_length)
        )
        if abs(motion_len - previous_length_s) > 1.0e-6:
            raise ValueError(
                "Timeline-preserving motion replacement changed duration: "
                f"old={previous_length_s:.9f}s new={motion_len:.9f}s"
            )
        self.motion_lib = motion_lib
        self._load_active_motion_extra_dof_reference(motion_file)
        self.motion_libs = [motion_lib]
        self.motion_ids = motion_ids
        self.motion_length = motion_length
        self.motion_dt = motion_lib._motion_dt[motion_ids]
        self.motion_len = motion_len
        if hasattr(self, "_obs_cfg_obs") and isinstance(
            self._obs_cfg_obs, DictConfig
        ):
            OmegaConf.set_struct(self._obs_cfg_obs, False)
            self._obs_cfg_obs.motion_file = str(motion_file)
            self._obs_cfg_obs.motion_len = self.motion_len
        self.cfg.robot.motion.motion_file = str(motion_file)
        self._stand_reference_motion = None
        self._pick_place_first_frame_motion = None
        self._invalidate_motion_reference_cache()

    def _reset_mujoco_to_active_motion_start_for_pick_place(self, label: str) -> bool:
        if self.motion_lib is None:
            logger.warning("Cannot reset to {} motion start because no active motion_lib is loaded.", label)
            return False
        if not self._refresh_motion_lib_initial_state(force=True):
            logger.warning("Cannot refresh {} motion frame-0 state before pick-place tracking.", label)
            return False

        preserve_scene_objects = bool(
            isinstance(getattr(self, "_pick_place_sequence", None), dict)
            and self._pick_place_sequence.get("roundtrip_leg") == "return"
        )
        preserved_scene_states: list[tuple[int, int, np.ndarray, np.ndarray]] = []
        if preserve_scene_objects:
            for entry in getattr(self, "_groot_spatial_scene_object_joints", []):
                qpos_adr = int(entry.get("qpos_adr", -1))
                qvel_adr = int(entry.get("qvel_adr", -1))
                if qpos_adr < 0 or qvel_adr < 0:
                    continue
                preserved_scene_states.append(
                    (
                        qpos_adr,
                        qvel_adr,
                        np.asarray(self.data.qpos[qpos_adr : qpos_adr + 7], dtype=np.float64).copy(),
                        np.asarray(self.data.qvel[qvel_adr : qvel_adr + 6], dtype=np.float64).copy(),
                    )
                )

        self._reset_extra_control_targets()
        self._reset()
        if preserved_scene_states:
            for qpos_adr, qvel_adr, qpos, qvel in preserved_scene_states:
                self.data.qpos[qpos_adr : qpos_adr + 7] = qpos
                self.data.qvel[qvel_adr : qvel_adr + 6] = qvel
            mujoco.mj_forward(self.model, self.data)
        self.act[:] = 0
        self.history_handler.reset([0])
        self.timer = 0
        self._motion_tracking_timer = 0
        self.motion_time = 0.0
        self.ref_motion_phase = 0.0
        self.cmd = np.array(self.cfg.deploy.defcmd)
        self.cmd[3] = self._reset_heading_yaw()
        self._sync_extra_control_targets_after_reset()
        self._reset_motion_warmup_state()
        self._reset_motion_advance_state()
        self._reset_wrist_reference_pid_state(clear_reference=False)
        self._reset_pick_place_joint_pid_state(clear_reference=False)
        self._latest_reference_motion_snapshot = None
        self._pick_place_first_frame_motion = None
        self._invalidate_motion_reference_cache()
        self._get_state()
        logger.info("Reset MuJoCo robot to {} motion frame 0 before pick-place stabilization.", label)
        return True

    def _build_motion_request_command(
        self,
        *,
        server_url: str,
        motion_prompt: str,
        prompt_texts: list[str] | tuple[str, ...] | None = None,
        prompt_num_frames: list[int] | tuple[int, ...] | None = None,
        motion_name: str,
        target_object_name: str,
        target_table_name: str | None,
        scene_metadata_path: str | Path,
        idle_frames: int,
        walk_frames: int,
        approach_frames: int,
        num_transition_frames: int,
        reach_hand: str,
        kimodo_motion_dir: str | None = None,
        constraint_style: str | None = None,
        hand_backoff: float | None = None,
        approach_backoff: float | None = None,
        hand_left_offset: float | None = None,
        hand_height_offset: float | None = None,
        robot_standoff: float | None = None,
        approach_root_lowering: float | None = None,
        approach_anchor_stride_frames: int | None = None,
        ee_hold_anchor_count: int | None = None,
        root_mid_anchor_count: int | None = None,
        approach_final_hold_frames: int | None = None,
        right_hand_root_left_bias_m: float | None = None,
        right_hand_object_pregrasp: bool | None = None,
        right_hand_table_clearance_m: float | None = None,
        right_hand_root_object_backoff_m: float | None = None,
        right_hand_root_solve_from_grasp: bool | None = None,
        right_hand_comfort_reach_offset: list[float] | tuple[float, ...] | None = None,
        root_waypoints_scene_xy: list[list[float]] | tuple[tuple[float, float], ...] | None = None,
        right_hand_final_pose_mode: str | None = None,
        right_hand_rotation_mode: str | None = None,
        kimodo_walk_hand_pose: str | None = None,
        kimodo_walk_hand_template: str | None = None,
        initial_pose_constraints_path: str | None = None,
        initial_pose_frame_selector: str | None = None,
        initial_pose_motion_path: str | None = None,
        constraints_override_path: str | None = None,
        num_frames_override: int | None = None,
        ik_grasp_root_enabled: bool | None = None,
        ik_grasp_append_enabled: bool | None = None,
        ik_grasp_kimodo_reach_hand: str | None = None,
        ik_grasp_interpolation_frames: int | None = None,
        ik_grasp_hold_frames: int | None = None,
        ik_grasp_max_position_error_m: float | None = None,
        ik_grasp_max_rotation_error_deg: float | None = None,
        ik_grasp_min_joint_margin_rad: float | None = None,
        terminal_root_jitter_x_m: float | None = None,
        terminal_root_jitter_y_m: float | None = None,
        terminal_root_jitter_yaw_rad: float | None = None,
        ik_root_table_clearance_m: float | None = None,
        ik_min_root_table_clearance_m: float | None = None,
        ik_max_yaw_facing_error_deg: float | None = None,
        ik_max_waist_roll_rad: float | None = None,
        ik_max_waist_pitch_rad: float | None = None,
        ik_max_root_lowering_m: float | None = None,
        seed: int | None = None,
        kimodo_cfg_enabled: bool | None = None,
        kimodo_text_cfg_weight: float | None = None,
        kimodo_constraint_cfg_weight: float | None = None,
        kimodo_diffusion_steps: int | None = None,
        preview_only: bool | None = None,
    ) -> list[str]:
        request_python = os.environ.get("MOTION_REQUEST_PYTHON", "").strip()
        if not request_python:
            prefix = os.environ.get("CONDA_PREFIX_OVERRIDE", "").strip()
            prefix_python = Path(prefix) / "bin/python" if prefix else None
            if prefix_python is not None and prefix_python.is_file():
                request_python = str(prefix_python)
        command_prefix = (
            [request_python]
            if request_python
            else [
                "conda",
                "run",
                "--no-capture-output",
                "-n",
                os.environ.get("CONDA_ENV", "clot"),
                "python",
            ]
        )
        command = command_prefix + [
            "scripts/request_motion.py",
            "--server-url",
            server_url,
            "--motion-prompt",
            motion_prompt,
            "--motion-name",
            motion_name,
            "--target-object-name",
            target_object_name,
            "--scene-metadata-path",
            str(self._resolve_runtime_path(scene_metadata_path)),
            "--idle-frames",
            str(int(idle_frames)),
            "--walk-frames",
            str(int(walk_frames)),
            "--approach-frames",
            str(int(approach_frames)),
            "--num-transition-frames",
            str(int(num_transition_frames)),
            "--reach-hand",
            reach_hand,
        ]
        if kimodo_motion_dir:
            command.extend(["--kimodo-motion-dir", str(self._resolve_runtime_path(kimodo_motion_dir))])
        if prompt_texts:
            command.extend(["--prompt-texts-json", json.dumps([str(text) for text in prompt_texts], ensure_ascii=True)])
        if prompt_num_frames:
            command.extend(
                ["--prompt-num-frames-json", json.dumps([int(num_frames) for num_frames in prompt_num_frames], ensure_ascii=True)]
            )
        if constraint_style:
            command.extend(["--constraint-style", str(constraint_style)])
        extra_cli_values = (
            ("--hand-backoff", hand_backoff),
            ("--approach-backoff", approach_backoff),
            ("--hand-left-offset", hand_left_offset),
            ("--hand-height-offset", hand_height_offset),
            ("--robot-standoff", robot_standoff),
            ("--approach-root-lowering", approach_root_lowering),
            ("--right-hand-root-left-bias-m", right_hand_root_left_bias_m),
            ("--right-hand-table-clearance-m", right_hand_table_clearance_m),
            ("--right-hand-root-object-backoff-m", right_hand_root_object_backoff_m),
            ("--terminal-root-jitter-x-m", terminal_root_jitter_x_m),
            ("--terminal-root-jitter-y-m", terminal_root_jitter_y_m),
            ("--terminal-root-jitter-yaw-rad", terminal_root_jitter_yaw_rad),
            ("--ik-root-table-clearance-m", ik_root_table_clearance_m),
            ("--ik-min-root-table-clearance-m", ik_min_root_table_clearance_m),
            ("--ik-max-yaw-facing-error-deg", ik_max_yaw_facing_error_deg),
            ("--ik-max-waist-roll-rad", ik_max_waist_roll_rad),
            ("--ik-max-waist-pitch-rad", ik_max_waist_pitch_rad),
            ("--ik-max-root-lowering-m", ik_max_root_lowering_m),
        )
        for cli_flag, value in extra_cli_values:
            if value is not None:
                command.extend([cli_flag, str(float(value))])
        if approach_anchor_stride_frames is not None:
            command.extend(["--approach-anchor-stride-frames", str(int(approach_anchor_stride_frames))])
        if ee_hold_anchor_count is not None:
            command.extend(["--ee-hold-anchor-count", str(int(ee_hold_anchor_count))])
        if root_mid_anchor_count is not None:
            command.extend(["--root-mid-anchor-count", str(int(root_mid_anchor_count))])
        if approach_final_hold_frames is not None:
            command.extend(["--approach-final-hold-frames", str(int(approach_final_hold_frames))])
        if right_hand_object_pregrasp is not None:
            command.extend(["--right-hand-object-pregrasp", "true" if right_hand_object_pregrasp else "false"])
        if right_hand_root_solve_from_grasp is not None:
            command.extend(
                [
                    "--right-hand-root-solve-from-grasp",
                    "true" if right_hand_root_solve_from_grasp else "false",
                ]
            )
        if right_hand_comfort_reach_offset is not None:
            command.append("--right-hand-comfort-reach-offset")
            command.extend(str(float(value)) for value in right_hand_comfort_reach_offset)
        if root_waypoints_scene_xy:
            command.append("--root-waypoints-scene-xy")
            for waypoint in root_waypoints_scene_xy:
                if len(waypoint) < 2:
                    continue
                command.extend([str(float(waypoint[0])), str(float(waypoint[1]))])
        if right_hand_final_pose_mode:
            command.extend(["--right-hand-final-pose-mode", str(right_hand_final_pose_mode)])
        if right_hand_rotation_mode:
            command.extend(["--right-hand-rotation-mode", str(right_hand_rotation_mode)])
        if kimodo_walk_hand_pose:
            command.extend(["--kimodo-walk-hand-pose", str(kimodo_walk_hand_pose)])
        if kimodo_walk_hand_template:
            command.extend(["--kimodo-walk-hand-template", str(kimodo_walk_hand_template)])
        if initial_pose_constraints_path:
            command.extend(["--initial-pose-constraints-path", str(initial_pose_constraints_path)])
        if initial_pose_frame_selector:
            command.extend(["--initial-pose-frame-selector", str(initial_pose_frame_selector)])
        if initial_pose_motion_path:
            command.extend(["--initial-pose-motion-path", str(initial_pose_motion_path)])
        if constraints_override_path:
            command.extend(["--constraints-override-path", str(constraints_override_path)])
        if num_frames_override is not None:
            command.extend(["--num-frames-override", str(int(num_frames_override))])
        if ik_grasp_root_enabled is not None:
            command.extend(["--ik-grasp-root-enabled", "true" if config_bool(ik_grasp_root_enabled) else "false"])
        if ik_grasp_append_enabled is not None:
            command.extend(["--ik-grasp-append-enabled", "true" if config_bool(ik_grasp_append_enabled) else "false"])
        if ik_grasp_kimodo_reach_hand:
            command.extend(["--ik-grasp-kimodo-reach-hand", str(ik_grasp_kimodo_reach_hand)])
        if ik_grasp_interpolation_frames is not None:
            command.extend(["--ik-grasp-interpolation-frames", str(int(ik_grasp_interpolation_frames))])
        if ik_grasp_hold_frames is not None:
            command.extend(["--ik-grasp-hold-frames", str(int(ik_grasp_hold_frames))])
        if ik_grasp_max_position_error_m is not None:
            command.extend(["--ik-grasp-max-position-error-m", str(float(ik_grasp_max_position_error_m))])
        if ik_grasp_max_rotation_error_deg is not None:
            command.extend(["--ik-grasp-max-rotation-error-deg", str(float(ik_grasp_max_rotation_error_deg))])
        if ik_grasp_min_joint_margin_rad is not None:
            command.extend(["--ik-grasp-min-joint-margin-rad", str(float(ik_grasp_min_joint_margin_rad))])
        if target_table_name:
            command.extend(["--target-table-name", target_table_name])
        scene_dir = os.environ.get("SCENE_DIR")
        if scene_dir:
            command.extend(["--scene-dir", scene_dir])
        scene_glb_path = os.environ.get("SCENE_GLB_PATH")
        if scene_glb_path:
            command.extend(["--scene-glb-path", scene_glb_path])
        scene_annotation_path = os.environ.get("SCENE_ANNOTATION_PATH")
        if scene_annotation_path:
            command.extend(["--scene-annotation-path", scene_annotation_path])
        kimodo_gpu = os.environ.get("KIMODO_GPU")
        if kimodo_gpu:
            command.extend(["--kimodo-gpu", kimodo_gpu])
        kimodo_device = os.environ.get("KIMODO_DEVICE")
        if kimodo_device:
            command.extend(["--kimodo-device", kimodo_device])
        kimodo_min_free_mb = os.environ.get("KIMODO_MIN_FREE_MB")
        if kimodo_min_free_mb:
            command.extend(["--kimodo-min-free-mb", kimodo_min_free_mb])
        kimodo_diffusion_steps = os.environ.get("KIMODO_DIFFUSION_STEPS")
        if kimodo_diffusion_steps:
            command.extend(["--kimodo-diffusion-steps", kimodo_diffusion_steps])
        if seed is not None:
            command.extend(["--seed", str(int(seed))])
        if kimodo_cfg_enabled is not None:
            command.extend(["--kimodo-cfg-enabled", "true" if bool(kimodo_cfg_enabled) else "false"])
        if kimodo_text_cfg_weight is not None:
            command.extend(["--kimodo-text-cfg-weight", str(float(kimodo_text_cfg_weight))])
        if kimodo_constraint_cfg_weight is not None:
            command.extend(["--kimodo-constraint-cfg-weight", str(float(kimodo_constraint_cfg_weight))])
        if kimodo_diffusion_steps is not None:
            command.extend(["--kimodo-diffusion-steps", str(int(kimodo_diffusion_steps))])
        if preview_only is not None:
            command.extend(["--preview-only", "true" if bool(preview_only) else "false"])
        return command

    def request_motion_from_server(
        self,
        *,
        server_url: str,
        motion_prompt: str,
        prompt_texts: list[str] | tuple[str, ...] | None = None,
        prompt_num_frames: list[int] | tuple[int, ...] | None = None,
        motion_name: str,
        target_object_name: str,
        target_table_name: str | None,
        scene_metadata_path: str | Path,
        idle_frames: int,
        walk_frames: int,
        approach_frames: int,
        num_transition_frames: int,
        reach_hand: str,
        kimodo_motion_dir: str | None = None,
        constraint_style: str | None = None,
        hand_backoff: float | None = None,
        approach_backoff: float | None = None,
        hand_left_offset: float | None = None,
        hand_height_offset: float | None = None,
        robot_standoff: float | None = None,
        approach_root_lowering: float | None = None,
        approach_anchor_stride_frames: int | None = None,
        ee_hold_anchor_count: int | None = None,
        root_mid_anchor_count: int | None = None,
        approach_final_hold_frames: int | None = None,
        right_hand_root_left_bias_m: float | None = None,
        right_hand_object_pregrasp: bool | None = None,
        right_hand_table_clearance_m: float | None = None,
        right_hand_root_object_backoff_m: float | None = None,
        right_hand_root_solve_from_grasp: bool | None = None,
        right_hand_comfort_reach_offset: list[float] | tuple[float, ...] | None = None,
        root_waypoints_scene_xy: list[list[float]] | tuple[tuple[float, float], ...] | None = None,
        right_hand_final_pose_mode: str | None = None,
        right_hand_rotation_mode: str | None = None,
        kimodo_walk_hand_pose: str | None = None,
        kimodo_walk_hand_template: str | None = None,
        initial_pose_constraints_path: str | None = None,
        initial_pose_frame_selector: str | None = None,
        initial_pose_motion_path: str | None = None,
        constraints_override_path: str | None = None,
        num_frames_override: int | None = None,
        ik_grasp_root_enabled: bool | None = None,
        ik_grasp_append_enabled: bool | None = None,
        ik_grasp_kimodo_reach_hand: str | None = None,
        ik_grasp_interpolation_frames: int | None = None,
        ik_grasp_hold_frames: int | None = None,
        ik_grasp_max_position_error_m: float | None = None,
        ik_grasp_max_rotation_error_deg: float | None = None,
        ik_grasp_min_joint_margin_rad: float | None = None,
        terminal_root_jitter_x_m: float | None = None,
        terminal_root_jitter_y_m: float | None = None,
        terminal_root_jitter_yaw_rad: float | None = None,
        ik_root_table_clearance_m: float | None = None,
        ik_min_root_table_clearance_m: float | None = None,
        ik_max_yaw_facing_error_deg: float | None = None,
        ik_max_waist_roll_rad: float | None = None,
        ik_max_waist_pitch_rad: float | None = None,
        ik_max_root_lowering_m: float | None = None,
        seed: int | None = None,
        kimodo_cfg_enabled: bool | None = None,
        kimodo_text_cfg_weight: float | None = None,
        kimodo_constraint_cfg_weight: float | None = None,
        kimodo_diffusion_steps: int | None = None,
        preview_only: bool | None = None,
    ) -> dict[str, Any]:
        sonic_auto_route = config_bool(
            os.environ.get("G1_SONIC_AUTO_ROUTE_ENABLED", "false")
        )
        if sonic_auto_route:
            if preview_only:
                raise RuntimeError(
                    "SONIC Auto Route is an offline MotionLib generator and does not "
                    "support Kimodo preview requests"
                )
            if not constraints_override_path:
                raise RuntimeError(
                    "SONIC Auto Route requires a collision-planned constraints override"
                )
            stage_name = "place" if "_place_" in str(motion_name) else "approach"
            template_env = (
                "G1_SONIC_PLACE_TEMPLATE_MOTION"
                if stage_name == "place"
                else "G1_SONIC_APPROACH_TEMPLATE_MOTION"
            )
            template_value = ""
            template_map_raw = os.environ.get(
                "G1_SONIC_TEMPLATE_MOTION_MAP_JSON", ""
            ).strip()
            if template_map_raw:
                try:
                    template_map = json.loads(template_map_raw)
                except json.JSONDecodeError as exc:
                    raise RuntimeError(
                        "G1_SONIC_TEMPLATE_MOTION_MAP_JSON must be a JSON object"
                    ) from exc
                if not isinstance(template_map, dict):
                    raise RuntimeError(
                        "G1_SONIC_TEMPLATE_MOTION_MAP_JSON must be a JSON object"
                    )
                # Round-trip legs share the same generic motion name, but their
                # targets and validated manipulation suffixes differ.  Select
                # the exact target first, then retain the stage-wide fallback
                # for ordinary one-way tasks.
                template_value = str(
                    template_map.get(str(target_object_name), "")
                ).strip()
            if not template_value:
                template_value = os.environ.get(template_env, "").strip()
            if not template_value:
                raise RuntimeError(
                    f"{template_env} is required so task-specific manipulation/IK "
                    "remains unchanged after the SONIC route"
                )
            planner_value = os.environ.get("G1_SONIC_PLANNER_PATH", "").strip()
            if not planner_value:
                raise RuntimeError("G1_SONIC_PLANNER_PATH is required")
            output_dir = self._resolve_runtime_path(
                kimodo_motion_dir
                or os.environ.get("MOTION_SERVER_OUTPUT_ROOT", "logs/sonic_routes")
            )
            output_dir.mkdir(parents=True, exist_ok=True)
            output_motion = output_dir / f"{motion_name}.pkl"
            from scripts.generate_g1_sonic_auto_route_from_constraints import (
                generate_sonic_auto_route_from_constraints,
            )

            logger.info(
                "Generating {} Auto Route locally with SONIC: constraints={}, "
                "template={}, output={}",
                stage_name,
                constraints_override_path,
                template_value,
                output_motion,
            )
            result = generate_sonic_auto_route_from_constraints(
                constraints_path=self._resolve_runtime_path(
                    constraints_override_path
                ),
                scene_metadata_path=self._resolve_runtime_path(
                    scene_metadata_path
                ),
                template_motion_path=self._resolve_runtime_path(template_value),
                output_motion_path=output_motion,
                planner_path=self._resolve_runtime_path(planner_value),
                target_object_name=str(target_object_name),
                provider=os.environ.get("G1_SONIC_PROVIDER", "auto"),
                preserve_sonic_lower_body_during_ik=(
                    os.environ.get(
                        f"G1_SONIC_{stage_name.upper()}_PRESERVE_LOWER_BODY_DURING_IK",
                        os.environ.get(
                            "G1_SONIC_PRESERVE_LOWER_BODY_DURING_IK", "true"
                        ),
                    ).strip().lower()
                    in {"1", "true", "yes", "on"}
                ),
                manipulation_lower_body_ownership=(
                    os.environ.get(
                        f"G1_SONIC_{stage_name.upper()}_MANIPULATION_LOWER_BODY_OWNERSHIP",
                        os.environ.get(
                            "G1_SONIC_MANIPULATION_LOWER_BODY_OWNERSHIP", ""
                        ),
                    ).strip()
                    or None
                ),
                template_suffix_start_frame=(
                    None
                    if not os.environ.get(
                        f"G1_SONIC_{stage_name.upper()}_TEMPLATE_SUFFIX_START_FRAME"
                    )
                    else int(
                        os.environ[
                            f"G1_SONIC_{stage_name.upper()}_TEMPLATE_SUFFIX_START_FRAME"
                        ]
                    )
                ),
            )
            # A manipulation event authored against the validated template
            # must retain its source-frame meaning after a variable-length
            # SONIC navigation prefix is prepended.  Interpreting the source
            # phase directly as the composed-motion phase starts the event in
            # the locomotion/settle prefix whenever the route length changes.
            source_preclose_phase_text = os.environ.get(
                "ROUNDTRIP_TERMINAL_PRECLOSE_SOURCE_PHASE", ""
            ).strip()
            if source_preclose_phase_text and stage_name == "approach":
                source_preclose_phase = float(source_preclose_phase_text)
                if not 0.0 <= source_preclose_phase < 1.0:
                    raise ValueError(
                        "ROUNDTRIP_TERMINAL_PRECLOSE_SOURCE_PHASE must be in "
                        f"[0, 1), got {source_preclose_phase}"
                    )
                from scripts.generate_g1_sonic_navigation_motion import (
                    map_template_source_phase_to_composed_motion,
                )

                mapped_preclose = map_template_source_phase_to_composed_motion(
                    result, source_phase=source_preclose_phase
                )
                mapped_phase = float(mapped_preclose["composed_phase"])
                os.environ["ROUNDTRIP_TERMINAL_PRECLOSE_PHASE"] = str(mapped_phase)
                result["mapped_terminal_preclose"] = mapped_preclose
                logger.info(
                    "Mapped terminal preclose from template phase {:.3f} "
                    "(source frame {}) to composed phase {:.6f} (frame {}).",
                    source_preclose_phase,
                    int(mapped_preclose["source_frame"]),
                    mapped_phase,
                    int(mapped_preclose["composed_frame"]),
                )
            result["constraints"] = str(
                self._resolve_runtime_path(constraints_override_path)
            )
            result["motion_file"] = str(output_motion)
            result["generator"] = "sonic_target_velocity_v2_offline"
            result["motion_server_used"] = False
            return result
        command = self._build_motion_request_command(
            server_url=server_url,
            motion_prompt=motion_prompt,
            prompt_texts=prompt_texts,
            prompt_num_frames=prompt_num_frames,
            motion_name=motion_name,
            kimodo_motion_dir=kimodo_motion_dir,
            target_object_name=target_object_name,
            target_table_name=target_table_name,
            scene_metadata_path=scene_metadata_path,
            idle_frames=idle_frames,
            walk_frames=walk_frames,
            approach_frames=approach_frames,
            num_transition_frames=num_transition_frames,
            reach_hand=reach_hand,
            constraint_style=constraint_style,
            hand_backoff=hand_backoff,
            approach_backoff=approach_backoff,
            hand_left_offset=hand_left_offset,
            hand_height_offset=hand_height_offset,
            robot_standoff=robot_standoff,
            approach_root_lowering=approach_root_lowering,
            approach_anchor_stride_frames=approach_anchor_stride_frames,
            ee_hold_anchor_count=ee_hold_anchor_count,
            root_mid_anchor_count=root_mid_anchor_count,
            approach_final_hold_frames=approach_final_hold_frames,
            right_hand_root_left_bias_m=right_hand_root_left_bias_m,
            right_hand_object_pregrasp=right_hand_object_pregrasp,
            right_hand_table_clearance_m=right_hand_table_clearance_m,
            right_hand_root_object_backoff_m=right_hand_root_object_backoff_m,
            right_hand_root_solve_from_grasp=right_hand_root_solve_from_grasp,
            right_hand_comfort_reach_offset=right_hand_comfort_reach_offset,
            root_waypoints_scene_xy=root_waypoints_scene_xy,
            right_hand_final_pose_mode=right_hand_final_pose_mode,
            right_hand_rotation_mode=right_hand_rotation_mode,
            kimodo_walk_hand_pose=kimodo_walk_hand_pose,
            kimodo_walk_hand_template=kimodo_walk_hand_template,
            initial_pose_constraints_path=initial_pose_constraints_path,
            initial_pose_frame_selector=initial_pose_frame_selector,
            initial_pose_motion_path=initial_pose_motion_path,
            constraints_override_path=constraints_override_path,
            num_frames_override=num_frames_override,
            ik_grasp_root_enabled=ik_grasp_root_enabled,
            ik_grasp_append_enabled=ik_grasp_append_enabled,
            ik_grasp_kimodo_reach_hand=ik_grasp_kimodo_reach_hand,
            ik_grasp_interpolation_frames=ik_grasp_interpolation_frames,
            ik_grasp_hold_frames=ik_grasp_hold_frames,
            ik_grasp_max_position_error_m=ik_grasp_max_position_error_m,
            ik_grasp_max_rotation_error_deg=ik_grasp_max_rotation_error_deg,
            ik_grasp_min_joint_margin_rad=ik_grasp_min_joint_margin_rad,
            terminal_root_jitter_x_m=terminal_root_jitter_x_m,
            terminal_root_jitter_y_m=terminal_root_jitter_y_m,
            terminal_root_jitter_yaw_rad=terminal_root_jitter_yaw_rad,
            ik_root_table_clearance_m=ik_root_table_clearance_m,
            ik_min_root_table_clearance_m=ik_min_root_table_clearance_m,
            ik_max_yaw_facing_error_deg=ik_max_yaw_facing_error_deg,
            ik_max_waist_roll_rad=ik_max_waist_roll_rad,
            ik_max_waist_pitch_rad=ik_max_waist_pitch_rad,
            ik_max_root_lowering_m=ik_max_root_lowering_m,
            seed=seed,
            kimodo_cfg_enabled=kimodo_cfg_enabled,
            kimodo_text_cfg_weight=kimodo_text_cfg_weight,
            kimodo_constraint_cfg_weight=kimodo_constraint_cfg_weight,
            kimodo_diffusion_steps=kimodo_diffusion_steps,
            preview_only=preview_only,
        )
        command.append("--output-json")
        request_timeout_s = float(
            os.environ.get(
                "MOTION_REQUEST_SUBPROCESS_TIMEOUT_S",
                os.environ.get("MOTION_REQUEST_TIMEOUT_S", "900"),
            )
        )
        logger.info(
            "Requesting motion from server: name={}, url={}, timeout_s={}, preview_only={}",
            motion_name,
            server_url,
            request_timeout_s,
            preview_only,
        )
        request_start_time = time.perf_counter()
        try:
            completed = subprocess.run(
                command,
                cwd=Path.cwd(),
                capture_output=True,
                text=True,
                check=False,
                timeout=max(1.0, request_timeout_s + 30.0),
            )
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(
                f"Motion request subprocess timed out after {request_timeout_s + 30.0:.1f}s: {exc}"
            ) from exc
        request_elapsed_s = float(time.perf_counter() - request_start_time)
        logger.info(
            "Motion request subprocess finished: name={}, returncode={}, elapsed_s={:.3f}",
            motion_name,
            completed.returncode,
            request_elapsed_s,
        )
        if completed.returncode != 0:
            combined_error = f"{completed.stdout}\n{completed.stderr}"
            if (
                os.environ.get("G1_PROJECT_GENERATED_QPOS_TO_MJCF_LIMITS", "false")
                .strip()
                .lower()
                in {"1", "true", "yes", "on"}
                and "Rejected malformed Kimodo G1 motion before rollout" in combined_error
            ):
                motion_match = re.search(r'"motion_file":\s*"([^"\\]+\.pkl)"', combined_error)
                if motion_match is not None:
                    failed_motion = Path(motion_match.group(1)).resolve()
                    failed_csv = failed_motion.with_suffix(".csv")
                    failed_npz = failed_motion.with_suffix(".npz")
                    failed_constraints = failed_motion.with_name(
                        failed_motion.stem + "_constraints.json"
                    )
                    if failed_csv.is_file() and failed_npz.is_file():
                        from scripts.g1_csv_to_motionlib_pkl import (
                            convert_g1_csv_to_motionlib_pkl,
                        )

                        convert_g1_csv_to_motionlib_pkl(
                            failed_csv,
                            mjcf_path=Path(
                                os.environ.get(
                                    "MOTIONLIB_MJCF",
                                    "humanoidverse/data/robots/g1/"
                                    "g1_23dof_lock_wrist_fitmotionONLY.xml",
                                )
                            ),
                            contact_source=failed_npz,
                            scene_metadata=Path(scene_metadata_path),
                            terminal_constraints=(
                                failed_constraints if failed_constraints.is_file() else None
                            ),
                            motion_key="constrained_motion",
                            output_path=failed_motion,
                        )
                        logger.warning(
                            "Recovered external GPU motion-server output by projecting "
                            "out-of-range generated joints to exact MJCF limits: {}",
                            failed_motion,
                        )
                        return {"motion_file": str(failed_motion)}
            raise RuntimeError(
                "Motion request failed with returncode "
                f"{completed.returncode}: stdout={completed.stdout!r}, stderr={completed.stderr!r}"
            )
        stdout = completed.stdout.strip()
        if not stdout:
            raise RuntimeError("Motion request returned empty stdout")
        try:
            result = json.loads(stdout.splitlines()[-1])
        except json.JSONDecodeError:
            motion_file = stdout.splitlines()[-1].strip()
            return {"motion_file": str(self._resolve_runtime_path(motion_file))}
        if result.get("motion_file"):
            result["motion_file"] = str(self._resolve_runtime_path(result["motion_file"]))
        for key in ("constraints", "kimodo_npz", "kimodo_bvh", "retarget_npz", "grasp_ik_json"):
            if result.get(key):
                result[key] = str(self._resolve_runtime_path(result[key]))
        return result

    def _start_motion_request_thread(self, request_key: str, request_kwargs: dict[str, Any]):
        state = getattr(self, "_pick_place_sequence", None)
        if state is None:
            return
        request_generation_key = f"{request_key}_request_generation"
        request_generation = int(state.get(request_generation_key, 0)) + 1
        request_attempt_index = int(state.get("attempt_index", -1))
        request_kwargs = dict(request_kwargs)
        base_motion_name = str(request_kwargs.get("motion_name", f"{request_key}_motion")).strip()
        request_motion_name = f"{base_motion_name}_gen{request_generation:03d}"
        request_kwargs["motion_name"] = request_motion_name
        state[request_generation_key] = request_generation
        state[f"{request_key}_ready"] = False
        state[f"{request_key}_error"] = None
        state[f"{request_key}_motion_file"] = None
        state[f"{request_key}_result"] = None
        if request_key == "approach":
            state["approach_constraints_file"] = None
            state["approach_kimodo_npz"] = None
        state[f"{request_key}_request_started_wall_time"] = time.time()
        state[f"{request_key}_request_finished_wall_time"] = None
        state[f"{request_key}_request_attempt_index"] = request_attempt_index
        state[f"{request_key}_request_motion_name"] = request_motion_name
        if config_bool(state.get("web_ui_attached", False)):
            state[f"{request_key}_user_approved"] = False
        else:
            state[f"{request_key}_user_approved"] = not config_bool(state.get("manual_motion_approval", False))
        state[f"{request_key}_auto_execute_when_ready"] = False

        def _runner():
            try:
                fixed_root_place = bool(
                    request_key == "place"
                    and config_bool(
                        state.get("fixed_root_place_from_post_grasp_enabled", False)
                    )
                )
                if fixed_root_place:
                    source_motion = state.get("post_grasp_reverse_motion_file")
                    if not source_motion:
                        raise RuntimeError(
                            "fixed-root place requires the settled post-grasp "
                            "recovery motion"
                        )
                    output_dir = self._resolve_runtime_path(
                        request_kwargs.get("kimodo_motion_dir")
                        or os.environ.get(
                            "MOTION_SERVER_OUTPUT_ROOT", "logs/fixed_root_place"
                        )
                    )
                    output_motion = output_dir / (
                        f"{request_kwargs['motion_name']}.pkl"
                    )
                    motion_result = build_terminal_hold_motion_seed(
                        self._resolve_runtime_path(source_motion),
                        output_motion,
                        hold_frames=int(
                            state.get("fixed_root_place_seed_hold_frames", 50)
                        ),
                    )
                    motion_result.update(
                        {
                            "generator": "fixed_root_post_grasp_terminal_hold",
                            "motion_server_used": False,
                            "sonic_place_route_used": False,
                            "kimodo_used": False,
                            "navigation_segments": 0,
                        }
                    )
                    logger.info(
                        "Built fixed-root place seed from the settled post-grasp "
                        "terminal frame; no second navigation is scheduled: {}",
                        motion_result,
                    )
                else:
                    motion_result = self.request_motion_from_server(**request_kwargs)
            except Exception as exc:
                if self._is_current_motion_request(
                    state,
                    request_key,
                    request_generation,
                    request_attempt_index,
                ):
                    logger.exception(f"{request_key} motion request failed: {exc}")
                    state[f"{request_key}_error"] = str(exc)
                    state[f"{request_key}_request_finished_wall_time"] = time.time()
                return
            if not self._is_current_motion_request(
                state,
                request_key,
                request_generation,
                request_attempt_index,
            ):
                stale_motion_file = motion_result["motion_file"] if isinstance(motion_result, dict) else motion_result
                logger.info(
                    f"Discarding stale {request_key} motion result for attempt "
                    f"{request_attempt_index + 1} (generation {request_generation}): {stale_motion_file}"
                )
                return
            motion_file = motion_result["motion_file"] if isinstance(motion_result, dict) else motion_result
            repo_root = str(REPO_ROOT)
            if repo_root not in sys.path:
                sys.path.insert(0, repo_root)
            if (
                request_key == "place"
                and config_bool(state.get("roundtrip_enabled", False))
                and not state.get("post_grasp_reverse_motion_file")
                and state.get("roundtrip_place_continuity_root_xy") is not None
                and state.get("roundtrip_place_continuity_root_yaw_rad") is not None
            ):
                try:
                    seam_summary = smooth_motion_root_start_seam(
                        motion_file,
                        desired_root_xy=state["roundtrip_place_continuity_root_xy"],
                        desired_root_yaw_rad=float(
                            state["roundtrip_place_continuity_root_yaw_rad"]
                        ),
                        blend_frames=int(
                            os.environ.get(
                                "ROUNDTRIP_PLACE_ROOT_SEAM_BLEND_FRAMES", "45"
                            )
                        ),
                        mjcf_path=(
                            "humanoidverse/data/robots/g1/"
                            "g1_23dof_lock_wrist_fitmotionONLY.xml"
                        ),
                    )
                    if isinstance(motion_result, dict):
                        motion_result["roundtrip_root_start_seam"] = seam_summary
                    state["roundtrip_place_root_start_seam_summary"] = seam_summary
                    logger.info(
                        "Smoothed round-trip place root seam from the live paused "
                        "pose without changing the generated route terminal: {}",
                        seam_summary,
                    )
                except Exception as exc:
                    logger.exception(
                        "round-trip place root seam smoothing failed: {}", exc
                    )
                    state[f"{request_key}_error"] = str(exc)
                    state[f"{request_key}_request_finished_wall_time"] = time.time()
                    return
            post_grasp_reference = state.get("post_grasp_reverse_motion_file")
            sonic_navigation_frames = (
                int(motion_result.get("navigation_frames", 0))
                if isinstance(motion_result, dict)
                else 0
            )
            if (
                request_key == "place"
                and post_grasp_reference
                and sonic_navigation_frames > 0
            ):
                try:
                    from humanoidverse.deploy_gripper.motion_reference_postprocess import (
                        interpolate_motion_start_from_reference,
                    )

                    atomic_seam_summary = interpolate_motion_start_from_reference(
                        motion_file,
                        self._resolve_runtime_path(post_grasp_reference),
                        motion_mjcf_path=(
                            "humanoidverse/data/robots/g1/"
                            "g1_23dof_lock_wrist_fitmotionONLY.xml"
                        ),
                        blend_frames=int(
                            os.environ.get("G1_REFERENCE_ATOMIC_SEAM_FRAMES", "50")
                        ),
                    )
                    if isinstance(motion_result, dict):
                        motion_result["atomic_reference_start_seam"] = (
                            atomic_seam_summary
                        )
                    state["place_atomic_reference_start_seam_summary"] = (
                        atomic_seam_summary
                    )
                    logger.info(
                        "Interpolated the current post-grasp reference into the "
                        "SONIC place reference with one 29-DoF/root seam: {}",
                        atomic_seam_summary,
                    )
                except Exception as exc:
                    logger.exception(
                        "post-grasp reference to SONIC seam failed: {}", exc
                    )
                    state[f"{request_key}_error"] = str(exc)
                    state[f"{request_key}_request_finished_wall_time"] = time.time()
                    return
            preserve_carry_upper_body = bool(
                request_key == "place"
                and config_bool(
                    state.get("place_preserve_carry_upper_body", False)
                )
            )
            if preserve_carry_upper_body:
                try:
                    from humanoidverse.deploy_gripper.motion_reference_postprocess import (
                        lock_g1_carry_upper_body_reference,
                    )

                    carry_source_motion = state.get(
                        "post_grasp_reverse_motion_file"
                    )
                    if not carry_source_motion:
                        raise RuntimeError(
                            "stable post-grasp reverse motion is unavailable for "
                            "place carry-reference locking"
                        )
                    carry_lock_summary = lock_g1_carry_upper_body_reference(
                        motion_file,
                        carry_source_motion,
                        motion_mjcf_path=(
                            "humanoidverse/data/robots/g1/"
                            "g1_23dof_lock_wrist_fitmotionONLY.xml"
                        ),
                    )
                    if isinstance(motion_result, dict):
                        motion_result["carry_upper_body_reference_lock"] = (
                            carry_lock_summary
                        )
                    state["place_carry_upper_body_reference_lock_summary"] = (
                        carry_lock_summary
                    )
                    logger.info(
                        "Locked place carry upper-body tracking reference to "
                        "the proven post-grasp pose: {}",
                        carry_lock_summary,
                    )
                except Exception as exc:
                    logger.exception(
                        "place carry upper-body reference locking failed: {}", exc
                    )
                    state[f"{request_key}_error"] = str(exc)
                    state[f"{request_key}_request_finished_wall_time"] = time.time()
                    return
            local_reference_ik_append = bool(
                (
                    request_key == "approach"
                    and config_bool(
                        state.get("local_approach_grasp_ik_append_enabled", False)
                    )
                )
                or (
                    request_key == "place"
                    and config_bool(
                        state.get("place_ik_grasp_append_enabled", False)
                    )
                    and not config_bool(state.get("roundtrip_enabled", False))
                )
            )
            if local_reference_ik_append:
                try:
                    from scripts.append_grasp_ik_motion_segment import (
                        append_grasp_ik_motion_segment,
                    )

                    grasp_ik_path = (
                        motion_result.get("grasp_ik_json")
                        if isinstance(motion_result, dict)
                        else None
                    )
                    if not grasp_ik_path:
                        if request_key != "place":
                            raise RuntimeError(
                                "motion response did not provide grasp_ik_json for local approach append"
                            )
                        # A carry-only route intentionally has no server-side
                        # terminal hand target.  Author the placement IK from
                        # the resolved metadata target and the generated
                        # route's terminal root.  This modifies only the
                        # reference file before tracking begins.
                        route_bundle = joblib.load(motion_file)
                        route_motion = route_bundle.get("constrained_motion")
                        if route_motion is None:
                            route_motion = next(iter(route_bundle.values()))
                        terminal_root = np.asarray(
                            route_motion["root_trans_offset"][-1],
                            dtype=np.float64,
                        )
                        terminal_quat_xyzw = np.asarray(
                            route_motion["root_rot"][-1], dtype=np.float64
                        )
                        placement_target = state.get("place_grasp_target")
                        if not isinstance(placement_target, dict):
                            raise RuntimeError(
                                "resolved placement target is unavailable for local place IK"
                            )
                        target_position = placement_target.get(
                            "grasp_center_world_position",
                            placement_target.get("grasp_world_position"),
                        )
                        target_quaternion = placement_target.get(
                            "grasp_center_world_quaternion_wxyz",
                            placement_target.get("grasp_world_quaternion_wxyz"),
                        )
                        if target_position is None or target_quaternion is None:
                            raise RuntimeError(
                                "resolved placement target lacks gripper-center pose"
                            )
                        grasp_ik = {
                            "root_position": terminal_root.tolist(),
                            "root_yaw_rad": float(
                                sRot.from_quat(terminal_quat_xyzw)
                                .as_euler("xyz")[2]
                            ),
                            "root_quaternion_xyzw": terminal_quat_xyzw.tolist(),
                            "target_gripper_center_position": list(target_position),
                            "target_gripper_center_quaternion_wxyz": list(
                                target_quaternion
                            ),
                            "gripper_side": str(state.get("gripper_side", "right")),
                            "max_waist_roll_rad": float(
                                state.get("ik_max_waist_roll_rad", 0.005)
                            ),
                            "max_waist_pitch_rad": float(
                                state.get("ik_max_waist_pitch_rad", 0.45)
                            ),
                            "source": "resolved_place_target_and_generated_route_terminal",
                        }
                    else:
                        grasp_ik = json.loads(
                            Path(str(grasp_ik_path)).read_text(encoding="utf-8")
                        )
                    from scripts.solve_grasp_root_ik_g1 import (
                        VLA_PICKER_DOF_NAMES,
                        refine_grasp_ik_at_fixed_root as refine_g1_grasp_ik_at_fixed_root,
                    )

                    motion_bundle = joblib.load(motion_file)
                    if not isinstance(motion_bundle, dict) or not motion_bundle:
                        raise ValueError(f"invalid motion bundle for local approach IK: {motion_file}")
                    motion_data = motion_bundle.get("constrained_motion")
                    if motion_data is None:
                        motion_data = next(iter(motion_bundle.values()))
                    policy_dof = np.asarray(motion_data["dof"], dtype=np.float64)
                    extra_dof = np.asarray(motion_data.get("extra_dof"), dtype=np.float64)
                    extra_dof_names = [
                        str(name) for name in motion_data.get("extra_dof_names", [])
                    ]
                    policy_dof_names = [str(name) for name in self.dof_names]
                    if policy_dof.ndim != 2 or policy_dof.shape[1] != len(policy_dof_names):
                        raise ValueError(
                            "policy DOF/name mismatch for local approach IK: "
                            f"dof={policy_dof.shape}, names={len(policy_dof_names)}"
                        )
                    if extra_dof.ndim != 2 or extra_dof.shape[1] != len(extra_dof_names):
                        raise ValueError(
                            "extra DOF/name mismatch for local approach IK: "
                            f"extra_dof={extra_dof.shape}, names={len(extra_dof_names)}"
                        )
                    motion_end_by_name = {
                        name: float(value)
                        for name, value in zip(policy_dof_names, policy_dof[-1])
                    }
                    motion_end_by_name.update(
                        {
                            name: float(value)
                            for name, value in zip(extra_dof_names, extra_dof[-1])
                        }
                    )
                    missing_dof_names = [
                        name for name in VLA_PICKER_DOF_NAMES if name not in motion_end_by_name
                    ]
                    if missing_dof_names:
                        raise ValueError(
                            "motion is missing joints required by local approach IK: "
                            f"{missing_dof_names}"
                        )
                    base_full_dof = np.asarray(
                        [motion_end_by_name[name] for name in VLA_PICKER_DOF_NAMES],
                        dtype=np.float64,
                    )
                    def solve_local_fixed_root_ik(
                        seed_dof: np.ndarray,
                        target_site_position: list[float] | np.ndarray,
                    ) -> dict:
                        return refine_g1_grasp_ik_at_fixed_root(
                            root_position=grasp_ik["root_position"],
                            root_yaw_rad=float(grasp_ik["root_yaw_rad"]),
                            base_dof=seed_dof,
                            target_site_position=target_site_position,
                            target_quaternion_wxyz=grasp_ik[
                                "target_gripper_center_quaternion_wxyz"
                            ],
                            target_site_name="right_gripper_center",
                            gripper_side=str(grasp_ik.get("gripper_side", "right")),
                            max_waist_roll_rad=float(
                                grasp_ik.get("max_waist_roll_rad", 0.005)
                            ),
                            max_waist_pitch_rad=float(
                                grasp_ik.get("max_waist_pitch_rad", 0.45)
                            ),
                            # Generate the reference against the exact
                            # scene/runtime kinematics. Execution remains pure
                            # low-level policy tracking.
                            ik_mjcf_path=str(getattr(self, "_loaded_xml_path", "")),
                        )

                    max_position_error_m = float(
                        state.get("ik_grasp_max_position_error_m", 0.020)
                    )
                    max_rotation_error_deg = float(
                        state.get("ik_grasp_max_rotation_error_deg", 5.0)
                    )
                    min_joint_margin_rad = float(
                        state.get("ik_grasp_min_joint_margin_rad", 0.0)
                    )

                    def validate_local_fixed_root_ik(
                        result: dict, *, label: str
                    ) -> None:
                        position_error_m = float(
                            result.get("position_error_m", float("inf"))
                        )
                        rotation_error_deg = float(
                            result.get("rotation_error_deg", float("inf"))
                        )
                        joint_margin_rad = float(
                            result.get(
                                "min_controlled_joint_margin_rad", float("-inf")
                            )
                        )
                        if (
                            position_error_m > max_position_error_m
                            or rotation_error_deg > max_rotation_error_deg
                            or joint_margin_rad + 1e-7 < min_joint_margin_rad
                        ):
                            raise RuntimeError(
                                f"local {label} IK failed the authored-reference gate: "
                                f"position={position_error_m:.4f}m/"
                                f"{max_position_error_m:.4f}m, "
                                f"rotation={rotation_error_deg:.2f}deg/"
                                f"{max_rotation_error_deg:.2f}deg, "
                                f"joint_margin={joint_margin_rad:.4f}rad/"
                                f"{min_joint_margin_rad:.4f}rad"
                            )

                    waypoint_append_summary = None
                    rim_entry_summary = None
                    if request_key == "place" and config_bool(
                        state.get("place_palm_down_waypoint_enabled", False)
                    ):
                        target_position = np.asarray(
                            grasp_ik["target_gripper_center_position"],
                            dtype=np.float64,
                        )
                        root_position = np.asarray(
                            grasp_ik["root_position"], dtype=np.float64
                        )
                        forward_xy = target_position[:2] - root_position[:2]
                        forward_norm = float(np.linalg.norm(forward_xy))
                        if forward_norm < 1e-6:
                            raise RuntimeError(
                                "palm-down place waypoint has undefined root-to-target direction"
                            )
                        forward_xy /= forward_norm
                        waypoint_position = target_position.copy()
                        waypoint_position[:2] -= float(
                            state.get("place_palm_down_waypoint_backoff_m", 0.12)
                        ) * forward_xy
                        waypoint_position[2] += float(
                            state.get("place_palm_down_waypoint_lift_m", 0.14)
                        )
                        rim_z = float(
                            state.get("place_palm_down_rim_z_m", float("-inf"))
                        )
                        rim_entry_clearance_m = float(
                            state.get(
                                "place_palm_down_rim_entry_clearance_m", 0.0
                            )
                        )
                        carried_object_below_center_m = float(
                            state.get(
                                "place_palm_down_carried_object_below_center_m",
                                0.0,
                            )
                        )
                        rim_validation_target = state.get("place_grasp_target")
                        containment = (
                            rim_validation_target.get("containment")
                            if isinstance(rim_validation_target, dict)
                            else None
                        )
                        if np.isfinite(rim_z) and isinstance(containment, dict):
                            bounds_min = np.asarray(
                                containment.get("min"), dtype=np.float64
                            )
                            bounds_max = np.asarray(
                                containment.get("max"), dtype=np.float64
                            )
                            if bounds_min.shape != (3,) or bounds_max.shape != (3,):
                                raise RuntimeError(
                                    "palm-down rim validation requires 3D containment bounds"
                                )
                            segment_xy = target_position[:2] - waypoint_position[:2]
                            entry_fraction = 0.0
                            exit_fraction = 1.0
                            for axis in range(2):
                                if abs(float(segment_xy[axis])) < 1e-9:
                                    if not (
                                        bounds_min[axis]
                                        <= waypoint_position[axis]
                                        <= bounds_max[axis]
                                    ):
                                        raise RuntimeError(
                                            "palm-down insertion segment never enters box opening"
                                        )
                                    continue
                                axis_fractions = sorted(
                                    (
                                        float(
                                            (bounds_min[axis] - waypoint_position[axis])
                                            / segment_xy[axis]
                                        ),
                                        float(
                                            (bounds_max[axis] - waypoint_position[axis])
                                            / segment_xy[axis]
                                        ),
                                    )
                                )
                                entry_fraction = max(
                                    entry_fraction, axis_fractions[0]
                                )
                                exit_fraction = min(
                                    exit_fraction, axis_fractions[1]
                                )
                            if (
                                entry_fraction > exit_fraction
                                or entry_fraction < -1e-8
                                or entry_fraction > 1.0 + 1e-8
                            ):
                                raise RuntimeError(
                                    "palm-down insertion segment does not cross the box opening"
                                )
                            entry_fraction = float(
                                np.clip(entry_fraction, 0.0, 1.0)
                            )
                            entry_z = float(
                                waypoint_position[2]
                                + entry_fraction
                                * (target_position[2] - waypoint_position[2])
                            )
                            required_entry_z = float(
                                rim_z
                                + rim_entry_clearance_m
                                + carried_object_below_center_m
                            )
                            if entry_z + 1e-7 < required_entry_z:
                                raise RuntimeError(
                                    "palm-down insertion crosses the box wall below the "
                                    "required rim clearance: "
                                    f"entry_z={entry_z:.4f}, required={required_entry_z:.4f}, "
                                    f"rim_z={rim_z:.4f}"
                                )
                            rim_entry_summary = {
                                "rim_z_m": rim_z,
                                "required_entry_clearance_m": rim_entry_clearance_m,
                                "carried_object_below_center_m": (
                                    carried_object_below_center_m
                                ),
                                "required_gripper_center_z_m": required_entry_z,
                                "entry_fraction": entry_fraction,
                                "entry_z_m": entry_z,
                                "actual_entry_clearance_m": float(entry_z - rim_z),
                                "waypoint_position": waypoint_position.tolist(),
                                "terminal_position": target_position.tolist(),
                            }
                        waypoint_ik = solve_local_fixed_root_ik(
                            base_full_dof, waypoint_position
                        )
                        validate_local_fixed_root_ik(
                            waypoint_ik, label="palm-down waypoint"
                        )
                        waypoint_ik["root_quaternion_xyzw"] = grasp_ik[
                            "root_quaternion_xyzw"
                        ]
                        waypoint_append_summary = append_grasp_ik_motion_segment(
                            motion_file,
                            waypoint_ik,
                            mjcf_path=(
                                "humanoidverse/data/robots/g1/"
                                "g1_23dof_lock_wrist_fitmotionONLY.xml"
                            ),
                            interp_frames=int(
                                state.get(
                                    "place_palm_down_waypoint_interpolation_frames",
                                    180,
                                )
                            ),
                            hold_frames=int(
                                state.get("place_palm_down_waypoint_hold_frames", 30)
                            ),
                            refine_at_fixed_root=False,
                        )
                        base_full_dof = np.asarray(
                            waypoint_ik["dof"], dtype=np.float64
                        )
                        logger.info(
                            "Appended slow palm-down waypoint before box insertion: "
                            "target_position={}, summary={}",
                            waypoint_position.tolist(),
                            waypoint_append_summary,
                        )

                    refined_grasp_ik = solve_local_fixed_root_ik(
                        base_full_dof,
                        grasp_ik["target_gripper_center_position"],
                    )
                    validate_local_fixed_root_ik(
                        refined_grasp_ik, label="terminal grasp"
                    )
                    refined_grasp_ik["root_quaternion_xyzw"] = grasp_ik[
                        "root_quaternion_xyzw"
                    ]
                    append_summary = append_grasp_ik_motion_segment(
                        motion_file,
                        refined_grasp_ik,
                        mjcf_path=(
                            "humanoidverse/data/robots/g1/"
                            "g1_23dof_lock_wrist_fitmotionONLY.xml"
                        ),
                        interp_frames=int(
                            state.get(
                                "place_ik_grasp_interpolation_frames",
                                state.get("ik_grasp_interpolation_frames", 90),
                            )
                            if request_key == "place"
                            else state.get("ik_grasp_interpolation_frames", 90)
                        ),
                        hold_frames=int(state.get("ik_grasp_hold_frames", 30)),
                        refine_at_fixed_root=False,
                    )
                    result_key = f"local_{request_key}_grasp_ik_append"
                    if isinstance(motion_result, dict):
                        motion_result[result_key] = append_summary
                    state[f"{result_key}_summary"] = append_summary
                    if waypoint_append_summary is not None:
                        state["local_place_palm_down_waypoint_append_summary"] = (
                            waypoint_append_summary
                        )
                    if rim_entry_summary is not None:
                        if isinstance(motion_result, dict):
                            motion_result["place_palm_down_rim_entry"] = (
                                rim_entry_summary
                            )
                        state["local_place_palm_down_rim_entry_summary"] = (
                            rim_entry_summary
                        )
                    state[f"local_{request_key}_gripper_center_refine_summary"] = (
                        refined_grasp_ik
                    )
                    logger.info(
                        "Appended local direct-G1 gripper-center IK to {} reference: {}",
                        request_key,
                        append_summary,
                    )
                except Exception as exc:
                    logger.exception(
                        "Local {} grasp IK append failed: {}", request_key, exc
                    )
                    state[f"{request_key}_error"] = str(exc)
                    state[f"{request_key}_request_finished_wall_time"] = time.time()
                    return
            if request_key == "place" and config_bool(
                state.get("roundtrip_sequential_place_enabled", False)
            ):
                try:
                    route_root_end_frame_value = state.get(
                        "roundtrip_place_route_root_end_frame"
                    )
                    if route_root_end_frame_value is None:
                        route_summary = json.loads(
                            self._resolve_runtime_path(
                                state["roundtrip_place_route_summary_path"]
                            ).read_text(encoding="utf-8")
                        )
                        route_root_end_frame_value = route_summary.get(
                            "manual_route_constraints", route_summary
                        ).get("manual_route_root_end_frame")
                    if route_root_end_frame_value is None:
                        raise ValueError(
                            "sequential placement route has no root-end frame"
                        )
                    # The route constraints retain a source-template frame
                    # number.  SONIC retimes that route from geometric length
                    # and commanded velocity, so the source frame can land in
                    # the middle of the generated walk.  The generator's
                    # navigation boundary is the authoritative terminal for a
                    # SONIC motion (the same mapping used by Task 10).
                    route_root_end_frame = (
                        sonic_navigation_frames - 1
                        if sonic_navigation_frames > 0
                        else int(route_root_end_frame_value)
                    )
                    if sonic_navigation_frames > 0:
                        logger.info(
                            "Mapped the round-trip sequential route terminal "
                            "to the SONIC navigation boundary: frame={} "
                            "(navigation_frames={}, source_frame={}).",
                            route_root_end_frame,
                            sonic_navigation_frames,
                            int(route_root_end_frame_value),
                        )
                    if str(state.get("roundtrip_leg")) == "return":
                        retimed_route_frames = int(
                            os.environ.get(
                                "ROUNDTRIP_RETURN_CARRY_EXECUTION_FRAMES", "0"
                            )
                        )
                        if retimed_route_frames > route_root_end_frame + 1:
                            retime_summary = retime_motion_prefix(
                                motion_file,
                                source_end_frame=route_root_end_frame,
                                target_frames=retimed_route_frames,
                                mjcf_path=(
                                    "humanoidverse/data/robots/g1/"
                                    "g1_23dof_lock_wrist_fitmotionONLY.xml"
                                ),
                            )
                            route_root_end_frame = int(
                                retime_summary["retimed_prefix_end_frame"]
                            )
                            if isinstance(motion_result, dict):
                                motion_result["return_carry_retime"] = retime_summary
                    truncation_summary = truncate_motion_at_frame(
                        motion_file,
                        end_frame=route_root_end_frame,
                        hold_frames=int(
                            os.environ.get(
                                "ROUNDTRIP_NAVIGATION_TERMINAL_HOLD_FRAMES", "90"
                            )
                        ),
                    )
                    if str(state.get("roundtrip_leg")) == "return":
                        start_hold_frames = int(
                            os.environ.get(
                                "ROUNDTRIP_RETURN_CARRY_START_HOLD_FRAMES", "0"
                            )
                        )
                        start_hold_summary = prepend_static_motion_hold(
                            motion_file, hold_frames=start_hold_frames
                        )
                        route_root_end_frame += start_hold_frames
                        truncation_summary["return_carry_start_hold"] = (
                            start_hold_summary
                        )
                    state["roundtrip_place_route_root_end_frame"] = (
                        route_root_end_frame
                    )
                    if isinstance(motion_result, dict):
                        motion_result["sequential_navigation_only"] = (
                            truncation_summary
                        )
                    logger.info(
                        "Prepared navigation-only round-trip place motion at frame {}: "
                        "all generated manipulation frames were discarded; local "
                        "tabletop placement will be selected after closed-loop arrival.",
                        route_root_end_frame,
                    )
                except Exception as exc:
                    logger.exception(
                        "sequential navigation-only motion preparation failed: {}", exc
                    )
                    state[f"{request_key}_error"] = str(exc)
                    state[f"{request_key}_request_finished_wall_time"] = time.time()
                    return
            if request_key == "place" and state.get("roundtrip_place_ik_result_path"):
                try:
                    from scripts.append_grasp_ik_motion_segment import append_grasp_ik_motion_segment
                    from scripts.solve_grasp_root_ik_g1 import (
                        VLA_PICKER_DOF_NAMES,
                        refine_grasp_ik_at_fixed_root as refine_g1_grasp_ik_at_fixed_root,
                    )

                    ik_result_path = Path(state["roundtrip_place_ik_result_path"])
                    ik_result = json.loads(ik_result_path.read_text(encoding="utf-8"))
                    motion_bundle = joblib.load(motion_file)
                    if not isinstance(motion_bundle, dict) or not motion_bundle:
                        raise ValueError(
                            f"invalid generated place motion bundle: {motion_file}"
                        )
                    motion_data = motion_bundle.get("constrained_motion")
                    if motion_data is None:
                        motion_data = next(iter(motion_bundle.values()))
                    route_root_end_frame_value = state.get(
                        "roundtrip_place_route_root_end_frame"
                    )
                    if route_root_end_frame_value is None:
                        summary_path_value = state.get(
                            "roundtrip_place_route_summary_path"
                        )
                        if not summary_path_value:
                            raise ValueError(
                                "round-trip place route is missing its Auto Route "
                                "root-end frame summary"
                            )
                        route_summary = json.loads(
                            self._resolve_runtime_path(summary_path_value).read_text(
                                encoding="utf-8"
                            )
                        )
                        manual_summary = route_summary.get(
                            "manual_route_constraints", route_summary
                        )
                        route_root_end_frame_value = manual_summary.get(
                            "manual_route_root_end_frame"
                        )
                    if route_root_end_frame_value is None:
                        raise ValueError(
                            "round-trip place route summary has no "
                            "manual_route_root_end_frame"
                        )
                    route_root_end_frame = int(route_root_end_frame_value)
                    generated_frame_count = int(
                        np.asarray(motion_data["root_trans_offset"]).shape[0]
                    )
                    if not 0 <= route_root_end_frame < generated_frame_count:
                        raise ValueError(
                            "round-trip Auto Route root-end frame is outside the "
                            "generated place motion: "
                            f"frame={route_root_end_frame}, "
                            f"frames={generated_frame_count}"
                        )
                    if str(state.get("roundtrip_leg")) == "return":
                        retimed_route_frames = int(
                            os.environ.get(
                                "ROUNDTRIP_RETURN_CARRY_EXECUTION_FRAMES", "0"
                            )
                        )
                        if retimed_route_frames > route_root_end_frame + 1:
                            retime_summary = retime_motion_prefix(
                                motion_file,
                                source_end_frame=route_root_end_frame,
                                target_frames=retimed_route_frames,
                                mjcf_path=(
                                    "humanoidverse/data/robots/g1/"
                                    "g1_23dof_lock_wrist_fitmotionONLY.xml"
                                ),
                            )
                            route_root_end_frame = int(
                                retime_summary["retimed_prefix_end_frame"]
                            )
                            state["roundtrip_place_route_root_end_frame"] = (
                                route_root_end_frame
                            )
                            motion_bundle = joblib.load(motion_file)
                            motion_data = motion_bundle.get("constrained_motion")
                            if motion_data is None:
                                motion_data = next(iter(motion_bundle.values()))
                            generated_frame_count = int(
                                np.asarray(motion_data["root_trans_offset"]).shape[0]
                            )
                            if isinstance(motion_result, dict):
                                motion_result["return_carry_retime"] = retime_summary
                            logger.info(
                                "Time-scaled the generated return Auto Route prefix "
                                "from {} to {} frames without changing its path or "
                                "terminal pose: {}",
                                retime_summary["source_prefix_frames"],
                                retime_summary["target_prefix_frames"],
                                retime_summary,
                            )
                        if config_bool(
                            os.environ.get(
                                "ROUNDTRIP_RETURN_LOCK_CARRY_POSE", "true"
                            )
                        ):
                            carry_lock_summary = lock_motion_prefix_carry_pose(
                                motion_file,
                                end_frame=route_root_end_frame,
                                policy_dof_start_index=12,
                                carry_pose_motion_file=self._resolve_runtime_path(
                                    state["post_grasp_reverse_motion_file"]
                                ),
                                carry_pose_frame=-1,
                                mjcf_path=(
                                    "humanoidverse/data/robots/g1/"
                                    "g1_23dof_lock_wrist_fitmotionONLY.xml"
                                ),
                            )
                            motion_bundle = joblib.load(motion_file)
                            motion_data = motion_bundle.get("constrained_motion")
                            if motion_data is None:
                                motion_data = next(iter(motion_bundle.values()))
                            if isinstance(motion_result, dict):
                                motion_result["return_carry_pose_lock"] = (
                                    carry_lock_summary
                                )
                            logger.info(
                                "Locked the generated return Auto Route upper-body "
                                "and wrist prefix to the executed inverse-IK recovery "
                                "pose while preserving root/leg locomotion: {}",
                                carry_lock_summary,
                            )
                    route_root_position = np.asarray(
                        motion_data["root_trans_offset"][route_root_end_frame],
                        dtype=np.float64,
                    )
                    route_root_quaternion_xyzw = np.asarray(
                        motion_data["root_rot"][route_root_end_frame],
                        dtype=np.float64,
                    )
                    route_root_quaternion_xyzw /= np.linalg.norm(
                        route_root_quaternion_xyzw
                    )
                    route_root_yaw = float(
                        sRot.from_quat(route_root_quaternion_xyzw)
                        .as_euler("xyz", degrees=False)[2]
                    )
                    policy_dof = np.asarray(motion_data["dof"], dtype=np.float64)
                    extra_dof = np.asarray(
                        motion_data.get("extra_dof"), dtype=np.float64
                    )
                    extra_dof_names = [
                        str(name) for name in motion_data.get("extra_dof_names", [])
                    ]
                    policy_dof_names = [str(name) for name in self.dof_names]
                    if (
                        policy_dof.ndim != 2
                        or policy_dof.shape[1] != len(policy_dof_names)
                    ):
                        raise ValueError(
                            "policy DOF/name mismatch for route-terminal place IK: "
                            f"dof={policy_dof.shape}, names={len(policy_dof_names)}"
                        )
                    if (
                        extra_dof.ndim != 2
                        or extra_dof.shape[1] != len(extra_dof_names)
                    ):
                        raise ValueError(
                            "extra DOF/name mismatch for route-terminal place IK: "
                            f"extra_dof={extra_dof.shape}, names={len(extra_dof_names)}"
                        )
                    route_terminal_dof_by_name = {
                        name: float(value)
                        for name, value in zip(
                            policy_dof_names, policy_dof[route_root_end_frame]
                        )
                    }
                    route_terminal_dof_by_name.update(
                        {
                            name: float(value)
                            for name, value in zip(
                                extra_dof_names, extra_dof[route_root_end_frame]
                            )
                        }
                    )
                    missing_route_terminal_dof_names = [
                        name
                        for name in VLA_PICKER_DOF_NAMES
                        if name not in route_terminal_dof_by_name
                    ]
                    if missing_route_terminal_dof_names:
                        raise ValueError(
                            "generated place route is missing joints required by "
                            "route-terminal place IK: "
                            f"{missing_route_terminal_dof_names}"
                        )
                    route_terminal_full_dof = np.asarray(
                        [
                            route_terminal_dof_by_name[name]
                            for name in VLA_PICKER_DOF_NAMES
                        ],
                        dtype=np.float64,
                    )
                    inherited_place_ik = refine_g1_grasp_ik_at_fixed_root(
                        root_position=route_root_position,
                        root_yaw_rad=route_root_yaw,
                        root_quaternion_xyzw=route_root_quaternion_xyzw,
                        # Stay on the generated Auto Route terminal joint
                        # branch.  Seeding this solve from the earlier global
                        # place IK can produce a small Cartesian residual while
                        # asking the motion-tracking policy to jump to a remote
                        # arm branch.  A modestly stronger rotation residual is
                        # enough to clear the 5-degree gate locally without
                        # changing Auto Route or the physical place target.
                        base_dof=route_terminal_full_dof,
                        target_site_position=ik_result[
                            "target_gripper_center_position"
                        ],
                        target_quaternion_wxyz=ik_result[
                            "target_gripper_center_quaternion_wxyz"
                        ],
                        target_site_name=str(
                            ik_result.get("site_name", "right_gripper_center")
                        ),
                        gripper_side=str(ik_result.get("gripper_side", "right")),
                        max_waist_roll_rad=float(
                            ik_result.get("max_waist_roll_rad", 0.005)
                        ),
                        max_waist_pitch_rad=float(
                            ik_result.get("max_waist_pitch_rad", 0.45)
                        ),
                        ik_mjcf_path=str(getattr(self, "_loaded_xml_path", "")),
                        lock_waist_to_base=(
                            not config_bool(
                                ik_result.get(
                                    "roundtrip_return_upright_allow_waist_ik",
                                    False,
                                )
                            )
                        ),
                        rotation_weight=float(
                            state.get(
                                "roundtrip_place_route_terminal_rotation_weight",
                                1.20,
                            )
                        ),
                    )
                    inherited_position_error_m = float(
                        inherited_place_ik.get("position_error_m", float("inf"))
                    )
                    inherited_rotation_error_deg = float(
                        inherited_place_ik.get("rotation_error_deg", float("inf"))
                    )
                    max_position_error_m = float(
                        state.get("ik_grasp_max_position_error_m", 0.020)
                    )
                    max_rotation_error_deg = float(
                        state.get("ik_grasp_max_rotation_error_deg", 5.0)
                    )
                    if (
                        not np.isfinite(inherited_position_error_m)
                        or not np.isfinite(inherited_rotation_error_deg)
                        or inherited_position_error_m > max_position_error_m
                        or inherited_rotation_error_deg > max_rotation_error_deg
                    ):
                        raise ValueError(
                            "route-terminal round-trip place IK is outside the "
                            "physical execution tolerance: "
                            f"position={inherited_position_error_m:.4f}m > "
                            f"{max_position_error_m:.4f}m or "
                            f"rotation={inherited_rotation_error_deg:.2f}deg > "
                            f"{max_rotation_error_deg:.2f}deg"
                        )
                    previous_root_position = ik_result.get("root_position")
                    previous_root_yaw = ik_result.get("root_yaw_rad")
                    inherited_place_ik.update(
                        {
                            "target_gripper_center_position": ik_result[
                                "target_gripper_center_position"
                            ],
                            "target_gripper_center_quaternion_wxyz": ik_result[
                                "target_gripper_center_quaternion_wxyz"
                            ],
                            "roundtrip_generated_route_terminal_pose_inheritance": {
                                "applied": True,
                                "previous_root_position": previous_root_position,
                                "previous_root_yaw_rad": previous_root_yaw,
                                "source": "manual_route_root_end_frame",
                                "route_root_end_frame": route_root_end_frame,
                                "generated_final_frame": generated_frame_count - 1,
                                "discarded_terminal_reach_frames": (
                                    generated_frame_count - route_root_end_frame - 1
                                ),
                                "route_terminal_root_position": route_root_position.tolist(),
                                "route_terminal_root_quaternion_xyzw": route_root_quaternion_xyzw.tolist(),
                                "route_terminal_root_yaw_rad": route_root_yaw,
                                "waist_locked_to_route_terminal_pose": True,
                            },
                        }
                    )
                    ik_result = inherited_place_ik
                    ik_result_path.write_text(
                        json.dumps(ik_result, indent=2) + "\n", encoding="utf-8"
                    )
                    state["roundtrip_place_terminal_root_position"] = (
                        route_root_position.tolist()
                    )
                    state["roundtrip_place_table_facing_yaw_rad"] = route_root_yaw
                    append_summary = append_grasp_ik_motion_segment(
                        motion_file,
                        ik_result,
                        mjcf_path="humanoidverse/data/robots/g1/g1_23dof_lock_wrist_fitmotionONLY.xml",
                        interp_frames=int(state.get("ik_grasp_interpolation_frames", 90)),
                        hold_frames=int(
                            state.get(
                                "roundtrip_place_ik_hold_frames",
                                state.get("ik_grasp_hold_frames", 30),
                            )
                        ),
                        refine_at_fixed_root=False,
                        truncate_to_frame=route_root_end_frame,
                    )
                    if str(state.get("roundtrip_leg")) == "return":
                        return_start_hold_frames = int(
                            os.environ.get(
                                "ROUNDTRIP_RETURN_CARRY_START_HOLD_FRAMES", "0"
                            )
                        )
                        start_hold_summary = prepend_static_motion_hold(
                            motion_file,
                            hold_frames=return_start_hold_frames,
                        )
                        if return_start_hold_frames > 0:
                            state["roundtrip_place_route_root_end_frame"] = int(
                                route_root_end_frame + return_start_hold_frames
                            )
                        append_summary["return_carry_start_hold"] = start_hold_summary
                        logger.info(
                            "Prepended {} static closed-grasp frames before the red-bottle "
                            "return Auto Route; authored route frames remain unchanged.",
                            return_start_hold_frames,
                        )
                    if isinstance(motion_result, dict):
                        motion_result["post_walk_ik_append"] = append_summary
                    logger.info(
                        "Appended round-trip place IK at Auto Route root-end frame {} "
                        "after discarding the generated terminal reach "
                        "(root_yaw_deg={:.2f}, position_error_m={:.4f}, "
                        "rotation_error_deg={:.2f}): {}",
                        route_root_end_frame,
                        np.degrees(route_root_yaw),
                        float(ik_result["position_error_m"]),
                        float(ik_result["rotation_error_deg"]),
                        append_summary,
                    )
                except Exception as exc:
                    logger.exception("round-trip place IK append failed: {}", exc)
                    state[f"{request_key}_error"] = str(exc)
                    state[f"{request_key}_request_finished_wall_time"] = time.time()
                    return
            if request_key == "place" and config_bool(
                state.get("task10_pedal_drop_ik_enabled", False)
            ) and config_bool(
                state.get("task10_pedal_drop_ik_append_enabled", True)
            ):
                try:
                    from scripts.append_task10_pedal_drop_ik_segment import (
                        append_task10_pedal_drop_ik_segment,
                    )

                    runtime_mjcf = Path(str(getattr(self, "_loaded_xml_path", ""))).resolve()
                    if not runtime_mjcf.is_file():
                        raise FileNotFoundError(
                            f"loaded runtime MJCF is unavailable for Task 10 IK: {runtime_mjcf}"
                        )
                    task10_ik_summary = append_task10_pedal_drop_ik_segment(
                        motion_file,
                        runtime_mjcf=runtime_mjcf,
                        hand_target_world=tuple(state["task10_drop_hand_target_world"]),
                        pedal_target_world=tuple(state["task10_pedal_foot_target_world"]),
                        interp_frames=int(
                            state.get("task10_pedal_drop_ik_interpolation_frames", 15)
                        ),
                        high_lift_hold_frames=int(
                            state.get("task10_pedal_high_lift_hold_frames", 0)
                        ),
                        descent_frames=int(
                            state.get("task10_pedal_descent_frames", 0)
                        ),
                        pre_lift_load_transfer_frames=int(
                            state.get(
                                "task10_pedal_pre_lift_load_transfer_frames",
                                30,
                            )
                        ),
                        pre_lift_load_fraction=float(
                            state.get(
                                "task10_pedal_pre_lift_load_fraction", 0.075
                            )
                        ),
                        pre_press_tracking_hold_frames=int(
                            state.get(
                                "task10_pedal_pre_press_tracking_hold_frames", 0
                            )
                        ),
                        pedal_press_frames=int(
                            state.get("task10_pedal_press_frames", 9)
                        ),
                        press_load_fraction=float(
                            state.get("task10_pedal_press_load_fraction", 1.0)
                        ),
                        post_press_stabilization_frames=int(
                            state.get(
                                "task10_post_press_stabilization_frames", 30
                            )
                        ),
                        load_transfer_frames=int(
                            state.get("task10_pedal_load_transfer_frames", 30)
                        ),
                        stabilization_frames=int(
                            state.get("task10_pedal_stabilization_frames", 30)
                        ),
                        hand_reach_frames=int(
                            state.get("task10_drop_hand_reach_frames", 60)
                        ),
                        hold_frames=int(state.get("task10_pedal_drop_ik_hold_frames", 45)),
                        max_nfev=int(state.get("task10_pedal_drop_ik_max_nfev", 240)),
                        lift_clearance_m=float(
                            state.get("task10_pedal_lift_clearance_m", 0.1475)
                        ),
                        max_root_translation_m=float(
                            state.get(
                                "task10_pedal_ik_max_root_translation_m", 0.10
                            )
                        ),
                        com_shift_toward_foot_m=float(
                            state.get(
                                "task10_pedal_com_shift_toward_foot_m", 0.10
                            )
                        ),
                        max_root_yaw_rad=float(
                            state.get("task10_pedal_ik_max_root_yaw_rad", 0.02)
                        ),
                        left_prestep_target_world=tuple(
                            state["task10_left_prestep_target_world"]
                        ),
                        left_prestep_frames=int(
                            state.get("task10_left_prestep_interpolation_frames", 36)
                        ),
                        left_prestep_load_transfer_frames=int(
                            state.get("task10_left_prestep_load_transfer_frames", 24)
                        ),
                        left_prestep_stabilization_frames=int(
                            state.get("task10_left_prestep_stabilization_frames", 24)
                        ),
                        left_prestep_lift_clearance_m=float(
                            state.get("task10_left_prestep_lift_clearance_m", 0.12)
                        ),
                        left_prestep_root_shift_m=float(
                            state.get("task10_left_prestep_root_shift_m", 0.06)
                        ),
                        continuity_source_motion=(
                            state.get("post_grasp_reverse_motion_file")
                            if config_bool(
                                state.get("task10_place_start_continuity_enabled", True)
                            )
                            else None
                        ),
                        continuity_frames=int(
                            state.get("task10_place_start_continuity_frames", 45)
                        ),
                        continuity_start_dof=state.get(
                            "task10_place_start_continuity_live_dof"
                        ),
                        continuity_start_extra_dof=state.get(
                            "task10_place_start_continuity_live_extra_dof"
                        ),
                        start_hold_frames=int(
                            state.get("task10_place_start_hold_frames", 0)
                        ),
                    )
                    if isinstance(motion_result, dict):
                        motion_result["task10_pedal_drop_ik"] = task10_ik_summary
                    state["task10_pedal_drop_ik_summary"] = task10_ik_summary
                    logger.info(
                        "Appended Task 10 pedal press, stabilization, and delayed drop-hand IK to motion 2: {}",
                        task10_ik_summary,
                    )
                except Exception as exc:
                    logger.exception("Task 10 motion-2 pedal/drop IK failed: {}", exc)
                    state[f"{request_key}_error"] = str(exc)
                    state[f"{request_key}_request_finished_wall_time"] = time.time()
                    return
            if (
                request_key == "place"
                and config_bool(state.get("task10_drawer_ik_enabled", False))
                and config_bool(
                    state.get(
                        "task10_drawer_sequential_manipulation_enabled", True
                    )
                )
            ):
                try:
                    if config_bool(
                        state.get("task10_place_start_continuity_enabled", True)
                    ):
                        from scripts.append_task10_pedal_drop_ik_segment import (
                            _apply_task10_start_continuity,
                        )

                        continuity_source = state.get(
                            "post_grasp_reverse_motion_file"
                        )
                        if not continuity_source:
                            raise ValueError(
                                "Task 10 sequential route start continuity has "
                                "no post-grasp recovery motion"
                            )
                        route_bundle = joblib.load(motion_file)
                        route_motion_key = (
                            "constrained_motion"
                            if "constrained_motion" in route_bundle
                            else next(iter(route_bundle))
                        )
                        route_continuity_summary = _apply_task10_start_continuity(
                            motion=route_bundle[route_motion_key],
                            motion_key=route_motion_key,
                            continuity_source_motion=continuity_source,
                            continuity_frames=int(
                                state.get("task10_place_start_continuity_frames", 90)
                            ),
                            motion_mjcf=(
                                "humanoidverse/data/robots/g1/"
                                "g1_23dof_lock_wrist_fitmotionONLY.xml"
                            ),
                            continuity_start_dof=state.get(
                                "task10_place_start_continuity_live_dof"
                            ),
                            continuity_start_extra_dof=state.get(
                                "task10_place_start_continuity_live_extra_dof"
                            ),
                        )
                        joblib.dump(route_bundle, motion_file, compress=3)
                        state["task10_place_route_start_continuity_summary"] = (
                            route_continuity_summary
                        )
                        if isinstance(motion_result, dict):
                            motion_result["task10_route_start_continuity"] = (
                                route_continuity_summary
                            )
                        logger.info(
                            "Smoothed Task 10 sequential Auto Route start from "
                            "the live closed-loop post-grasp posture: {}",
                            route_continuity_summary,
                        )
                    # The drawer metadata stores the route-end frame from the
                    # retained manipulation template.  A SONIC replacement has
                    # a different 50 Hz navigation length, so that legacy frame
                    # number can point into the middle of the generated walk.
                    # Use the planner's declared navigation boundary while
                    # retaining the metadata value for non-SONIC generators.
                    route_root_end_frame = (
                        sonic_navigation_frames - 1
                        if sonic_navigation_frames > 0
                        else int(state["task10_drawer_place_route_root_end_frame"])
                    )
                    if sonic_navigation_frames > 0:
                        state["task10_drawer_place_route_root_end_frame"] = (
                            route_root_end_frame
                        )
                        logger.info(
                            "Mapped the Task 10 drawer route terminal to the "
                            "SONIC navigation boundary: frame={} "
                            "(navigation_frames={}).",
                            route_root_end_frame,
                            sonic_navigation_frames,
                        )
                    if not self._prepare_task10_drawer_nominal_manipulation(
                        state,
                        motion_file,
                        route_root_end_frame,
                    ):
                        raise RuntimeError(
                            "reusable nominal-endpoint drawer manipulation "
                            "could not be prepared"
                        )
                    truncation_summary = truncate_motion_at_frame(
                        motion_file,
                        end_frame=route_root_end_frame,
                        hold_frames=int(
                            state.get(
                                "task10_drawer_navigation_terminal_hold_frames", 90
                            )
                        ),
                        terminal_blend_frames=int(
                            state.get(
                                "task10_drawer_navigation_terminal_blend_frames",
                                60,
                            )
                        ),
                        mjcf_path=(
                            "humanoidverse/data/robots/g1/"
                            "g1_23dof_lock_wrist_fitmotionONLY.xml"
                        ),
                    )
                    state["task10_drawer_navigation_motion_prepared"] = True
                    if isinstance(motion_result, dict):
                        motion_result["task10_drawer_navigation_only"] = (
                            truncation_summary
                        )
                    logger.info(
                        "Prepared Task 10 drawer navigation-only motion at frame {}. "
                        "The cached nominal-endpoint drawer manipulation will start "
                        "after closed-loop Auto Route completes.",
                        route_root_end_frame,
                    )
                except Exception as exc:
                    logger.exception(
                        "Task 10 drawer navigation-only motion preparation failed: {}",
                        exc,
                    )
                    state[f"{request_key}_error"] = str(exc)
                    state[f"{request_key}_request_finished_wall_time"] = time.time()
                    return
            if (
                request_key == "place"
                and config_bool(state.get("task10_drawer_ik_enabled", False))
                and not config_bool(
                    state.get(
                        "task10_drawer_sequential_manipulation_enabled", True
                    )
                )
            ):
                try:
                    from scripts.append_task10_drawer_ik_segment import (
                        append_task10_drawer_ik_segment,
                    )

                    runtime_mjcf = Path(
                        str(getattr(self, "_loaded_xml_path", ""))
                    ).resolve()
                    if not runtime_mjcf.is_file():
                        raise FileNotFoundError(
                            "loaded runtime MJCF is unavailable for Task 10 "
                            f"drawer IK: {runtime_mjcf}"
                        )
                    drawer_summary = append_task10_drawer_ik_segment(
                        motion_file,
                        runtime_mjcf=runtime_mjcf,
                        finger_flick_enabled=config_bool(
                            state.get("task10_drawer_finger_flick_enabled", False)
                        ),
                        drawer_open_angle_rad=float(
                            state.get("task10_drawer_reference_open_angle_rad", 1.48)
                        ),
                        drawer_close_overshoot_fraction=float(
                            state.get(
                                "task10_drawer_close_overshoot_fraction", 0.35
                            )
                        ),
                        left_open_pull_down_offset_m=float(
                            state.get(
                                "task10_drawer_left_open_pull_down_offset_m", 0.015
                            )
                        ),
                        left_flick_contact_height_m=float(
                            state.get(
                                "task10_drawer_left_flick_contact_height_m", 0.055
                            )
                        ),
                        left_flick_press_depth_m=float(
                            state.get(
                                "task10_drawer_left_flick_press_depth_m", 0.030
                            )
                        ),
                        left_flick_contact_inset_m=float(
                            state.get(
                                "task10_drawer_left_flick_contact_inset_m", 0.025
                            )
                        ),
                        left_flick_follow_inset_m=float(
                            state.get(
                                "task10_drawer_left_flick_follow_inset_m", 0.025
                            )
                        ),
                        left_flick_open_hold_inset_m=float(
                            state.get(
                                "task10_drawer_left_flick_open_hold_inset_m",
                                0.020,
                            )
                        ),
                        left_flick_open_hold_lift_m=float(
                            state.get(
                                "task10_drawer_left_flick_open_hold_lift_m", 0.040
                            )
                        ),
                        left_flick_lateral_offset_m=float(
                            state.get(
                                "task10_drawer_left_flick_lateral_offset_m", 0.0
                            )
                        ),
                        handle_crouch_m=float(
                            state.get("task10_drawer_handle_crouch_m", 0.04)
                        ),
                        left_flick_safe_withdraw_inset_m=float(
                            state.get(
                                "task10_drawer_left_flick_safe_withdraw_inset_m",
                                0.030,
                            )
                        ),
                        left_flick_safe_withdraw_height_m=float(
                            state.get(
                                "task10_drawer_left_flick_safe_withdraw_height_m",
                                0.080,
                            )
                        ),
                        left_flick_safe_lift_height_m=float(
                            state.get(
                                "task10_drawer_left_flick_safe_lift_height_m",
                                0.200,
                            )
                        ),
                        left_flick_clearance_backoff_m=float(
                            state.get(
                                "task10_drawer_left_flick_clearance_backoff_m", 0.11
                            )
                        ),
                        left_flick_clearance_height_m=float(
                            state.get(
                                "task10_drawer_left_flick_clearance_height_m", 0.10
                            )
                        ),
                        left_prehandle_frames=int(
                            state.get("task10_drawer_left_prehandle_frames", 45)
                        ),
                        left_flick_safe_lift_frames=int(
                            state.get(
                                "task10_drawer_left_flick_safe_lift_frames", 60
                            )
                        ),
                        left_flick_safe_lift_hold_frames=int(
                            state.get(
                                "task10_drawer_left_flick_safe_lift_hold_frames",
                                60,
                            )
                        ),
                        left_handle_frames=int(
                            state.get("task10_drawer_left_handle_frames", 30)
                        ),
                        left_grasp_hold_frames=int(
                            state.get("task10_drawer_left_grasp_hold_frames", 60)
                        ),
                        left_pull_mid_frames=int(
                            state.get("task10_drawer_left_pull_mid_frames", 45)
                        ),
                        left_pull_open_frames=int(
                            state.get("task10_drawer_left_pull_open_frames", 45)
                        ),
                        drawer_open_contact_hold_frames=int(
                            state.get(
                                "task10_drawer_open_contact_hold_frames", 60
                            )
                        ),
                        drawer_open_hold_frames=int(
                            state.get("task10_drawer_open_hold_frames", 60)
                        ),
                        left_clear_after_open_frames=int(
                            state.get(
                                "task10_drawer_left_clear_after_open_frames", 45
                            )
                        ),
                        left_clear_stable_hold_frames=int(
                            state.get(
                                "task10_drawer_left_clear_stable_hold_frames", 60
                            )
                        ),
                        right_preplace_frames=int(
                            state.get("task10_drawer_right_preplace_frames", 45)
                        ),
                        right_place_frames=int(
                            state.get("task10_drawer_right_place_frames", 60)
                        ),
                        right_release_hold_frames=int(
                            state.get("task10_drawer_right_release_hold_frames", 45)
                        ),
                        terminal_hold_frames=int(
                            state.get("task10_drawer_terminal_hold_frames", 30)
                        ),
                        pre_manipulation_hold_frames=int(
                            state.get(
                                "task10_drawer_pre_manipulation_hold_frames", 0
                            )
                        ),
                        post_release_stable_hold_frames=int(
                            state.get(
                                "task10_drawer_post_release_stable_hold_frames",
                                75,
                            )
                        ),
                        close_end_hold_frames=int(
                            state.get(
                                "task10_drawer_reverse_end_hold_frames", 30
                            )
                        ),
                        left_index_retract_fraction=float(
                            state.get(
                                "task10_drawer_left_index_retract_fraction", 0.65
                            )
                        ),
                        right_place_interaction_offset_m=float(
                            state.get(
                                "task10_drawer_right_place_interaction_offset_m",
                                -0.11,
                            )
                        ),
                        right_place_lateral_offset_m=float(
                            state.get(
                                "task10_drawer_right_place_lateral_offset_m", 0.12
                            )
                        ),
                        right_place_height_offset_m=float(
                            state.get(
                                "task10_drawer_right_place_height_offset_m", 0.12
                            )
                        ),
                        right_place_world_x_rotation_deg=float(
                            state.get(
                                "task10_drawer_right_place_world_x_rotation_deg",
                                -90.0,
                            )
                        ),
                        right_place_rotation_weight=float(
                            state.get(
                                "task10_drawer_right_place_rotation_weight", 6.0
                            )
                        ),
                        max_root_translation_m=float(
                            state.get("task10_drawer_ik_max_root_translation_m", 0.08)
                        ),
                        max_root_yaw_rad=float(
                            state.get("task10_drawer_ik_max_root_yaw_rad", 0.04)
                        ),
                        max_nfev=int(state.get("task10_drawer_ik_max_nfev", 360)),
                        continuity_source_motion=(
                            state.get("post_grasp_reverse_motion_file")
                            if config_bool(
                                state.get(
                                    "task10_place_start_continuity_enabled", True
                                )
                            )
                            else None
                        ),
                        continuity_frames=int(
                            state.get("task10_place_start_continuity_frames", 90)
                        ),
                        continuity_start_dof=state.get(
                            "task10_place_start_continuity_live_dof"
                        ),
                        continuity_start_extra_dof=state.get(
                            "task10_place_start_continuity_live_extra_dof"
                        ),
                        start_hold_frames=int(
                            state.get("task10_place_start_hold_frames", 0)
                        ),
                    )
                    if isinstance(motion_result, dict):
                        motion_result["task10_drawer_ik"] = drawer_summary
                    state["task10_drawer_ik_summary"] = drawer_summary
                    logger.info(
                        "Appended Task 10 open-index drawer flick and right-hand "
                        "drawer placement IK to motion 2: {}",
                        drawer_summary,
                    )
                except Exception as exc:
                    logger.exception("Task 10 motion-2 drawer IK failed: {}", exc)
                    state[f"{request_key}_error"] = str(exc)
                    state[f"{request_key}_request_finished_wall_time"] = time.time()
                    return
            if (
                request_key == "approach"
                and state.get("roundtrip_leg") == "return"
                and state.get("roundtrip_return_left_pick_ik_result_path")
            ):
                try:
                    from humanoidverse.deploy_gripper.roundtrip_left_pick_motion import (
                        append_roundtrip_left_pick_segments,
                    )

                    left_pick_pregrasp_ik = json.loads(
                        Path(state["roundtrip_return_left_pick_ik_result_path"]).read_text(
                            encoding="utf-8"
                        )
                    )
                    terminal_ik_path = state.get(
                        "roundtrip_return_left_pick_terminal_ik_result_path"
                    )
                    left_pick_terminal_ik = (
                        json.loads(
                            Path(terminal_ik_path).read_text(encoding="utf-8")
                        )
                        if terminal_ik_path
                        else None
                    )
                    roundtrip_route_arm_joint_names = [
                        f"{arm_side}_{joint_name}_joint"
                        for arm_side in ("left", "right")
                        for joint_name in (
                            "shoulder_pitch",
                            "shoulder_roll",
                            "shoulder_yaw",
                            "elbow",
                            "wrist_roll",
                            "wrist_pitch",
                            "wrist_yaw",
                        )
                    ]
                    motion_mjcf_path = (
                        "humanoidverse/data/robots/g1/"
                        "g1_23dof_lock_wrist_fitmotionONLY.xml"
                    )
                    runtime_mjcf_path = str(getattr(self, "_loaded_xml_path", ""))
                    if not runtime_mjcf_path or not Path(runtime_mjcf_path).is_file():
                        raise FileNotFoundError(
                            "round-trip left-pick terminal IK requires the exact "
                            f"runtime MJCF, got {runtime_mjcf_path!r}"
                        )
                    (
                        append_summary,
                        refined_pregrasp_ik,
                        refined_terminal_ik,
                    ) = append_roundtrip_left_pick_segments(
                        motion_file,
                        left_pick_pregrasp_ik,
                        left_pick_terminal_ik,
                        motion_mjcf_path=motion_mjcf_path,
                        runtime_mjcf_path=runtime_mjcf_path,
                        pregrasp_interp_frames=int(
                            state.get("ik_grasp_interpolation_frames", 90)
                        ),
                        terminal_interp_frames=int(
                            state.get(
                                "roundtrip_left_pick_terminal_insertion_frames",
                                state.get("ik_grasp_interpolation_frames", 90),
                            )
                        ),
                        terminal_hold_frames=int(
                            state.get(
                                "roundtrip_left_pick_ik_hold_frames",
                                int(state.get("ik_grasp_hold_frames", 30)),
                            )
                        ),
                        lock_prefix_joint_names=roundtrip_route_arm_joint_names,
                    )
                    state["roundtrip_return_left_pick_runtime_pregrasp_ik"] = (
                        refined_pregrasp_ik
                    )
                    state["roundtrip_return_left_pick_runtime_terminal_ik"] = (
                        refined_terminal_ik
                    )
                    if isinstance(motion_result, dict):
                        motion_result["post_walk_left_pick_ik_append"] = append_summary
                    logger.info(
                        "Appended round-trip left-pick pregrasp and terminal IK "
                        "after dense Manual Route: {}",
                        append_summary,
                    )
                except Exception as exc:
                    logger.exception("round-trip left-pick IK append failed: {}", exc)
                    state[f"{request_key}_error"] = str(exc)
                    state[f"{request_key}_request_finished_wall_time"] = time.time()
                    return
            if request_key == "place" and isinstance(motion_result, dict):
                reused_task10_ik = motion_result.get("task10_pedal_drop_ik")
                if isinstance(reused_task10_ik, dict):
                    state["task10_pedal_drop_ik_summary"] = reused_task10_ik
                    logger.info(
                        "Loaded reused Task 10 IK atomic-skill boundaries from "
                        "the SONIC-composed place motion: {}",
                        reused_task10_ik,
                    )
            state[f"{request_key}_motion_file"] = str(motion_file)
            state[f"{request_key}_result"] = motion_result
            if request_key == "approach" and isinstance(motion_result, dict):
                constraints_path = motion_result.get("constraints")
                if constraints_path:
                    state["approach_constraints_file"] = str(self._resolve_runtime_path(constraints_path))
                kimodo_npz = motion_result.get("kimodo_npz")
                if kimodo_npz:
                    state["approach_kimodo_npz"] = str(self._resolve_runtime_path(kimodo_npz))
            state[f"{request_key}_ready"] = True
            state[f"{request_key}_request_finished_wall_time"] = time.time()
            if bool(state.get("web_execution_enabled", False)) and bool(
                state.get(f"{request_key}_auto_execute_when_ready", False)
            ):
                state[f"{request_key}_user_approved"] = True

        thread = threading.Thread(
            target=_runner,
            daemon=True,
            name=f"kimodo-{request_key}-attempt{request_attempt_index + 1:03d}-gen{request_generation:03d}",
        )
        state[f"{request_key}_thread"] = thread
        thread.start()

    def start_initial_pick_place_motion_request(self):
        state = getattr(self, "_pick_place_sequence", None)
        if not getattr(self, "_pick_place_sequence_enabled", False) or state is None:
            return
        if state.get("stage") != "warmup_to_pick":
            return
        if config_bool(state.get("defer_initial_request", False)):
            return
        if (
            state.get("approach_request_started_wall_time") is not None
            or state.get("approach_ready")
            or state.get("approach_error") is not None
        ):
            return
        request_kwargs = state.get("approach_request_kwargs")
        if request_kwargs is None:
            return
        logger.info("Starting initial pick-place approach motion request before the URCI render/control loop.")
        self._start_motion_request_thread("approach", request_kwargs)

    def approve_pick_place_motion_for_stage(self, stage: str) -> dict[str, Any]:
        state = getattr(self, "_pick_place_sequence", None)
        if not getattr(self, "_pick_place_sequence_enabled", False) or state is None:
            raise RuntimeError("pick-place sequence is not enabled")
        stage_key = "approach" if str(stage).strip().lower() in {"approach", "pick"} else "place"
        if not state.get(f"{stage_key}_ready") or not state.get(f"{stage_key}_motion_file"):
            raise RuntimeError(f"{stage_key} motion is not ready")
        state[f"{stage_key}_user_approved"] = True
        state[f"{stage_key}_auto_execute_when_ready"] = False
        return self.get_pick_place_web_snapshot()

    def set_pick_place_web_execution_enabled(self, enabled: bool) -> dict[str, Any]:
        state = getattr(self, "_pick_place_sequence", None)
        if not getattr(self, "_pick_place_sequence_enabled", False) or state is None:
            return self.get_pick_place_web_snapshot()

        enabled = bool(enabled)
        state["web_ui_attached"] = True
        state["web_execution_enabled"] = enabled

        if not enabled:
            state["approach_auto_execute_when_ready"] = False
            state["place_auto_execute_when_ready"] = False
            state["pick_test_only"] = False
            return self.get_pick_place_web_snapshot()

        stage = str(state.get("stage", "") or "")
        stage_key = None
        if stage in {"warmup_to_pick", "stabilize_pick_motion", "track_pick_motion", "close_gripper"}:
            stage_key = "approach"
        elif stage in {"warmup_to_place", "stabilize_place_motion", "track_place_motion", "open_gripper"}:
            stage_key = "place"

        if stage_key is not None:
            state[f"{stage_key}_auto_execute_when_ready"] = True
            if state.get(f"{stage_key}_ready") and state.get(f"{stage_key}_motion_file"):
                state[f"{stage_key}_user_approved"] = True
        return self.get_pick_place_web_snapshot()

    def set_pick_place_pick_test_only(self, enabled: bool) -> dict[str, Any]:
        state = getattr(self, "_pick_place_sequence", None)
        if not getattr(self, "_pick_place_sequence_enabled", False) or state is None:
            return self.get_pick_place_web_snapshot()

        enabled = bool(enabled)
        state["web_ui_attached"] = True
        state["pick_test_only"] = enabled
        if enabled:
            state["place_auto_execute_when_ready"] = False
            state["place_user_approved"] = False
        return self.get_pick_place_web_snapshot()

    def set_pick_place_gripper_side(self, gripper_side: str) -> dict[str, Any]:
        side = str(gripper_side).strip().lower()
        if side not in {"left", "right"}:
            raise ValueError(f"unsupported pick-place gripper side {gripper_side!r}")
        state = getattr(self, "_pick_place_sequence", None)
        if not getattr(self, "_pick_place_sequence_enabled", False) or state is None:
            return self.get_pick_place_web_snapshot()
        if bool(state.get("pick_motion_started", False)) or bool(state.get("has_object", False)):
            raise RuntimeError("grasp hand cannot change after pick execution has started")

        keypoint_name = f"{side}_hand_link"
        rigid_body_index = self.rigid_body_name_to_extend_index.get(keypoint_name)
        if rigid_body_index is None:
            raise ValueError(f"pick-place keypoint {keypoint_name!r} is missing from rigid_body_names_extend")
        current_site_name = f"{side}_gripper_center"

        self._pick_place_keypoint_name = keypoint_name
        self._pick_place_rigid_body_index = int(rigid_body_index)
        OmegaConf.set_struct(self.cfg, False)
        self._pick_place_sequence_cfg.gripper_side = side
        self._pick_place_sequence_cfg.keypoint_name = keypoint_name
        self._pick_place_sequence_cfg.current_site_name = current_site_name
        self._pick_place_sequence_cfg.ik_grasp_kimodo_reach_hand = side
        state["gripper_side"] = side
        state["keypoint_name"] = keypoint_name
        state["current_site_name"] = current_site_name
        state["ik_grasp_kimodo_reach_hand"] = side

        close_pid_cfg = self._pick_place_sequence_cfg.get("close_joint_pid")
        if close_pid_cfg is not None and close_pid_cfg.get("joint_names") is not None:
            opposite = "right" if side == "left" else "left"
            opposite_title = opposite.title()
            side_title = side.title()
            close_pid_cfg.joint_names = [
                str(name)
                .replace(f"{opposite}_", f"{side}_")
                .replace(f"_{opposite_title}", f"_{side_title}")
                for name in close_pid_cfg.get("joint_names")
            ]
            self._initialize_pick_place_joint_pid()
        logger.info(
            "Pick-place grasp hand changed: side={}, keypoint={}, current_site={}",
            side,
            keypoint_name,
            current_site_name,
        )
        return self.get_pick_place_web_snapshot()

    def set_pick_place_planned_stage_result(
        self,
        stage: str,
        motion_result: dict[str, Any],
        *,
        approved: bool = False,
    ) -> dict[str, Any]:
        state = getattr(self, "_pick_place_sequence", None)
        if not getattr(self, "_pick_place_sequence_enabled", False) or state is None:
            raise RuntimeError("pick-place sequence is not enabled")
        if not isinstance(motion_result, dict):
            raise TypeError("motion_result must be a dict")

        stage_key = "approach" if str(stage).strip().lower() in {"approach", "pick"} else "place"
        motion_file = motion_result.get("motion_file")
        if not motion_file:
            raise RuntimeError(f"{stage_key} motion result is missing motion_file")

        state["web_ui_attached"] = True
        state[f"{stage_key}_error"] = None
        state[f"{stage_key}_motion_file"] = str(self._resolve_runtime_path(motion_file))
        state[f"{stage_key}_result"] = motion_result
        state[f"{stage_key}_ready"] = True
        state[f"{stage_key}_request_finished_wall_time"] = time.time()
        state[f"{stage_key}_auto_execute_when_ready"] = False
        state[f"{stage_key}_user_approved"] = bool(approved)

        if stage_key == "approach":
            state["stand_pre_switch_aligned_motion_file"] = None
            state["stand_pre_switch_aligned_for_motion_file"] = None
            self._reset_pick_place_stand_pre_switch_stabilization_state()
            constraints_path = motion_result.get("constraints")
            if constraints_path:
                state["approach_constraints_file"] = str(self._resolve_runtime_path(constraints_path))
            kimodo_npz = motion_result.get("kimodo_npz")
            if kimodo_npz:
                state["approach_kimodo_npz"] = str(self._resolve_runtime_path(kimodo_npz))
        return self.get_pick_place_web_snapshot()

    def clear_pick_place_planned_stage_result(self, stage: str) -> dict[str, Any]:
        state = getattr(self, "_pick_place_sequence", None)
        if not getattr(self, "_pick_place_sequence_enabled", False) or state is None:
            return self.get_pick_place_web_snapshot()

        stage_key = "approach" if str(stage).strip().lower() in {"approach", "pick"} else "place"
        state["web_ui_attached"] = True
        state[f"{stage_key}_request_generation"] = int(state.get(f"{stage_key}_request_generation", 0)) + 1
        state[f"{stage_key}_thread"] = None
        state[f"{stage_key}_ready"] = False
        state[f"{stage_key}_error"] = None
        state[f"{stage_key}_motion_file"] = None
        state[f"{stage_key}_result"] = None
        state[f"{stage_key}_request_started_wall_time"] = None
        state[f"{stage_key}_request_finished_wall_time"] = None
        state[f"{stage_key}_user_approved"] = False
        state[f"{stage_key}_auto_execute_when_ready"] = False
        state[f"{stage_key}_constraints_override_path"] = None
        state[f"{stage_key}_root_waypoints_scene_xy"] = None
        state[f"{stage_key}_num_frames_override"] = None
        if stage_key == "approach":
            state["approach_constraints_file"] = None
            state["approach_kimodo_npz"] = None
            state["pick_motion_started"] = False
            state["stand_pre_switch_aligned_motion_file"] = None
            state["stand_pre_switch_aligned_for_motion_file"] = None
            state["has_object"] = False
            if state.get("stage") in {
                "warmup_to_pick",
                "stabilize_pick_motion",
                "track_pick_motion",
                "close_gripper",
                "pick_test_lift",
                "pick_test_lift_hold",
                "pick_test_done",
            }:
                state["stage"] = "warmup_to_pick"
                state["stage_logged"] = None
        else:
            state["place_motion_started"] = False
            if state.get("stage") in {
                "warmup_to_place",
                "stabilize_place_motion",
                "track_place_motion",
                "open_gripper",
                "done",
            }:
                state["stage"] = "warmup_to_place"
                state["stage_logged"] = None
        state["motion_start_stabilization_active"] = False
        state["motion_start_stabilization_next_stage"] = None
        state["motion_start_stabilization_label"] = None
        state["motion_start_stabilization_stable_steps"] = 0
        self._reset_pick_place_stand_pre_switch_stabilization_state()
        state["web_execution_enabled"] = False
        state["pick_test_only"] = False
        self._force_stand_reference = True
        self._frozen_reference_motion = None
        self._pick_place_first_frame_motion = None
        return self.get_pick_place_web_snapshot()

    def replay_pick_place_web_execution(
        self,
        *,
        approach_result: dict[str, Any] | None = None,
        place_result: dict[str, Any] | None = None,
        pick_test_only: bool | None = None,
    ) -> dict[str, Any]:
        with self._runtime_state_lock:
            return self._replay_pick_place_web_execution_locked(
                approach_result=approach_result,
                place_result=place_result,
                pick_test_only=pick_test_only,
            )

    def _replay_pick_place_web_execution_locked(
        self,
        *,
        approach_result: dict[str, Any] | None = None,
        place_result: dict[str, Any] | None = None,
        pick_test_only: bool | None = None,
    ) -> dict[str, Any]:
        state = getattr(self, "_pick_place_sequence", None)
        if not getattr(self, "_pick_place_sequence_enabled", False) or state is None:
            raise RuntimeError("pick-place sequence is not enabled")

        if approach_result is None:
            existing = state.get("approach_result")
            approach_result = dict(existing) if isinstance(existing, dict) else {}
        else:
            approach_result = dict(approach_result)
        if not approach_result.get("motion_file") and state.get("approach_motion_file"):
            approach_result["motion_file"] = state["approach_motion_file"]
        if not approach_result.get("motion_file"):
            raise RuntimeError("no approach motion is available to replay")

        if place_result is None:
            existing = state.get("place_result")
            place_result = dict(existing) if isinstance(existing, dict) else None
        elif isinstance(place_result, dict):
            place_result = dict(place_result)
        if place_result is not None and not place_result.get("motion_file") and state.get("place_motion_file"):
            place_result["motion_file"] = state["place_motion_file"]

        if pick_test_only is None:
            pick_test_only = config_bool(state.get("pick_test_only", False))
        pick_test_only = bool(pick_test_only)

        logger.info("Replaying current pick-place execution from the initial robot state.")
        self._pending_auto_reset_reason = None
        bootstrap_motion_file = str(state.get("bootstrap_motion_file", "") or "").strip()
        if bootstrap_motion_file:
            bootstrap_motion_path = self._resolve_runtime_path(bootstrap_motion_file)
            if bootstrap_motion_path.is_file():
                self.replace_active_motion(bootstrap_motion_path)
                self._refresh_motion_lib_initial_state(force=True)
            else:
                logger.warning("Pick-place bootstrap motion file for replay is missing: {}", bootstrap_motion_path)
                self._refresh_motion_lib_initial_state(force=True)
        else:
            self._refresh_motion_lib_initial_state(force=True)
        self._pick_place_force_fresh_web_replay = True
        try:
            self.Reset()
        finally:
            self._pick_place_force_fresh_web_replay = False
        self._pending_auto_reset_reason = None

        self.set_pick_place_pick_test_only(pick_test_only)
        self.set_pick_place_planned_stage_result("approach", approach_result, approved=True)
        if not pick_test_only and isinstance(place_result, dict) and place_result.get("motion_file"):
            self.set_pick_place_planned_stage_result("place", place_result, approved=True)
        self.set_pick_place_web_execution_enabled(True)
        return self.get_pick_place_web_snapshot()

    def request_pick_place_motion_for_stage(
        self,
        stage: str,
        *,
        motion_prompt: str | None = None,
        prompt_texts: list[str] | tuple[str, ...] | None = None,
        prompt_num_frames: list[int] | tuple[int, ...] | None = None,
        root_waypoints_scene_xy: list[list[float]] | tuple[tuple[float, float], ...] | None = None,
        constraints_override_path: str | None = None,
        num_frames_override: int | None = None,
        seed: int | None = None,
        kimodo_cfg_enabled: bool | None = None,
        kimodo_text_cfg_weight: float | None = None,
        kimodo_constraint_cfg_weight: float | None = None,
        kimodo_diffusion_steps: int | None = None,
        num_transition_frames: int | None = None,
    ) -> dict[str, Any]:
        state = getattr(self, "_pick_place_sequence", None)
        if not getattr(self, "_pick_place_sequence_enabled", False) or state is None:
            raise RuntimeError("pick-place sequence is not enabled")

        stage_key = "approach" if str(stage).strip().lower() in {"approach", "pick"} else "place"
        normalized_constraints_override = None
        if constraints_override_path:
            normalized_constraints_override = str(self._resolve_runtime_path(constraints_override_path))
        normalized_waypoints = None
        if root_waypoints_scene_xy is not None:
            normalized_waypoints = [
                [float(waypoint[0]), float(waypoint[1])]
                for waypoint in root_waypoints_scene_xy
                if isinstance(waypoint, (list, tuple)) and len(waypoint) >= 2
            ]

        if stage_key == "approach":
            if seed is not None:
                state["kimodo_seed"] = int(seed)
            if kimodo_cfg_enabled is not None:
                state["kimodo_cfg_enabled"] = bool(kimodo_cfg_enabled)
            if kimodo_text_cfg_weight is not None:
                state["kimodo_text_cfg_weight"] = float(kimodo_text_cfg_weight)
            if kimodo_constraint_cfg_weight is not None:
                state["kimodo_constraint_cfg_weight"] = float(kimodo_constraint_cfg_weight)
            if kimodo_diffusion_steps is not None:
                state["kimodo_diffusion_steps"] = int(kimodo_diffusion_steps)
            if num_transition_frames is not None:
                state["num_transition_frames"] = int(num_transition_frames)
            if motion_prompt is not None:
                state["approach_prompt"] = str(motion_prompt)
            if prompt_texts is not None:
                state["approach_prompt_texts"] = [str(text) for text in prompt_texts]
            if prompt_num_frames is not None:
                state["approach_prompt_num_frames"] = [int(num_frames) for num_frames in prompt_num_frames]
            if root_waypoints_scene_xy is not None:
                state["approach_root_waypoints_scene_xy"] = normalized_waypoints
            if constraints_override_path is not None:
                state["approach_constraints_override_path"] = normalized_constraints_override
            if num_frames_override is not None:
                state["approach_num_frames_override"] = int(num_frames_override)
            request_kwargs = self._build_pick_motion_request_kwargs(state)
            state["approach_request_kwargs"] = request_kwargs
            self._start_motion_request_thread("approach", request_kwargs)
        else:
            if seed is not None:
                state["kimodo_seed"] = int(seed)
            if kimodo_cfg_enabled is not None:
                state["kimodo_cfg_enabled"] = bool(kimodo_cfg_enabled)
            if kimodo_text_cfg_weight is not None:
                state["kimodo_text_cfg_weight"] = float(kimodo_text_cfg_weight)
            if kimodo_constraint_cfg_weight is not None:
                state["kimodo_constraint_cfg_weight"] = float(kimodo_constraint_cfg_weight)
            if kimodo_diffusion_steps is not None:
                state["kimodo_diffusion_steps"] = int(kimodo_diffusion_steps)
            if num_transition_frames is not None:
                state["num_transition_frames"] = int(num_transition_frames)
            if motion_prompt is not None:
                state["place_prompt"] = str(motion_prompt)
            if prompt_texts is not None:
                state["place_prompt_texts"] = [str(text) for text in prompt_texts]
            if prompt_num_frames is not None:
                state["place_prompt_num_frames"] = [int(num_frames) for num_frames in prompt_num_frames]
            if root_waypoints_scene_xy is not None:
                state["place_root_waypoints_scene_xy"] = normalized_waypoints
            if constraints_override_path is not None:
                state["place_constraints_override_path"] = normalized_constraints_override
            if num_frames_override is not None:
                state["place_num_frames_override"] = int(num_frames_override)
            runtime_scene_metadata = self._write_runtime_scene_metadata(
                state["scene_metadata_path"],
                output_tag=f"pick_place_place_attempt_{state['attempt_index']:03d}_web",
            )
            request_kwargs = self._build_place_motion_request_kwargs(
                state,
                runtime_scene_metadata,
            )
            state["place_request_kwargs"] = request_kwargs
            self._start_motion_request_thread("place", request_kwargs)
        return self.get_pick_place_web_snapshot()

    def get_pick_place_web_snapshot(self) -> dict[str, Any]:
        state = getattr(self, "_pick_place_sequence", None)
        video_status_getter = getattr(self, "get_web_video_recording_status", None)
        video_status = video_status_getter() if callable(video_status_getter) else {}
        if not getattr(self, "_pick_place_sequence_enabled", False) or state is None:
            return {
                "enabled": False,
                "status_line": self.get_runtime_status_line(),
                "video_recording": video_status,
            }
        return {
            "enabled": True,
            "status_line": self.get_runtime_status_line(),
            "video_recording": video_status,
            "stage": str(state.get("stage", "")),
            "attempt_index": int(state.get("attempt_index", -1)),
            "has_object": bool(state.get("has_object", False)),
            "gripper_side": str(state.get("gripper_side", "right")),
            "keypoint_name": str(state.get("keypoint_name", "")),
            "current_site_name": str(state.get("current_site_name", "")),
            "retry_count": int(state.get("retry_count", 0)),
            "last_reset_reason": str(state.get("last_reset_reason", "") or ""),
            "manual_motion_approval": config_bool(state.get("manual_motion_approval", False)),
            "defer_initial_request": config_bool(state.get("defer_initial_request", False)),
            "defer_place_request": config_bool(state.get("defer_place_request", False)),
            "web_execution_enabled": bool(state.get("web_execution_enabled", True)),
            "pick_test_only": bool(state.get("pick_test_only", False)),
            "approach_ready": bool(state.get("approach_ready", False)),
            "approach_user_approved": bool(state.get("approach_user_approved", False)),
            "approach_error": state.get("approach_error"),
            "approach_motion_file": state.get("approach_motion_file"),
            "approach_result": state.get("approach_result"),
            "approach_request_started_wall_time": state.get("approach_request_started_wall_time"),
            "approach_request_finished_wall_time": state.get("approach_request_finished_wall_time"),
            "approach_constraints_override_path": state.get("approach_constraints_override_path"),
            "approach_root_waypoints_scene_xy": state.get("approach_root_waypoints_scene_xy"),
            "place_ready": bool(state.get("place_ready", False)),
            "place_user_approved": bool(state.get("place_user_approved", False)),
            "place_error": state.get("place_error"),
            "place_motion_file": state.get("place_motion_file"),
            "place_result": state.get("place_result"),
            "place_request_started_wall_time": state.get("place_request_started_wall_time"),
            "place_request_finished_wall_time": state.get("place_request_finished_wall_time"),
            "place_constraints_override_path": state.get("place_constraints_override_path"),
            "place_root_waypoints_scene_xy": state.get("place_root_waypoints_scene_xy"),
            "approach_prompt": str(state.get("approach_prompt", "")),
            "place_prompt": str(state.get("place_prompt", "")),
        }

    def _is_current_motion_request(
        self,
        state: dict[str, Any] | None,
        request_key: str,
        request_generation: int,
        request_attempt_index: int,
    ) -> bool:
        if state is None:
            return False
        if state is not getattr(self, "_pick_place_sequence", None):
            return False
        current_generation = int(state.get(f"{request_key}_request_generation", -1))
        current_attempt_index = int(state.get("attempt_index", -1))
        return current_generation == int(request_generation) and current_attempt_index == int(request_attempt_index)

    def _write_runtime_scene_metadata(self, src_metadata_path: str | Path, *, output_tag: str) -> Path:
        src_path = self._resolve_runtime_path(src_metadata_path)
        metadata = json.loads(src_path.read_text())
        if hasattr(self, "pos") and hasattr(self, "quat"):
            metadata.setdefault("robot_state", {}).setdefault("root", {})
            metadata["robot_state"]["root"]["position"] = [float(v) for v in self.pos.tolist()]
            metadata["robot_state"]["root"]["quaternion"] = [
                float(self.data.qpos[3]),
                float(self.data.qpos[4]),
                float(self.data.qpos[5]),
                float(self.data.qpos[6]),
            ]
        state = getattr(self, "_pick_place_sequence", None)
        live_pose_getter = getattr(self, "get_pick_place_live_object_pose", None)
        materialized_live_objects: list[str] = []
        if callable(live_pose_getter):
            for object_entry in metadata.get("scene_graph", {}).get("objects", []):
                asset = object_entry.get("asset")
                if not isinstance(asset, dict) or not asset.get("mesh"):
                    continue
                live_object_name = str(object_entry.get("name", "")).strip()
                if not live_object_name:
                    continue
                live_pose = live_pose_getter(live_object_name)
                if not isinstance(live_pose, dict):
                    continue
                live_position = np.asarray(live_pose.get("position"), dtype=np.float64)
                live_quaternion = np.asarray(live_pose.get("quaternion_wxyz"), dtype=np.float64)
                if live_position.shape == (3,) and np.isfinite(live_position).all():
                    object_entry.setdefault("pose", {})["position"] = live_position.tolist()
                if live_quaternion.shape == (4,) and np.isfinite(live_quaternion).all():
                    object_entry.setdefault("pose", {})["quaternion"] = live_quaternion.tolist()
                    object_entry["pose"]["yaw_rad"] = float(
                        sRot.from_quat(live_quaternion[[1, 2, 3, 0]]).as_euler("xyz")[2]
                    )
                materialized_live_objects.append(live_object_name)
        if materialized_live_objects:
            runtime_state = metadata.setdefault("runtime_state", {})
            runtime_state["live_object_names"] = materialized_live_objects
            runtime_state["live_object_name"] = str(
                state.get("pick_object_target_name", materialized_live_objects[0])
                if isinstance(state, dict)
                else materialized_live_objects[0]
            )
            runtime_state["live_object_pose_materialized"] = True
        runtime_dir = self._resolve_runtime_path("logs/runtime_scene_metadata")
        runtime_dir.mkdir(parents=True, exist_ok=True)
        out_path = runtime_dir / f"{output_tag}.json"
        out_path.write_text(json.dumps(metadata, indent=2) + "\n")
        return out_path

    def _pick_place_retry_root_jitter(self, retry_count: int) -> dict[str, float]:
        retry_count = max(0, int(retry_count))
        if retry_count <= 0:
            return {
                "terminal_root_jitter_x_m": 0.0,
                "terminal_root_jitter_y_m": 0.0,
                "terminal_root_jitter_yaw_rad": 0.0,
            }
        max_xy = min(0.12, 0.03 * retry_count)
        max_yaw = min(0.35, 0.10 * retry_count)
        return {
            "terminal_root_jitter_x_m": random.uniform(-max_xy, max_xy),
            "terminal_root_jitter_y_m": random.uniform(-max_xy, max_xy),
            "terminal_root_jitter_yaw_rad": random.uniform(-max_yaw, max_yaw),
        }

    def _build_pick_motion_request_kwargs(self, state: dict[str, Any]) -> dict[str, Any]:
        request_kwargs = {
            "server_url": state["server_url"],
            "motion_prompt": state["approach_prompt"],
            "motion_name": f"pick_place_pick_{state['attempt_index']:03d}",
            "kimodo_motion_dir": state.get("kimodo_motion_dir") or None,
            "target_object_name": state["pick_object_target_name"],
            "target_table_name": state["pick_table_name"],
            "scene_metadata_path": state["scene_metadata_path"],
            "idle_frames": state["approach_idle_frames"],
            "walk_frames": state["approach_walk_frames"],
            "approach_frames": state["approach_frames"],
            "num_transition_frames": state["num_transition_frames"],
            "reach_hand": state["gripper_side"],
            "constraint_style": state["constraint_style"],
            "hand_backoff": float(state.get("hand_backoff", 0.30)),
            "approach_backoff": float(state.get("approach_backoff", 0.00)),
            "hand_left_offset": float(state.get("hand_left_offset", 0.12)),
            "hand_height_offset": float(state.get("hand_height_offset", 0.00)),
            "robot_standoff": float(state.get("robot_standoff", 0.32)),
            "approach_root_lowering": float(state.get("approach_root_lowering", 0.00)),
            "approach_anchor_stride_frames": int(state.get("approach_anchor_stride_frames", 30)),
            "ee_hold_anchor_count": int(state.get("ee_hold_anchor_count", 3)),
            "root_mid_anchor_count": int(state.get("root_mid_anchor_count", 2)),
            "approach_final_hold_frames": int(state.get("approach_final_hold_frames", 20)),
            "right_hand_root_left_bias_m": float(state.get("right_hand_root_left_bias_m", 0.12)),
            "right_hand_object_pregrasp": config_bool(state.get("right_hand_object_pregrasp", True)),
            "right_hand_table_clearance_m": float(state.get("right_hand_table_clearance_m", 0.08)),
            "right_hand_root_object_backoff_m": float(state.get("right_hand_root_object_backoff_m", 0.55)),
            "right_hand_root_solve_from_grasp": config_bool(
                state.get("right_hand_root_solve_from_grasp", True)
            ),
            "right_hand_comfort_reach_offset": list(
                state.get("right_hand_comfort_reach_offset", [0.46, -0.16, 0.0])
            ),
            "right_hand_final_pose_mode": str(
                state.get(
                    "pick_right_hand_final_pose_mode",
                    state.get("right_hand_final_pose_mode", "grasp"),
                )
            ),
            "right_hand_rotation_mode": str(state.get("right_hand_rotation_mode", "natural")),
            "kimodo_walk_hand_pose": str(state.get("kimodo_walk_hand_pose", "rest")),
            "kimodo_walk_hand_template": str(
                state.get(
                    "kimodo_walk_hand_template",
                    "data/kimodo_motions/codex_mainchain_walk_hand_template_v1_constraints.json",
                )
            ),
            "ik_grasp_root_enabled": config_bool(state.get("ik_grasp_root_enabled", True)),
            "ik_grasp_append_enabled": config_bool(state.get("ik_grasp_append_enabled", False)),
            "ik_grasp_kimodo_reach_hand": str(state.get("ik_grasp_kimodo_reach_hand", "right")),
            "ik_grasp_interpolation_frames": int(state.get("ik_grasp_interpolation_frames", 90)),
            "ik_grasp_hold_frames": int(state.get("ik_grasp_hold_frames", 30)),
            "ik_grasp_max_position_error_m": float(state.get("ik_grasp_max_position_error_m", 0.020)),
            "ik_grasp_max_rotation_error_deg": float(state.get("ik_grasp_max_rotation_error_deg", 5.0)),
            "ik_grasp_min_joint_margin_rad": float(state.get("ik_grasp_min_joint_margin_rad", 0.0)),
            "ik_root_table_clearance_m": float(state.get("ik_root_table_clearance_m", 0.40)),
            "ik_min_root_table_clearance_m": float(state.get("ik_min_root_table_clearance_m", state.get("ik_root_table_clearance_m", 0.40))),
            "ik_max_yaw_facing_error_deg": float(state.get("ik_max_yaw_facing_error_deg", 25.0)),
            "ik_max_waist_roll_rad": float(state.get("ik_max_waist_roll_rad", 0.005)),
            "ik_max_waist_pitch_rad": float(state.get("ik_max_waist_pitch_rad", 0.45)),
            "ik_max_root_lowering_m": float(state.get("ik_max_root_lowering_m", 0.16)),
            "seed": int(state.get("kimodo_seed", 42)),
            "kimodo_cfg_enabled": config_bool(state.get("kimodo_cfg_enabled", True)),
            "kimodo_text_cfg_weight": float(state.get("kimodo_text_cfg_weight", 2.0)),
            "kimodo_constraint_cfg_weight": float(state.get("kimodo_constraint_cfg_weight", 2.0)),
            "kimodo_diffusion_steps": int(state.get("kimodo_diffusion_steps", 100)),
        }
        custom_root_waypoints = state.get("approach_root_waypoints_scene_xy")
        if custom_root_waypoints is not None:
            request_kwargs["root_waypoints_scene_xy"] = custom_root_waypoints
        prompt_texts = state.get("approach_prompt_texts")
        if prompt_texts:
            request_kwargs["prompt_texts"] = [str(text) for text in prompt_texts]
        prompt_num_frames = state.get("approach_prompt_num_frames")
        if prompt_num_frames:
            request_kwargs["prompt_num_frames"] = [int(num_frames) for num_frames in prompt_num_frames]
        constraints_override_path = state.get("approach_constraints_override_path")
        if constraints_override_path:
            request_kwargs["constraints_override_path"] = str(constraints_override_path)
        num_frames_override = state.get("approach_num_frames_override")
        if num_frames_override is not None:
            request_kwargs["num_frames_override"] = int(num_frames_override)
        request_kwargs.update(self._pick_place_retry_root_jitter(int(state.get("retry_count", 0))))
        return request_kwargs

    def _load_scene_metadata_tables(self, scene_metadata_path: str | Path) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
        metadata_path = self._resolve_runtime_path(scene_metadata_path)
        metadata = json.loads(metadata_path.read_text())
        tables = {
            str(table_entry.get("name", f"table_{idx}")): table_entry
            for idx, table_entry in enumerate(metadata.get("tables", []))
        }
        return metadata, tables

    def _compute_place_root_waypoints_scene_xy(
        self,
        state: dict[str, Any],
        runtime_scene_metadata_path: str | Path,
    ) -> list[list[float]]:
        try:
            _, tables = self._load_scene_metadata_tables(runtime_scene_metadata_path)
        except Exception as exc:
            logger.warning(f"Failed to load scene metadata for place root waypoints: {exc}")
            return []

        pick_table = tables.get(str(state.get("pick_table_name", "")))
        place_table = tables.get(str(state.get("place_table_name", "")))
        if pick_table is None or place_table is None:
            return []

        current_root_xy = np.asarray(
            getattr(self, "pos", [0.0, 0.0, 0.0])[:2],
            dtype=np.float64,
        )
        pick_center_xy = np.asarray(pick_table.get("position", [0.0, 0.0])[:2], dtype=np.float64)
        place_center_xy = np.asarray(place_table.get("position", [0.0, 0.0])[:2], dtype=np.float64)
        pick_size_xy = np.asarray(pick_table.get("size", [0.6, 0.6])[:2], dtype=np.float64)
        place_size_xy = np.asarray(place_table.get("size", [0.6, 0.6])[:2], dtype=np.float64)

        aisle_margin = float(state.get("place_root_waypoint_margin_m", 0.42))
        side_sign = 1.0 if float(place_center_xy[1] - pick_center_xy[1]) >= 0.0 else -1.0

        # The IK terminal root is already outside the destination table.  Only
        # clear the source table before heading there; routing around the far
        # edge of both tables creates a long S-turn that the tracking policy
        # cannot reliably execute while carrying an object.
        source_safe_y = float(
            pick_center_xy[1] + side_sign * (0.5 * pick_size_xy[1] + aisle_margin)
        )
        source_safe_x = float(current_root_xy[0])
        source_min_x = float(pick_center_xy[0] - 0.5 * pick_size_xy[0] - aisle_margin)
        source_max_x = float(pick_center_xy[0] + 0.5 * pick_size_xy[0] + aisle_margin)
        if source_min_x < source_safe_x < source_max_x:
            source_safe_x = (
                source_min_x
                if abs(source_safe_x - source_min_x) <= abs(source_safe_x - source_max_x)
                else source_max_x
            )
        waypoint_1 = [source_safe_x, source_safe_y]

        waypoints: list[list[float]] = []
        for waypoint in (waypoint_1,):
            if not np.all(np.isfinite(np.asarray(waypoint, dtype=np.float64))):
                continue
            if np.linalg.norm(np.asarray(waypoint, dtype=np.float64) - current_root_xy) < 0.05:
                continue
            if waypoints and np.linalg.norm(np.asarray(waypoint, dtype=np.float64) - np.asarray(waypoints[-1], dtype=np.float64)) < 0.05:
                continue
            waypoints.append([float(waypoint[0]), float(waypoint[1])])
        return waypoints

    def _build_place_motion_request_kwargs(
        self,
        state: dict[str, Any],
        runtime_scene_metadata_path: str | Path,
    ) -> dict[str, Any]:
        place_seed = int(state.get("kimodo_seed", 42))
        if (
            config_bool(state.get("roundtrip_enabled", False))
            and str(state.get("roundtrip_leg", "outbound")) == "return"
        ):
            place_seed = int(
                os.environ.get(
                    "ROUNDTRIP_RETURN_PLACE_KIMODO_SEED",
                    str(place_seed),
                )
            )
        request_kwargs = {
            "server_url": state["server_url"],
            "motion_prompt": state["place_prompt"],
            "motion_name": f"pick_place_place_{state['attempt_index']:03d}",
            "target_object_name": state["place_object_target_name"],
            "target_table_name": state["place_table_name"],
            "scene_metadata_path": str(runtime_scene_metadata_path),
            "idle_frames": state["place_idle_frames"],
            "walk_frames": state["place_walk_frames"],
            "approach_frames": state["place_frames"],
            "num_transition_frames": state["num_transition_frames"],
            "reach_hand": state["gripper_side"],
            "constraint_style": state["constraint_style"],
            "hand_backoff": float(state.get("hand_backoff", 0.30)),
            "approach_backoff": float(state.get("approach_backoff", 0.00)),
            "hand_left_offset": float(state.get("hand_left_offset", 0.12)),
            "hand_height_offset": float(state.get("hand_height_offset", 0.00)),
            "robot_standoff": float(state.get("place_robot_standoff", state.get("robot_standoff", 0.32))),
            "approach_root_lowering": float(
                state.get("place_approach_root_lowering", state.get("approach_root_lowering", 0.00))
            ),
            "approach_anchor_stride_frames": int(state.get("approach_anchor_stride_frames", 30)),
            "ee_hold_anchor_count": int(state.get("ee_hold_anchor_count", 3)),
            "root_mid_anchor_count": int(state.get("root_mid_anchor_count", 2)),
            "approach_final_hold_frames": int(state.get("approach_final_hold_frames", 20)),
            "right_hand_root_left_bias_m": float(state.get("right_hand_root_left_bias_m", 0.12)),
            "right_hand_object_pregrasp": config_bool(state.get("right_hand_object_pregrasp", True)),
            "right_hand_table_clearance_m": float(state.get("right_hand_table_clearance_m", 0.08)),
            "right_hand_root_object_backoff_m": float(
                state.get("place_right_hand_root_object_backoff_m", state.get("right_hand_root_object_backoff_m", 0.55))
            ),
            "right_hand_root_solve_from_grasp": config_bool(
                state.get("place_right_hand_root_solve_from_grasp", state.get("right_hand_root_solve_from_grasp", True))
            ),
            "right_hand_comfort_reach_offset": list(
                state.get("place_right_hand_comfort_reach_offset", state.get("right_hand_comfort_reach_offset", [0.46, -0.16, 0.0]))
            ),
            "right_hand_final_pose_mode": str(
                state.get("place_right_hand_final_pose_mode", "pregrasp")
            ),
            "right_hand_rotation_mode": str(state.get("right_hand_rotation_mode", "natural")),
            "kimodo_walk_hand_pose": str(state.get("kimodo_walk_hand_pose", "rest")),
            "kimodo_walk_hand_template": str(
                state.get(
                    "kimodo_walk_hand_template",
                    "data/kimodo_motions/codex_mainchain_walk_hand_template_v1_constraints.json",
                )
            ),
            # The generated motion NPZ is the canonical cross-segment seed.
            # Manual Route exact inputs are fullbody constraints and cannot be
            # parsed as the legacy left-hand/right-hand/root2d triplet.
            "initial_pose_constraints_path": None,
            "initial_pose_frame_selector": "last",
            "initial_pose_motion_path": (
                None
                if config_bool(state.get("post_grasp_reverse_enabled", False))
                else state.get("approach_kimodo_npz")
            ),
            "ik_grasp_root_enabled": config_bool(state.get("place_ik_grasp_root_enabled", state.get("ik_grasp_root_enabled", True))),
            "ik_grasp_append_enabled": (
                config_bool(state.get("place_ik_grasp_append_enabled", False))
                or config_bool(state.get("roundtrip_enabled", False))
            ),
            "ik_grasp_kimodo_reach_hand": str(state.get("ik_grasp_kimodo_reach_hand", "right")),
            "ik_grasp_interpolation_frames": int(state.get("ik_grasp_interpolation_frames", 90)),
            "ik_grasp_hold_frames": int(state.get("ik_grasp_hold_frames", 30)),
            "ik_grasp_max_position_error_m": float(state.get("ik_grasp_max_position_error_m", 0.020)),
            "ik_grasp_max_rotation_error_deg": float(state.get("ik_grasp_max_rotation_error_deg", 5.0)),
            "ik_grasp_min_joint_margin_rad": float(state.get("ik_grasp_min_joint_margin_rad", 0.0)),
            "ik_root_table_clearance_m": float(
                state.get("place_ik_root_table_clearance_m", state.get("ik_root_table_clearance_m", 0.40))
            ),
            "ik_min_root_table_clearance_m": float(
                state.get(
                    "place_ik_min_root_table_clearance_m",
                    state.get("ik_min_root_table_clearance_m", state.get("ik_root_table_clearance_m", 0.40)),
                )
            ),
            "ik_max_yaw_facing_error_deg": float(state.get("ik_max_yaw_facing_error_deg", 25.0)),
            "ik_max_waist_roll_rad": float(state.get("ik_max_waist_roll_rad", 0.005)),
            "ik_max_waist_pitch_rad": float(state.get("ik_max_waist_pitch_rad", 0.45)),
            "ik_max_root_lowering_m": float(state.get("ik_max_root_lowering_m", 0.16)),
            "seed": place_seed,
            "kimodo_cfg_enabled": config_bool(state.get("kimodo_cfg_enabled", True)),
            "kimodo_text_cfg_weight": float(state.get("kimodo_text_cfg_weight", 2.0)),
            "kimodo_constraint_cfg_weight": float(state.get("kimodo_constraint_cfg_weight", 2.0)),
            "kimodo_diffusion_steps": int(state.get("kimodo_diffusion_steps", 100)),
        }
        custom_root_waypoints = state.get("place_root_waypoints_scene_xy")
        if custom_root_waypoints is not None:
            root_waypoints = custom_root_waypoints
        else:
            root_waypoints = self._compute_place_root_waypoints_scene_xy(state, runtime_scene_metadata_path)
        if root_waypoints:
            request_kwargs["root_waypoints_scene_xy"] = root_waypoints
        prompt_texts = state.get("place_prompt_texts")
        if prompt_texts:
            request_kwargs["prompt_texts"] = [str(text) for text in prompt_texts]
        prompt_num_frames = state.get("place_prompt_num_frames")
        if prompt_num_frames:
            request_kwargs["prompt_num_frames"] = [int(num_frames) for num_frames in prompt_num_frames]
        constraints_override_path = state.get("place_constraints_override_path")
        if constraints_override_path:
            request_kwargs["constraints_override_path"] = str(constraints_override_path)
        num_frames_override = state.get("place_num_frames_override")
        if num_frames_override is not None:
            request_kwargs["num_frames_override"] = int(num_frames_override)
        roundtrip_request_active = config_bool(state.get("roundtrip_enabled", False))
        logger.info(
            "Building place motion request: roundtrip_enabled={}, leg={}, "
            "approach_kimodo_npz={}, approach_motion_file={}.",
            roundtrip_request_active,
            state.get("roundtrip_leg"),
            state.get("approach_kimodo_npz"),
            state.get("approach_motion_file"),
        )
        if roundtrip_request_active:
            manual_place = self._build_roundtrip_manual_place_constraints(
                state,
                runtime_scene_metadata_path,
                root_waypoints=request_kwargs.get("root_waypoints_scene_xy", []),
            )
            if manual_place is not None:
                request_kwargs["constraints_override_path"] = manual_place["constraints_path"]
                request_kwargs["num_frames_override"] = int(manual_place["num_frames"])
                request_kwargs["root_waypoints_scene_xy"] = None
            else:
                raise RuntimeError(
                    "round-trip place planning requires Manual Route carry constraints; "
                    "refusing generic place fallback"
                )
        request_kwargs.update(self._pick_place_retry_root_jitter(int(state.get("retry_count", 0))))
        return request_kwargs

    def _pick_place_simulation_pause_active(self) -> bool:
        """Return true while motion 2 is pending without advancing simulation."""

        state = getattr(self, "_pick_place_sequence", None)
        if not isinstance(state, dict):
            return False
        if not config_bool(state.get("pause_simulation_during_place_planning", False)):
            return False
        # Never suspend a real robot's control loop. This is an exact MuJoCo
        # state freeze for offline closed-loop collection.
        if bool(getattr(self, "REAL", False)):
            return False
        if str(state.get("stage", "")) != "warmup_to_place":
            return False
        if state.get("place_error") is not None:
            return False

        ready_to_execute = bool(
            state.get("place_ready")
            and state.get("place_motion_file")
            and state.get("place_user_approved", True)
            and state.get("web_execution_enabled", True)
        )
        if ready_to_execute:
            if state.get("place_planning_pause_logged", False):
                state["place_planning_pause_finished_wall_time"] = time.time()
                elapsed = float(state["place_planning_pause_finished_wall_time"]) - float(
                    state.get("place_planning_pause_started_wall_time") or time.time()
                )
                current_sim_time = float(self.data.time) if hasattr(self, "data") else None
                frozen_sim_time = state.get("place_planning_pause_sim_time")
                if (
                    current_sim_time is not None
                    and frozen_sim_time is not None
                    and abs(current_sim_time - float(frozen_sim_time)) > 1.0e-12
                ):
                    raise RuntimeError(
                        "MuJoCo time advanced while a place reference was being "
                        "planned: "
                        f"{float(frozen_sim_time):.9f} -> {current_sim_time:.9f}"
                    )
                logger.info(
                    "Place-reference planning finished after {:.3f}s wall time; "
                    "resuming control with MuJoCo time unchanged at {}.",
                    elapsed,
                    current_sim_time,
                )
                state["place_planning_pause_logged"] = False
            return False

        if not state.get("place_planning_pause_logged", False):
            state["place_planning_pause_started_wall_time"] = time.time()
            state["place_planning_pause_sim_time"] = (
                float(self.data.time) if hasattr(self, "data") else None
            )
            state["place_planning_pause_timer"] = int(getattr(self, "timer", 0))
            state["place_planning_pause_motion_timer"] = int(
                getattr(self, "_motion_tracking_timer", 0)
            )
            state["place_planning_pause_logged"] = True
            logger.info(
                "Pausing MuJoCo advancement while the next place reference is generated: "
                "sim_time={}, timer={}, motion_timer={}.",
                state["place_planning_pause_sim_time"],
                state["place_planning_pause_timer"],
                state["place_planning_pause_motion_timer"],
            )
        return True
