"""MotionTracking behavior for URCIRobot."""

from humanoidverse.deploy_gripper.urcirobot_components.common import *
from humanoidverse.deploy_gripper.urcirobot_components.common import (
    _keypoint_target_point_role,
    _resolve_numeric_config_array,
)


class MotionTrackingMixin:
    def _reset_motion_warmup_state(self):
        warmup_cfg = OmegaConf.select(self.cfg, "deploy.motion_warmup", default=None)
        enabled = bool(
            self.is_motion_tracking
            and warmup_cfg is not None
            and warmup_cfg.get("enabled", False)
        )
        self._motion_tracking_timer = 0
        if not enabled:
            self._motion_warmup_active = False
            self._motion_warmup_steps = 0
            self._stand_reference_motion = None
            return

        duration_s = float(warmup_cfg.get("duration_s", 0.0))
        self._motion_warmup_steps = max(0, int(round(duration_s / self.dt)))
        self._motion_warmup_active = self._motion_warmup_steps > 0
        self._stand_reference_motion = None
        if self._motion_warmup_active:
            logger.info(
                "Motion warmup enabled: "
                f"holding default standing pose for {self._motion_warmup_steps} control steps "
                f"({self._motion_warmup_steps * self.dt:.2f}s) before tracking motion."
            )

    def _consume_motion_warmup(self) -> bool:
        if not self._motion_warmup_active:
            return False

        self._motion_warmup_steps -= 1
        if self._motion_warmup_steps <= 0:
            self._motion_warmup_active = False
            self._motion_tracking_timer = 0
            self.timer = 0
            self._stand_reference_motion = None
            self._kick_motion_res_counter = -1
            self._kick_motion_res_counter_advance = -1
            self._kick_motion_res_counter_multistep = -1
            self._kick_motion_res_counter_multistep_advance = -1
            self._reset_motion_advance_state()
            logger.info("Motion warmup completed. Starting Kimodo motion tracking from frame 0.")
        return True

    def _sync_extra_control_targets_after_reset(self):
        return

    def _reset_heading_yaw(self) -> float:
        if hasattr(self, "root_init_rot"):
            return wrap_to_pi_float(float(sRot.from_quat(np.asarray(self.root_init_rot)).as_euler("xyz")[2]))
        if hasattr(self, "ref_init_yaw"):
            return float(self.ref_init_yaw[0])
        if hasattr(self, "rpy"):
            return float(self.rpy[2])
        return 0.0

    def Reset(self):
        with self._runtime_state_lock:
            # self.TrySaveMotionFile()
            self._reset_extra_control_targets()
            self._reset()

            self.act[:] = 0
            self.history_handler.reset([0])
            self.timer: int = 0
            self._motion_tracking_timer = 0
            self.cmd: np.ndarray = np.array(self.cfg.deploy.defcmd)
            self.cmd[3] = self._reset_heading_yaw()
            self._sync_extra_control_targets_after_reset()
            self._reset_motion_warmup_state()
            self._reset_motion_advance_state()
            self._reference_future_handoff = None
            self._reset_gripper_state_machine()
            self._reset_post_motion_hand_sequence()
            self._reset_pick_place_sequence()
            self._reset_groot_spatial_rollout_recording()
            self._reset_wrist_reference_pid_state(clear_reference=True)
            self._reset_pick_place_joint_pid_state(clear_reference=True)
            controller = getattr(self, "_groot_spatial_vla_controller", None)
            if controller is not None:
                controller.reset()

            self.UpdateObs()

    def _apply_action(self, target_q):
        raise NotImplementedError("Not implemented")

    # @_prof_applyaction
    def ApplyAction(self, action):
        with self._runtime_state_lock:
            self.timer += 1
            in_warmup = self._consume_motion_warmup()
            force_stand_reference = bool(getattr(self, "_force_stand_reference", False))
            first_frame_stabilization = self._pick_place_motion_start_stabilization_active()
            frozen_reference_motion = getattr(self, "_frozen_reference_motion", None) is not None
            if in_warmup or force_stand_reference or first_frame_stabilization:
                if first_frame_stabilization:
                    self._motion_tracking_timer = 0
                self.motion_advance_buffer = 0
                self.control_counter[:] = 0
                self.reasoning_time[:] = 0.0
                self.ref_motion_phase = 0.0
            elif frozen_reference_motion:
                self.motion_advance_buffer = 0
                self.control_counter[:] = 0
                self.reasoning_time[:] = 0.0
            else:
                self._motion_tracking_timer += 1
                self._step_motion_advance_state()

            clipped_action = np.clip(action, -self.clip_action_limit, self.clip_action_limit)
            self.act = clipped_action
            action = clipped_action
            # logger.info(f"action: {action}")
            if "action_filt" in self.cfg.robot.control and self.cfg.robot.control.action_filt:
                action = torch.tensor(action)
                action = self.action_filter.filter(action)
                action = np.array(action)
            target_q = action * self.action_scale + self.dof_init_pose

            self._apply_action(target_q)



    def Obs(self)->Dict[str, np.ndarray]:
        if 'use_transformer' in self.cfg.env.config and self.cfg.env.config.use_transformer:
            return {'actor_obs_current': torch2np(self.obs_buf_dict['actor_obs_current']),
                    'actor_obs_past': torch2np(self.obs_buf_dict['actor_obs_past']),
                    'actor_obs_future': torch2np(self.obs_buf_dict['actor_obs_future'])}
        else:
            return {'actor_obs': torch2np(self.obs_buf_dict['actor_obs']).reshape(1, -1)}


    def _get_state(self):
        raise NotImplementedError("Not implemented")

    def GetState(self):
        self._get_state()


        if self.heading_cmd:
            self.cmd[2] = np.clip(0.5*wrap_to_pi_float(self.cmd[3] - self.rpy[2]), -1., 1.)

        if self.is_motion_tracking:
            if self._motion_warmup_active or self._pick_place_motion_start_stabilization_active():
                self.motion_time = 0.0
                self.ref_motion_phase = 0.0
            else:
                self.motion_time = self._motion_tracking_timer * self.dt
                self.ref_motion_phase = self.motion_time / self.motion_len
                # Pick/place continues running while the gripper closes after
                # the authored motion ends. Keep the phase observation at the
                # exact terminal frame; otherwise the policy sees phase > 1
                # and can drift even though MotionLib has saturated its pose.
                if self._should_hold_after_motion_end():
                    self.ref_motion_phase = clamp01(self.ref_motion_phase)
        self._update_interactive_task_sequence()
        self._update_pick_place_sequence()
        self._update_post_motion_hand_sequence()
        if getattr(self.cfg.deploy, "print_cmd", False):
            print("cmd: ", self.cmd, end='\r\b')


    def _cache_deploy_observation_contract(self) -> None:
        """Cache the immutable deployment observation ABI as plain Python."""

        self._deploy_use_transformer = bool(
            OmegaConf.select(self.cfg, "env.config.use_transformer", default=False)
        )
        self._deploy_future_ref_steps = int(
            OmegaConf.select(self.cfg, "obs.future_ref_steps", default=1)
        )
        tracking_diag_enabled = OmegaConf.select(
            self.cfg, "deploy.tracking_diagnostics.enabled", default=False
        )
        if isinstance(tracking_diag_enabled, str):
            tracking_diag_enabled = tracking_diag_enabled.strip().lower() in {
                "1",
                "true",
                "yes",
                "on",
            }
        self._deploy_tracking_diagnostics_enabled = bool(
            tracking_diag_enabled
        )
        self._deploy_tracking_diagnostics_interval_steps = max(
            1,
            int(
                OmegaConf.select(
                    self.cfg,
                    "deploy.tracking_diagnostics.interval_steps",
                    default=50,
                )
            ),
        )
        actor_keys = tuple(
            sorted(str(key) for key in self._obs_cfg_obs.obs_dict["actor_obs"])
        )
        self._deploy_actor_obs_keys = actor_keys
        self._deploy_actor_obs_spec = tuple(
            (
                key,
                key[:-4] if key.endswith("_raw") else key,
                float(
                    self._obs_cfg_obs.obs_scales[
                        key[:-4] if key.endswith("_raw") else key
                    ]
                ),
            )
            for key in actor_keys
        )
        self._deploy_history_obs_spec = tuple(
            (
                str(key),
                str(key)[:-4] if str(key).endswith("_raw") else str(key),
                float(
                    self.cfg.obs.obs_scales[
                        str(key)[:-4] if str(key).endswith("_raw") else str(key)
                    ]
                ),
            )
            for key in self.history_handler.history.keys()
        )
        history_actor = self._obs_cfg_obs.obs_auxiliary.get("history_actor")
        self._deploy_history_actor_items = (
            tuple(
                (str(key), int(history_actor[key]))
                for key in sorted(history_actor.keys())
            )
            if history_actor is not None
            else ()
        )

    def SetObsCfg(self, obs_cfg: ObsCfg):
        if isinstance(obs_cfg, DictConfig):
            self._obs_cfg_obs = obs_cfg
            self.motion_len = self._obs_cfg_obs.motion_len
        elif isinstance(obs_cfg, Callable):
            self._obs_cfg_obs = obs_cfg
            self.motion_len = -1
        else:
            raise NotImplementedError("Not implemented")

        # Deployment observation structure is immutable while one policy is
        # active. Materialize the OmegaConf-backed lists and scalar scales
        # once instead of resolving the same interpolation tree at 50 Hz.
        # Actor keys remain sorted exactly as before concatenation.
        if isinstance(self._obs_cfg_obs, DictConfig):
            self._cache_deploy_observation_contract()

        # self.act[:] = 0
        # self.history_handler.reset([0])
        # 确保motion_lib索引有效
        if len(self.motion_libs) > 0:
            # 如果只有一个motion_lib，始终使用索引0
            if len(self.motion_libs) == 1:
                self.motion_lib = self.motion_libs[0]
            else:
                # 如果有多个motion_lib，使用策略索引
                self.motion_lib = self.motion_libs[self._ref_pid]
        else:
            self.motion_lib = None

        if self.motion_lib is not None:
            self.motion_length = self.motion_lib.get_motion_length(self.motion_ids)
            self.motion_dt = self.motion_lib._motion_dt[self.motion_ids]
        else:
            self.motion_length = -1
            self.motion_dt = 0.0
        self.timer: int = 0
        self._motion_tracking_timer = 0
        self.cmd: np.ndarray = np.array(self.cfg.deploy.defcmd)
        self.cmd[3]=self.rpy[2]
        self._reset_motion_advance_state()
        self.ref_init_yaw[0] = self.rpy[2]
        if 'ref_motion_phase' in self.history_handler.history.keys():
            self.ref_motion_phase = 0.
            self.history_handler.history['ref_motion_phase']*=0
        self.KickMotionLib()
        # self.UpdateObsWoHistory() # Recompute obs with new _obs_cfg_obs
        ...

    def UpdateObsWoHistory(self):
        if not hasattr(self, "_deploy_actor_obs_spec"):
            self._cache_deploy_observation_contract()
        raw_obs: dict[str, torch.Tensor] = {}
        for _key, raw_key, scale in self._deploy_actor_obs_spec:
            if raw_key in raw_obs:
                continue
            getter = getattr(self, f"_get_obs_{raw_key}", None)
            if getter is None:
                raise KeyError(f"No deployment observation getter for '{raw_key}'")
            value = getter().clone()
            from humanoidverse.deploy_gripper.tracker_collection_disturbance import sensor_observation
            value = sensor_observation(self, raw_key, value)
            if scale != 1.0:
                value.mul_(scale)
            raw_obs[raw_key] = value

        self.obs_buf_dict_raw = {"actor_obs": raw_obs}
        obs_keys = self._deploy_actor_obs_keys
        if self._deploy_use_transformer:
            self.obs_buf_dict = {
                "actor_obs_current": torch.cat(
                    [raw_obs[key[:-4] if key.endswith("_raw") else key] for key in obs_keys if "history" not in key and "future" not in key],
                    dim=-1,
                ).unsqueeze(1),
                "actor_obs_past": torch.cat(
                    [raw_obs[key[:-4] if key.endswith("_raw") else key] for key in obs_keys if "history" in key],
                    dim=-1,
                ),
                "actor_obs_future": torch.cat(
                    [raw_obs[key[:-4] if key.endswith("_raw") else key] for key in obs_keys if "future" in key],
                    dim=-1,
                ),
            }
        else:
            actor_obs = torch.cat(
                [raw_obs[key[:-4] if key.endswith("_raw") else key] for key in obs_keys],
                dim=-1,
            )
            self.obs_buf_dict = {
                "actor_obs": torch.clip(
                    actor_obs, -self.clip_observations, self.clip_observations
                )
            }

    def UpdateObsForHistory(self):
        self.hist_obs_dict = {}
        for key, raw_key, scale in self._deploy_history_obs_spec:
            if raw_key not in self.hist_obs_dict:
                getter = getattr(self, f"_get_obs_{raw_key}", None)
                if getter is None:
                    raise KeyError(f"No deployment history getter for '{raw_key}'")
                value = getter().clone()
                from humanoidverse.deploy_gripper.tracker_collection_disturbance import sensor_observation
                value = sensor_observation(self, raw_key, value)
                if scale != 1.0:
                    value.mul_(scale)
                self.hist_obs_dict[raw_key] = value
            self.history_handler.add(key, self.hist_obs_dict[raw_key])

    _kick_motion_res_counter = -1
    _kick_motion_res_buffer: Optional[Dict[str, torch.Tensor]] = None
    def _current_motion_reference_time_s(self) -> float:
        reference_time = max(float(getattr(self, "_motion_tracking_timer", 0)) * float(self.dt), 0.0)
        if self._should_hold_after_motion_end() and float(getattr(self, "motion_len", 0.0)) > 0.0:
            reference_time = min(reference_time, float(self.motion_len))
        return reference_time

    def _advanced_motion_reference_time_s(self) -> float:
        reference_time = max(
            (
                float(getattr(self, "_motion_tracking_timer", 0))
                + float(getattr(self, "motion_advance_buffer", 0))
            )
            * float(self.dt),
            0.0,
        )
        if self._should_hold_after_motion_end() and float(getattr(self, "motion_len", 0.0)) > 0.0:
            reference_time = min(reference_time, float(self.motion_len))
        return reference_time

    def _kick_motion_res(self)->Dict[str, torch.Tensor]:
        if self._kick_motion_res_counter == self.timer:
            return self._kick_motion_res_buffer # type: ignore

        self._kick_motion_res_counter = self.timer

        if self._pick_place_motion_start_stabilization_active():
            self._kick_motion_res_buffer = self._get_pick_place_first_frame_motion()
        else:
            motion_times = torch.tensor(self._current_motion_reference_time_s(), dtype=torch.float32)
            self._kick_motion_res_buffer = self.motion_lib.get_motion_state(self.motion_ids, motion_times)

        return self._kick_motion_res_buffer

    def _make_stand_reference_motion(self, motion_res: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        if not self._motion_warmup_active and not getattr(self, "_force_stand_reference", False):
            return motion_res

        if self._stand_reference_motion is None:
            # Spatial-VLA evaluation resets the physical robot from frame 0 of
            # the selected dataset bootstrap motion.  Its stabilization target
            # must be that same frame.  Falling back to cfg.init_state here
            # puts the reference at the canonical world origin; the robot then
            # walks from the sampled scene spawn to (0, 0) before the first VLA
            # request, which is outside the training distribution.
            vla_bootstrap_frame0 = bool(
                getattr(
                    self,
                    "_groot_spatial_vla_stand_reference_from_motion_frame0",
                    False,
                )
            ) or config_bool(
                os.environ.get(
                    "GROOT_SPATIAL_VLA_STAND_REFERENCE_FROM_MOTION_FRAME0",
                    "false",
                )
            )
            if self._pick_place_aligned_stand_reference_active() or vla_bootstrap_frame0:
                stand_motion = {
                    key: value.clone() if torch.is_tensor(value) else value
                    for key, value in motion_res.items()
                }
                for key in ("root_vel", "root_ang_vel", "dof_vel", "body_vel", "body_ang_vel", "body_vel_t", "body_ang_vel_t"):
                    value = stand_motion.get(key)
                    if torch.is_tensor(value):
                        stand_motion[key] = torch.zeros_like(value)
                self._stand_reference_motion = stand_motion
                logger.info(
                    "Using active motion frame 0 as the aligned pre-switch stand reference "
                    "(root_pos={}, root_yaw={:.4f}).",
                    np.round(stand_motion["root_pos"].detach().cpu().numpy().reshape(-1)[:3], 4).tolist()
                    if torch.is_tensor(stand_motion.get("root_pos"))
                    else None,
                    float(
                        sRot.from_quat(
                            stand_motion["root_rot"].detach().cpu().numpy().reshape(-1)[:4]
                        ).as_euler("xyz")[2]
                    )
                    if torch.is_tensor(stand_motion.get("root_rot"))
                    else 0.0,
                )
            else:
                stand_motion = {
                    key: value.clone() if torch.is_tensor(value) else value
                    for key, value in motion_res.items()
                }

                root_pos = torch.tensor(self.cfg.robot.init_state.pos, dtype=torch.float32).view(1, 3)
                root_rot = torch.tensor(self.cfg.robot.init_state.rot, dtype=torch.float32).view(1, 4)
                dof_pos = torch.from_numpy(self.dof_init_pose).to(dtype=torch.float32).view(1, -1)
                if hasattr(self, "dof_names"):
                    dof_pos = dof_pos.clone()
                    for joint_name, joint_value in CHEST_WAIT_ARM_POSE.items():
                        if joint_name not in self.dof_names:
                            continue
                        dof_index = self.dof_names.index(joint_name)
                        dof_pos[0, dof_index] = float(joint_value)
                zeros3 = torch.zeros(1, 3, dtype=torch.float32)
                zeros_dof = torch.zeros_like(dof_pos)

                stand_motion["root_pos"] = root_pos
                stand_motion["root_rot"] = root_rot
                stand_motion["dof_pos"] = dof_pos
                stand_motion["root_vel"] = zeros3.clone()
                stand_motion["root_ang_vel"] = zeros3.clone()
                stand_motion["dof_vel"] = zeros_dof

                if self.motion_lib is None or getattr(self.motion_lib, "mesh_parsers", None) is None:
                    raise RuntimeError("Warmup standing reference requires motion_lib.mesh_parsers for forward kinematics.")

                mesh_parsers = self.motion_lib.mesh_parsers
                dof_axis = mesh_parsers.dof_axis.to(dtype=torch.float32)
                num_bodies = len(mesh_parsers.body_names)
                num_augment_joint = len(OmegaConf.select(self.cfg, "robot.motion.extend_config", default=[]))
                pose_aa = torch.zeros(1, 1, num_bodies + num_augment_joint, 3, dtype=torch.float32)
                root_rot_vec = torch.from_numpy(sRot.from_quat(root_rot.numpy()).as_rotvec()).to(dtype=torch.float32).view(1, 3)
                pose_aa[:, 0, 0, :] = root_rot_vec
                pose_aa[:, 0, 1 : 1 + dof_pos.shape[1], :] = dof_axis * dof_pos.view(-1, 1)
                fk_res = mesh_parsers.fk_batch(
                    pose_aa,
                    root_pos.view(1, 1, 3),
                    return_full=False,
                    dt=self.dt,
                )

                stand_motion["rg_pos"] = fk_res.global_translation.squeeze(0)
                stand_motion["rb_rot"] = fk_res.global_rotation.squeeze(0)
                stand_motion["body_vel"] = torch.zeros_like(stand_motion["rg_pos"])
                stand_motion["body_ang_vel"] = torch.zeros_like(stand_motion["rg_pos"])

                if hasattr(fk_res, "global_translation_extend"):
                    stand_motion["rg_pos_t"] = fk_res.global_translation_extend.squeeze(0)
                    stand_motion["rg_rot_t"] = fk_res.global_rotation_extend.squeeze(0)
                    stand_motion["body_vel_t"] = torch.zeros_like(stand_motion["rg_pos_t"])
                    stand_motion["body_ang_vel_t"] = torch.zeros_like(stand_motion["rg_pos_t"])
                else:
                    stand_motion["rg_pos_t"] = stand_motion["rg_pos"].clone()
                    stand_motion["rg_rot_t"] = stand_motion["rb_rot"].clone()
                    stand_motion["body_vel_t"] = stand_motion["body_vel"].clone()
                    stand_motion["body_ang_vel_t"] = stand_motion["body_ang_vel"].clone()

                self._stand_reference_motion = stand_motion

        stand_motion = {
            key: value.clone() if torch.is_tensor(value) else value
            for key, value in self._stand_reference_motion.items()
        }
        return stand_motion

    def _make_stand_reference_motion_multistep(self) -> Dict[str, torch.Tensor]:
        stand_motion = self._make_stand_reference_motion(self._kick_motion_res())
        future_steps = int(self._deploy_future_ref_steps)
        return {
            k: v.unsqueeze(1).repeat(1, future_steps, *([1] * (v.dim() - 1)))
            if torch.is_tensor(v) and v.dim() >= 1
            else v
            for k, v in stand_motion.items()
        }

    _kick_motion_res_counter_advance = -1
    _kick_motion_res_buffer_advance: Optional[Dict[str, torch.Tensor]] = None
    def kick_motion_res_advance(self) -> Dict[str, torch.Tensor]:
        if self._kick_motion_res_counter_advance == self.timer:
            return self._kick_motion_res_buffer_advance # type: ignore

        if self._pick_place_motion_start_stabilization_active():
            self._kick_motion_res_counter_advance = self.timer
            self._kick_motion_res_buffer_advance = self._get_pick_place_first_frame_motion()
            return self._kick_motion_res_buffer_advance

        if self._motion_warmup_active or getattr(self, "_force_stand_reference", False):
            self._kick_motion_res_counter_advance = self.timer
            self._kick_motion_res_buffer_advance = self._make_stand_reference_motion(self._kick_motion_res())
            return self._kick_motion_res_buffer_advance

        self._kick_motion_res_counter_advance = self.timer
        motion_times = torch.tensor(
            self._advanced_motion_reference_time_s(),
            dtype=torch.float32,
        )
        self._kick_motion_res_buffer_advance = self.motion_lib.get_motion_state(self.motion_ids, motion_times)
        return self._kick_motion_res_buffer_advance

    _kick_motion_res_counter_multistep = -1
    _kick_motion_res_multistep_buffer: Optional[Dict[str, torch.Tensor]] = None
    def kick_motion_res_multiplestep(self) -> Dict[str, torch.Tensor]:
        if self._kick_motion_res_counter_multistep == self.timer:
            return self._kick_motion_res_multistep_buffer # type: ignore
        if self._pick_place_motion_start_stabilization_active():
            self._kick_motion_res_counter_multistep = self.timer
            self._kick_motion_res_multistep_buffer = self._get_pick_place_first_frame_motion_multistep()
            return self._kick_motion_res_multistep_buffer
        if self._motion_warmup_active or getattr(self, "_force_stand_reference", False):
            self._kick_motion_res_counter_multistep = self.timer
            self._kick_motion_res_multistep_buffer = self._make_stand_reference_motion_multistep()
            return self._kick_motion_res_multistep_buffer
        self._kick_motion_res_counter_multistep = self.timer
        base_time = self._current_motion_reference_time_s()
        future_steps = int(self._deploy_future_ref_steps)
        motion_times = torch.tensor(
            [(base_time + i * self.dt) for i in range(future_steps)],
            dtype=torch.float32,
        )
        motion_ids = self.motion_ids.repeat(future_steps)
        motion = self.motion_lib.get_motion_state(motion_ids, motion_times)
        self._kick_motion_res_multistep_buffer = {k: v.unsqueeze(0) for k, v in motion.items()}
        return self._kick_motion_res_multistep_buffer

    _kick_motion_res_counter_multistep_advance = -1
    _kick_motion_res_multistep_buffer_advance: Optional[Dict[str, torch.Tensor]] = None
    def kick_motion_res_multiplestep_advance(self) -> Dict[str, torch.Tensor]:
        if self._kick_motion_res_counter_multistep_advance == self.timer:
            return self._kick_motion_res_multistep_buffer_advance # type: ignore

        if self._pick_place_motion_start_stabilization_active():
            self._kick_motion_res_counter_multistep_advance = self.timer
            self._kick_motion_res_multistep_buffer_advance = self._get_pick_place_first_frame_motion_multistep()
            return self._kick_motion_res_multistep_buffer_advance

        if self._motion_warmup_active or getattr(self, "_force_stand_reference", False):
            self._kick_motion_res_counter_multistep_advance = self.timer
            self._kick_motion_res_multistep_buffer_advance = self._make_stand_reference_motion_multistep()
            return self._kick_motion_res_multistep_buffer_advance

        self._kick_motion_res_counter_multistep_advance = self.timer
        future_steps = int(self._deploy_future_ref_steps)
        # Legacy fixed-window trackers were trained with references spaced by
        # five low-level ticks (100 ms).  The versioned receding-horizon v2
        # checkpoint declares a dense one-tick (20 ms) spacing instead.  Keep
        # the legacy value as the absence-default so old checkpoint configs
        # and the existing launcher remain byte-for-byte equivalent at runtime.
        stride_steps = int(
            OmegaConf.select(
                self.cfg,
                "obs.future_ref_stride_lowlevel_steps",
                default=5,
            )
        )
        if stride_steps <= 0:
            raise ValueError(
                "obs.future_ref_stride_lowlevel_steps must be positive; "
                f"got {stride_steps}"
            )
        i_values = torch.arange(
            0,
            future_steps * stride_steps,
            step=stride_steps,
            dtype=torch.float32,
        )
        base_time = self._advanced_motion_reference_time_s()
        motion_times = torch.clamp(base_time + i_values * self.dt, min=0.0)
        motion_ids = self.motion_ids.repeat(future_steps)
        motion = self.motion_lib.get_motion_state(motion_ids, motion_times)
        self._kick_motion_res_multistep_buffer_advance = {k: v.unsqueeze(0) for k, v in motion.items()}
        return self._kick_motion_res_multistep_buffer_advance

    def _sample_advance_interval_s(self) -> float:
        interval_range = OmegaConf.select(self.cfg, "domain_rand.advance_interval_s", default=None)
        if interval_range is None:
            return 0.0
        low, high = float(interval_range[0]), float(interval_range[1])
        if high <= low:
            return low
        if getattr(self, "_is_g1_hand", False):
            mean = float(OmegaConf.select(self.cfg, "deploy.motion_advance_sampling.mean_s", default=0.5 * (low + high)))
            std_default = max(1e-6, 0.18 * (high - low))
            std = float(OmegaConf.select(self.cfg, "deploy.motion_advance_sampling.std_s", default=std_default))
            mean = float(np.clip(mean, low, high))
            std = max(1e-6, float(std))
            value = mean
            for _ in range(4):
                value = float(np.random.normal(mean, std))
                if low <= value <= high:
                    return value
            return float(np.clip(value, low, high))
        return float(np.random.uniform(low, high))

    def _reset_motion_advance_state(self):
        self.motion_advance_buffer = 0
        self._advance_elapsed_steps = 0
        self._advance_enabled = bool(OmegaConf.select(self.cfg, "domain_rand.motion_time_advance", default=False))
        lowlevel_policy_abi = str(
            OmegaConf.select(self.cfg, "obs.lowlevel_policy_abi", default="")
        )
        if (
            lowlevel_policy_abi.startswith("g1_spatial_receding_horizon_v2")
            and self._advance_enabled
        ):
            raise ValueError(
                "V2 deployment requires motion_time_advance=false: the legacy "
                "stop/wait clock delays policy targets relative to the task/ref "
                "clock. Use run_g1_interactive_task_rollout_v2.sh or "
                "collect_g1_interactive_task_rollouts_v2.py."
            )
        if self._advance_enabled:
            self._advance_interval_s = self._sample_advance_interval_s()
            # Match training initialization: the first command is conditioned
            # on the interval sampled for the first command-update cycle.
            self.reasoning_time[:] = self._advance_interval_s
            self._advance_interval_steps = max(1, int(self._advance_interval_s / self.dt))
            if not getattr(self, "_motion_advance_sampling_logged", False):
                configured_support = list(OmegaConf.select(self.cfg, "domain_rand.advance_interval_s", default=[]))
                logger.info(
                    "Motion-time advance enabled: support_s={}, initial_interval_s={:.3f}, "
                    "initial_steps={}, sampling={}",
                    configured_support,
                    float(self._advance_interval_s),
                    int(self._advance_interval_steps),
                    "g1_centered_normal" if getattr(self, "_is_g1_hand", False) else "uniform",
                )
                self._motion_advance_sampling_logged = True
        else:
            self._advance_interval_s = 0.0
            self._advance_interval_steps = 0
            self.reasoning_time[:] = 0.0
        self.control_counter[:] = 0
        self._invalidate_motion_reference_cache()

    def _step_motion_advance_state(self):
        if not getattr(self, "_advance_enabled", False):
            self.motion_advance_buffer = 0
            self.control_counter[:] = 0
            self.reasoning_time[:] = 0.0
            return

        self._advance_elapsed_steps += 1
        self.motion_advance_buffer -= 1
        self.control_counter[:] += 1

        if self._advance_elapsed_steps >= self._advance_interval_steps:
            self._advance_elapsed_steps = 0
            self.motion_advance_buffer = -self._advance_interval_steps
            self.control_counter[:] = 0
            # The current command receives the interval that separated it from
            # the previous command. Only then is the next interval sampled.
            self.reasoning_time[:] = self._advance_interval_s
            self._advance_interval_s = self._sample_advance_interval_s()
            self._advance_interval_steps = max(1, int(self._advance_interval_s / self.dt))
            self._invalidate_motion_reference_cache()


    def _initialize_reference_overrides(self):
        overrides_cfg = OmegaConf.select(self.cfg, "deploy.reference_overrides", default=None)
        if overrides_cfg is None or not overrides_cfg.get("enabled", False):
            return

        for entry_index, entry_cfg in enumerate(overrides_cfg.get("entries", [])):
            if not bool(entry_cfg.get("enabled", True)):
                continue

            keypoint_name = str(entry_cfg.get("keypoint_name", "")).strip()
            if not keypoint_name:
                continue

            rigid_body_index = self.rigid_body_name_to_extend_index.get(keypoint_name)
            if rigid_body_index is None:
                logger.warning(
                    f"Reference override keypoint '{keypoint_name}' is not in rigid_body_names_extend; skipping."
                )
                continue

            entry_name = str(entry_cfg.get("name", "") or "").strip() or f"{keypoint_name}#{entry_index}"
            if entry_name in self.reference_override_entries_by_name:
                duplicate_name = entry_name
                entry_name = f"{entry_name}#{entry_index}"
                logger.warning(
                    f"Duplicate reference override name '{duplicate_name}' detected; renamed to '{entry_name}'."
                )

            entry = {
                "name": entry_name,
                "keypoint_name": keypoint_name,
                "rigid_body_index": rigid_body_index,
                "mode": str(entry_cfg.get("mode", "scene_grasp_pose")),
                "target_object_name": str(entry_cfg.get("target_object_name", "")),
                "replace_position": bool(entry_cfg.get("replace_position", True)),
                "replace_rotation": bool(entry_cfg.get("replace_rotation", False)),
                "use_live_object_pose": bool(entry_cfg.get("use_live_object_pose", True)),
                "position_source": str(entry_cfg.get("position_source", "grasp")),
                "position_local_offset": [
                    float(v) for v in entry_cfg.get("position_local_offset", [0.0, 0.0, 0.0])
                ],
                "position_offset_quaternion_source": str(
                    entry_cfg.get("position_offset_quaternion_source", "target")
                ),
                "rotation_quaternion_source": str(
                    entry_cfg.get("rotation_quaternion_source", "target")
                ),
                "rotation_offset_local_wxyz": [
                    float(v) for v in entry_cfg.get("rotation_offset_local_wxyz", [1.0, 0.0, 0.0, 0.0])
                ],
                "active_phase_start": float(entry_cfg.get("active_phase_start", 0.0)),
                "active_phase_end": float(entry_cfg.get("active_phase_end", 1.0)),
                "blend_phase": float(entry_cfg.get("blend_phase", 0.0)),
            }
            self.reference_override_entries.append(entry)
            self.reference_override_entries_by_name[entry["name"]] = entry
            self._reference_override_last_states[entry["name"]] = False

        if self.reference_override_entries:
            logger.info(
                "Reference overrides enabled for keypoints: "
                + ", ".join(entry["keypoint_name"] for entry in self.reference_override_entries)
            )

    def _reference_override_phase_for_future_step(self, future_step: int) -> float:
        if self.motion_len <= 1e-6:
            return float(getattr(self, "ref_motion_phase", 0.0))
        if self._pick_place_motion_start_stabilization_active():
            return 0.0
        stride_steps = max(1, int(getattr(self, "_reference_override_future_stride_steps", 5)))
        base_time = self._advanced_motion_reference_time_s()
        future_time = base_time + float(future_step) * stride_steps * self.dt
        return clamp01(future_time / self.motion_len)

    def _resolve_reference_override_pose(self, entry, *, future_step: Optional[int] = None):
        if entry["mode"] != "scene_grasp_pose":
            logger.warning(f"Unsupported reference override mode '{entry['mode']}', skipping.")
            return None

        if not hasattr(self, "get_reference_override_target"):
            return None

        target = self.get_reference_override_target(entry, future_step=future_step)
        if target is None:
            return None

        position_source = str(entry.get("position_source", "grasp")).lower()
        keypoint_name = str(entry.get("keypoint_name", "")).strip().lower()
        if keypoint_name in {"right_hand", "right_gripper_ee", "left_hand", "left_gripper_ee"}:
            point_role = "ee"
        elif keypoint_name in {"right_wrist_yaw_link", "left_wrist_yaw_link"}:
            point_role = "wrist"
        else:
            point_role = "center"
        world_position = resolve_target_world_position(
            target,
            position_source=position_source,
            point_role=point_role,
        )
        if world_position is None:
            if position_source == "approach":
                approach_fallback = target.get("approach_ee_world_position", target.get("approach_world_position"))
                if approach_fallback is not None:
                    world_position = np.asarray(approach_fallback, dtype=np.float64)
            if world_position is None:
                grasp_fallback = target.get("grasp_ee_world_position", target["grasp_world_position"])
                world_position = np.asarray(grasp_fallback, dtype=np.float64)

        if point_role == "ee":
            world_quat_wxyz = target.get("grasp_ee_world_quaternion_wxyz", target.get("grasp_world_quaternion_wxyz"))
        elif point_role == "wrist":
            world_quat_wxyz = target.get(
                "grasp_center_world_quaternion_wxyz",
                target.get("grasp_world_quaternion_wxyz"),
            )
        else:
            world_quat_wxyz = target.get(
                "grasp_center_world_quaternion_wxyz",
                target.get("grasp_world_quaternion_wxyz"),
            )
        target_pos = None
        target_rot = None

        if entry.get("replace_position", True):
            if np.linalg.norm(entry["position_local_offset"]) > 1e-12 and world_quat_wxyz is not None:
                offset_quat = rotation_source_quaternion(
                    world_quat_wxyz,
                    entry.get("position_offset_quaternion_source", "target"),
                )
                world_position = world_position + np.asarray(
                    rotate_vector_wxyz(offset_quat, entry["position_local_offset"]),
                    dtype=np.float64,
                )
            elif np.linalg.norm(entry["position_local_offset"]) > 1e-12:
                world_position = world_position + np.asarray(entry["position_local_offset"], dtype=np.float64)
            target_pos = torch.tensor(world_position, dtype=torch.float32)

        if entry.get("replace_rotation", False) and world_quat_wxyz is not None:
            target_quat_wxyz = rotation_source_quaternion(
                world_quat_wxyz,
                entry.get("rotation_quaternion_source", "target"),
            )
            target_quat_wxyz = transform_quaternion_wxyz(
                target_quat_wxyz,
                entry.get("rotation_offset_local_wxyz", [1.0, 0.0, 0.0, 0.0]),
            )
            target_quat_wxyz = quat_normalize_wxyz(target_quat_wxyz)
            target_rot = torch.tensor(
                [
                    float(target_quat_wxyz[1]),
                    float(target_quat_wxyz[2]),
                    float(target_quat_wxyz[3]),
                    float(target_quat_wxyz[0]),
                ],
                dtype=torch.float32,
            )

        return target_pos, target_rot

    def _apply_reference_overrides_to_current_refs(self, ref_body_pos_extend, ref_body_rot_extend, ref_body_pos_extend_advance):
        if not getattr(self, "reference_override_entries", None):
            return ref_body_pos_extend, ref_body_rot_extend, ref_body_pos_extend_advance

        phase = float(getattr(self, "ref_motion_phase", 0.0))
        for entry in self.reference_override_entries:
            blend = phase_blend_weight(
                phase,
                entry["active_phase_start"],
                entry["active_phase_end"],
                entry["blend_phase"],
            )
            active = blend > 0.0
            if self._reference_override_last_states.get(entry["name"]) != active:
                if active:
                    logger.info(
                        f"Reference override active: keypoint={entry['keypoint_name']}, "
                        f"phase={phase:.4f}, blend={blend:.3f}, mode={entry['mode']}"
                    )
                else:
                    logger.info(
                        f"Reference override inactive: keypoint={entry['keypoint_name']}, phase={phase:.4f}"
                    )
                self._reference_override_last_states[entry["name"]] = active

            if blend <= 0.0:
                continue

            override_pose = self._resolve_reference_override_pose(entry)
            if override_pose is None:
                continue
            target_pos, target_rot = override_pose
            rigid_body_index = entry["rigid_body_index"]
            blend_value = float(blend)

            if entry.get("replace_position", True) and target_pos is not None:
                target_pos = target_pos.to(dtype=ref_body_pos_extend.dtype, device=ref_body_pos_extend.device)
                ref_body_pos_extend[0, rigid_body_index] = (
                    ref_body_pos_extend[0, rigid_body_index] * (1.0 - blend_value)
                    + target_pos * blend_value
                )
                ref_body_pos_extend_advance[0, rigid_body_index] = (
                    ref_body_pos_extend_advance[0, rigid_body_index] * (1.0 - blend_value)
                    + target_pos * blend_value
                )

            if entry.get("replace_rotation", False) and target_rot is not None:
                target_rot = target_rot.to(dtype=ref_body_rot_extend.dtype, device=ref_body_rot_extend.device)
                blend_tensor = torch.tensor([[blend_value]], dtype=ref_body_rot_extend.dtype, device=ref_body_rot_extend.device)
                ref_body_rot_extend[0, rigid_body_index] = slerp(
                    ref_body_rot_extend[0, rigid_body_index].view(1, 4),
                    target_rot.view(1, 4),
                    blend_tensor,
                )[0]

        return ref_body_pos_extend, ref_body_rot_extend, ref_body_pos_extend_advance

    def _apply_reference_overrides_to_future_refs(self, future_ref_body_pos_extend, future_ref_body_pos_extend_advance, future_global_key_rot):
        if not getattr(self, "reference_override_entries", None):
            return future_ref_body_pos_extend, future_ref_body_pos_extend_advance, future_global_key_rot

        future_steps = int(future_ref_body_pos_extend.shape[1])
        for future_step in range(future_steps):
            phase = self._reference_override_phase_for_future_step(future_step)
            for entry in self.reference_override_entries:
                blend = phase_blend_weight(
                    phase,
                    entry["active_phase_start"],
                    entry["active_phase_end"],
                    entry["blend_phase"],
                )
                if blend <= 0.0:
                    continue

                override_pose = self._resolve_reference_override_pose(entry, future_step=future_step)
                if override_pose is None:
                    continue
                target_pos, target_rot = override_pose
                rigid_body_index = entry["rigid_body_index"]
                blend_value = float(blend)

                if entry.get("replace_position", True) and target_pos is not None:
                    target_pos = target_pos.to(dtype=future_ref_body_pos_extend.dtype, device=future_ref_body_pos_extend.device)
                    future_ref_body_pos_extend[0, future_step, rigid_body_index] = (
                        future_ref_body_pos_extend[0, future_step, rigid_body_index] * (1.0 - blend_value)
                        + target_pos * blend_value
                    )
                    future_ref_body_pos_extend_advance[0, future_step, rigid_body_index] = (
                        future_ref_body_pos_extend_advance[0, future_step, rigid_body_index] * (1.0 - blend_value)
                        + target_pos * blend_value
                    )

                if entry.get("replace_rotation", False) and target_rot is not None:
                    target_rot = target_rot.to(dtype=future_global_key_rot.dtype, device=future_global_key_rot.device)
                    blend_tensor = torch.tensor([[blend_value]], dtype=future_global_key_rot.dtype, device=future_global_key_rot.device)
                    future_global_key_rot[0, future_step, rigid_body_index] = slerp(
                        future_global_key_rot[0, future_step, rigid_body_index].view(1, 4),
                        target_rot.view(1, 4),
                        blend_tensor,
                    )[0]

        return future_ref_body_pos_extend, future_ref_body_pos_extend_advance, future_global_key_rot

    # @_prof_getmotion
    def KickMotionLib(self):
        # motion_time x motion lib -> ref state  for obs
        if self.motion_lib is None:
            return
        # Capture the policy input clock before ApplyAction advances physics.
        # Replay uses these scalars to distinguish input latency from tracking
        # error without retaining a second control/reference implementation.
        self._policy_reference_time_s = self._advanced_motion_reference_time_s()
        self._policy_current_reference_time_s = self._current_motion_reference_time_s()
        self._policy_observation_sim_time_s = float(
            getattr(getattr(self, "data", None), "time", float("nan"))
        )
        frozen_reference_motion = getattr(self, "_frozen_reference_motion", None)
        stand_reference_active = bool(self._motion_warmup_active or getattr(self, "_force_stand_reference", False))

        if frozen_reference_motion is not None:
            ref_root_pos = frozen_reference_motion.get("ref_root_pos")
            ref_root_rot = frozen_reference_motion.get("ref_root_rot")
            ref_joint_pos = frozen_reference_motion["ref_joint_pos"]
            ref_joint_vel = frozen_reference_motion["ref_joint_vel"]
            ref_body_vel_extend = frozen_reference_motion["ref_body_vel_extend"]
            ref_body_pos_extend = frozen_reference_motion["ref_body_pos_extend"]
            ref_body_rot_extend = frozen_reference_motion["ref_body_rot_extend"]
            ref_body_pos_extend_advance = frozen_reference_motion["ref_body_pos_extend_advance"]
        else:
            motion_res = self._make_stand_reference_motion(self._kick_motion_res())
            ref_root_pos = motion_res.get("root_pos")
            ref_root_rot = motion_res.get("root_rot")
            if stand_reference_active:
                motion_res_advance = self._make_stand_reference_motion(self._kick_motion_res())
            else:
                motion_res_advance = self.kick_motion_res_advance()
            ref_joint_pos = motion_res["dof_pos"] # [num_envs, num_dofs]
            ref_joint_vel = motion_res["dof_vel"] # [num_envs, num_dofs]
            ref_body_vel_extend = motion_res["body_vel_t"] # [num_envs, num_markers, 3]
            ref_body_pos_extend = motion_res["rg_pos_t"].clone()
            ref_body_rot_extend = motion_res["rg_rot_t"].clone()
            ref_body_pos_extend_advance = motion_res_advance["rg_pos_t"].clone()
            ref_body_pos_extend, ref_body_rot_extend, ref_body_pos_extend_advance = self._apply_reference_overrides_to_current_refs(
                ref_body_pos_extend,
                ref_body_rot_extend,
                ref_body_pos_extend_advance,
            )
            ref_body_pos_extend, ref_body_rot_extend, ref_body_pos_extend_advance = self._apply_pick_place_sequence_to_current_refs(
                ref_body_pos_extend,
                ref_body_rot_extend,
                ref_body_pos_extend_advance,
            )
            ref_body_pos_extend, ref_body_rot_extend, ref_body_pos_extend_advance = self._apply_post_motion_hand_sequence_to_current_refs(
                ref_body_pos_extend,
                ref_body_rot_extend,
                ref_body_pos_extend_advance,
            )
        ref_joint_pos, ref_joint_vel = self._apply_pick_place_lift_to_current_joint_refs(
            ref_joint_pos,
            ref_joint_vel,
        )
        self._update_wrist_reference_pid_targets(ref_joint_pos, ref_joint_vel, ref_body_rot_extend)
        # (Pdb) motion_res.keys()
        # dict_keys(['contact_mask', 'root_pos', 'root_rot', 'dof_pos', 'root_vel', 'root_ang_vel', 'dof_vel', 'motion_aa', 'motion_bodies', 'rg_pos', 'rb_rot', 'body_vel', 'body_ang_vel', 'rg_pos_t', 'rg_rot_t', 'body_vel_t', 'body_ang_vel_t'])

        current_yaw = self.rpy[2]
        self.relyaw = current_yaw - self.ref_init_yaw

        relyaw_heading_inv_quat = calc_yaw_heading_quat_inv(torch.from_numpy(self.relyaw).to(dtype=torch.float32).unsqueeze(0))
        relyaw_heading_inv_quat_expand = relyaw_heading_inv_quat.unsqueeze(1).expand(-1, self.num_rigid_bodies_extend, -1).reshape(-1, 4)

        heading_inv_rot = calc_heading_quat_inv(torch.from_numpy(self.quat).to(dtype=torch.float32).unsqueeze(0), w_last=True) #xyzw
        self.heading_inv_rot = heading_inv_rot
        # # expand to (B*num_rigid_bodies, 4) for fatser computation in jit
        heading_inv_rot_expand = heading_inv_rot.unsqueeze(1).expand(-1, self.num_rigid_bodies_extend, -1).reshape(-1, 4)

        if hasattr(self, "_rigid_body_rot_tensor"):
            if hasattr(self, "body_indices") and self.body_indices is not None:
                rigid_body_rot_extend = self._rigid_body_rot_tensor[self.body_indices]
            else:
                rigid_body_rot_extend = self._rigid_body_rot_tensor[1:]

            if hasattr(self, "extend_body_parent_ids") and hasattr(self, "extend_rot_xyzw"):
                extend_parent_rot = self._rigid_body_rot_tensor[self.extend_body_parent_ids]
                extend_local_rot = self.extend_rot_xyzw.reshape(-1, 4)
                if hasattr(self, "extend_curr_rot_correction_xyzw"):
                    extend_local_rot = quat_mul(
                        extend_local_rot,
                        self.extend_curr_rot_correction_xyzw.reshape(-1, 4),
                        w_last=True,
                    )
                extend_curr_rot = quat_mul(
                    extend_parent_rot.reshape(-1, 4),
                    extend_local_rot,
                    w_last=True,
                )
                rigid_body_rot_extend = torch.cat([rigid_body_rot_extend, extend_curr_rot], dim=0)

            self.rigid_body_rot_extend = rigid_body_rot_extend.unsqueeze(0)
        else:
            self.rigid_body_rot_extend = torch.zeros(1, self.num_rigid_bodies_extend, 4, dtype=torch.float32)
            self.rigid_body_rot_extend[..., 3] = 1.0
        local_body_rot_flat = quat_mul(
            heading_inv_rot_expand.view(-1, 4),
            self.rigid_body_rot_extend.view(-1, 4),
            w_last=True,
        )
        self.local_body_rot = local_body_rot_flat.view(1, -1)

        ref_body_ang_vel_extend = None
        if frozen_reference_motion is None:
            ref_body_ang_vel_extend = motion_res["body_ang_vel_t"]
        self.ref_root_pos = ref_root_pos.clone() if torch.is_tensor(ref_root_pos) else None
        self.ref_root_rot = ref_root_rot.clone() if torch.is_tensor(ref_root_rot) else None
        self.ref_joint_pos = ref_joint_pos.clone()
        self.ref_joint_vel = ref_joint_vel.clone()
        self.ref_body_rot_extend = ref_body_rot_extend.clone()
        self.ref_motion = ref_body_pos_extend
        root_pos = torch.from_numpy(self.pos).float()


        # ref_body_pos_extend 没有问题
        diff_body_pos_extend = ref_body_pos_extend - self.rigid_body_pos_extend
        diff_local_body_pos_extend = my_quat_rotate(heading_inv_rot_expand.view(-1, 4), diff_body_pos_extend.view(-1, 3))
        self._obs_dif_local_rigid_body_pos = diff_local_body_pos_extend.view(1, -1)
        diff_local_body_pos_track = diff_local_body_pos_extend.view(ref_body_pos_extend.shape) - ref_body_pos_extend[:, 0:1, :]

        q_err = quat_mul(
            ref_body_rot_extend,
            quat_conjugate(self.rigid_body_rot_extend, w_last=True),
            w_last=True,
        )
        q_err = q_err / (q_err.norm(dim=-1, keepdim=True) + 1e-8)
        cos_half_angle = torch.clamp(q_err[..., 3].abs(), -1.0 + 1e-7, 1.0 - 1e-7)
        self.dif_global_body_rot = 2.0 * torch.acos(cos_half_angle)

        global_body_pos = ref_body_pos_extend - root_pos.unsqueeze(0)
        local_body_pos = my_quat_rotate(heading_inv_rot_expand.view(-1, 4), global_body_pos.view(-1, 3))
        self._obs_local_ref_rigid_body_pos = local_body_pos.view(1, -1)

        global_ref_body_vel = ref_body_vel_extend.view(1, -1, 3)
        local_ref_rigid_body_vel_flat = my_quat_rotate(heading_inv_rot_expand.view(-1, 4), global_ref_body_vel.view(-1, 3))
        self._obs_local_ref_rigid_body_vel = local_ref_rigid_body_vel_flat.view(1, -1)

        ## diff compute - kinematic joint position
        self.dif_joint_angles = (ref_joint_pos - self.q).to(dtype=torch.float32).view(1, -1)
        ## diff compute - kinematic joint velocity
        self.dif_joint_velocities = (ref_joint_vel - self.dq).to(dtype=torch.float32).view(1, -1)
        if bool(self._deploy_tracking_diagnostics_enabled):
            if (
                int(getattr(self, "counter", 0))
                % self._deploy_tracking_diagnostics_interval_steps
                == 0
            ):
                body_err = torch.linalg.norm(diff_body_pos_extend.reshape(-1, 3), dim=-1)
                joint_err = torch.abs(self.dif_joint_angles.reshape(-1))
                max_joint_idx = int(torch.argmax(joint_err).item()) if joint_err.numel() > 0 else -1
                max_joint_name = (
                    str(self.dof_names[max_joint_idx])
                    if 0 <= max_joint_idx < len(getattr(self, "dof_names", []))
                    else f"dof_{max_joint_idx}"
                )
                state = getattr(self, "_pick_place_sequence", None)
                stage = str(state.get("stage", "")) if isinstance(state, dict) else ""
                logger.info(
                    "Tracking diagnostic: timer={}, motion_time={:.3f}, phase={:.4f}, stage={}, "
                    "root_err={:.4f}, body_err_mean={:.4f}, body_err_max={:.4f}, "
                    "joint_err_mean={:.4f}, joint_err_max={:.4f}({})",
                    int(getattr(self, "_motion_tracking_timer", getattr(self, "timer", 0))),
                    float(getattr(self, "motion_time", 0.0)),
                    float(getattr(self, "ref_motion_phase", 0.0)),
                    stage,
                    float(body_err[0].item()) if body_err.numel() > 0 else 0.0,
                    float(body_err.mean().item()) if body_err.numel() > 0 else 0.0,
                    float(body_err.max().item()) if body_err.numel() > 0 else 0.0,
                    float(joint_err.mean().item()) if joint_err.numel() > 0 else 0.0,
                    float(joint_err[max_joint_idx].item()) if max_joint_idx >= 0 else 0.0,
                    max_joint_name,
                )
        self._obs_global_ref_body_vel = global_ref_body_vel.view(1, -1) # (num_envs, num_rigid_bodies*3)
        self._obs_local_ref_rigid_body_vel = local_ref_rigid_body_vel_flat.view(1, -1) # (num_envs, num_rigid_bodies*3)
        self._obs_local_ref_rigid_body_vel_relyaw = my_quat_rotate(relyaw_heading_inv_quat_expand.view(-1, 4),
                                                                   global_ref_body_vel.view(-1, 3)).view(1, -1)

        should_store_latest_snapshot = (
            frozen_reference_motion is None
            and not stand_reference_active
        )
        future_ref_joint_pos = None
        future_ref_joint_vel = None
        future_ref_body_pos_extend = None
        future_ref_body_pos_extend_advance = None
        future_global_key_rot = None
        future_steps = int(self._deploy_future_ref_steps)
        # Once the receding-horizon v2 controller owns the low-level future
        # window, controller.step() below this method replaces all three
        # actor future tensors on the same control tick. Sampling and
        # transforming the legacy MotionLib future here is therefore dead
        # work. Keep the old path through stand stabilization and make the
        # optimization explicit/opt-in so v1 and data collection are
        # byte-for-byte unchanged.
        v2_owns_future_window = (
            config_bool(
                os.environ.get(
                    "GROOT_SPATIAL_V2_SKIP_UNUSED_MOTIONLIB_FUTURE",
                    "false",
                )
            )
            and getattr(
                self,
                "_groot_spatial_vla_receding_v2_controller",
                None,
            )
            is not None
            and bool(getattr(self, "_groot_spatial_vla_control_active", False))
        )
        if future_steps > 0 and not v2_owns_future_window:
            if frozen_reference_motion is not None:
                future_ref_joint_pos = frozen_reference_motion["future_ref_joint_pos"]
                future_ref_joint_vel = frozen_reference_motion["future_ref_joint_vel"]
                future_ref_body_pos_extend = frozen_reference_motion["future_ref_body_pos_extend"].clone()
                future_ref_body_pos_extend_advance = frozen_reference_motion["future_ref_body_pos_extend_advance"].clone()
                future_global_key_rot = frozen_reference_motion["future_global_key_rot"].clone()
            else:
                future_motion_res = self.kick_motion_res_multiplestep()
                future_motion_res_advance = self.kick_motion_res_multiplestep_advance()
                future_ref_joint_pos = future_motion_res["dof_pos"] # [num_envs, num_future_steps, num_dofs]
                future_ref_joint_vel = future_motion_res["dof_vel"] # [num_envs, num_future_steps, num_dofs]
                future_ref_body_pos_extend = future_motion_res["rg_pos_t"].clone() # [num_envs, num_future_steps, num_markers, 3]
                future_ref_body_pos_extend_advance = future_motion_res_advance["rg_pos_t"].clone()
                future_global_key_rot = future_motion_res_advance["rg_rot_t"].clone()
                (
                    future_ref_body_pos_extend,
                    future_ref_body_pos_extend_advance,
                    future_global_key_rot,
                ) = self._apply_reference_overrides_to_future_refs(
                    future_ref_body_pos_extend,
                    future_ref_body_pos_extend_advance,
                    future_global_key_rot,
                )
                (
                    future_ref_body_pos_extend,
                    future_ref_body_pos_extend_advance,
                    future_global_key_rot,
                ) = self._apply_pick_place_sequence_to_future_refs(
                    future_ref_body_pos_extend,
                    future_ref_body_pos_extend_advance,
                    future_global_key_rot,
                )
                (
                    future_ref_body_pos_extend,
                    future_ref_body_pos_extend_advance,
                    future_global_key_rot,
                ) = self._apply_post_motion_hand_sequence_to_future_refs(
                    future_ref_body_pos_extend,
                    future_ref_body_pos_extend_advance,
                    future_global_key_rot,
                )
                (
                    future_ref_joint_pos,
                    future_ref_joint_vel,
                    future_ref_body_pos_extend,
                    future_ref_body_pos_extend_advance,
                    future_global_key_rot,
                ) = self._apply_reference_future_handoff(
                    future_ref_joint_pos=future_ref_joint_pos,
                    future_ref_joint_vel=future_ref_joint_vel,
                    future_ref_body_pos_extend=future_ref_body_pos_extend,
                    future_ref_body_pos_extend_advance=(
                        future_ref_body_pos_extend_advance
                    ),
                    future_global_key_rot=future_global_key_rot,
                )

            future_ref_joint_pos, future_ref_joint_vel = self._apply_pick_place_lift_to_future_joint_refs(
                future_ref_joint_pos,
                future_ref_joint_vel,
            )

            self._obs_future_ref_dof_pos = future_ref_joint_pos.view(1, -1) # [num_envs, num_future_steps * num_dofs]
            self._obs_future_ref_dof_vel = future_ref_joint_vel.view(1, -1) # [num_envs, num_future_steps * num_dofs]
            future_ref_body_pos_extend = future_ref_body_pos_extend.view(1, -1, 3) # [num_envs, num_future_steps * num_markers, 3]
            future_ref_body_pos_extend_advance = future_ref_body_pos_extend_advance.view(1, -1, 3)
            future_global_ref_body_pos_extend = future_ref_body_pos_extend - root_pos.unsqueeze(0).unsqueeze(0)
            future_global_ref_body_pos_extend_advance = future_ref_body_pos_extend_advance - root_pos.unsqueeze(0).unsqueeze(0)

            if future_steps > 0:
                heading_inv_future = heading_inv_rot.unsqueeze(1).expand(-1, future_steps * self.num_rigid_bodies_extend, -1).reshape(-1, 4)
                future_local_ref_body_pos_flat = my_quat_rotate(heading_inv_future.view(-1, 4), future_global_ref_body_pos_extend.view(-1, 3))
                self._obs_future_local_ref_body_pos_extend = future_local_ref_body_pos_flat.view(1, -1) # (num_envs, num_rigid_bodies*3)
                future_local_ref_body_pos_flat_advance = my_quat_rotate(heading_inv_future.view(-1, 4), future_global_ref_body_pos_extend_advance.view(-1, 3))
                self._obs_future_local_key_pos = future_local_ref_body_pos_flat_advance.view(1, future_steps, -1, 3)
                self._obs_future_local_key_pos = self._obs_future_local_key_pos[..., self.key_points_index, :].reshape(1, -1)

                future_global_ref_body_rot_extend = future_global_key_rot.view(1, -1, 4)
                future_local_ref_body_rot_flat = quat_mul(
                    heading_inv_future.view(-1, 4),
                    future_global_ref_body_rot_extend.view(-1, 4),
                    w_last=True,
                )
                self._obs_future_local_key_rot = future_local_ref_body_rot_flat.view(1, future_steps, -1, 4)
                self._obs_future_local_key_rot = self._obs_future_local_key_rot[..., self.key_points_index, :].reshape(1, -1)

                future_dif_global_body_pos = future_ref_body_pos_extend.view(1, future_steps, -1, 3) - self.rigid_body_pos_extend.view(1, 1, -1, 3)
                future_dif_global_body_pos_advance = future_ref_body_pos_extend_advance.view(1, future_steps, -1, 3) - self.rigid_body_pos_extend.view(1, 1, -1, 3)
                heading_inv_future = heading_inv_rot.unsqueeze(1).expand(-1, future_steps * self.num_rigid_bodies_extend, -1).reshape(-1, 4)
                future_dif_local_body_pos = my_quat_rotate(heading_inv_future.view(-1, 4), future_dif_global_body_pos.view(-1, 3))
                self._obs_future_dif_local_rigid_body_pos = future_dif_local_body_pos.view(1, -1) # (num_envs, num_rigid_bodies*3)
                future_dif_local_body_pos_advance = my_quat_rotate(heading_inv_future.view(-1, 4), future_dif_global_body_pos_advance.view(-1, 3))
                self._obs_future_dif_local_key_pos = future_dif_local_body_pos_advance.view(1, future_steps, -1, 3)
                self._obs_future_dif_local_key_pos = self._obs_future_dif_local_key_pos[..., self.key_points_index, :].reshape(1, -1)

            if should_store_latest_snapshot:
                self._store_latest_reference_motion_snapshot(
                    ref_root_pos=ref_root_pos,
                    ref_root_rot=ref_root_rot,
                    ref_joint_pos=ref_joint_pos,
                    ref_joint_vel=ref_joint_vel,
                    ref_body_vel_extend=ref_body_vel_extend,
                    ref_body_pos_extend=ref_body_pos_extend,
                    ref_body_rot_extend=ref_body_rot_extend,
                    ref_body_pos_extend_advance=ref_body_pos_extend_advance,
                    future_ref_joint_pos=future_ref_joint_pos,
                    future_ref_joint_vel=future_ref_joint_vel,
                    future_ref_body_pos_extend=future_ref_body_pos_extend,
                    future_ref_body_pos_extend_advance=future_ref_body_pos_extend_advance,
                    future_global_key_rot=future_global_key_rot,
                )
        elif should_store_latest_snapshot and not v2_owns_future_window:
            self._store_latest_reference_motion_snapshot(
                ref_root_pos=ref_root_pos,
                ref_root_rot=ref_root_rot,
                ref_joint_pos=ref_joint_pos,
                ref_joint_vel=ref_joint_vel,
                ref_body_vel_extend=ref_body_vel_extend,
                ref_body_pos_extend=ref_body_pos_extend,
                ref_body_rot_extend=ref_body_rot_extend,
                ref_body_pos_extend_advance=ref_body_pos_extend_advance,
            )


        if self.counter % 5 == 0:
            # 累积数据到列表
            self.track_ref_accumulated['ref_dof_pos'].append(np.array(ref_joint_pos))
            self.track_ref_accumulated['ref_body_pos_extend'].append(np.array(ref_body_pos_extend))
            self.track_ref_accumulated['dof_pos'].append(np.array(self.q))
            self.track_ref_accumulated['body_pos_extend'].append(np.array(self.rigid_body_pos_extend))
            self.track_ref_accumulated['dif_local_rigid_body_pos'].append(np.array(diff_local_body_pos_track))
            self.track_ref_accumulated['counter'].append(int(self.counter / 5))
        self.counter += 1
        return

    # def save_batch(self, batch_num=None):
    #     """保存当前批次数据"""
    #     if batch_num is None:
    #         batch_num = len([f for f in os.listdir(self.save_dir) if f.startswith("batch_")])

    #     filename = os.path.join(self.save_dir, f"batch_{batch_num:04d}.npz")

    #     save_data = {}
    #     for key, value_list in self.track_ref_accumulated.items():
    #         if value_list:
    #             save_data[key] = np.array(value_list)

    #     np.savez(filename, **save_data)
    #     print(f"已保存批次 {batch_num} 到: {filename}")

    #     # 清空累积列表
    #     for key in self.track_ref_accumulated:
    #         self.track_ref_accumulated[key].clear()
