"""Observation behavior for URCIRobot."""

from humanoidverse.deploy_gripper.urcirobot_components.common import *
from humanoidverse.deploy_gripper.urcirobot_components.common import (
    _keypoint_target_point_role,
    _resolve_numeric_config_array,
)


class ObservationMixin:
    def UpdateObs(self):
        profile_enabled = getattr(self, "_g1_observation_profile_enabled", None)
        if profile_enabled is None:
            profile_enabled = os.environ.get("G1_RUNTIME_PROFILE", "0").strip().lower() in {
                "1",
                "true",
                "yes",
                "on",
            }
            self._g1_observation_profile_enabled = profile_enabled
            self._g1_observation_profile_interval = max(
                1,
                int(os.environ.get("G1_RUNTIME_PROFILE_INTERVAL_STEPS", "250")),
            )
            self._g1_observation_profile_samples = {
                "get_state": [],
                "kick_motion_lib": [],
                "gripper_targets": [],
                "vla_controller": [],
                "obs_current": [],
                "obs_history": [],
            }
        with self._runtime_state_lock:
            stage_started = time.perf_counter()
            self.GetState()
            if profile_enabled:
                self._g1_observation_profile_samples["get_state"].append(
                    time.perf_counter() - stage_started
                )
            stage_started = time.perf_counter()
            self.KickMotionLib()
            if profile_enabled:
                self._g1_observation_profile_samples["kick_motion_lib"].append(
                    time.perf_counter() - stage_started
                )
            stage_started = time.perf_counter()
            self._update_gripper_control_targets()
            if profile_enabled:
                self._g1_observation_profile_samples["gripper_targets"].append(
                    time.perf_counter() - stage_started
                )
            controller = getattr(self, "_groot_spatial_vla_controller", None)
            stage_started = time.perf_counter()
            if controller is not None:
                controller.step(self)
            if profile_enabled:
                self._g1_observation_profile_samples["vla_controller"].append(
                    time.perf_counter() - stage_started
                )
            stage_started = time.perf_counter()
            self.UpdateObsWoHistory()
            if profile_enabled:
                self._g1_observation_profile_samples["obs_current"].append(
                    time.perf_counter() - stage_started
                )
            stage_started = time.perf_counter()
            self.UpdateObsForHistory()
            if profile_enabled:
                samples = self._g1_observation_profile_samples
                samples["obs_history"].append(time.perf_counter() - stage_started)
                if len(samples["get_state"]) >= self._g1_observation_profile_interval:
                    summary = {}
                    for name, values in samples.items():
                        array = np.asarray(values, dtype=np.float64) * 1e3
                        summary[name] = {
                            "mean_ms": round(float(array.mean()), 3),
                            "p50_ms": round(float(np.percentile(array, 50)), 3),
                            "p95_ms": round(float(np.percentile(array, 95)), 3),
                            "max_ms": round(float(array.max()), 3),
                        }
                        values.clear()
                    logger.info(
                        "G1_OBSERVATION_PROFILE {}",
                        json.dumps(summary, sort_keys=True),
                    )

    def _check_init(self):
        assert self.dt is not None, "dt is not set"
        assert self.dt>0 and self.dt < 0.1, "dt is not in the valid range"
        assert self.cfg is not None or not isinstance(self.cfg, OmegaConf), "cfg is not set"

        assert self.num_dofs is not None, "num_dofs is not set"
        # assert self.num_dofs == 23, "In policy level, only 23 dofs are supported for now"
        assert self.policy_kp is not None and type(self.policy_kp) == np.ndarray and self.policy_kp.shape == (self.num_dofs,), "policy_kp is not set"
        assert self.policy_kd is not None and type(self.policy_kd) == np.ndarray and self.policy_kd.shape == (self.num_dofs,), "policy_kd is not set"
        assert self.actuator_kp is not None and type(self.actuator_kp) == np.ndarray and self.actuator_kp.shape == (self.num_dofs,), "actuator_kp is not set"
        assert self.actuator_kd is not None and type(self.actuator_kd) == np.ndarray and self.actuator_kd.shape == (self.num_dofs,), "actuator_kd is not set"

        assert (self.dof_init_pose is not None and type(self.dof_init_pose) == np.ndarray and
                    self.dof_init_pose.shape == (self.num_dofs,)), "dof_init_pose is not set"

        assert self.tau_limit is not None and type(self.tau_limit) == np.ndarray and self.tau_limit.shape == (self.num_dofs,), "tau_limit is not set"

        assert self.BYPASS_ACT is not None, "BYPASS_ACT is not set"
        assert self.BYPASS_ACT in [True, False], "BYPASS_ACT is not a boolean, got {self.BYPASS_ACT}"

        if getattr(self, "wrist_reference_pid_enabled", False):
            count = int(self.wrist_reference_pid_ref_q.shape[0])
            assert count > 0, "wrist_reference_pid is enabled but no joints were resolved"
            assert self.wrist_reference_pid_kp.shape == (count,), "wrist_reference_pid_kp shape mismatch"
            assert self.wrist_reference_pid_ki.shape == (count,), "wrist_reference_pid_ki shape mismatch"
            assert self.wrist_reference_pid_kd.shape == (count,), "wrist_reference_pid_kd shape mismatch"
            assert self.wrist_reference_pid_integral_limit.shape == (count,), "wrist_reference_pid_integral_limit shape mismatch"

        assert self._pid_size > 0, "pid_size is not correctly set"

    def _make_init_pose(self):
        cfg_init_state = self.cfg.robot.init_state
        self.body_names = self.cfg.robot.body_names
        self.dof_names = self.cfg.robot.dof_names
        self.num_bodies = len(self.body_names)
        self.num_dofs = len(self.dof_names)
        # assert self.num_dofs == 23, "Only 23 dofs are supported for now"


        dof_init_pose = cfg_init_state.default_joint_angles
        dof_effort_limit_list = self.cfg.robot.dof_effort_limit_list

        self.dof_init_pose = np.array([dof_init_pose[name] for name in self.dof_names], dtype=np.float64)
        self.policy_effort_limit = np.array(dof_effort_limit_list, dtype=np.float64)

        self.policy_kp, self.policy_kd = resolve_control_gains_from_config(
            self.dof_names,
            self.cfg.robot.control.stiffness,
            self.cfg.robot.control.damping,
        )
        for i, name in enumerate(self.dof_names):
            logger.debug(
                f"Policy gain of joint {name} were defined, setting them to "
                f"{self.policy_kp[i]} and {self.policy_kd[i]}"
            )

        profile = resolve_actuator_profile(
            robot_type=self.cfg.robot.asset.robot_type,
            dof_names=self.dof_names,
            fallback_kp=self.policy_kp,
            fallback_kd=self.policy_kd,
            fallback_effort_limit=self.policy_effort_limit,
        )
        self.actuator_profile_source = profile.source
        self.actuator_match_exprs = profile.matched_exprs
        self.actuator_kp = profile.actuator_kp
        self.actuator_kd = profile.actuator_kd
        self.actuator_max_torque = profile.actuator_max_torque
        self.actuator_max_torque_speed = profile.actuator_max_torque_speed
        self.actuator_no_load_speed = profile.actuator_no_load_speed
        self.tau_limit = self.actuator_max_torque.copy()

        # Backward-compatible aliases for code paths that still expect self.kp/self.kd.
        self.kp = self.policy_kp
        self.kd = self.policy_kd
        self._initialize_extra_control()
        self._initialize_wrist_reference_pid()
        initial_motion_file = str(
            OmegaConf.select(self.cfg, "robot.motion.motion_file", default="") or ""
        ).strip()
        if initial_motion_file:
            # Startup motion-tracking clips do not pass through
            # replace_active_motion().  Load their omitted wrist/finger-space
            # references here as well, after extra control and wrist PID have
            # been initialized, so the physical wrist PD does not silently
            # fall back to its zero pose.
            self._load_active_motion_extra_dof_reference(initial_motion_file)
        self._initialize_pick_place_joint_pid()

        motion_lib = self.motion_libs[0] if len(self.motion_libs) > 0 else None
        if motion_lib is not None:
            # 获取第0帧的状态
            motion_times = torch.tensor(0.0, dtype=torch.float32)
            self.motion_ids = torch.zeros((1), dtype=torch.int32)
            motion_res = motion_lib.get_motion_state(self.motion_ids, motion_times)
        if USE_MOTION_LIB_INIT:
            # 从motion_lib的第0帧读取初始状态

            if motion_lib is not None:
                # 存储初始状态
                self.root_init_pos = motion_res["root_pos"].cpu().numpy().flatten()
                self.root_init_pos[2] += 0.05
                self.root_init_rot = motion_res["root_rot"].cpu().numpy().flatten()
                self.dof_init_pos = motion_res["dof_pos"].cpu().numpy().flatten()
                self.dof_init_vel = motion_res["dof_vel"].cpu().numpy().flatten()
                self.root_init_vel = motion_res["root_vel"].cpu().numpy().flatten()
                self.root_init_ang_vel = motion_res["root_ang_vel"].cpu().numpy().flatten()



    def _make_buffer(self):
        self.cmd: np.ndarray = np.array(self.cfg.deploy.defcmd)

        self.q = np.zeros(self.num_dofs)
        self.dq = np.zeros(self.num_dofs)
        self.quat = np.zeros(4)  # XYZW
        self.omega = np.zeros(3)
        self.gvec = np.zeros(3)
        self.rpy = np.zeros(3)

        self.act = np.zeros(self.num_dofs)

        obs_auxiliary = OmegaConf.select(self.cfg, "obs.obs_auxiliary", default={}) or {}
        self.only_actor_obs_auxiliary = {}
        if "history_actor" in obs_auxiliary:
            self.only_actor_obs_auxiliary["history_actor"] = obs_auxiliary["history_actor"]
        elif "short_history" in obs_auxiliary:
            self.only_actor_obs_auxiliary["short_history"] = obs_auxiliary["short_history"]
        self.history_handler = HistoryHandler(1, self.only_actor_obs_auxiliary, self.cfg.obs.obs_dims, self.device)

        self.motion_lib = None
        self.ref_init_yaw = np.zeros(1,dtype=np.float32)
        self.relyaw = np.zeros(1,dtype=np.float32)
        self._pending_auto_reset_reason = None
        self._force_stand_reference = False
        self.control_counter = torch.zeros(1, dtype=torch.int32)
        self.reasoning_time = torch.zeros(1, dtype=torch.float32)
        self.motion_advance_buffer = 0
        self._advance_enabled = False
        self._advance_interval_s = 0.0
        self._advance_interval_steps = 0
        self._advance_elapsed_steps = 0
        n_re = self.num_rigid_bodies_extend
        self.dif_joint_angles = torch.zeros(self.num_dofs, dtype=torch.float32)
        self.dif_joint_velocities = torch.zeros(self.num_dofs, dtype=torch.float32)
        self.dif_global_body_rot = torch.zeros(1, n_re, dtype=torch.float32)
        key_points = OmegaConf.select(self.cfg, "robot.motion.key_points", default=[])
        extend_body_names = [
            extend_config["joint_name"]
            for extend_config in OmegaConf.select(self.cfg, "robot.motion.extend_config", default=[])
        ]
        self.rigid_body_names_extend = list(self.body_names) + extend_body_names
        self.reference_override_entries = []
        self.reference_override_entries_by_name = {}
        self._reference_override_last_states = {}
        self.gripper_state_machine_entries = []
        self._gripper_state_machine_default_states = ("open", "open")
        self._gripper_state_machine_last_command = None
        self.rigid_body_name_to_extend_index = {
            name: idx for idx, name in enumerate(self.rigid_body_names_extend)
        }
        self._reference_override_future_stride_steps = int(
            OmegaConf.select(self.cfg, "deploy.reference_overrides.future_stride_steps", default=5)
        )
        self._initialize_reference_overrides()
        self._initialize_gripper_state_machine()
        self._initialize_post_motion_hand_sequence()
        self._initialize_pick_place_sequence()
        self._initialize_interactive_task_sequence()
        self.key_points_index = [self.rigid_body_names_extend.index(link) for link in key_points]
        n_key_points = len(self.key_points_index)
        future_ref_steps = OmegaConf.select(self.cfg, "obs.future_ref_steps", default=0)
        self._obs_global_ref_body_vel = torch.zeros(n_re * 3, dtype=torch.float32)
        self._obs_local_ref_rigid_body_vel = torch.zeros(n_re * 3, dtype=torch.float32)
        self._obs_future_dif_local_rigid_body_pos = torch.zeros(n_re * 3 * future_ref_steps, dtype=torch.float32)
        self._obs_future_local_ref_body_pos_extend = torch.zeros(n_re * 3 * future_ref_steps, dtype=torch.float32)
        self._obs_future_dif_local_key_pos = torch.zeros(n_key_points * 3 * future_ref_steps, dtype=torch.float32)
        self._obs_future_local_key_pos = torch.zeros(n_key_points * 3 * future_ref_steps, dtype=torch.float32)
        self._obs_future_local_key_rot = torch.zeros(n_key_points * 4 * future_ref_steps, dtype=torch.float32)
        self.local_body_rot = torch.zeros(1, n_re * 4, dtype=torch.float32)

        self._obs_local_ref_rigid_body_pos_relyaw = torch.zeros(n_re * 3, dtype=torch.float32)

        # Initialize observation variables to prevent AttributeError during Reset
        self._obs_dif_local_rigid_body_pos = torch.zeros(n_re * 3, dtype=torch.float32)
        self._obs_local_ref_rigid_body_pos = torch.zeros(n_re * 3, dtype=torch.float32)
        self._obs_local_ref_rigid_body_vel_relyaw = torch.zeros(n_re * 3, dtype=torch.float32)

        self._initialize_groot_spatial_rollout_recorder()
        # Data collection uses compiled SONIC/IK references.
        self._groot_spatial_vla_receding_v2_controller = None
        self._groot_spatial_vla_controller = None

        ...

    def _make_motionlib_from_config(self):
        """从配置中创建motion_libs，用于初始化阶段"""
        self.motion_len = self.cfg.obs.motion_len

        # 创建motion_libs列表
        self.motion_libs: List[Optional[MotionLibRobot]] = []

        # 从配置中获取motion_file信息
        if hasattr(self.cfg.robot.motion, 'motion_file') and self.cfg.robot.motion.motion_file:
            m_cfg = DictConfig({
                'motion_file': self.cfg.robot.motion.motion_file,
                'asset': self.cfg.robot.motion.asset,
                'extend_config': self.cfg.robot.motion.extend_config,
            })

            motion_lib = MotionLibRobot(m_cfg, num_envs=1, device='cpu')
            # motion_lib.load_motions(random_sample=False, start_idx=self.motion_start_idx)
            self.motion_libs.append(motion_lib)
            logger.info(f"Created motion_lib from config: {self.cfg.robot.motion.motion_file}")
        else:
            logger.warning("No motion_file found in config, motion_libs will be empty")

        logger.info(f"len(self.motion_libs): {len(self.motion_libs)}")

    def _make_motionlib(self, cfg_policies: List[URCIPolicyObs]):
        self.motion_len = self.cfg.obs.motion_len # an initial value

        # For all motion tracking policy, load the motion lib file
        self.motion_libs: List[Optional[MotionLibRobot]] = []

        for cfg_policy in cfg_policies:
            obs_cfg, policy_fn = cfg_policy
            if isinstance(obs_cfg, DictConfig):
                m_cfg = DictConfig({
                    'motion_file': obs_cfg.motion_file,
                    'asset': self.cfg.robot.motion.asset,
                    'extend_config': self.cfg.robot.motion.extend_config,
                })

                motion_lib = MotionLibRobot(m_cfg, num_envs=1, device='cpu')
                self.num_motions = motion_lib._num_unique_motions
                logger.info(f"DEBUG: num_motions = {self.num_motions}")
                motion_lib.load_motions(random_sample=False, start_idx=self.motion_start_idx)
                self.motion_libs.append(motion_lib)
            elif isinstance(obs_cfg, Callable):
                # self.motion_len = -1
                # pass
                self.motion_libs.append(None)
            else:
                raise ValueError(f"Invalid obs_cfg: {obs_cfg}")


        assert len(self.motion_libs) == len(cfg_policies), f"{len(self.motion_libs)=} != {len(cfg_policies)=}"
        logger.info(f"len(self.motion_libs): {len(self.motion_libs)}")
        # breakpoint()


    # ---- Save Motion System----

    # def _make_init_save_motion(self):
    #     save_dir = self.cfg.checkpoint.parent.parent / "motions"
    #     # os.makedirs(save_dir, exist_ok = True)

    #     self._save_motion_id = 0

    #     if hasattr(self.cfg, 'dump_motion_name'):
    #         raise NotImplementedError
    #         self.save_motion_dir = save_dir / (str(self.cfg.eval_timestamp) + "_" + self.cfg.dump_motion_name)
    #     else:
    #         self.save_motion_dir = save_dir / f"{self.cfg.env.config.save_note}_URCI_{type(self).__name__}_{self.cfg.eval_timestamp}"
    #     self.save_motion_dir.mkdir(parents=True, exist_ok=True)
    #     logger.info("Save Motion Dir: ", self.save_motion_dir)
    #     OmegaConf.save(self.cfg, self.save_motion_dir / "config.yaml")


    #     self._dof_axis = np.load('humanoidverse/utils/motion_lib/dof_axis.npy', allow_pickle=True)
    #     self._dof_axis = self._dof_axis.astype(np.float32)

    #     self.num_augment_joint = len(self.cfg.robot.motion.extend_config)
    #     self.motions_for_saving: Dict[str, List[np.ndarray]] = {'root_trans_offset':[], 'pose_aa':[], 'dof':[], 'root_rot':[], 'action':[], 'terminate':[],
    #                                 'root_lin_vel':[], 'root_ang_vel':[], 'dof_vel':[]}
    #     self.motion_times_buf = []

    #     # breakpoint()

    # def _get_motion_to_save(self)->Tuple[float, Dict[str, np.ndarray]]:
    #     raise NotImplementedError("Not implemented")

    # def TrySaveMotionStep(self):
    #     if self.save_motion:
    #         motion_time, motion_data = self._get_motion_to_save()
    #         self.motion_times_buf.append(motion_time)
    #         for key, value in motion_data.items():
    #             if not key in self.motions_for_saving.keys():
    #                 self.motions_for_saving[key] = []
    #                 assert isinstance(value, np.ndarray), f"key: {key} is not a np.ndarray"
    #             self.motions_for_saving[key].append(value)

    # def TrySaveMotionFile(self, pid: int):
    #     if self.save_motion:
    #         import joblib
    #         from termcolor import colored
    #         if self.motions_for_saving['root_trans_offset'] == []:
    #             return

    #         for k, v in self.motions_for_saving.items():
    #             self.motions_for_saving[k] = np.stack(v).astype(np.float32) # type: ignore

    #         self.motions_for_saving['motion_times'] = np.array(self.motion_times_buf, dtype=np.float32) # type: ignore

    #         dump_data = {}
    #         keys_to_save = self.motions_for_saving.keys()

    #         motion_key = f"motion{self._save_motion_id}"
    #         dump_data[motion_key] = {
    #             key: self.motions_for_saving[key] for key in keys_to_save
    #         }
    #         dump_data[motion_key]['fps'] = 1 / self.dt

    #         save_path = f'{self.save_motion_dir}/{self._save_motion_id}_pid{pid}_frame{len(self.motions_for_saving["dof"])}_{time.strftime("%Y%m%d_%H%M%S")}.pkl'
    #         joblib.dump(dump_data, save_path)

    #         logger.info(colored(f"Saved motion data to {save_path}", 'green'))

    #         self._save_motion_id += 1
    #         self.motions_for_saving = {'root_trans_offset':[], 'pose_aa':[], 'dof':[], 'root_rot':[], 'action':[], 'terminate':[],
    #                                     'root_lin_vel':[], 'root_ang_vel':[], 'dof_vel':[]}
    #         self.motion_times_buf = []
    #     ...

    def _update_init_state(self):
        if USE_MOTION_LIB_INIT and self.motion_lib is not None:
            motion_times = torch.tensor(0.0, dtype=torch.float32)
            motion_res = self.motion_lib.get_motion_state(self.motion_ids, motion_times)

            # 存储初始状态
            self.root_init_pos = motion_res["root_pos"].cpu().numpy().flatten()
            self.root_init_pos[2] +=0.05
            self.root_init_rot = motion_res["root_rot"].cpu().numpy().flatten()
            self.dof_init_pos = motion_res["dof_pos"].cpu().numpy().flatten()
            self.dof_init_vel = motion_res["dof_vel"].cpu().numpy().flatten()
            self.root_init_vel = motion_res["root_vel"].cpu().numpy().flatten()
            self.root_init_ang_vel = motion_res["root_ang_vel"].cpu().numpy().flatten()
    # --------------------------------------------


    ######################### Observations #########################
    def _get_obs_command_lin_vel(self):
        return np2torch(self.cmd[:2]).view(1, -1)

    def _get_obs_command_ang_vel(self):
        return np2torch(self.cmd[2:3]).view(1, -1)

    def _get_obs_actions(self,):
        return np2torch(self.act).view(1, -1)

    def _get_obs_base_pos_z(self,):
        # raise NotImplementedError("Not Implemented")
        return np2torch(self.pos[2:3]).view(1, -1)

    def _get_obs_feet_contact_force(self,):
        raise NotImplementedError("Not implemented")
        return self.data.contact.force[:, :].view(self.num_envs, -1)

    def _get_obs_reasoning_time(self,):
        return self.reasoning_time.view(1, -1)

    def _get_obs_control_counter(self,):
        return (self.control_counter.float() * self.dt).view(1, -1)

    def _get_obs_base_lin_vel(self,):
        return np2torch(self.vel).view(1, -1)

    def _get_obs_base_ang_vel(self,):
        return np2torch(self.omega).view(1, -1)

    def _get_obs_projected_gravity(self,):
        return np2torch(self.gvec).view(1, -1)

    def _get_obs_dof_pos(self,):
        return np2torch(self.q - self.dof_init_pose).view(1, -1)

    def _get_obs_dof_vel(self,):
        # print(f"dof_vel: mean:{self.dq.mean()}, std:{self.dq.std()}")
        return np2torch(self.dq).view(1, -1)

    def _get_obs_base_quat(self,):
        return np2torch(self.quat).view(1, -1)

    def _get_obs_base_ang_vel_noise(self,):
        return np2torch(self.omega).view(1, -1)

    def _get_obs_projected_gravity_noise(self,):
        return np2torch(self.gvec).view(1, -1)

    def _get_obs_dof_pos_noise(self,):
        return np2torch(self.q - self.dof_init_pose).view(1, -1)

    def _get_obs_dof_vel_noise(self,):
        return np2torch(self.dq).view(1, -1)

    def _get_obs_ref_motion_phase(self):
        # logger.info(f"Phase: {self.ref_motion_phase} | {self.motion_len}")
        return torch.tensor(self.ref_motion_phase).reshape(1,)

    def _get_obs_relyaw(self):
        return np2torch(self.relyaw).view(1, -1)

    def _get_obs_dif_joint_angles(self):
        # print(f"dif_joint_angles: mean:{self.dif_joint_angles.mean()}, std:{self.dif_joint_angles.std()}")
        return self.dif_joint_angles.view(1, -1)

    def _get_obs_dif_joint_velocities(self):
        # print(f"dif_joint_velocities: mean:{self.dif_joint_velocities.mean()}, std:{self.dif_joint_velocities.std()}")
        return self.dif_joint_velocities.view(1, -1)

    def _get_obs_global_ref_rigid_body_vel(self):
        # print(f"global_ref_body_vel: mean:{self._obs_global_ref_body_vel.mean()}, std:{self._obs_global_ref_body_vel.std()}")
        return self._obs_global_ref_body_vel.view(1, -1)

    def _get_obs_local_ref_rigid_body_vel(self):
        # print(f"local_ref_rigid_body_vel: mean:{self._obs_local_ref_rigid_body_vel.mean()}, std:{self._obs_local_ref_rigid_body_vel.std()}")
        return self._obs_local_ref_rigid_body_vel.view(1, -1)


    def _get_obs_local_ref_rigid_body_vel_relyaw(self):
        return self._obs_local_ref_rigid_body_vel_relyaw.view(1, -1)

    def _get_obs_dif_local_rigid_body_pos(self):
        return self._obs_dif_local_rigid_body_pos.view(1, -1)

    def _get_obs_local_ref_rigid_body_pos(self):
        return self._obs_local_ref_rigid_body_pos.view(1, -1)

    def _get_obs_future_local_ref_body_pos_extend(self):
        if self._deploy_use_transformer:
            return self._obs_future_local_ref_body_pos_extend.view(1, self._deploy_future_ref_steps, -1)
        else:
            return self._obs_future_local_ref_body_pos_extend.view(1, -1)

    def _get_obs_future_dif_local_rigid_body_pos(self):
        if self._deploy_use_transformer:
            return self._obs_future_dif_local_rigid_body_pos.view(1, self._deploy_future_ref_steps, -1)
        else:
            return self._obs_future_dif_local_rigid_body_pos.view(1, -1)

    def _get_obs_future_dif_local_key_pos(self):
        if self._deploy_use_transformer:
            return self._obs_future_dif_local_key_pos.view(1, self._deploy_future_ref_steps, -1)
        else:
            return self._obs_future_dif_local_key_pos.view(1, -1)

    def _get_obs_future_local_key_pos(self):
        if self._deploy_use_transformer:
            return self._obs_future_local_key_pos.view(1, self._deploy_future_ref_steps, -1)
        else:
            return self._obs_future_local_key_pos.view(1, -1)

    def _get_obs_future_local_key_rot(self):
        if self._deploy_use_transformer:
            return self._obs_future_local_key_rot.view(1, self._deploy_future_ref_steps, -1)
        else:
            return self._obs_future_local_key_rot.view(1, -1)

    def _get_obs_local_key_rot(self):
        return self.local_body_rot.view(1, -1, 4)[:, self.key_points_index, :].reshape(1, -1)

    def _get_obs_dif_global_body_rot(self):
        return self.dif_global_body_rot.view(1, -1)

    def _get_obs_history_dif_body_pos(self):
        return self.rigid_body_pos_extend.clone().reshape(1, -1)

    def _get_obs_history_body_pos(self):
        return self.rigid_body_pos_extend.clone().reshape(1, -1)


    def _get_obs_history_actor(self,):
        # obs_cfg_obs = self._obs_cfg_obs
        # assert "history_actor" in obs_cfg_obs.obs_auxiliary.keys()
        # history_config = obs_cfg_obs.obs_auxiliary['history_actor']
        # history_key_list = history_config.keys()
        # history_tensors = []
        # for key in sorted(history_config.keys()):
        #     history_length = history_config[key]
        #     history_tensor = self.history_handler.query(key)[:, :history_length]
        #     history_tensor = history_tensor.reshape(history_tensor.shape[0], -1)  # Shape: [4096, history_length*obs_dim]
        #     history_tensors.append(history_tensor)

        # # print("history_tensors:", {key: history_tensors[i].shape for i, key in enumerate(sorted(history_config.keys()))})
        # # breakpoint()
        # return torch.cat(history_tensors, dim=1).reshape(-1)
        history_items = self._deploy_history_actor_items
        assert history_items
        if self._deploy_use_transformer:
            transformer_history=[]
        else:
            history_tensors = []
        for key, history_length in history_items:
            history_tensor = self.history_handler.query(key)[:, :history_length]

            if key == "history_dif_body_pos":
                num_rigid_bodies = self.num_rigid_bodies_extend
                history_body_pos = history_tensor.view(1, history_length, -1, 3)
                history_body_pos_diff = history_body_pos - self.rigid_body_pos_extend.view(1, 1, -1, 3)
                heading_inv_rot = calc_heading_quat_inv(torch.from_numpy(self.quat).float().unsqueeze(0), w_last=True) #xyzw
                heading_inv_history = heading_inv_rot.unsqueeze(1).expand(-1, history_length * self.num_rigid_bodies_extend, -1).reshape(-1, 4)
                history_tensor = my_quat_rotate(heading_inv_history.view(-1, 4), history_body_pos_diff.view(-1, 3)).view(1, history_length, -1)
            if key == "history_body_pos":
                num_rigid_bodies = self.num_rigid_bodies_extend
                history_body_pos = history_tensor.view(1, -1, 3)
                history_body_pos_diff = history_body_pos - torch.from_numpy(self.pos).float().view(1, 1, 3)
                heading_inv_rot = calc_heading_quat_inv(torch.from_numpy(self.quat).float().unsqueeze(0), w_last=True) #xyzw
                heading_inv_history = heading_inv_rot.unsqueeze(1).expand(-1, history_length * self.num_rigid_bodies_extend, -1).reshape(-1, 4)
                history_tensor = my_quat_rotate(heading_inv_history.view(-1, 4), history_body_pos_diff.view(-1, 3)).view(1, history_length, -1)

            if self._deploy_use_transformer:
                history_tensor_transformer = history_tensor.clone()
                transformer_history.append(history_tensor_transformer)
            else:
                history_tensor = history_tensor.reshape(history_tensor.shape[0], -1)  # Shape: [4096, history_length*obs_dim]
                history_tensors.append(history_tensor)
        if self._deploy_use_transformer:
            return torch.cat(transformer_history, dim=2)
        else:
            return torch.cat(history_tensors, dim=1)

    def _get_obs_history_critic(self,):
        # obs_cfg_obs = self._obs_cfg_obs
        # assert "history_critic" in obs_cfg_obs.obs_auxiliary.keys()
        # history_config = obs_cfg_obs.obs_auxiliary['history_critic']
        # history_key_list = history_config.keys()
        # history_tensors = []
        # for key in sorted(history_config.keys()):
        #     history_length = history_config[key]
        #     history_tensor = self.history_handler.query(key)[:, :history_length]
        #     history_tensor = history_tensor.reshape(history_tensor.shape[0], -1)
        #     history_tensors.append(history_tensor)
        # return torch.cat(history_tensors, dim=1).reshape(-1)
        obs_cfg_obs = self._obs_cfg_obs
        assert "history_critic" in obs_cfg_obs.obs_auxiliary.keys()
        history_config = obs_cfg_obs.obs_auxiliary['history_critic']
        history_key_list = history_config.keys()
        # history_tensors = []
        if 'use_transformer' in self.cfg.env.config and self.cfg.env.config.use_transformer:
            transformer_history=[]
        else:
            history_tensors = []
        for key in sorted(history_config.keys()):
            history_length = history_config[key]
            history_tensor = self.history_handler.query(key)[:, :history_length]

            if key == "history_dif_body_pos":
                num_rigid_bodies = self.num_rigid_bodies_extend
                history_body_pos = history_tensor.view(1, history_length, -1, 3)
                history_body_pos_diff = history_body_pos - self.rigid_body_pos_extend.view(1, 1, -1, 3)
                heading_inv_rot = calc_heading_quat_inv(torch.from_numpy(self.quat).float().unsqueeze(0), w_last=True) #xyzw
                heading_inv_history = heading_inv_rot.unsqueeze(1).expand(-1, history_length * self.num_rigid_bodies_extend, -1).reshape(-1, 4)
                history_tensor = my_quat_rotate(heading_inv_history.view(-1, 4), history_body_pos_diff.view(-1, 3)).view(1, history_length, -1)
            if key == "history_body_pos":
                num_rigid_bodies = self.num_rigid_bodies_extend
                history_body_pos = history_tensor.view(1, -1, 3)
                history_body_pos_diff = history_body_pos - torch.from_numpy(self.pos).float().view(1, 1, 3)
                heading_inv_rot = calc_heading_quat_inv(torch.from_numpy(self.quat).float().unsqueeze(0), w_last=True) #xyzw
                heading_inv_history = heading_inv_rot.unsqueeze(1).expand(-1, history_length * self.num_rigid_bodies_extend, -1).reshape(-1, 4)
                history_tensor = my_quat_rotate(heading_inv_history.view(-1, 4), history_body_pos_diff.view(-1, 3)).view(1, history_length, -1)
            if 'use_transformer' in self.cfg.env.config and self.cfg.env.config.use_transformer:
                history_tensor_transformer = history_tensor.clone()
                transformer_history.append(history_tensor_transformer)
            else:
                history_tensor = history_tensor.reshape(history_tensor.shape[0], -1)  # Shape: [4096, history_length*obs_dim]
                history_tensors.append(history_tensor)
        if 'use_transformer' in self.cfg.env.config and self.cfg.env.config.use_transformer:
            return torch.cat(transformer_history, dim=2)
        else:
            return torch.cat(history_tensors, dim=1)
    matrix_to_quat_wxyz,
