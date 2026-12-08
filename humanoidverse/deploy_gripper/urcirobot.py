"""Compatibility facade for the modular G1 gripper controller.

Public imports remain here; implementations live in urcirobot_components.
"""

from humanoidverse.deploy_gripper.urcirobot_components.common import *
from humanoidverse.deploy_gripper.urcirobot_components.common import (
    _keypoint_target_point_role,
    _resolve_numeric_config_array,
)
from humanoidverse.deploy_gripper.urcirobot_components.runtime_core import RuntimeCoreMixin
from humanoidverse.deploy_gripper.urcirobot_components.auxiliary_control import AuxiliaryControlMixin
from humanoidverse.deploy_gripper.urcirobot_components.gripper_control import GripperControlMixin
from humanoidverse.deploy_gripper.urcirobot_components.motion_requests import MotionRequestMixin
from humanoidverse.deploy_gripper.urcirobot_components.route_transitions import RouteTransitionMixin
from humanoidverse.deploy_gripper.urcirobot_components.segment_recovery import SegmentRecoveryMixin
from humanoidverse.deploy_gripper.urcirobot_components.motion_tracking_contract import MotionTrackingContractMixin
from humanoidverse.deploy_gripper.urcirobot_components.pick_place_setup import PickPlaceSetupMixin
from humanoidverse.deploy_gripper.urcirobot_components.pick_place_reference import PickPlaceReferenceMixin
from humanoidverse.deploy_gripper.urcirobot_components.task_manipulation import TaskManipulationMixin
from humanoidverse.deploy_gripper.urcirobot_components.interactive_task_sequence import InteractiveTaskSequenceMixin
from humanoidverse.deploy_gripper.urcirobot_components.pick_place_state_machine import PickPlaceStateMachineMixin
from humanoidverse.deploy_gripper.urcirobot_components.gripper_schedule import GripperScheduleMixin
from humanoidverse.deploy_gripper.urcirobot_components.motion_tracking import MotionTrackingMixin
from humanoidverse.deploy_gripper.urcirobot_components.rollout_recorder import RolloutRecorderMixin
from humanoidverse.deploy_gripper.urcirobot_components.observations import ObservationMixin


class URCIRobot(
    RuntimeCoreMixin,
    AuxiliaryControlMixin,
    GripperControlMixin,
    MotionRequestMixin,
    RouteTransitionMixin,
    SegmentRecoveryMixin,
    MotionTrackingContractMixin,
    PickPlaceSetupMixin,
    PickPlaceReferenceMixin,
    TaskManipulationMixin,
    InteractiveTaskSequenceMixin,
    PickPlaceStateMachineMixin,
    GripperScheduleMixin,
    MotionTrackingMixin,
    RolloutRecorderMixin,
    ObservationMixin,
):
    REAL: bool
    BYPASS_ACT: bool
    SWITCH_EMA: bool

    dt: float # big dt, not small dt
    clip_observations: float
    cfg: OmegaConf

    q: np.ndarray
    dq: np.ndarray
    # pos: np.ndarray
    # vel: np.ndarray
    quat: np.ndarray  # XYZW
    omega: np.ndarray
    gvec: np.ndarray
    rpy: np.ndarray

    act: np.ndarray

    _obs_cfg_obs: ObsCfg
    # _obs_cfg_obs: Optional[ObsCfg]=None
    _ref_pid = -2 # reference policy id
                    # Normal pid: (0,1,2,3)
                    # Special pid: (-2, -3, -4)
    _pid_size = -1

    def __init__(self, cfg: CfgType):
        self.BYPASS_ACT = cfg.deploy.BYPASS_ACT
        self.SWITCH_EMA = cfg.deploy.SWITCH_EMA
        self.counter = 0
        self.num_envs = 1
        self._runtime_state_lock = threading.RLock()
        self.track_ref_accumulated = {
            'ref_dof_pos': [],
            'ref_body_pos_extend': [],
            'dof_pos': [],
            'body_pos_extend': [],
            'dif_local_rigid_body_pos': [],
            'counter': []
        }
        # self.save_dir = 'logs/track_data_without_advance'
        # os.makedirs(self.save_dir, exist_ok=True)


        self.cfg: OmegaConf = cfg
        self._obs_cfg_obs = cfg.obs
        self.device: str = "cpu"
        self.dt: float = cfg.deploy.ctrl_dt
        robot_type_hint = " ".join(
            str(value or "")
            for value in (
                OmegaConf.select(cfg, "robot.asset.robot_type", default=""),
                OmegaConf.select(cfg, "robot.asset.xml_file", default=""),
                OmegaConf.select(cfg, "robot.motion.humanoid_type", default=""),
            )
        ).lower()
        self._is_g1_hand = "g1" in robot_type_hint
        self.timer: int = 0
        self._motion_tracking_timer: int = 0
        self._motion_warmup_active: bool = False
        self._motion_warmup_steps: int = 0
        self._stand_reference_motion: Optional[Dict[str, torch.Tensor]] = None
        self._frozen_reference_motion: Optional[Dict[str, torch.Tensor]] = None
        self._latest_reference_motion_snapshot: Optional[Dict[str, torch.Tensor]] = None
        self._reference_future_handoff: Optional[Dict[str, Any]] = None
        self._pick_place_first_frame_motion: Optional[Dict[str, torch.Tensor]] = None
        self.ref_root_pos: Optional[torch.Tensor] = None
        self.ref_root_rot: Optional[torch.Tensor] = None
        self.ref_joint_pos: Optional[torch.Tensor] = None
        self.ref_joint_vel: Optional[torch.Tensor] = None
        self.motion_start_idx: int = 0
        self.motion_libs: List[Optional[MotionLibRobot]] = []

        self.num_actions = cfg.robot.actions_dim
        self.heading_cmd = cfg.deploy.heading_cmd
        self.clip_action_limit: float = cfg.robot.control.action_clip_value
        self.clip_observations: float = cfg.env.config.normalization.clip_observations
        self.effort_limit = np.array(cfg.robot.dof_effort_limit_list)
        # num_rigid_bodies_extend = num_bodies + nums_extend_bodies (e.g. G1: 24+3=27, Adam: 24+3=27)
        num_bodies = OmegaConf.select(cfg, "robot.num_bodies", default=24)
        nums_extend_bodies = OmegaConf.select(cfg, "robot.motion.nums_extend_bodies", default=3)
        self.num_rigid_bodies_extend = num_bodies + nums_extend_bodies
        # self.action_scale: float = cfg.robot.control.action_scale
        if "action_filt" in cfg.robot.control and cfg.robot.control.action_filt:
            self.action_filter = ActionFilterButterTorch(lowcut=np.zeros(self.num_actions),
                                                        highcut=np.ones(self.num_actions) * cfg.robot.control.action_cutfreq,
                                                        sampling_rate=1./self.dt, num_joints=self.num_actions,
                                                        device=self.device)

        if cfg.log_task_name == "motion_tracking":
            self.is_motion_tracking = True
            # 在初始化时就创建motion_libs，而不是传入空列表
            self._make_motionlib_from_config()
        else:
            self.is_motion_tracking = False

        self._make_init_pose()
        self._make_buffer()
        self.action_scale = 0.25 * self.effort_limit / self.policy_kp
        self._validate_pure_motion_tracking_contract()
        # if 'save_motion' in cfg.env.config:
        #     self.save_motion = bool(cfg.env.config.save_motion)
        #     if self.save_motion: self._make_init_save_motion()
        # else:
        #     self.save_motion = False
