# Unified Robot Control Interface for HumanoidVerse
# Weiji Xie @ 2025.03.04

REAL       :bool    = False


import os
import sys
import faulthandler
import atexit
import multiprocessing as mp
import queue
import time
from pathlib import Path

import torch
import hydra
from hydra.utils import instantiate
from hydra.core.hydra_config import HydraConfig
from hydra.core.config_store import ConfigStore
from omegaconf import OmegaConf, ListConfig, DictConfig
from humanoidverse.utils.logging import HydraLoggerBridge
from humanoidverse.utils.helpers import parse_observation
from humanoidverse.deploy_gripper import URCIRobot, URCIPolicyObs, CfgType
from scipy.spatial.transform import Rotation as R
import logging
from utils.config_utils import *  # noqa: E402, F403
# add argparse arguments

from typing import Dict, Optional
from humanoidverse.utils.config_utils import *  # noqa: E402, F403
from loguru import logger


import onnxruntime as ort
import numpy as np
from utils.devtool import pdb_decorator

import threading
import imageio
import signal

faulthandler.enable()


def _build_onnx_session(checkpoint: Path, intra_op_threads: int, inter_op_threads: int):
    """Build the CPU ONNX session without importing the simulator in a worker."""
    session_options = ort.SessionOptions()
    session_options.intra_op_num_threads = max(1, int(intra_op_threads))
    session_options.inter_op_num_threads = max(1, int(inter_op_threads))
    session_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    session_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(
        str(checkpoint),
        sess_options=session_options,
        providers=["CPUExecutionProvider"],
    )
    return session, session.get_outputs()[0].name


def _onnx_policy_worker(
    checkpoint: str,
    input_queue,
    output_queue,
    ready_event,
    intra_op_threads: int,
    inter_op_threads: int,
):
    """Run low-level ONNX outside the MuJoCo/control process.

    The queues are deliberately latest-value queues. A stale low-level
    observation is less useful than the current one, and backlog would turn
    process isolation into an artificial control delay.
    """
    session, output_name = _build_onnx_session(
        Path(checkpoint), intra_op_threads, inter_op_threads
    )
    ready_event.set()
    while True:
        item = input_queue.get()
        if item is None:
            return
        obs_dict = item
        try:
            action = session.run([output_name], obs_dict)[0]
            while True:
                try:
                    output_queue.get_nowait()
                except queue.Empty:
                    break
            try:
                output_queue.put_nowait(action)
            except queue.Full:
                pass
        except Exception as exc:
            while True:
                try:
                    output_queue.get_nowait()
                except queue.Empty:
                    break
            try:
                output_queue.put_nowait(exc)
            except queue.Full:
                pass


def _has_display() -> bool:
    """Return whether an interactive display is likely available."""
    if sys.platform.startswith("linux"):
        return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    return True


@hydra.main(config_path="config", config_name="base_eval")
def main(override_config: OmegaConf):
    """
    Grammar:
    1. Single  Policy Method
        python humanoidverse/urci.py +simulator=mujoco +checkpoint=/path/to/checkpoint.onnx
        python humanoidverse/urci.py +simulator=real +checkpoint=/path/to/checkpoint.onnx
            simulator.config.sim.fps=500 simulator.config.sim.control_decimation=10
            robot.asset.xml_file="g1/g1_23dof_lock_wrist_phys_inertia.xml"
        $EVALMJC=_external_sin
        
    2. Multiple Policy Method
        export CKPTS="[/path/to/ckp1.onnx,/path/to/ckp2.onnx,/path/to/ckp3.onnx]"
        python humanoidverse/urci.py +simulator=mujoco +checkpoint=$CKPTS
        
        
        export CKPTS="[../logs/G1Loco/20250310_114838-v0CollNoDR-locomotion-g1_23dof_lock_wrist/exported/model_6300.onnx,../logs/MotionTracking/20250318_235021-TRe2_Guitar_TMF02_drtr2s-motion_tracking-g1_23dof_lock_wrist/exported/model_88900.onnx,_external_zero]"
        HYDRA_FULL_ERROR=1 python humanoidverse/urci.py +simulator=mujoco +checkpoint=$CKPTS
    
    """
    def on_press(key, robot):
        try:
            if hasattr(key, 'char'):
                if key.char == 'r' or key.char == 'R':
                    # Save video when R key is pressed
                    if hasattr(robot, 'is_recording') and robot.is_recording and hasattr(robot, '_video_buffer') and len(robot._video_buffer) > 0:
                        logger.info("Saving video on R key press...")
                        import time
                        model_path:Path = robot.cfg.checkpoint
                        model_id = model_path.stem.replace('model_', 'ckpt_')
                        video_path:Path = model_path.parent.parent / 'renderings' / model_id / f'video_{time.strftime("%Y%m%d_%H%M%S")}.mp4'
                        video_path.parent.mkdir(parents=True, exist_ok=True)
                        import imageio
                        imageio.mimsave(video_path, robot._video_buffer, fps=robot.fps, macro_block_size=robot.macro_block_size)
                        logger.info(f"Video saved to {video_path}")
                    else:
                        logger.warning("No video buffer available for saving")
        except AttributeError:
            pass

    def listen_for_keypress(robot):
        from pynput import keyboard

        with keyboard.Listener(on_press=lambda key: on_press(key, robot)) as listener:
            listener.join()

    def setup_logging():
    
        # logging to hydra log file
        hydra_log_path = os.path.join(HydraConfig.get().runtime.output_dir, "eval.log")
        logger.remove()
        logger.add(hydra_log_path, level="DEBUG")

        # Get log level from LOGURU_LEVEL environment variable or use INFO as default
        console_log_level = os.environ.get("LOGURU_LEVEL", "INFO").upper()
        logger.add(sys.stdout, level=console_log_level, colorize=True)

        logging.basicConfig(level=logging.DEBUG)
        logging.getLogger().addHandler(HydraLoggerBridge())

        os.chdir(hydra.utils.get_original_cwd())
        
    def setup_simulator(simulator_type):    
        # simulator_type = config.simulator['_target_'].split('.')[-1]
        # simulator_type = config.simulator.config.name
        
        if simulator_type == 'real':
            raise NotImplementedError("Real deployment is not implemented")
        elif simulator_type == 'mujoco':
            from humanoidverse.deploy_gripper.mujoco import MujocoRobot
            RobotCls = MujocoRobot
        else:
            raise NotImplementedError(f"Simulator type {simulator_type} not implemented")
        
        from humanoidverse.utils.helpers import pre_process_config
        import torch

        return RobotCls, pre_process_config, torch
        
    def setup_logging2(config: CfgType):
        eval_log_dir = Path(config.eval_log_dir)
        eval_log_dir.mkdir(parents=True, exist_ok=True)

        logger.info(f"Saving eval logs to {eval_log_dir}")
        with open(eval_log_dir / "config.yaml", "w") as file:
            OmegaConf.save(config, file)

    def load_policy(config: CfgType, checkpoint: Path):
        assert checkpoint.suffix == '.onnx', f"File {checkpoint} is not a .onnx file."

        # The low-level controller runs on CPU while the VLA server owns the
        # policy GPU. Keep ORT's thread pool bounded so it cannot starve the
        # simulator, image preprocessing, or the VLA RPC/CUDA submit thread.
        intra_op_threads = max(1, int(os.environ.get("GROOT_LOWLEVEL_ORT_INTRA_OP_THREADS", "8")))
        inter_op_threads = max(1, int(os.environ.get("GROOT_LOWLEVEL_ORT_INTER_OP_THREADS", "1")))
        use_worker = os.environ.get("GROOT_LOWLEVEL_ORT_ASYNC", "0").strip().lower() in {"1", "true", "yes", "on"}
        logger.info(
            "Loading low-level ONNX on CPU with ORT threads: "
            f"intra_op={intra_op_threads}, inter_op={inter_op_threads}, mode=sequential, "
            f"async_worker={use_worker}"
        )
        if use_worker:
            ctx = mp.get_context("spawn")
            input_queue = ctx.Queue(maxsize=1)
            output_queue = ctx.Queue(maxsize=1)
            ready_event = ctx.Event()
            worker = ctx.Process(
                target=_onnx_policy_worker,
                args=(str(checkpoint), input_queue, output_queue, ready_event, intra_op_threads, inter_op_threads),
                name="g1-lowlevel-onnx", daemon=True,
            )
            worker.start()
            if not ready_event.wait(timeout=60.0):
                worker.terminate()
                worker.join(timeout=5.0)
                raise RuntimeError("Timed out waiting for low-level ONNX worker")
            latest_action = None
            first_action = True

            def policy_fn(obs_dict: Dict[str, np.ndarray]) -> np.ndarray:
                nonlocal latest_action, first_action
                while True:
                    try:
                        input_queue.get_nowait()
                    except queue.Empty:
                        break
                try:
                    input_queue.put_nowait(obs_dict)
                except queue.Full:
                    pass
                if first_action:
                    deadline = time.monotonic() + 10.0
                    while latest_action is None and time.monotonic() < deadline:
                        try:
                            result = output_queue.get(timeout=0.05)
                        except queue.Empty:
                            continue
                        if isinstance(result, Exception):
                            raise result
                        latest_action = result
                    if latest_action is None:
                        raise RuntimeError("Timed out waiting for low-level ONNX action")
                    first_action = False
                else:
                    while True:
                        try:
                            result = output_queue.get_nowait()
                        except queue.Empty:
                            break
                        if isinstance(result, Exception):
                            raise result
                        latest_action = result
                return latest_action

            def close_worker() -> None:
                if worker.is_alive():
                    try:
                        input_queue.put_nowait(None)
                    except queue.Full:
                        pass
                    worker.join(timeout=2.0)
                if worker.is_alive():
                    worker.terminate()
                    worker.join(timeout=2.0)
                input_queue.close()
                output_queue.close()

            atexit.register(close_worker)
            return policy_fn

        session, output_name = _build_onnx_session(checkpoint, intra_op_threads, inter_op_threads)

        # actor_dim = config.robot.algo_obs_dim_dict['actor_obs']
        # action_dim = config.env.config.robot.actions_dim

        # input_name = session.get_inputs()[0].name
        output_name = session.get_outputs()[0].name
        
        # example_input = np.random.randn(1, actor_dim).astype(np.float32)
        # try_inferr = session.run([output_name], {input_name: example_input})
        # assert try_inferr[0].shape == (1, action_dim), f"Action shape {try_inferr[0].shape} does not match expected shape (1, {action_dim})."
        
        def policy_fn(obs_dict: Dict[str, np.ndarray]) -> np.ndarray:
            # assert obs.shape == (1, actor_dim), f"Observation shape {obs.shape} does not match expected shape (1, {actor_dim})."
            result = session.run([output_name], obs_dict)
            # obs = obs_dict[input_name]
            # result = session.run([output_name], {input_name: obs_dict})
            # result = session.run([output_name], {input_name: obs})
            return result[0]
                
        return policy_fn
        
    def get_policy_obs(config: CfgType)->URCIPolicyObs:
        ckpt: Path = config.checkpoint
        
        if ckpt.name.startswith('_external'):
            from humanoidverse.deploy.external import GetExternalPolicy
            return GetExternalPolicy(ckpt.name, config)
        else: # Internal ckpt
            return (config.obs, load_policy(config, ckpt))
        ...
        
    def load_raw_ckpt_config(path: str, override_config: CfgType):
            
        
        
        if path.startswith('_external'):
            config_path = Path("humanoidverse/config/deploy/external.yaml")
            checkpoint = Path(f"logs/External/{path}/{path}")
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
        else:
            checkpoint = Path(path)
            config_path = checkpoint.parent / "config.yaml"
            
            if not config_path.exists():
                config_path = checkpoint.parent.parent / "config.yaml"
                if not config_path.exists():
                    logger.error(f"Could not find config path: {config_path}")
                    raise NotImplementedError("Not implemented")

        logger.info(f"Loading training config file from {config_path}")
        with open(config_path) as file:
            train_config = OmegaConf.load(file)

        config = merge_training_and_runtime_config(train_config, override_config)
        gain_source = OmegaConf.select(
            config, "deploy.policy_control_gains_source", default="runtime"
        )
        logger.info(
            "Policy control gains source: {} (checkpoint config: {})",
            gain_source,
            config_path,
        )
                
        try:    
            ckpt_num = path.split('/')[-1].split('_')[-1].split('.')[0]
        except:
            ckpt_num = -1
        OmegaConf.set_struct(config, False)
        config.checkpoint = checkpoint
        config.env.config.save_rendering_dir = str(checkpoint.parent / "renderings" / f"ckpt_{ckpt_num}")
        config.env.config.ckpt_dir = str(checkpoint.parent) # commented out for now, might need it back to save motion
        return config
    
        ...
    
    def check_compatibility_config_robot(main_cfg: CfgType, sub_cfg: CfgType):
        """
        递归检查 robot 配置的兼容性（跳过 robot.motion.motion_file）
        """
        def _check_compatibility(main_node, sub_node, path="robot"):
            # 跳过 robot.motion.motion_file
            if path == "robot.motion.motion_file" or path == "robot.asset.urdf_file":
                return

            # 基本类型直接比较
            if not (isinstance(main_node, (dict, list, DictConfig, ListConfig))):
                if main_node != sub_node:
                    raise ValueError(f"Mismatch at {path}: {main_node} != {sub_node}")
                return

            # 字典类型递归检查
            if isinstance(main_node, (dict, DictConfig)):
                if isinstance(main_node, DictConfig):
                    main_node = OmegaConf.to_container(main_node, resolve=True)  # 转换为普通字典
                    sub_node = OmegaConf.to_container(sub_node, resolve=True) if sub_node is not None else {}
                
                for key in main_node:
                    if key not in sub_node:
                        raise ValueError(f"Missing key at {path}.{key}")
                    _check_compatibility(main_node[key], sub_node[key], f"{path}.{key}")

            # 列表类型逐元素检查
            elif isinstance(main_node, (list, ListConfig)):
                if isinstance(main_node, ListConfig):
                    main_node = OmegaConf.to_container(main_node, resolve=True)
                    sub_node = OmegaConf.to_container(sub_node, resolve=True) if sub_node is not None else []
                
                if len(main_node) != len(sub_node):
                    raise ValueError(f"List length mismatch at {path}: {len(main_node)} vs {len(sub_node)}")
                
                for i, (m_item, s_item) in enumerate(zip(main_node, sub_node)):
                    _check_compatibility(m_item, s_item, f"{path}[{i}]")

        # 从 robot 根节点开始检查
        _check_compatibility(
            main_cfg.robot,
            sub_cfg.robot,
            path="robot"
        )
                
    def check_compatibility_config_obs(main_cfg: CfgType, sub_cfg: CfgType):
        # Helper function to convert list of dicts to a single dict
        def list_of_dicts_to_dict(list_of_dicts):
            result = {}
            for d in list_of_dicts:
                if len(d) != 1:
                    raise ValueError("Each item in obs_dims should be a dict with exactly one key-value pair")
                key = list(d.keys())[0]
                value = d[key]
                result[key] = value
            return result

        # Convert list of dicts to a single dict for both main and sub configs
        main_obs_dims = list_of_dicts_to_dict(main_cfg.obs.obs_dims)
        sub_obs_dims = list_of_dicts_to_dict(sub_cfg.obs.obs_dims)

        # Check obs_auxiliary: template must fully contain sub-config's obs_auxiliary
        for key in sub_cfg.obs.obs_auxiliary:
            if key not in main_cfg.obs.obs_auxiliary:
                raise ValueError(f"obs_auxiliary key {key} in sub-config is missing in main config")
            
            # Recursive check for nested dictionaries in obs_auxiliary
            def recursive_check(main_aux, sub_aux, path):
                for sub_key in sub_aux:
                    if sub_key not in main_aux:
                        raise ValueError(f"obs_auxiliary key {path}{sub_key} in sub-config is missing in main config")
                    if isinstance(sub_aux[sub_key], dict):
                        recursive_check(main_aux[sub_key], sub_aux[sub_key], f"{path}{sub_key}.")
                    else:
                        if main_aux[sub_key] != sub_aux[sub_key]:
                            raise ValueError(f"Mismatch in obs_auxiliary for key {path}{sub_key}: {main_aux[sub_key]} != {sub_aux[sub_key]}")
            
            recursive_check(main_cfg.obs.obs_auxiliary[key], sub_cfg.obs.obs_auxiliary[key], f"{key}.")

        # Check obs_scales: same name, same scale
        for key, value in sub_cfg.obs.obs_scales.items():
            if key not in main_cfg.obs.obs_scales:
                raise ValueError(f"obs_scales key {key} in sub-config is missing in main config")
            if main_cfg.obs.obs_scales[key] != value:
                raise ValueError(f"Mismatch in obs_scales for key {key}: {main_cfg.obs.obs_scales[key]} != {value}")

        # Check noise_scales: template must contain all sub-config's noise_scales and set them to 0
        for key in sub_cfg.obs.noise_scales:
            if key not in main_cfg.obs.noise_scales:
                raise ValueError(f"noise_scales key {key} in sub-config is missing in main config")
            main_cfg.obs.noise_scales[key] = 0  # Set noise scale to 0

        # Check obs_dims: same name, same dimension
        for key, value in sub_obs_dims.items():
            if key not in main_obs_dims:
                raise ValueError(f"obs_dims key {key} in sub-config is missing in main config")
            if main_obs_dims[key] != value:
                raise ValueError(f"Mismatch in obs_dims for key {key}: {main_obs_dims[key]} != {value}")
    
    setup_logging()
    
    simulator_type = override_config.simulator.config.name
    
    single_policy_config = OmegaConf.load("humanoidverse/config/deploy_gripper/single.yaml")
    multiple_policy_config = OmegaConf.merge(
        single_policy_config,
        OmegaConf.load("humanoidverse/config/deploy_gripper/multiple.yaml"),
    )

    is_single_policy = isinstance(override_config.checkpoint, str) 
    is_multiple_policy = isinstance(override_config.checkpoint, ListConfig)
    
    if is_single_policy:
        # OmegaConf.set_struct(override_config, False)
        override_config = OmegaConf.merge(single_policy_config, override_config)
        
        config = load_raw_ckpt_config(override_config.checkpoint, override_config)
        # config = OmegaConf.merge(config, single_policy_config)
        # breakpoint()
        main_cfg = config
        sub_configs = [config]
        main_cfg.real_ckpt = override_config.checkpoint
    
    elif is_multiple_policy:
        # override_config = OmegaConf.merge(multiple_policy_config, override_config)
        # 1. load multiple configs
        # 2. check the compatibility of different configs
            # * check terms: 
            #  
            # cfg.robot: Must SAME (all terms except cfg.robot.motion.motion_file)
            # cfg.obs:
                # Idea: one template, comparing with multiple sub-configs
                # obs_auxiliary: template要完全包含sub的
                # obs_scales: same name, same scale
                # noise_scales: template 包含所有sub里出现的名字, 并且设置为0
                # obs_dims: template 包含所有sub里出现的名字, same name same dim
                # Others: don't care

        # 3. return one merged config with multiple sub-configs
        
        sub_configs = [load_raw_ckpt_config(path, override_config) for path in (override_config.checkpoint)]
        
        main_cfg = OmegaConf.merge(sub_configs[0], multiple_policy_config)
        # main_cfg = sub_configs[0]
        
        for sub_cfg in sub_configs:
            # TODO: check more cfg, not only robot and obs
            check_compatibility_config_robot(main_cfg, sub_cfg)
            check_compatibility_config_obs(main_cfg, sub_cfg)
        
        main_cfg.real_ckpt = override_config.checkpoint
    else:
        raise ValueError(f"Invalid checkpoint type: {type(override_config.checkpoint)}")
    
    
    has_display = _has_display()
    if simulator_type == "mujoco" and main_cfg.deploy.render and not has_display:
        os.environ.setdefault("MUJOCO_GL", "egl")
        os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
        OmegaConf.set_struct(main_cfg, False)
        main_cfg.deploy.offscreen_video = True
        main_cfg.recording = True
        logger.info(
            "No interactive display detected; using MuJoCo offscreen video output "
            f"(MUJOCO_GL={os.environ.get('MUJOCO_GL')}, "
            f"PYOPENGL_PLATFORM={os.environ.get('PYOPENGL_PLATFORM')})."
        )
    elif simulator_type == "mujoco" and main_cfg.deploy.render:
        OmegaConf.set_struct(main_cfg, False)
        main_cfg.deploy.offscreen_video = False
        logger.info("Interactive display detected; using MuJoCo viewer output.")

    RobotCls, pre_process_config, torch= setup_simulator(simulator_type)
    pre_process_config(main_cfg)
    [pre_process_config(cfg) for cfg in sub_configs]
    
    setup_logging2(main_cfg)
    
    cfg_policies= [get_policy_obs(cfg) for cfg in sub_configs]
    
    
    
    assert RobotCls.REAL==REAL, f" {RobotCls.REAL=} is not equal to {REAL=}!!! Please manually set the REAL flag in the header for safety."
    robot:URCIRobot = RobotCls(main_cfg)
    
    offscreen_finalize_done = False

    def finalize_offscreen_recording():
        nonlocal offscreen_finalize_done
        if offscreen_finalize_done:
            return
        finalize_recording = getattr(robot, "finalize_recording", None)
        if callable(finalize_recording) and getattr(main_cfg.deploy, "offscreen_video", False):
            finalize_recording()
            offscreen_finalize_done = True

    replay_finalize_done = False

    def finalize_replay_capture():
        nonlocal replay_finalize_done
        if replay_finalize_done:
            return
        finalizer = getattr(robot, "finalize_replay_capture", None)
        if callable(finalizer):
            finalizer(reason="entrypoint_exit")
        replay_finalize_done = True

    if getattr(main_cfg.deploy, "offscreen_video", False):
        def _offscreen_signal_handler(signum, frame):
            finalize_offscreen_recording()
            if signum == signal.SIGINT:
                raise KeyboardInterrupt
            raise SystemExit(128 + signum)

        signal.signal(signal.SIGINT, _offscreen_signal_handler)
        signal.signal(signal.SIGTERM, _offscreen_signal_handler)

    # Start a thread to listen for key press only when a display is available.
    # In offscreen mode pynput can fail while trying to connect to X/Wayland.
    if has_display:
        key_listener_thread = threading.Thread(target=listen_for_keypress, args=(robot,))
        key_listener_thread.daemon = True
        key_listener_thread.start()
    
    try:
        robot.routing(cfg_policies)
    finally:
        finalize_replay_capture()
        finalize_offscreen_recording()
    
    
if __name__ == "__main__":
    runtime_profile_path = os.environ.get("G1_RUNTIME_CPROFILE_PATH", "").strip()
    if runtime_profile_path:
        import cProfile

        profile_target = Path(runtime_profile_path).expanduser().resolve()
        profile_target.parent.mkdir(parents=True, exist_ok=True)
        profiler = cProfile.Profile()
        try:
            profiler.enable()
            main()
        finally:
            profiler.disable()
            profiler.dump_stats(str(profile_target))
            logger.info("Saved runtime cProfile data to {}", profile_target)
    else:
        main()
