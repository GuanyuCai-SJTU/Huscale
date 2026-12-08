"""Public compatibility facade for the modular MuJoCo deployment runtime."""

from humanoidverse.deploy_gripper.mujoco_common import *  # noqa: F401,F403
from humanoidverse.deploy_gripper.mujoco_viewer import MViewerPlugin, ViewerPlugin
from humanoidverse.deploy_gripper.mujoco_robot import MujocoRobot

# Retain the historical qualified names for pickling and external reflection.
MViewerPlugin.__module__ = __name__
ViewerPlugin.__module__ = __name__
MujocoRobot.__module__ = __name__
