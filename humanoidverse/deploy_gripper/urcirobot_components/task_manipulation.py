"""Public compatibility facade for modular task-manipulation behavior."""

from humanoidverse.deploy_gripper.urcirobot_components.task_manipulation_common import *  # noqa: F401,F403
from humanoidverse.deploy_gripper.urcirobot_components.task_manipulation_feedback import TaskManipulationFeedbackMixin
from humanoidverse.deploy_gripper.urcirobot_components.task_manipulation_replanning import TaskManipulationReplanningMixin
from humanoidverse.deploy_gripper.urcirobot_components.task_manipulation_roundtrip import TaskManipulationRoundtripMixin


class TaskManipulationMixin(
    TaskManipulationFeedbackMixin,
    TaskManipulationReplanningMixin,
    TaskManipulationRoundtripMixin,
):
    """Backward-compatible composition of focused manipulation responsibilities."""

    pass
