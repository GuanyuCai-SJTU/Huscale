"""TaskManipulation behavior for URCIRobot."""

from humanoidverse.deploy_gripper.urcirobot_components.common import *
from humanoidverse.deploy_gripper.urcirobot_components.common import (
    _keypoint_target_point_role,
    _resolve_numeric_config_array,
)
from humanoidverse.deploy_gripper.interaction_profile import (
    current_reference_palm_compensation,
)

# Hydra may change the process working directory before a live IK correction
# is requested.  Keep the repository's ``scripts`` namespace importable from
# the component's absolute source location so frozen-time replans never depend
# on the launcher's cwd.
_TASK_MANIPULATION_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_TASK_MANIPULATION_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_TASK_MANIPULATION_REPO_ROOT))



__all__ = [name for name in globals() if not name.startswith('__')]
