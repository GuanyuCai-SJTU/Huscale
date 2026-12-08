#!/usr/bin/env python3
"""Compatibility facade for the modular interactive G1 IK planner.

New code should import the focused project, scene-assets, solver, or runtime
module.  Existing callers may keep importing this module unchanged.
"""

from scripts.g1_interactive_ik_project import *  # noqa: F401,F403
from scripts.g1_interactive_ik_scene_assets import *  # noqa: F401,F403
from scripts.g1_interactive_ik_solver import *  # noqa: F401,F403
from scripts.g1_interactive_ik_runtime import *  # noqa: F401,F403
