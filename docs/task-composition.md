# Task recipes and navigation between skills

[Project overview](../README.md) · [简体中文](task-composition.zh-CN.md) · [Skill calibration](custom-skills.md) · [Release guide](release-guide.md)

Calibrate reusable geometry in Viser. Put the skill order, object instances, hand and scene-specific detours in the task recipe. The six released tasks use seven skills. T6's extra approach waypoint belongs to the recipe, so T5 and T6 still use the same left-hand grasp.

| Task | Ordered atomic skills by Viser workspace ID |
| --- | --- |
| T1 · Pick and lift | `grasp_bottle_right` |
| T2 · Pick and place in a box | `grasp_bottle_right` → `place_box_right` |
| T3 · Pedal disposal | `grasp_bottle_right` → `pedal_disposal_right` |
| T4 · Bedside cabinet storage | `grasp_bottle_right` → `bedside_stow_right` |
| T5 · Drawer storage | `grasp_bottle_left` → `drawer_stow_left` |
| T6 · Two-object transport | `grasp_bottle_right` → `place_box_right` → `grasp_bottle_left` → `place_box_left` |

## Edit, review, and roll out a recipe

Run these commands from the repository in the [Conda environment](release-guide.md#install-on-ubuntu). Use the same `--workdir` in Viser and the composer to pick up published changes.

```bash
python compose.py --preset task6 --workdir runs/project --init-only
python compose.py --task runs/project/recipes/task6.yaml --workdir runs/project --check
python compose.py --task runs/project/recipes/task6.yaml --workdir runs/project --output runs/task6_candidate
python collect.py --target runs/task6_candidate/generated_task.json --require-all --output runs/task6_trial
```

After the first command, edit `runs/project/recipes/task6.yaml`. Rerunning `--init-only` does not overwrite it. Each item in `steps` calls a template by its YAML `id`, using real object names from `runs/project/scenes/task6/scene.yaml`. The Viser workspace IDs in the table are selection labels. Their template IDs are listed in [the skill catalog](../data/g1_task_generation/skill_catalog.json). To start another recipe, copy a recipe, change its `id`, and keep its scene path correct relative to the recipe. The compiler checks preconditions such as holding the object in the chosen hand before placement.

`--check` shows ordered calls, template hashes, grounded preconditions and effects, the SONIC/IK timeline, hand events, and the physical acceptance contract. It does not simulate. Export writes `composition_review.json`, `generated_task.json`, and `task.backend_project.json`. Keep the referenced scene files. After a trial, inspect `physics/batch_manifest.json` and its per-attempt `batch_attempt.json` for `verified_success`, then [inspect the recorded replay](release-guide.md#render-and-export-in-local-mujoco). The command `collect.py --task task6` still uses the frozen release snapshot. Use `--target` to run a newly composed recipe.

## Chain multiple IK and SONIC segments

A recipe is an ordered list, not a single walk followed by a single manipulation. Each skill can contain multiple SONIC and IK segments, with multiple phases inside each IK segment. Use the Viser binding workbench's **Insert SONIC segment after current** or **Insert IK segment after current** to edit the reusable skill. For a route specific to one task, edit its recipe instead. For example, T6 already resolves to four SONIC and four IK segments.

Use a standalone `navigate` entry for an extra leg, even immediately after another navigation. The example below is a fragment to insert under `steps`, not a complete task. Replace the coordinates with clear waypoints in your scene and keep the skill calls that follow.

```yaml
- op: navigate
  goal_world_xy_m: [-2.25, -0.05]
  facing_yaw_deg: 0
  navigation:
    speed_m_s: 0.35
- op: navigate
  goal_world_xy_m: [-2.03, -0.05]
  facing_yaw_deg: 0
  handoff_duration_s: 0.9
```

Coordinates are world XY in metres. Arrival yaw is in degrees about world +Z, with zero pointing along +X. A transit follows the route heading before settling to its requested yaw. It is not another atomic skill and does not change the symbolic grasp state or open/close the hands. A carried object keeps its previous reference upper-body posture. For waypoints that should be followed as part of **one** leg instead of creating several segment boundaries, use the `via_goal_heading_xy_m` field below.

## Where to change a connector

1. The compiler resolves the next skill's stand pose from its object-relative translation and yaw rule. It starts at the previous reference endpoint or uses the scene spawn for the first SONIC segment. It can omit a redundant skill approach when pose and posture already match. Explicit transit steps are not deduplicated.
2. At rollout time the first navigation starts at the authored spawn. Later segments plan from the terminal pose of the **active tracked reference**, not from a stale authored waypoint. The shared planar route planner uses scene obstacle metadata and any required waypoints. SONIC produces the walking reference. Simulation time does not advance while the next segment is prepared. A seam check gates smooth activation and the next IK block inherits the ending reference and hand state.

| What you want to change | Where to change it |
| --- | --- |
| Every call to a skill should stand elsewhere or face a different direction | Set the SONIC stance and heading in the skill's Viser workspace, then publish. The template stores `root_object_relative` and the yaw rule. |
| Only this call should pass behind a table or move more slowly | Set `navigation.via_goal_heading_xy_m` or `navigation.speed_m_s` on that recipe step. The override applies to its first SONIC segment. Each waypoint is an offset from the goal in metres, with +X forward and +Y left relative to the goal yaw. T6 uses `[-0.45, 0.0]` before its left-hand grasp. |
| Change the pause or blend length | Set `navigation.terminal_hold_s` for the first SONIC segment, or `handoff_duration_s` (0.8–1.5 seconds) for the segments emitted by that call. To set different handoffs inside a reusable skill, edit its segment timeline/template. |
| Set a retreat for a SONIC-to-SONIC leg | Set `navigation.departure_retreat_m` from 0 to 0.25. The first leg does not retreat. For an IK-to-SONIC boundary the current runtime uses its shared 0.20 m retreat instead. To change that shared behavior, edit `effective_navigation_retreat_m` in [the task runtime](../humanoidverse/deploy_gripper/interactive_task_runtime.py) and recheck physical trials. |
| The obstacle layout or the planner itself is wrong | For obstacle placement and bounds, change the scene MJCF and metadata together. For route search or obstacle inflation, start in [the planar route planner](../scripts/build_auto_route_constraints.py) and the [runtime connector](../humanoidverse/deploy_gripper/interactive_task_runtime.py). For steering and terminal settling, see [the SONIC reference generator](../scripts/generate_g1_sonic_navigation_motion.py). |

Validate changed connectors with a physical rollout. A recipe can compile even if a waypoint is obstructed or the robot cannot settle at the specified stance.
