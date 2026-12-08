# Calibrate and author atomic skills

[Project overview](../README.md) · [Release guide](release-guide.md) · [Viser controls](viser-controls.md) · [Task recipes](task-composition.md) · [简体中文](custom-skills.zh-CN.md)

HuScale separates **what a skill does** from **which scene and task use it**. An interaction YAML stores navigation, phases, hand events, and preconditions/effects. Its binding JSON stores the object-relative keypoint poses. A semantic task YAML names the scene and calls those skills in order. Use the Conda setup in the [release guide](release-guide.md#recommended-environment) first.

## Calibrate one of the seven included skills

```bash
python calibrate.py --workdir runs/project --skill grasp_bottle_right --lang en
```

Open `http://127.0.0.1:10088` and use **Switch workspace** to choose a skill. See [which tasks use each skill](task-composition.md). In an IK spatial phase, drag a keypoint to adjust its pose relative to the object. Put a deliberate gripper event in its own open/close phase. In a SONIC segment, use the root gizmo and **Heading rule** to change the reusable approach stance.

- **Preview current phase** checks whether the intended reference can be solved. **Run physics preview** uses the current draft for an isolated MuJoCo trial. Inspect contacts and hand timing using **Load latest replay**. A placement skill preview does not verify the preceding grasp or delivery route.
- **Save binding draft** writes the editable draft under `runs/project/skills/interactions/authoring/`. **Publish binding / interaction** writes the local template under `runs/project/skills/interactions/` and updates `runs/project/skills/bindings.json`. The catalog is `runs/project/skills/catalog.json`. Published phase and segment edits are shared by callers the next time you compose. Existing exports and the frozen six examples stay unchanged.

## 1. Start a separate calibration workspace

The following independent-grasp example creates a new skill with its own IDs.

From the repository root, make an editable bottle grasp with a new ID and its own binding IDs. The starting geometry comes from the shipped grasp. Your edits do not overwrite the stock grasp or the bundled tasks.

```bash
python calibrate.py --mode binding --init-only \
  --workdir runs/my_skills --new-grasp-id my_bottle_grasp

W=runs/my_skills/binding/task2
python calibrate.py --mode binding --lang en --port 10089 --workdir runs/my_skills \
  --workspace-catalog "$W/binding_workspaces.json" \
  --binding-library "$W/global_object_keypoint_bindings_g1.json"
```

Open `http://127.0.0.1:10089`. Choose **Custom bottle grasp**, select an IK segment and a spatial phase, then adjust the keypoint gizmos relative to the bottle. Use separate **Close hand** or **Open hand** phases to change gripper state. Check **Preview current phase**, then **Save binding draft**. Click **Publish binding / interaction** to write the edited geometry and phase sequence into the workspace YAML and binding JSON. Saving the draft alone does not change what the task composer reads.

The optional **Run physics preview** checks this interaction in isolation. A placement that requires a held object may use a closed empty hand in that preview. Validate grasp-to-placement handoff with a full task rollout. Publishing geometry does not certify physical success or automatically mark a `needs_authoring` template `ready`.

## 2. Compose grasp, navigation, and placement

The scaffold writes `$W/my_task.yaml`. Its two calls are shown below. The placement skill's navigation segment walks to the box while preserving the held-object handoff. The compiler checks that the selected hand is holding `pantene_bottle` before placement.

```yaml
schema: g1_semantic_task_v1
id: custom_bottle_pick_place
scene_instance: binding_scene.yaml
steps:
  - op: grasp
    object: pantene_bottle
    hand: right
    template: my_bottle_grasp
  - op: place_in
    object: pantene_bottle
    target: task2_open_box
    hand: right
    template: container_place_in_right
```

```bash
W=runs/my_skills/binding/task2
python compose.py --task "$W/my_task.yaml" \
  --interactions "$W/interactions" \
  --bindings "$W/global_object_keypoint_bindings_g1.json" \
  --output runs/my_composed_task
```

`compose.py` writes `generated_task.json` and its companion `task.backend_project.json`. It prints the resolved skills and segment counts. Keep the referenced scene XML, meshes and metadata available. Recompose to a new output directory after publishing edits to a template.

## 3. Run the assembled task and inspect the result

Download the external SONIC planner as described in the [release guide](release-guide.md#add-the-navigation-planner-and-verify-the-runtime). Run one trial before changing the number of workers or attempts.

```bash
python collect.py --target runs/my_composed_task/generated_task.json \
  --seed 438000001 --output runs/my_composed_rollouts
```

Inspect `physics/batch_manifest.json` and the attempt's `batch_attempt.json`. A saved replay means the runtime recorded a trajectory. Only `verified_success` means the physical acceptance check passed. Add `--require-all` if a failed or unverified sample should make the command exit nonzero. Use the [local replay commands](release-guide.md#render-and-export-in-local-mujoco) to inspect the full trial before collecting in bulk.

## Use your own object or scene

1. Make a `g1_scene_instance_v1` YAML with your robot spawn pose, object names, MuJoCo body names, categories and supported interaction modes. Start with the generated `binding_scene.yaml`. Supply a G1 MJCF and scene metadata compatible with the [bundled example](../tasks/task2/). Use absolute asset paths for a custom calibration workspace. The composer also resolves `scene_instance` relative to the task YAML and the scene's two `base_scene` paths relative to the scene YAML.
2. Add a `g1_interaction_template_v1` YAML in your `interactions/` directory. Use the supplied grasp and placement templates as schema examples. Give each skill a unique ID and maintain its `preconditions`, `effects` and `success` fields. Use a workspace-owned binding JSON. The fork command above allocates separate bindings when starting from the bottle grasp. If you manually copy an existing YAML and keep its binding IDs, editing the shared poses can affect every template that references them.
3. Add a row to your `g1_interaction_binding_workspace_catalog_v1` file. Set `id`, `label`, `scene_instance`, `interaction_template`, `object`, and `object_argument`. `object` is a **scene object name**. Set `object_argument` to `object` for grasping or `target` when calibrating the destination of the placement example. Then open the catalog with the two `calibrate.py` flags above.
4. Call the new template ID from your task's `steps`. For placement acceptance, supply `local_bounds` for the manipulated object's physical body and `containment` for the destination in the scene metadata. If the evaluator has no usable geometry, inspect the replay and fix the metadata rather than treating an unverified trial as a success.

`HS_COMPOSE` prints the underlying schema or compilation detail. The interface composes explicit steps. It does not infer a task from a natural-language instruction or define new symbolic operations for you. Run `python tests/smoke_custom_skills.py` to check the example's isolated binding IDs, export, and rejection of placement before grasp without downloading SONIC.
