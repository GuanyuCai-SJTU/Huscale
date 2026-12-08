# Viser controls reference

[Project overview](../README.md) · [简体中文](viser-controls.zh-CN.md) · [Release guide](release-guide.md) · [Custom skills](custom-skills.md)

The **Binding workbench** is the default (`calibrate.py`). Calibrate one of the seven reusable skills there. Use the [task recipe](task-composition.md) to arrange calls to those shared templates. The **Task planner** (`calibrate.py --mode ik`) is a separate editor for inspecting or debugging a single materialized timeline. Its local edits do not publish to the seven-skill library. **Language / 语言** switches the current panel between English and Chinese without reloading the draft.

[![Binding workbench controls and 3D view](media/viser-binding-en.webp)](media/viser-binding-en.webp)

**Segment or phase?** A segment is one navigation or manipulation block. A phase is one step inside an IK segment, such as reaching, closing the hand, or lifting. Select a SONIC segment to see navigation controls, or a spatial IK phase to see keypoint handles. A hand-only phase inherits the preceding body pose. It does not solve body IK.

## Task planner

### Task and scene

| Control | What it does |
| --- | --- |
| **Task scene** | Selects a built-in scene or a custom one. For a custom task, enter the MJCF/XML path, optional metadata JSON, and editable project path on the machine running Viser. |
| **Load scene and start a new timeline (with SONIC)** | Opens the selected scene with a new timeline seeded by one SONIC segment. Use **Open the selected task's saved timeline** to resume an existing edit. |
| **Save task and export for physical rollout** | Saves the editable task and exports a separate executable target JSON. Copy the displayed path into `collect.py --target` to run the full task in MuJoCo. |

Under **Scene assets (optional)**, enable **Edit scene objects** and pick a **Physical root asset**. Edit XYZ in metres and roll, pitch, and yaw in degrees, or drag the object's handles. Child bodies and metadata points can be binding targets, but are not independently movable scene assets.

| Button | What it does |
| --- | --- |
| **Apply pose and check stability** | Applies the edited root pose in the current scene and checks whether the object is stable. |
| **Recheck stability** | Checks stability again using the current pose. |
| **Duplicate asset as a new instance** / **Remove asset from this task** | Adds a separate instance of the selected root asset or removes it from this task. Recheck affected bindings after removing an asset. |
| **Add asset to this task scene** | Imports a standalone MJCF/XML asset into the task's scene. Choose a file that does not contain another robot. |

### Segment timeline and navigation

| Control | What it does |
| --- | --- |
| **Current task segment** | Selects the segment to edit. Switching between segments keeps your edits. |
| **Insert IK segment after current** / **Insert SONIC segment after current** | Adds a manipulation or navigation segment after the selection. |
| **Move segment up** / **Move segment down** / **Delete current segment** | Reorders or removes the selected segment. Recheck the neighboring handoff after changing the order. |
| **Edit first SONIC start (off: edit endpoint)** | Switches the root handle between the first segment's start and end. Later starts inherit the previous segment's endpoint. Drag the handle in world XY and rotate around Z to set yaw. The cyan line is a guide, not a collision-checked route. |
| **SONIC travel speed (m/s)** / **Handoff duration into this segment (s)** | Sets the nominal walking speed and the smoothing duration into the selected segment. |
| **Edit shared Auto Route / IK default pose (29 joints)** | In the first SONIC segment, displays joint handles to edit the standing pose shared by Auto Route and IK within this workspace. |
| **Save shared Auto Route / IK default pose** / **Discard edits and reload shared default pose** | Saves the edited joint values as the workspace default, or discards the unsaved edits and restores the saved values. This is distinct from resetting a single IK phase. |

### IK phase and bindings

| Control | What it does |
| --- | --- |
| **Current phase**, **Phase name**, **Phase type**, **Phase duration (s)** | Selects a phase and edits its label, behavior, or duration. Use the spatial type to edit body targets. Use explicit hand-only phases for opening and closing. |
| **Insert phase before** / **Insert phase after** / **Delete current phase** | Inserts a phase initialized from the sequence around the insertion point or removes the selected phase. The planner requires at least two phases. |
| **Current keypoint**, **Constrain this keypoint**, **Constrain orientation** | Selects one of the six tracked points. A constraint requests its position and, when enabled, its orientation. Support feet follow their own contact and orientation rules. |
| **Undo last keypoint edit** | Reverts the last edit to a keypoint in the current phase. It is not a general undo for asset or timeline edits. |
| **Bind/apply shared point without enabling compensation** | Binds the selected robot keypoint to the selected object or applies the chosen reusable binding. The template dropdown also lets you create or overwrite a named template from the current pose. |
| **Current bindings** / **Delete selected binding** | Lists links and removes the selected object link. Removing a binding does not remove the underlying keypoint constraint. |
| **Enable rollout compensation for selected binding** / **Maximum compensation replans** | Allows runtime IK replanning for an already-bound point and limits retries for the phase. Binding an object does not enable compensation automatically. |
| **Left-hand state** / **Right-hand state** | Sets the intended hand state for the phase. Choose **Keep previous state** when that hand should not change. |
| **Solve and preview current phase IK** | Checks the selected phase endpoint for reachability. The formal rollout solves again. |
| **Preview all phases** / **Stop motion preview** | Plays or stops the active IK segment's reference motion. This is an IK preview, not a MuJoCo contact result. |

## Binding workbench

### Workspace and segments

| Control | What it does |
| --- | --- |
| **Object / interaction** + **Save and switch** | Saves the current workspace's draft and opens the selected object/interaction workspace. Stop any running physics preview first. This does not publish a template. |
| **Current segment**, **Segment name**, **Handoff interpolation into this segment (s)** | Selects or renames a segment and adjusts how smoothly the previous segment leads into it. |
| **Insert SONIC segment after current** / **Insert IK segment after current** | Adds a navigation or manipulation block after the selected segment. |
| **Move segment up** / **Move segment down** / **Delete current segment** | Changes the order or removes a segment from this skill draft. |
| **Heading rule** | Chooses whether to face the object, use its heading, or keep a fixed world heading at the navigation endpoint. The large root gizmo edits the stance. Joint rings edit the SONIC upper body. |
| **Restore default SONIC upper-body pose** | Restores the current navigation segment's upper-body pose. It does not reset an IK phase or change the destination. |

### Phase editing and resets

| Control | What it does |
| --- | --- |
| **Current phase**, **Phase name**, **Phase type**, **Duration (s)** | Selects and edits a phase. For **Open hand** and **Close hand**, use **Hand scope for opening/closing** to choose the affected hand or hands. Other phases preserve the hand state. |
| **Current keypoint**, **Constrain orientation**, **Binding name** | Selects and configures a point. Dragging its gizmo in a spatial phase creates or updates an object-relative binding. Orientation is optional where the point's solver rules allow it. |
| **Reset this keypoint (hand: hold phase-start posture)** | Resets only the selected point. For a hand it removes the Cartesian target and holds the phase-start posture. Drag the hand again if you want a new Cartesian target. |
| **Restore default whole-body pose (keep stance and heading)** | Sets the selected spatial phase to return to the shared standing pose while preserving the phase-start foot placement and heading. Clears that phase's authored object targets and compensation. It does not reset the entire IK segment. |
| **Enable rollout compensation for this keypoint** / **Maximum replans** | Allows an explicitly bound point to be corrected from the measured object pose during rollout. Sets the retry limit for the phase. |
| **Insert new phase after** / **Duplicate phase** | Inserts a blank phase of the chosen type or copies the selected phase after it. Give the new phase a distinct name. |
| **Move phase up** / **Move phase down** / **Delete phase** | Reorders or removes the selected phase. Keep at least one IK phase. |

### Preview, replay, and publish

| Button or control | What it does |
| --- | --- |
| **Preview current phase** / **Play all phases in current IK segment** / **Stop phase playback** | Checks one phase or plays the IK reference for the current segment. The stop button ends only this playback. |
| **Run physics preview** | Saves the latest draft and launches an isolated MuJoCo contact preview. It checks the current skill, not full-task completion. |
| **Stop physics preview** | Requests that the running preview subprocess stop. It does not stop a loaded replay or close the editor. |
| **Load latest replay** / **Replay frame** | Opens the last available recorded preview. Move the slider to inspect an individual frame. A replay can be available even if video encoding failed. |
| **Play replay** / **Pause replay** / **Physics replay speed** | Controls playback of the loaded recording without running the policy again. |
| **Overlay cyan reference** | Shows the reference alongside the executed motion. The cyan body is a visual overlay, not the robot's actual pose. |
| **Return to calibration** | Closes the replay view and restores the current editable phase. |
| **Save binding draft** | Stores the editable draft locally. Reusable templates stay unchanged. |
| **Publish binding / interaction** | Updates the local reusable template and binding library with the calibrated geometry and phase definitions. Re-export dependent tasks to use the update. Publishing does not certify physical success. |

When a control is hidden, check the editor mode, segment, and phase first. When it reports an error, see the [troubleshooting guide](troubleshooting.md).
