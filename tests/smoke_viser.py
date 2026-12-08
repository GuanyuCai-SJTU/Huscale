"""Exercise both calibration panels on local examples without a planner (Linux)."""

import copy
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from collect import ROOT, TASKS, materialize
from scripts.viser_ui import bounded_output, check_port


def check_standalone_mesh_conversion():
    import mujoco
    import numpy as np
    from scripts.viser_mujoco_mesh import merge_body_geoms

    model = mujoco.MjModel.from_xml_string("""
    <mujoco>
      <compiler angle="degree"/>
      <asset>
        <material name="green" rgba="0 1 0 1"/>
        <mesh name="tetra" vertex="0 0 0 1 0 0 0 1 0 0 0 1"/>
      </asset>
      <worldbody>
        <geom type="plane" size="0 0 0.1"/>
        <body pos="10 0 0">
          <geom name="box" type="box" size=".2 .1 .3" pos="1 0 0"
                euler="0 0 90" material="green"/>
          <geom name="mesh" type="mesh" mesh="tetra" pos="2 1 0"/>
        </body>
      </worldbody>
    </mujoco>
    """)
    assert merge_body_geoms(model, [0]) is None
    box = merge_body_geoms(model, [1])
    np.testing.assert_allclose(box.bounds, [[.9, -.2, -.3], [1.1, .2, .3]], atol=1e-6)
    assert np.all(box.visual.vertex_colors == [0, 255, 0, 255])
    mesh = merge_body_geoms(model, [2])
    np.testing.assert_allclose(mesh.bounds, [[2, 1, 0], [3, 2, 1]], atol=1e-6)
    merged = merge_body_geoms(model, [1, 2])
    assert len(merged.faces) == len(box.faces) + len(mesh.faces)
    print('Standalone body-local MuJoCo mesh positions and material colors verified', flush=True)


check_standalone_mesh_conversion()


def port():
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        return s.getsockname()[1]


with TemporaryDirectory(prefix='HuScale 测试 ') as temp:
    root = Path(temp)
    # Build the six shipped project paths as calibrate.py does on first use.
    for task in TASKS:
        materialize(task, root / task)
    os.environ['HUSCALE_IK_TASKS_DIR'] = str(root)
    os.environ['HUSCALE_VISER_LANG'] = 'en'
    os.environ['G1_SHARED_INTERACTION_LIBRARY_PATH'] = str(root / 'local_interactions.json')
    from scripts.g1_interactive_ik_planner_core import load_or_create_project
    from scripts.g1_interactive_ik_task_profiles import BUILTIN_TASK_PROFILES
    from scripts.serve_g1_interactive_ik_planner import InteractivePlannerServer
    from scripts.viser_ik_worker import solve_preview
    from scripts.g1_interactive_ik_project import save_shared_auto_route_default_full_dof, load_auto_route_default_full_dof
    import viser

    p = BUILTIN_TASK_PROFILES['task2']
    project = load_or_create_project(project_path=p.default_project_path, scene_mjcf_path=p.scene_mjcf_path,
                                     scene_metadata_path=p.scene_metadata_path)
    project.setdefault('task_profile', {})['profile_id'] = 'task2'
    x = port()
    app = InteractivePlannerServer(project, host='127.0.0.1', port=x, render_mode='lite')
    try:
        assert urllib.request.urlopen(f'http://127.0.0.1:{x}', timeout=5).status == 200
        assert app.scene.robot_handles and app.scene.task_handles
        old_task = app.task_select.value
        assert 'Task 2' in app.task_select._raw.value, app.task_select._raw.value
        app.ui.set_language('zh')
        assert app.task_select.value == old_task and '任务 2' in app.task_select._raw.value
        assert '保存' in app.save_and_export_task_button._raw.label
        app.ui.set_language('en')
        assert 'Save task' in app.save_and_export_task_button._raw.label
        # Different built-in task and back. A malformed custom scene must leave the active task intact.
        app._load_builtin_task('task3', blank=False)
        assert app.project['task_profile']['profile_id'] == 'task3'
        assert app.ui.language == 'en'
        invalid = copy.deepcopy(app.project)
        invalid['scene']['mjcf_path'] = str(root / 'does-not-exist.xml')
        try:
            app._replace_project_in_page(invalid)
        except (ValueError, OSError):
            pass
        else:
            raise AssertionError('Bad model must not open')
        assert app.project['task_profile']['profile_id'] == 'task3'
        try:
            check_port('127.0.0.1', x)
        except RuntimeError:
            pass
        else:
            raise AssertionError('Occupied port was accepted')
        app._load_builtin_task('task2', blank=False)
        local_pose = root / 'saved_default_pose.json'
        report = save_shared_auto_route_default_full_dof(copy.deepcopy(app.project),
                                                         model=app.model, default_pose_path=local_pose)
        saved_angles, pose_info = load_auto_route_default_full_dof(local_pose)
        assert len(saved_angles) == 29 and pose_info['conversion'] == 'native_mujoco_29dof'
        assert report['reload_max_joint_error_rad'] == 0.0
        print('IK UI HTTP 200, zh/en controls, task switching, bad scene recovery and occupied port verified', flush=True)
    finally:
        app.shared_binding_sync.close()
        app.server.stop()

    work = root / 'authoring test'
    y = port()
    run = subprocess.Popen([sys.executable, 'calibrate.py', '--mode', 'binding', '--workdir', str(work),
                            '--port', str(y), '--lang', 'zh'], cwd=ROOT, stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL, start_new_session=True)
    import time
    try:
        for _ in range(100):
            if run.poll() is not None:
                raise RuntimeError('Binding UI wrapper exited early')
            try:
                if urllib.request.urlopen(f'http://127.0.0.1:{y}', timeout=1).status == 200:
                    break
            except OSError:
                time.sleep(.15)
        else:
            raise AssertionError('Binding UI did not serve HTTP')
    finally:
        import signal
        try:
            os.killpg(run.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        run.wait(timeout=5)

    from scripts.serve_g1_interaction_binding_author import InteractionBindingAuthorServer
    from humanoidverse.task_generation.interaction_binding_authoring import load_authoring_draft, save_authoring_draft
    from humanoidverse.task_generation.interaction_binding_workspaces import load_interaction_binding_workspaces
    ws = load_interaction_binding_workspaces(work / 'binding' / 'task2' / 'binding_workspaces.json', repo_root=ROOT)
    draft_path = next(work.rglob('pantene_bottle.json'))
    draft = load_authoring_draft(draft_path)
    binding = InteractionBindingAuthorServer(draft, workspaces=ws, current_workspace_id='bottle_grasp',
                                             host='127.0.0.1', port=port())
    try:
        binding.ui.set_language('zh')
        assert '保存' in binding.save_button._raw.label
        binding.ui.set_language('en')
        assert 'Save binding draft' == binding.save_button._raw.label
        binding._switch_workspace(ws[1])
        assert binding.draft['object_name'] == 'task2_open_box' and binding.ui.language == 'en'
        binding._switch_workspace(ws[0])
        path = save_authoring_draft(binding.draft)
        assert load_authoring_draft(path)['object_name'] == 'pantene_bottle'
        os.environ['G1_SONIC_PLANNER_PATH'] = str(root / 'absent.onnx')
        binding._start_physics_preview()
        assert 'Missing SONIC' in binding.status._raw.content
        preview = binding.preview_project
        preview['timeline']['keyframes'] = preview['timeline']['keyframes'][:1]
        result = solve_preview(preview)
        assert len(result['records']) == 1
        binding._run_preview(current_phase_only=True)
        assert len(binding.preview_project['solution']['records']) >= 1, binding.status.content
        print('Binding UI HTTP 200, zh/en labels, workspace switching/save, optional planner recovery and isolated IK verified', flush=True)
    finally:
        binding.server.stop()

    from scripts.release_skill_workspace import scaffold_skills
    from scripts.serve_g1_interaction_binding_author import load_or_create_workspace_authoring
    from humanoidverse.task_generation.interaction_binding_authoring import publish_authoring_geometry
    from humanoidverse.task_generation.schemas import InteractionTemplate

    skills = scaffold_skills(root / 'seven skills')
    all_ws = load_interaction_binding_workspaces(skills['workspace_catalog'], repo_root=ROOT)
    assert len(all_ws) == 7
    initial = all_ws[4]
    draft = load_or_create_workspace_authoring(initial, binding_library=skills['bindings'])
    binding = InteractionBindingAuthorServer(draft, workspaces=all_ws, current_workspace_id=initial.workspace_id,
                                             host='127.0.0.1', port=port())
    try:
        assert binding.scene.robot_handles and binding.scene.task_handles
        binding.ui.set_language('en')
        for ws in all_ws:
            binding._switch_workspace(ws)
            assert binding.current_workspace_id == ws.workspace_id
            assert binding.draft['object_name'] == ws.object_name
            assert len(binding.segments) >= 2
        binding.ui.set_language('zh')
        binding._switch_workspace(initial)
        assert binding.ui.language == 'zh' and binding.current_workspace_id == 'grasp_bottle_left'
        print('All seven released skill workspaces opened and switched in both languages', flush=True)
        binding._switch_workspace(all_ws[0])
        binding.segments[0]['handoff_duration_s'] = .9
        binding.segments[1]['handoff_duration_s'] = 1.2
        publish_authoring_geometry(binding.draft)
        updated = InteractionTemplate.from_path(all_ws[0].interaction_template_path)
        assert [s.handoff_duration_s for s in updated.sequence] == [.9, 1.2]
        print('Published skills preserve custom per-segment handoffs', flush=True)
    finally:
        binding.server.stop()

child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'], start_new_session=True,
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
assert bounded_output(child, .5)[2] and child.poll() is not None
from importlib.metadata import version
print('Timeout and process cleanup verified', version('viser'), flush=True)
