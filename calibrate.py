#!/usr/bin/env python3
"""Open the original Viser calibration panels on local example inputs."""

import argparse
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys

from collect import ROOT, SONIC, TASKS, materialize, sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', choices=TASKS, default='task2')
    parser.add_argument('--mode', choices=('ik', 'binding'), default='ik')
    parser.add_argument('--workdir', type=Path, default=ROOT / 'runs' / 'calibration')
    parser.add_argument('--port', type=int, default=10088)
    parser.add_argument('--planner', type=Path, default=SONIC)
    parser.add_argument('--lang', choices=('en', 'zh'), default='en')
    parser.add_argument('--ik-timeout', type=int, default=120, help='IK worker timeout in seconds')
    parser.add_argument('--preview-timeout', type=int, default=300, help='Physics preview timeout in seconds')
    parser.add_argument('--preview-gl', choices=('egl', 'osmesa', 'glfw'),
                        help='MuJoCo OpenGL backend for previews (default: environment or EGL)')
    parser.add_argument('--doctor', action='store_true', help='Print runtime and optional preview dependencies')
    args = parser.parse_args()
    planner = args.planner.expanduser().resolve()
    packages = {}
    for name in ('mujoco', 'numpy', 'scipy', 'viser', 'PyYAML', 'torch', 'onnxruntime', 'imageio-ffmpeg'):
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            packages[name] = None
    if args.doctor:
        import importlib
        import_errors = {}
        for name in ('mujoco', 'scipy', 'viser', 'yaml', 'torch', 'onnxruntime'):
            try:
                importlib.import_module(name)
            except Exception as error:
                import_errors[name] = str(error)
        print(json.dumps(dict(python=sys.version.split()[0], executable=sys.executable,
                              platform=platform.platform(), packages=packages, import_errors=import_errors,
                              bash=shutil.which('bash'), planner=str(planner), planner_present=planner.is_file(),
                              preview_gl=args.preview_gl or os.environ.get('MUJOCO_GL', 'egl')),
                         indent=2, ensure_ascii=False))
        return int(bool(import_errors))
    if not 1 <= args.port <= 65535 or min(args.preview_timeout, args.ik_timeout) <= 0:
        parser.error('Choose a port between 1 and 65535 and a positive preview timeout')
    missing = [name for name in ('mujoco', 'numpy', 'scipy', 'viser', 'PyYAML', 'torch') if not packages[name]]
    if missing:
        parser.error('Missing packages: ' + ', '.join(missing) + '. See README and run python calibrate.py --doctor.')
    from scripts.viser_ui import check_port
    try:
        check_port('127.0.0.1', args.port)
    except RuntimeError as error:
        parser.error(str(error))
    if args.mode == 'binding' and args.task != 'task2':
        parser.error('The bundled object-binding example uses task2; use IK mode for the other tasks')
    work = args.workdir.expanduser().resolve()
    inputs = work / args.mode / args.task
    if not (inputs / 'generated_task.json').exists():
        materialize(args.task, inputs)
    if args.mode == 'ik':
        shared = work / 'ik' / 'shared'
        shared.mkdir(parents=True, exist_ok=True)
        for name in ('manual_route_default_pose_g1.json', 'global_object_keypoint_bindings_g1.json'):
            if not (shared / name).exists():
                shutil.copy2(ROOT / 'data/g1_interactive_ik_projects/shared' / name, shared / name)
        for task in TASKS:
            target = work / 'ik' / task
            if not (target / 'generated_task.json').exists():
                materialize(task, target)
            project_path = target / 'generated_task.backend_project.json'
            project = json.loads(project_path.read_text(encoding='utf-8'))
            local_pose = str(shared / 'manual_route_default_pose_g1.json')
            if project['robot'].get('auto_route_default_pose_path') != local_pose:
                project['robot']['auto_route_default_pose_path'] = local_pose
                from scripts.g1_shared_binding_sync import atomic_project_write
                atomic_project_write(project, project_path)
        cmd = ['-m', 'scripts.serve_g1_interactive_ik_planner', '--task', args.task,
               '--project', str(inputs / 'generated_task.backend_project.json'),
               '--scene', str(inputs / 'scene_room.xml'), '--scene-metadata', str(inputs / 'metadata.json')]
    else:
        import yaml
        data = ROOT / 'data/g1_task_generation'
        scene = inputs / 'binding_scene.yaml'
        library = inputs / 'global_object_keypoint_bindings_g1.json'
        if not library.exists():
            shutil.copy2(ROOT / 'data/g1_interactive_ik_projects/shared' / library.name, library)
        scene_data = yaml.safe_load((data / 'scene_instances/task2_reference.yaml').read_text(encoding='utf-8'))
        scene_data['base_scene'] = {'mjcf_path': str(inputs / 'scene_room.xml'),
                                    'metadata_path': str(inputs / 'metadata.json')}
        scene_data['asset_hashes'] = {'scene_mjcf': sha256(inputs / 'scene_room.xml'),
                                      'scene_metadata': sha256(inputs / 'metadata.json'),
                                      'global_bindings': sha256(library)}
        scene_data['template_hash'] = sha256(data / 'scene_instances/task2_reference.yaml')
        scene.write_text(yaml.safe_dump(scene_data, sort_keys=False), encoding='utf-8')
        demos = [('bottle_grasp', '瓶子抓取', 'bottle.yaml', 'pantene_bottle', 'object'),
                 ('box_place', '箱内放置', 'container.yaml', 'task2_open_box', 'target')]
        entries = []
        for key, label, template, object_name, argument in demos:
            local_template = inputs / 'interactions' / template
            local_template.parent.mkdir(exist_ok=True)
            if not local_template.exists():
                shutil.copy2(data / 'interactions' / template, local_template)
            entries.append(dict(id=key, label=label, scene_instance=str(scene),
                                interaction_template=str(local_template), object=object_name,
                                object_argument=argument))
        catalog = inputs / 'binding_workspaces.json'
        catalog.write_text(json.dumps({'schema': 'g1_interaction_binding_workspace_catalog_v1',
                                       'workspaces': entries}, indent=2), encoding='utf8')
        cmd = ['-m', 'scripts.serve_g1_interaction_binding_author',
               '--workspace-catalog', str(catalog), '--binding-library', str(library)]
    cmd += ['--host', '127.0.0.1', '--port', str(args.port)]
    env = dict(os.environ, PYTHONUTF8='1', G1_TRACKING_PYTHON=sys.executable, HUSCALE_VISER_LANG=args.lang,
               G1_SONIC_PLANNER_PATH=str(planner), G1_SONIC_PROVIDER='cpu',
               HUSCALE_PREVIEW_TIMEOUT_S=str(args.preview_timeout),
               HUSCALE_IK_TIMEOUT_S=str(args.ik_timeout),
               HUSCALE_PREVIEW_OUTPUT=str(work / 'previews'))
    if args.preview_gl:
        env['MUJOCO_GL'] = args.preview_gl
        if args.preview_gl in ('egl', 'osmesa'):
            env['PYOPENGL_PLATFORM'] = args.preview_gl
        else:
            env.pop('PYOPENGL_PLATFORM', None)
    if args.mode == 'ik':
        env['HUSCALE_IK_TASKS_DIR'] = str(work / 'ik')
        env['HUSCALE_IK_SHARED_DIR'] = str(shared)
        projects = list((work / 'ik').glob('*/generated_task.backend_project.json'))
        env['G1_SHARED_BINDING_PROJECTS_JSON'] = json.dumps([str(path) for path in projects])
        env['G1_SHARED_INTERACTION_LIBRARY_PATH'] = str(work / 'ik' / 'shared_authored_interactions.json')
    try:
        return subprocess.call([sys.executable, *cmd], cwd=ROOT, env=env)
    except KeyboardInterrupt:
        return 130


if __name__ == '__main__':
    raise SystemExit(main())
