#!/usr/bin/env python3
"""Calibrate reusable atomic skills in Viser. Build tasks separately with compose.py."""

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

from collect import ROOT, SONIC, TASKS, materialize, sha256
from scripts import check_runtime as runtime
from scripts.release_skill_workspace import DEFAULT_WORKDIR, scaffold_skills


def validate_skill_catalog(path, selected):
    from humanoidverse.task_generation.interaction_binding_workspaces import load_interaction_binding_workspaces

    ids = [item.workspace_id for item in load_interaction_binding_workspaces(path, repo_root=ROOT)]
    if selected and selected not in ids:
        raise ValueError(f'Unknown skill {selected!r}. Available skill IDs: {", ".join(ids)}')
    return ids


def report_catalog_error(error):
    return runtime.report_error(runtime.Issue(
        'HS_INPUT', 'Cannot open the atomic-skill workspace.',
        'Check the skill ID, catalog, templates, scene and binding paths. For the bundled skill IDs, run calibrate.py --init-only.',
        str(error),
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', choices=TASKS, default='task2', help='Scene for the legacy task timeline')
    parser.add_argument('--mode', choices=('skills', 'binding', 'ik'), default='skills',
                        help='skills: seven-skill workbench; binding: legacy two-skill example; ik: legacy timeline')
    parser.add_argument('--skill', help='Open this workspace ID first in the skill workbench')
    parser.add_argument('--workspace-catalog', type=Path, help='Open your own binding workspace catalog')
    parser.add_argument('--binding-library', type=Path, help='Writable binding JSON for a custom catalog')
    parser.add_argument('--init-only', action='store_true', help='Create an editable workspace and exit without opening Viser')
    parser.add_argument('--new-grasp-id', help='Give the scaffold its own editable grasp template and bindings')
    parser.add_argument('--workdir', type=Path)
    parser.add_argument('--port', type=int, default=10088)
    parser.add_argument('--planner', type=Path, default=SONIC)
    parser.add_argument('--lang', choices=('en', 'zh'), default='en')
    parser.add_argument('--ik-timeout', type=int, default=120, help='IK worker timeout in seconds')
    parser.add_argument('--preview-timeout', type=int, default=300, help='Physics preview timeout in seconds')
    parser.add_argument('--preview-gl', choices=runtime.BACKENDS, help='Preview OpenGL backend; default auto')
    parser.add_argument('--doctor', action='store_true', help='Print runtime and optional preview dependencies')
    args = parser.parse_args()
    args.workdir = args.workdir or (DEFAULT_WORKDIR if args.mode == 'skills' else ROOT / 'runs/calibration')
    planner = args.planner.expanduser().resolve()
    if args.doctor:
        options = ['--for', 'all', '--planner', str(planner), '--output-dir', str(args.workdir), '--json']
        return runtime.main(options + (['--gl', args.preview_gl] if args.preview_gl else []))
    if not 1 <= args.port <= 65535 or min(args.preview_timeout, args.ik_timeout) <= 0:
        parser.error('Choose a port between 1 and 65535 and a positive preview timeout')
    try:
        if not args.init_only:
            runtime.check_port('127.0.0.1', args.port)
        runtime.require_base('compile' if args.init_only else 'editor', output=args.workdir)
    except runtime.RuntimeCheckError as error:
        return runtime.report_error(error)
    import yaml
    if (args.workspace_catalog or args.binding_library or args.init_only or args.new_grasp_id or args.skill) and args.mode == 'ik':
        parser.error('Skill options are not available in the legacy task timeline')
    if args.new_grasp_id and args.mode != 'binding':
        parser.error('--new-grasp-id requires --mode binding for the independent grasp example')
    if bool(args.workspace_catalog) != bool(args.binding_library):
        parser.error('Provide --workspace-catalog and --binding-library together')
    if args.workspace_catalog and (args.init_only or args.new_grasp_id):
        parser.error('--init-only and --new-grasp-id are for the example scaffold, not custom catalogs')
    if args.new_grasp_id and not re.fullmatch(r'[a-z][a-z0-9_]{0,63}', args.new_grasp_id):
        parser.error('--new-grasp-id needs a lowercase identifier such as my_bottle_grasp')
    if args.new_grasp_id in ('bottle_side_grasp_right', 'container_place_in_right'):
        parser.error('--new-grasp-id must differ from the bundled skill IDs')
    if args.mode == 'binding' and args.task != 'task2' and not args.workspace_catalog:
        parser.error('The bundled object-binding example uses task2; use IK mode for the other tasks')
    work = args.workdir.expanduser().resolve()
    inputs = work / args.mode / args.task
    if args.mode != 'skills' and not args.workspace_catalog and not (inputs / 'generated_task.json').exists():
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
    elif args.workspace_catalog:
        catalog, library = (p.expanduser().resolve() for p in (args.workspace_catalog, args.binding_library))
        if not catalog.is_file() or not library.is_file():
            return runtime.report_error(runtime.Issue('HS_INPUT', 'Custom catalog or binding library does not exist.',
                                                       'Check the two paths, or start with --mode binding --init-only.'))
        try:
            validate_skill_catalog(catalog, args.skill)
        except (OSError, ValueError, RuntimeError, yaml.YAMLError) as error:
            return report_catalog_error(error)
        cmd = ['-m', 'scripts.serve_g1_interaction_binding_author',
               '--workspace-catalog', str(catalog), '--binding-library', str(library)]
    elif args.mode == 'skills':
        try:
            paths = scaffold_skills(work)
            ids = validate_skill_catalog(paths['workspace_catalog'], args.skill)
            if args.init_only:
                from humanoidverse.task_generation.interaction_registry import InteractionRegistry
                InteractionRegistry.from_paths(paths['interactions'], paths['bindings'])
        except (OSError, ValueError, RuntimeError, yaml.YAMLError) as error:
            return report_catalog_error(error)
        if args.init_only:
            print(json.dumps({**{k: str(v) for k, v in paths.items()}, 'skill_ids': ids}, indent=2))
            return 0
        cmd = ['-m', 'scripts.serve_g1_interaction_binding_author',
               '--workspace-catalog', str(paths['workspace_catalog']),
               '--binding-library', str(paths['bindings'])]
    else:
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
        if not scene.exists():
            scene.write_text(yaml.safe_dump(scene_data, sort_keys=False), encoding='utf-8')
        demos = [('bottle_grasp', '瓶子抓取', 'bottle.yaml', 'pantene_bottle', 'object'),
                 ('box_place', '箱内放置', 'container.yaml', 'task2_open_box', 'target')]
        entries = []
        previous_fork = inputs / 'interactions/my_grasp.yaml'
        if previous_fork.is_file() and not args.new_grasp_id:
            args.new_grasp_id = yaml.safe_load(previous_fork.read_text(encoding='utf-8'))['id']
        if args.new_grasp_id:
            demos[0] = ('custom_grasp', '自定义瓶子抓取', 'my_grasp.yaml', 'pantene_bottle', 'object')
        grasp_id = 'bottle_side_grasp_right'
        for key, label, template, object_name, argument in demos:
            local_template = inputs / 'interactions' / template
            local_template.parent.mkdir(exist_ok=True)
            if not local_template.exists():
                if key == 'custom_grasp':
                    fork_grasp(data / 'interactions/bottle.yaml', local_template, library, args.new_grasp_id)
                else:
                    shutil.copy2(data / 'interactions' / template, local_template)
            if key in ('bottle_grasp', 'custom_grasp'):
                grasp_id = yaml.safe_load(local_template.read_text(encoding='utf-8'))['id']
                if args.new_grasp_id and grasp_id != args.new_grasp_id:
                    parser.error('This workspace already has a different grasp ID. Choose a new --workdir.')
            entries.append(dict(id=key, label=label, scene_instance=str(scene),
                                interaction_template=str(local_template), object=object_name,
                                object_argument=argument))
        catalog = inputs / 'binding_workspaces.json'
        catalog.write_text(json.dumps({'schema': 'g1_interaction_binding_workspace_catalog_v1',
                                       'workspaces': entries}, indent=2), encoding='utf8')
        try:
            validate_skill_catalog(catalog, args.skill)
        except (OSError, ValueError, RuntimeError, yaml.YAMLError) as error:
            return report_catalog_error(error)
        task_file = inputs / ('my_task.yaml' if args.new_grasp_id else 'example_task.yaml')
        if not task_file.exists():
            task_file.write_text(yaml.safe_dump({
                'schema': 'g1_semantic_task_v1', 'id': 'custom_bottle_pick_place',
                'description': 'Pick up the bottle, walk to the other table, and place it in the open box.',
                'scene_instance': scene.name,
                'steps': [{'op': 'grasp', 'object': 'pantene_bottle', 'hand': 'right', 'template': grasp_id},
                          {'op': 'place_in', 'object': 'pantene_bottle', 'target': 'task2_open_box',
                           'hand': 'right', 'template': 'container_place_in_right'}]}, sort_keys=False), encoding='utf-8')
        if args.init_only:
            print(json.dumps(dict(workspace_catalog=str(catalog), bindings=str(library), task=str(task_file),
                                  interactions=str(inputs / 'interactions'), scene=str(scene)), indent=2))
            return 0
        cmd = ['-m', 'scripts.serve_g1_interaction_binding_author',
               '--workspace-catalog', str(catalog), '--binding-library', str(library)]
    if args.skill:
        cmd += ['--workspace-id', args.skill]
    cmd += ['--host', '127.0.0.1', '--port', str(args.port)]
    env = dict(os.environ, PYTHONUTF8='1', G1_TRACKING_PYTHON=sys.executable, HUSCALE_VISER_LANG=args.lang,
               G1_SONIC_PLANNER_PATH=str(planner), G1_SONIC_PROVIDER='cpu',
               HUSCALE_PREVIEW_TIMEOUT_S=str(args.preview_timeout),
               HUSCALE_IK_TIMEOUT_S=str(args.ik_timeout),
               HUSCALE_PREVIEW_OUTPUT=str(work / 'previews'))
    env['HUSCALE_PREVIEW_GL'] = args.preview_gl or env.get('HUSCALE_RENDER_BACKEND') or env.get('MUJOCO_GL') or 'auto'
    if env['HUSCALE_PREVIEW_GL'] in ('disable', 'disabled', 'off') and args.preview_gl is None:
        env['HUSCALE_PREVIEW_GL'] = 'auto'
    runtime.configure_env(env, 'disable')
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


def fork_grasp(source, destination, library, new_id):
    import yaml
    from scripts.g1_shared_binding_sync import atomic_project_write

    template = yaml.safe_load(source.read_text(encoding='utf-8'))
    data = json.loads(library.read_text(encoding='utf-8'))
    records = {row['binding_id']: row for row in data['records']}
    new_records = {}

    def remap(value):
        if isinstance(value, list):
            for item in value:
                remap(item)
        elif isinstance(value, dict):
            if 'binding_id' in value:
                old = value['binding_id']
                renamed = 'binding_' + hashlib.sha256(f'{new_id}:{old}'.encode()).hexdigest()[:20]
                if renamed not in records:
                    new_records[renamed] = dict(copy.deepcopy(records[old]), binding_id=renamed)
                value['binding_id'] = renamed
            for item in value.values():
                remap(item)

    remap(template)
    template['id'] = new_id
    data['records'].extend(new_records.values())
    atomic_project_write(data, library)
    destination.write_text(yaml.safe_dump(template, sort_keys=False, allow_unicode=True), encoding='utf-8')


if __name__ == '__main__':
    raise SystemExit(main())
