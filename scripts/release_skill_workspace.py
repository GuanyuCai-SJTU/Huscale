"""Materialize the editable skill library and task recipes without editing the release."""
import json
import math
from pathlib import Path
import shutil

from collect import ROOT, TASKS, materialize

DATA = ROOT / 'data/g1_task_generation'
DATA_BINDINGS = ROOT / 'data/g1_interactive_ik_projects/shared/global_object_keypoint_bindings_g1.json'
CATALOG = json.loads((DATA / 'skill_catalog.json').read_text(encoding='utf-8'))['skills']
DEFAULT_WORKDIR = ROOT / 'runs/authoring'


def _json(path, record):
    path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def materialize_scene(work, preset):
    import yaml

    location = work / 'scenes' / preset
    scene = location / 'scene.yaml'
    if not scene.is_file():
        materialize(preset, location)
        # The original bedside snapshot supported "open" on the upper drawer.
        # Its composed stow uses the same drawer as a containment target as well.
        if preset == 'task4':
            data = yaml.safe_load(scene.read_text(encoding='utf-8'))
            modes = data['objects']['real_deploy_drawer_upper_drawer']['interaction_modes']
            if 'place_in' not in modes:
                modes.append('place_in')
            scene.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding='utf-8')
    return scene


def skill_paths(work):
    work = Path(work).expanduser().resolve()
    base = work / 'skills'
    return {'workspace_catalog': base / 'catalog.json', 'bindings': base / 'bindings.json',
            'interactions': base / 'interactions'}


def scaffold_skills(work):
    paths = skill_paths(work)
    work = Path(work).expanduser().resolve()
    paths['interactions'].mkdir(parents=True, exist_ok=True)
    if not paths['bindings'].is_file():
        shutil.copy2(DATA_BINDINGS, paths['bindings'])
    workspaces = []
    for item in CATALOG:
        template = paths['interactions'] / item['file']
        if not template.is_file():
            shutil.copy2(DATA / 'interactions' / item['file'], template)
        scene = materialize_scene(work, item['task'])
        workspaces.append({
            'id': item['id'], 'label': item['label'], 'scene_instance': str(scene),
            'interaction_template': str(template), 'object': item['object'],
            'object_argument': item['object_argument'],
        })
    if not paths['workspace_catalog'].is_file():
        _json(paths['workspace_catalog'], {'schema': 'g1_interaction_binding_workspace_catalog_v1',
                                           'workspaces': workspaces})
    return paths


def scaffold_preset(work, preset):
    import yaml

    if preset not in TASKS:
        raise ValueError(f'Unknown task preset: {preset}')
    work = Path(work).expanduser().resolve()
    paths = scaffold_skills(work)
    scene = materialize_scene(work, preset)
    recipe = work / 'recipes' / f'{preset}.yaml'
    recipe.parent.mkdir(exist_ok=True)
    if not recipe.is_file():
        command = yaml.safe_load((scene.parent / 'command.yaml').read_text(encoding='utf-8'))
        command['scene_instance'] = f'../scenes/{preset}/scene.yaml'
        baseline = json.loads((scene.parent / 'generated_task.json').read_text(encoding='utf-8'))
        if len(baseline['segments']) != 2 * len(command['steps']):
            raise ValueError(f'Unexpected preset segment count: {preset}')
        for i, step in enumerate(command['steps']):
            nav, ik = baseline['segments'][2*i:2*i+2]
            if (nav['segment_type'], ik['segment_type']) != ('sonic', 'ik'):
                raise ValueError(f'Unexpected preset segment order: {preset}')
            if step['template'] == 'cola_side_grasp_left_table_approach':
                step['template'] = 'cola_side_grasp_left'
            data = nav['navigation']
            goal = data['goal_root_position']
            heading = data['goal_facing_yaw_rad']
            c, s = math.cos(heading), math.sin(heading)
            points = []
            for world_x, world_y in data.get('required_via_points_xy_m', []):
                dx, dy = world_x-goal[0], world_y-goal[1]
                points.append([c*dx+s*dy, -s*dx+c*dy])
            local = {}
            if points:
                local['via_goal_heading_xy_m'] = points
            for option, key, default in (('speed_m_s', 'nominal_speed_m_s', .40),
                                         ('departure_retreat_m', 'departure_retreat_m', 0.0),
                                         ('terminal_hold_s', 'terminal_hold_s', 0.0)):
                val = data.get(key, default)
                if val != default:
                    local[option] = val
            if local:
                step['navigation'] = local
            if nav['handoff_duration_s'] == ik['handoff_duration_s'] != 1:
                step['handoff_duration_s'] = nav['handoff_duration_s']
        recipe.write_text(yaml.safe_dump(command, allow_unicode=True, sort_keys=False), encoding='utf-8')
    return {'task': recipe, 'scene': scene, **paths}
