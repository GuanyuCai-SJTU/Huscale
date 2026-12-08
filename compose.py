#!/usr/bin/env python3
"""Compose reusable calibrated interactions into a runnable HuScale task."""

import argparse
from dataclasses import replace
import json
import os
from pathlib import Path

from scripts import check_runtime as runtime
from scripts.release_skill_workspace import DEFAULT_WORKDIR, scaffold_preset, skill_paths
from collect import TASKS


def relative_to_file(value, path):
    value = Path(value).expanduser()
    return (value if value.is_absolute() else path.parent / value).resolve()


def composition_review(compiled, contract, source, scene_path, bindings):
    state = compiled.final_symbolic_state
    interactions = iter(compiled.interactions)
    calls = []
    for index, call in enumerate(compiled.task.steps, start=1):
        record = {
            'step': index, 'operation': call.semantic.value,
            'navigation_override': call.navigation, 'handoff_override_s': call.handoff_duration_s,
        }
        if call.navigation_goal is not None:
            x, y, yaw = call.navigation_goal
            record.update(goal_world_xy_m=[x, y], facing_yaw_deg=yaw, preconditions=[], effects=[])
        else:
            item = next(interactions)
            record.update(template=item.template_id, template_sha256=item.template_hash,
                          arguments={k: v for k, v in call.arguments.items() if k != 'template'},
                          preconditions=[p.to_dict() for p in item.preconditions],
                          effects=[p.to_dict() for p in item.effects])
        calls.append(record)
    return {
        'schema': 'huscale_composition_review_v1',
        'status': 'composition_checks_passed',
        'physical_validation': 'not_run',
        'recipe': str(source),
        'scene': str(scene_path),
        'bindings_sha256': runtime.sha256(bindings.expanduser().resolve()),
        'calls': calls,
        'segments': [
            {
                'id': segment.segment_id,
                'type': segment.segment_type,
                'skills': list(segment.interaction_ids),
                'handoff_duration_s': segment.handoff_duration_s,
                **({
                    'target_object': segment.navigation.target_object,
                    'goal_world_xyz': segment.navigation.target_root_pose.xyz,
                    'goal_world_yaw_rad': segment.navigation.target_root_pose.yaw_rad,
                    'via_world_xy_m': segment.navigation.required_via_points_xy_m,
                    'speed_m_s': segment.navigation.nominal_speed_m_s,
                    'terminal_hold_s': segment.navigation.terminal_hold_s,
                    'carried_objects': dict(segment.navigation.carried_objects),
                    'facing': 'route_then_goal_yaw' if segment.navigation.path_facing_only else 'skill_approach',
                } if segment.navigation else {
                    'phases': [{'name': p.name, 'duration_s': p.duration_s, 'hands': p.hands}
                               for p in segment.phases],
                }),
            }
            for segment in compiled.segments
        ],
        'terminal_symbolic_state': {'holding': state.holding, 'inside': state.object_container,
                                    'articulation': state.articulation_state},
        'rollout_acceptance_contract': contract,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument('--task', type=Path, help='Editable g1_semantic_task_v1 YAML/JSON recipe')
    selection.add_argument('--preset', choices=TASKS, help='Initialize or use an editable copy of one of the six recipes')
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument('--init-only', action='store_true', help='Create the preset workspace files without compiling')
    actions.add_argument('--check', action='store_true', help='Print a composition review without exporting a target')
    parser.add_argument('--workdir', type=Path, default=DEFAULT_WORKDIR, help='Same workspace used by calibrate.py')
    parser.add_argument('--interactions', type=Path, help='Override the workspace interaction YAML directory')
    parser.add_argument('--bindings', type=Path, help='Override the workspace binding library')
    parser.add_argument('--output', type=Path, help='New directory for the task target, backend project and review')
    args = parser.parse_args()
    if args.init_only and not args.preset:
        parser.error('--init-only requires --preset')
    if (args.check or args.init_only) and args.output:
        parser.error('--output applies to export, not --check or --init-only')
    if not (args.check or args.init_only or args.output):
        parser.error('Use --output for export or --check to review the recipe')
    if bool(args.interactions) != bool(args.bindings):
        parser.error('Specify --interactions and --bindings together')
    if args.init_only and args.bindings:
        parser.error('Choose another library at review/export time, after initializing the recipe')
    output = args.output.expanduser().resolve() if args.output else None
    try:
        if output is not None and output.exists():
            raise runtime.RuntimeCheckError(runtime.Issue('HS_OUTPUT', f'Output already exists: {output}.', 'Choose a new --output directory.'))
        runtime.require_base('compile', output=output)
        runtime.configure_env(os.environ, 'disable')
        import yaml
        from humanoidverse.task_generation.export_adapter import (
            build_backend_project_snapshot, build_existing_task_export, build_physical_success_contract,
            write_backend_project_snapshot, write_existing_task_export,
        )
        from humanoidverse.task_generation.interaction_registry import InteractionRegistry
        from humanoidverse.task_generation.scene_graph import SceneGraph
        from humanoidverse.task_generation.schemas import SceneInstance, SemanticTask, TaskGenerationError
        from humanoidverse.task_generation.task_compiler import compile_semantic_task, compiled_task_summary
        from humanoidverse.deploy_gripper.phase_keypoint_runtime import load_interactive_task_segment_plan
        try:
            paths = scaffold_preset(args.workdir, args.preset) if args.preset else skill_paths(args.workdir)
            if args.init_only:
                print(json.dumps({k: str(v) for k, v in paths.items()}, indent=2))
                return 0
            source = paths['task'] if args.preset else args.task.expanduser().resolve()
            interactions = args.interactions or paths['interactions']
            bindings = args.bindings or paths['bindings']
            task = SemanticTask.from_path(source)
            scene_path = relative_to_file(task.scene_instance, source)
            scene = SceneInstance.from_path(scene_path)
            mjcf = relative_to_file(scene.base_mjcf_path, scene_path)
            metadata = relative_to_file(scene.scene_metadata_path, scene_path)
            actual_hashes = dict(scene.asset_hashes, scene_mjcf=runtime.sha256(mjcf),
                                 scene_metadata=runtime.sha256(metadata),
                                 global_bindings=runtime.sha256(bindings.expanduser().resolve()))
            scene = replace(scene, base_mjcf_path=str(mjcf), scene_metadata_path=str(metadata), asset_hashes=actual_hashes)
            registry = InteractionRegistry.from_paths(interactions, bindings)
            compiled = compile_semantic_task(task, SceneGraph(scene), registry)
            export_contract = build_physical_success_contract(compiled)
            review = composition_review(compiled, export_contract, source, scene_path, bindings)
            if args.check:
                print(json.dumps(review, indent=2, ensure_ascii=False))
                return 0
            backend = output / 'task.backend_project.json'
            target = output / 'generated_task.json'
            project = build_backend_project_snapshot(compiled, repo_root=runtime.ROOT, project_path=backend)
            output.mkdir(parents=True)
            write_backend_project_snapshot(project, backend)
            export = build_existing_task_export(compiled, repo_root=runtime.ROOT, backend_project_path=backend)
            write_existing_task_export(export, target)
            load_interactive_task_segment_plan(target)
            review_path = output / 'composition_review.json'
            review_path.write_text(json.dumps(review, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
            print(json.dumps({'generated_task': str(target), 'review': str(review_path),
                              'summary': compiled_task_summary(compiled)}, indent=2))
        except TaskGenerationError as error:
            return runtime.report_error(runtime.Issue('HS_COMPOSE', 'Task compilation failed.',
                                                        'Check the scene objects, template readiness and step preconditions.',
                                                        json.dumps(error.to_dict(), ensure_ascii=False)))
        except yaml.YAMLError as error:
            return runtime.report_error(runtime.Issue('HS_COMPOSE', 'Cannot parse a YAML input.',
                                                        'Check YAML indentation and values in the task, scene and skill files.', str(error)))
    except runtime.RuntimeCheckError as error:
        return runtime.report_error(error)
    except (OSError, ValueError, RuntimeError) as error:
        return runtime.report_error(runtime.Issue('HS_COMPOSE', 'Could not load or export the task.',
                                                   'Keep the scene, templates and bindings available at their referenced paths.', str(error)))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
