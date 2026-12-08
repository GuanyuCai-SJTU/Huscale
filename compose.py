#!/usr/bin/env python3
"""Compose reusable calibrated interactions into a runnable HuScale task."""

import argparse
from dataclasses import replace
import json
import os
from pathlib import Path

from scripts import check_runtime as runtime


def relative_to_file(value, path):
    value = Path(value).expanduser()
    return (value if value.is_absolute() else path.parent / value).resolve()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', required=True, type=Path, help='g1_semantic_task_v1 YAML/JSON')
    parser.add_argument('--interactions', required=True, type=Path, help='Directory of calibrated interaction YAMLs')
    parser.add_argument('--bindings', required=True, type=Path, help='Shared binding JSON referenced by the templates')
    parser.add_argument('--output', required=True, type=Path, help='New directory for the task export and backend project')
    args = parser.parse_args()
    output = args.output.expanduser().resolve()
    try:
        if output.exists():
            raise runtime.RuntimeCheckError(runtime.Issue('HS_OUTPUT', f'Output already exists: {output}.', 'Choose a new --output directory.'))
        runtime.require_base('compile', output=output)
        runtime.configure_env(os.environ, 'disable')
        import yaml
        from humanoidverse.task_generation.export_adapter import (
            build_backend_project_snapshot, build_existing_task_export,
            write_backend_project_snapshot, write_existing_task_export,
        )
        from humanoidverse.task_generation.interaction_registry import InteractionRegistry
        from humanoidverse.task_generation.scene_graph import SceneGraph
        from humanoidverse.task_generation.schemas import SceneInstance, SemanticTask, TaskGenerationError
        from humanoidverse.task_generation.task_compiler import compile_semantic_task, compiled_task_summary
        from humanoidverse.deploy_gripper.phase_keypoint_runtime import load_interactive_task_segment_plan
        try:
            source = args.task.expanduser().resolve()
            task = SemanticTask.from_path(source)
            scene_path = relative_to_file(task.scene_instance, source)
            scene = SceneInstance.from_path(scene_path)
            scene = replace(scene, base_mjcf_path=str(relative_to_file(scene.base_mjcf_path, scene_path)),
                            scene_metadata_path=str(relative_to_file(scene.scene_metadata_path, scene_path)))
            registry = InteractionRegistry.from_paths(args.interactions, args.bindings)
            compiled = compile_semantic_task(task, SceneGraph(scene), registry)
            backend = output / 'task.backend_project.json'
            target = output / 'generated_task.json'
            project = build_backend_project_snapshot(compiled, repo_root=runtime.ROOT, project_path=backend)
            output.mkdir(parents=True)
            write_backend_project_snapshot(project, backend)
            export = build_existing_task_export(compiled, repo_root=runtime.ROOT, backend_project_path=backend)
            write_existing_task_export(export, target)
            load_interactive_task_segment_plan(target)
            print(json.dumps({'generated_task': str(target), 'summary': compiled_task_summary(compiled)}, indent=2))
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
