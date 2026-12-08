"""Semantic task registry and custom scene inputs for the G1 editor.

Task numbers identify the seven authored task chains. They are deliberately
not inferred from ``scene/scene/taskN``: those are historical asset IDs.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import os
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class InteractiveIKTaskProfile:
    task_id: str
    display_name_zh: str
    description_zh: str
    source_task: str
    scene_mjcf_path: Path
    scene_metadata_path: Path | None
    default_project_path: Path


def _profile(
    task_id: str,
    display_name_zh: str,
    description_zh: str,
    source_task: str,
    scene_mjcf_path: str,
    scene_metadata_path: str | None,
) -> InteractiveIKTaskProfile:
    return InteractiveIKTaskProfile(
        task_id=task_id,
        display_name_zh=display_name_zh,
        description_zh=description_zh,
        source_task=source_task,
        scene_mjcf_path=(REPO_ROOT / scene_mjcf_path).resolve(),
        scene_metadata_path=(
            None
            if scene_metadata_path is None
            else (REPO_ROOT / scene_metadata_path).resolve()
        ),
        default_project_path=(
            REPO_ROOT / f"data/g1_interactive_ik_projects/{task_id}/project.json"
        ).resolve(),
    )


BUILTIN_TASK_PROFILES = {
    "task1": _profile(
        "task1",
        "任务 1｜单手抓瓶并稳定抬起",
        "接近桌面瓶子，单手真实抓取、抬起并稳定保持。",
        "semantic_task1_single_hand_bottle_lift",
        "logs/grasp_scene/g1_with_hand_attempt_000001_worker00_scene_metadata_98bd091f6efa.xml",
        "data/g1_grasp_batch/task1_pure_tracking_success_v11_20260827/attempts/attempt_000001_worker00/scene_metadata.json",
    ),
    "task2": _profile(
        "task2",
        "任务 2｜同桌抓瓶并放入开口箱",
        "抓起同桌瓶子，越过箱沿后掌心向下释放到开口箱内。",
        "semantic_task2_same_table_open_box",
        "scene/scene/task2/g1/scene_43dof.xml",
        "scene/scene/task2/task2_bottle_open_box.json",
    ),
    "task3": _profile(
        "task3",
        "任务 3｜踩踏板并把瓶子投入垃圾桶",
        "持瓶导航到垃圾桶，踩下踏板打开盖子，投放并恢复稳定。",
        "semantic_task3_pedal_trash_bin",
        "logs/task10_trash_runtime/xmls/g1_with_hand.xml",
        "logs/task10_trash_runtime/metadata/scene_metadata.json",
    ),
    "task4": _profile(
        "task4",
        "任务 4｜转把手、开门并穿过门框",
        "真实压动横杆把手并开门，接续 SONIC 穿门后恢复稳定。",
        "semantic_task4_standing_passive_door",
        "scene/scene/task18/g1/scene_43dof.xml",
        "scene/scene/task18/task18_standing_door.json",
    ),
    "task5": _profile(
        "task5",
        "任务 5｜抓瓶、开抽屉、放入并关闭",
        "左手持瓶、右手操作抽屉，放入瓶子后关闭并恢复姿态。",
        "semantic_task5_bottle_drawer",
        "logs/task10_drawer_runtime/xmls/g1_with_hand.xml",
        "logs/task10_drawer_runtime/metadata/scene_metadata.json",
    ),
    "task6": _profile(
        "task6",
        "任务 6｜双桌双瓶连续换手往返",
        "无 reset 完成双桌搬运、真实落姿重抓、左右手切换与返程放置。",
        "semantic_task6_dual_table_dual_bottle_roundtrip",
        "logs/grasp_scene/g1_with_hand_attempt_000003_worker00_scene_metadata_de61e0ed187a.xml",
        "data/g1_roundtrip/task6_canonical_left_grasp_v31_20260827/attempts/attempt_000003_worker00/scene_metadata.json",
    ),
}

if release_root := os.environ.get('HUSCALE_IK_TASKS_DIR'):
    for task_id, profile in list(BUILTIN_TASK_PROFILES.items()):
        inputs = Path(release_root) / task_id
        BUILTIN_TASK_PROFILES[task_id] = replace(profile, scene_mjcf_path=inputs / 'scene_room.xml',
            scene_metadata_path=inputs / 'metadata.json',
            default_project_path=inputs / 'generated_task.backend_project.json')


def resolve_interactive_ik_project_inputs(
    *,
    task_id: str | None,
    project_path: Path | None,
    scene_mjcf_path: Path | None,
    scene_metadata_path: Path | None,
) -> dict[str, Path | str | None]:
    """Resolve a semantic built-in task or an explicitly imported MJCF."""

    selected = str(task_id or "").strip().lower()
    if not selected and project_path is None and scene_mjcf_path is None:
        selected = "task2"
    if selected and selected != "custom" and selected not in BUILTIN_TASK_PROFILES:
        raise ValueError(
            f"Unsupported built-in task {selected!r}; expected task1..task7 or custom"
        )
    if selected in BUILTIN_TASK_PROFILES:
        profile = BUILTIN_TASK_PROFILES[selected]
        scene = Path(scene_mjcf_path or profile.scene_mjcf_path).expanduser().resolve()
        metadata = (
            Path(scene_metadata_path).expanduser().resolve()
            if scene_metadata_path is not None
            else profile.scene_metadata_path
        )
        project = Path(project_path or profile.default_project_path).expanduser().resolve()
        profile_id = selected
    else:
        project = Path(
            project_path
            or REPO_ROOT / "data/g1_interactive_ik_projects/custom/project.json"
        ).expanduser().resolve()
        if scene_mjcf_path is None:
            if project.is_file():
                return {
                    "profile_id": "saved_project",
                    "project_path": project,
                    "scene_mjcf_path": None,
                    "scene_metadata_path": None,
                }
            raise ValueError(
                "A new custom project requires --scene (an MJCF/XML asset entry file)"
            )
        scene = Path(scene_mjcf_path).expanduser().resolve()
        metadata = (
            None
            if scene_metadata_path is None
            else Path(scene_metadata_path).expanduser().resolve()
        )
        profile_id = "custom"
    if not scene.is_file():
        raise FileNotFoundError(f"Interactive IK scene does not exist: {scene}")
    if metadata is not None and not metadata.is_file():
        raise FileNotFoundError(f"Interactive IK metadata does not exist: {metadata}")
    return {
        "profile_id": profile_id,
        "project_path": project,
        "scene_mjcf_path": scene,
        "scene_metadata_path": metadata,
    }
