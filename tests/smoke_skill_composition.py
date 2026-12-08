"""Run after installing the release dependencies. No SONIC weights are needed."""
import json
from pathlib import Path
import socket
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import yaml
from scripts.release_skill_workspace import scaffold_preset


def run(*args):
    return json.loads(subprocess.check_output(
        [sys.executable, str(ROOT / "compose.py"), *map(str, args)], cwd=ROOT, encoding="utf-8",
    ))


def main(work):
    paths = scaffold_preset(work, "task6")
    assert len(json.loads(paths["workspace_catalog"].read_text(encoding="utf-8"))["workspaces"]) == 7
    for flags in (("--init-only",), ()):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        invalid = subprocess.run(
            [sys.executable, str(ROOT / "calibrate.py"), "--workdir", str(work),
             "--port", str(port), "--skill", "misspelled", *flags],
            cwd=ROOT, encoding="utf-8", capture_output=True,
        )
        assert invalid.returncode == 2
        assert "[HS_INPUT]" in invalid.stderr and "grasp_bottle_right" in invalid.stderr
        assert "Traceback" not in invalid.stderr
    reviews = [run("--preset", f"task{i}", "--workdir", work, "--check") for i in range(1, 7)]
    expected = [1, 2, 2, 2, 2, 4]
    for review, count in zip(reviews, expected, strict=True):
        assert [segment["type"] for segment in review["segments"]] == ["sonic", "ik"] * count
        assert review["physical_validation"] == "not_run"
    left5, left6 = reviews[4]["calls"][0], reviews[5]["calls"][2]
    assert left5["template"] == left6["template"] == "cola_side_grasp_left"
    assert left5["template_sha256"] == left6["template_sha256"]
    assert abs(left6["navigation_override"]["via_goal_heading_xy_m"][0][0] + 0.45) < 1e-6

    paths = scaffold_preset(work, "task2")
    recipe = yaml.safe_load(paths["task"].read_text(encoding="utf-8"))
    spawn = yaml.safe_load(paths["scene"].read_text(encoding="utf-8"))["robot_spawn"]["xyz"]
    for index, distance in enumerate((.20, .42)):
        recipe["steps"].insert(index, {"op": "navigate", "goal_world_xy_m": [spawn[0] + distance, spawn[1]],
                                        "facing_yaw_deg": 0., "handoff_duration_s": .9})
    text = yaml.safe_dump(recipe, allow_unicode=True, sort_keys=False)
    paths["task"].write_text(text, encoding="utf-8")
    scaffold_preset(work, "task2")
    assert paths["task"].read_text(encoding="utf-8") == text
    result = run("--preset", "task2", "--workdir", work, "--output", work / "compiled_multi")
    export = json.loads(Path(result["generated_task"]).read_text(encoding="utf-8"))
    review = json.loads(Path(result["review"]).read_text(encoding="utf-8"))
    assert [s["segment_type"] for s in export["segments"]] == ["sonic", "sonic", "sonic", "ik", "sonic", "ik"]
    assert [s["operation"] for s in review["calls"]] == ["navigate", "navigate", "grasp", "place_in"]
    assert export["segments"][0]["navigation"]["path_facing_only"] is True
    assert export["segments"][1]["navigation"]["start_pose_source"] == "previous_segment_terminal_reference"
    assert export["transitions"][0]["duration_s"] == 0.9
    assert export["segments"][3]["ik_plan"]["phases"][0]["hands"] == {"left": "hold", "right": "hold"}
    project = json.loads((work / "compiled_multi" / "task.backend_project.json").read_text(encoding="utf-8"))
    assert project["task_timeline"]["segments"][1]["navigation"]["path_facing_only"] is True
    assert project["physical_success_contract"] == export["physical_success_contract"]
    # Split the original IK timeline without altering skill meaning or the order of hand events.
    grasp_file = paths["interactions"] / "bottle.yaml"
    grasp = yaml.safe_load(grasp_file.read_text(encoding="utf-8"))
    phases = grasp.pop("manipulation")["phases"]
    grasp["sequence"] = [
        {"segment_type": "sonic", "name": "approach", "navigation": grasp.pop("navigation")},
        {"segment_type": "ik", "name": "reach", "phases": phases[:1], "handoff_duration_s": .9},
        {"segment_type": "ik", "name": "capture and lift", "phases": phases[1:], "handoff_duration_s": 1.2},
    ]
    grasp_file.write_text(yaml.safe_dump(grasp, sort_keys=False), encoding="utf-8")
    result = run("--preset", "task2", "--workdir", work, "--output", work / "compiled_adjacent")
    export = json.loads(Path(result["generated_task"]).read_text(encoding="utf-8"))
    assert [s["segment_type"] for s in export["segments"]] == ["sonic", "sonic", "sonic", "ik", "ik", "sonic", "ik"]
    assert export["transitions"][3]["duration_s"] == 1.2
    print("Seven shared templates, six editable recipes, and ordered multi-SONIC/multi-IK export passed.")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        main(Path(sys.argv[1]).resolve())
    else:
        with tempfile.TemporaryDirectory() as tmp:
            main(Path(tmp))
