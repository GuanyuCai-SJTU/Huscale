"""Run interactive IK in a bounded child process, separate from the UI."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def solve_preview(project, *, timeline=False):
    from scripts.g1_interactive_ik_project import _jsonable

    timeout = int(os.environ.get('HUSCALE_IK_TIMEOUT_S', '120'))
    with tempfile.TemporaryDirectory(prefix='huscale-ik-') as temp:
        request = Path(temp) / 'request.json'
        result = Path(temp) / 'result.json'
        request.write_text(json.dumps(_jsonable(project)), encoding='utf-8')
        env = dict(os.environ)
        env.setdefault('OMP_NUM_THREADS', '1')
        env.setdefault('OPENBLAS_NUM_THREADS', '1')
        try:
            run = subprocess.run([sys.executable, '-m', 'scripts.viser_ik_worker', str(request),
                                  str(result), 'timeline' if timeline else 'phase'],
                                 cwd=Path(__file__).resolve().parents[1], capture_output=True,
                                 encoding='utf-8', errors='replace', timeout=timeout, env=env)
        except subprocess.TimeoutExpired as error:
            raise RuntimeError(f'IK timed out after {timeout}s. Your project was not changed.') from error
        if run.returncode or not result.is_file():
            detail = (run.stderr or run.stdout).strip()[-2400:]
            raise RuntimeError(f'IK worker exited with code {run.returncode}. {detail}')
        return json.loads(result.read_text(encoding='utf-8'))


def main():
    from scripts.g1_interactive_ik_project import _jsonable
    from scripts.g1_interactive_ik_solver import solve_project_keyframes, solve_project_fast_preview_timeline

    request, result, mode = sys.argv[1:]
    project = json.loads(Path(request).read_text(encoding='utf-8'))
    solve = solve_project_fast_preview_timeline if mode == 'timeline' else solve_project_keyframes
    Path(result).write_text(json.dumps(_jsonable(solve(project))), encoding='utf-8')


if __name__ == '__main__':
    main()
