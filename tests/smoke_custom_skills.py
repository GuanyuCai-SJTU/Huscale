"""Exercise skill isolation, task composition, and symbolic order without SONIC."""

import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import yaml


ROOT = Path(__file__).resolve().parents[1]


def run(*args):
    return subprocess.run([sys.executable, *map(str, args)], cwd=ROOT,
                          capture_output=True, encoding='utf-8', errors='replace', timeout=75)


with TemporaryDirectory(prefix='huscale-custom-smoke-') as temp:
    root = Path(temp)
    fork = run('calibrate.py', '--mode', 'binding', '--init-only', '--workdir', root,
               '--new-grasp-id', 'my_bottle_grasp')
    assert fork.returncode == 0, fork.stderr
    manifest = json.loads(fork.stdout)
    templates = Path(manifest['interactions'])
    included = yaml.safe_load((ROOT / 'data/g1_task_generation/interactions/bottle.yaml').read_text(encoding='utf-8'))
    authored = yaml.safe_load((templates / 'my_grasp.yaml').read_text(encoding='utf-8'))

    def bindings(skill):
        return {item['binding_template']['binding_id']
                for phase in skill['manipulation']['phases'] if phase.get('targets')
                for item in phase['targets'].values()}

    assert authored['id'] == 'my_bottle_grasp'
    assert bindings(authored) and bindings(authored).isdisjoint(bindings(included))
    command = ['compose.py', '--interactions', templates, '--bindings', manifest['bindings']]
    ok = run(*command, '--task', manifest['task'], '--output', root / 'valid')
    assert ok.returncode == 0, ok.stderr
    report = json.loads(ok.stdout)
    assert report['summary']['interaction_templates'] == ['my_bottle_grasp', 'container_place_in_right']
    assert report['summary']['sonic_segments'] == 2 and report['summary']['ik_segments'] == 2
    assert Path(report['generated_task']).is_file()

    task = Path(manifest['task'])
    program = yaml.safe_load(task.read_text(encoding='utf-8'))
    program['steps'].reverse()
    reversed_task = task.with_name('invalid_order.yaml')
    reversed_task.write_text(yaml.safe_dump(program), encoding='utf-8')
    bad = run(*command, '--task', reversed_task, '--output', root / 'invalid')
    assert bad.returncode == 2 and 'HS_COMPOSE' in bad.stderr and 'holding' in bad.stderr, bad.stderr
    print('Custom binding IDs, two-skill export and rejection of placement before grasp verified.')
