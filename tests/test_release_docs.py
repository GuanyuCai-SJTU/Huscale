"""Offline checks for the shipped bilingual documentation and example paths."""

import ast
import json
from pathlib import Path
import re
import sys
import unittest
import unicodedata
from urllib.parse import unquote, urlsplit
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PAIRS = (
    ('README.md', 'README.zh-CN.md'),
    ('docs/release-guide.md', 'docs/release-guide.zh-CN.md'),
    ('docs/custom-skills.md', 'docs/custom-skills.zh-CN.md'),
    ('docs/viser-controls.md', 'docs/viser-controls.zh-CN.md'),
    ('docs/task-composition.md', 'docs/task-composition.zh-CN.md'),
    ('docs/troubleshooting.md', 'docs/troubleshooting.zh-CN.md'),
)
DOCS = {ROOT / name: (ROOT / name).read_text(encoding='utf-8') for pair in PAIRS for name in pair}
NOTICE = ROOT / 'THIRD_PARTY_NOTICES.md'
DOCS[NOTICE] = NOTICE.read_text(encoding='utf-8')
LINK = re.compile(r'\]\(([^\s)]+)(?:\s+"[^"]*")?\)|\b(?:href|src)="([^"]+)"')
FENCES = re.compile(r'^\x60\x60\x60[^\n]*\n.*?^\x60\x60\x60[ \t]*$', re.M | re.S)
BASH = re.compile(r'^\x60\x60\x60bash\s*\n(.*?)^\x60\x60\x60[ \t]*$', re.M | re.S)


def links(data):
    return (md or html for md, html in LINK.findall(FENCES.sub('', data)))


def anchors(data):
    slugs = set(re.findall(r'\b(?:id|name)="([^"]+)"', data))
    for title in re.findall(r'^#{1,6}\s+(.+)$', FENCES.sub('', data), re.M):
        bare = re.sub(r'\[([^]]+)\]\([^)]+\)', r'\1', title.strip().lower())
        slug = ''.join(
            '-' if c == ' ' else c
            for c in bare
            if c in ' -_' or unicodedata.category(c)[0] in 'LMN'
        )
        candidate, count = slug, 1
        while candidate in slugs:
            candidate = f'{slug}-{count}'
            count += 1
        slugs.add(candidate)
    return slugs


def bash_examples(data):
    for block in BASH.findall(data):
        yield [
            re.sub(r'\s+', ' ', re.sub(r'--lang (?:en|zh)\b', '--lang LOCALE', line.strip()))
            for line in block.replace(chr(92) + '\n', ' ').splitlines()
            if line.strip() and not line.lstrip().startswith('#')
        ]


def cli_flags(path):
    flags = set()
    for node in ast.walk(ast.parse(path.read_text(encoding='utf-8'))):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == 'add_argument':
            flags.update(a.value for a in node.args if isinstance(a, ast.Constant) and isinstance(a.value, str)
                         and a.value.startswith('--'))
    return flags


class ReleaseDocumentationTests(unittest.TestCase):
    def test_relative_links_and_fragments(self):
        for source, data in DOCS.items():
            self.assertEqual(data.count('```') % 2, 0, source)
            for value in links(data):
                url = urlsplit(value)
                if url.scheme or url.netloc:
                    continue
                target = (source.parent / unquote(url.path)).resolve() if url.path else source
                with self.subTest(source=source.name, link=value):
                    self.assertTrue(target.exists())
                    parts = target.relative_to(ROOT).parts
                    parent = ROOT
                    for part in parts:
                        self.assertIn(part, {entry.name for entry in parent.iterdir()})
                        parent /= part
                    if url.fragment:
                        self.assertIn(unquote(url.fragment), anchors(target.read_text(encoding='utf-8')))

    def test_bilingual_pages_cross_link_and_are_reachable_from_home(self):
        for left, right in PAIRS:
            a, b = ROOT / left, ROOT / right
            self.assertIn(b.name, set(links(DOCS[a])), a)
            self.assertIn(a.name, set(links(DOCS[b])), b)
        for language in (0, 1):
            home = ROOT / PAIRS[0][language]
            for docs in PAIRS[1:]:
                self.assertIn(docs[language], set(links(DOCS[home])))

    def test_guides_use_same_commands_and_get_started_paths(self):
        for left, right in (*PAIRS[1:3], PAIRS[4]):
            self.assertEqual(list(bash_examples(DOCS[ROOT / left])), list(bash_examples(DOCS[ROOT / right])), left)

    def test_documented_public_flags_are_accepted(self):
        commands = {'calibrate.py': 'calibrate.py', 'collect.py': 'collect.py', 'compose.py': 'compose.py'}
        commands.update({
            f'-m scripts.{name}': f'scripts/{name}.py'
            for name in ('check_runtime', 'render_g1_replay', 'augment_g1_rollout_ego_rgb_from_replay')
        })
        for command, script in commands.items():
            flags = cli_flags(ROOT / script)
            for path, data in DOCS.items():
                for block in bash_examples(data):
                    for line in block:
                        if line.startswith(f'python {command} '):
                            for flag in re.findall(r'(?<!\S)--[a-z][a-z0-9-]*(?=\s|=|$)', line):
                                self.assertIn(flag, flags, (path, line))

    def test_six_task_scene_assets_and_names(self):
        tasks = json.loads((ROOT / 'tasks/index.json').read_text(encoding='utf-8'))
        self.assertEqual(set(tasks), {f'task{i}' for i in range(1, 7)})
        for key, metadata in tasks.items():
            for language in (0, 1):
                self.assertIn(f'| `{key}` |', DOCS[ROOT / PAIRS[1][language]])
            self.assertIn(f'| `{key}` | {metadata["name"]} |', DOCS[ROOT / PAIRS[1][0]])
            task = ROOT / 'tasks' / key
            for filename in ('generated_task.json', 'generated_task.backend_project.json', 'metadata.json'):
                self.assertTrue((task / filename).is_file(), task / filename)
            plan = json.loads((task / 'generated_task.json').read_text(encoding='utf-8'))
            backend = json.loads((task / 'generated_task.backend_project.json').read_text(encoding='utf-8'))
            context = plan['execution_context']
            runtime_paths = [
                plan['project_path'], context['scene_mjcf_path'], context['scene_metadata_path'],
                context['auto_route_default_pose_path'],
                backend['scene']['mjcf_path'], backend['scene']['metadata_path'],
            ]
            for spec in runtime_paths:
                path = Path(spec.replace('@REPO@', str(ROOT)).replace('@TASK@', str(task)))
                self.assertTrue((task / path).is_file(), (key, spec))
            for element in ET.parse(task / 'scene_room.xml').iter():
                if asset := element.get('file'):
                    path = Path(asset.replace('@REPO@', str(ROOT)).replace('@TASK@', str(task)))
                    self.assertTrue((task / path).is_file(), (key, asset))

    def test_diagnostic_codes_are_documented_in_both_languages(self):
        codes = set()
        for name in ('collect.py', 'calibrate.py', 'compose.py', 'scripts/check_runtime.py',
                     'scripts/render_g1_replay.py', 'scripts/run_g1_interaction_binding_physics_preview.py',
                     'scripts/augment_g1_rollout_ego_rgb_from_replay.py'):
            codes.update(re.findall(r'\bHS_[A-Z0-9_]+\b', (ROOT / name).read_text(encoding='utf-8')))
        for name in PAIRS[-1]:
            for code in codes:
                self.assertIn(f'`{code}`', DOCS[ROOT / name])


if __name__ == '__main__':
    unittest.main()
