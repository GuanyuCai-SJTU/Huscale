"""Operation-specific HuScale checks. No non-stdlib imports in the launcher."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import importlib
import json
import os
from pathlib import Path
import platform
import shutil
import socket
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
PLANNER = ROOT / 'models/sonic/planner_sonic.onnx'
PLANNER_SHA = '39b553e197f62f077975ba38512bc04781a3fc37c2af7c6756e04629f760edea'
BACKENDS = ('auto', 'egl', 'egl-software', 'osmesa', 'glfw')
PROFILES = ('editor', 'tracker', 'collect', 'rgb', 'replay', 'preview')
_SIMULATION_MODULES = ('mujoco', 'numpy', 'scipy', 'torch', 'onnxruntime', 'omegaconf', 'hydra',
                       'yaml', 'joblib', 'loguru', 'lxml.etree', 'trimesh', 'easydict', 'rich', 'stl', 'termcolor')
MODULES = {
    'editor': ('mujoco', 'numpy', 'scipy', 'viser', 'yaml', 'trimesh', 'torch', 'joblib'),
    'compile': ('mujoco', 'numpy', 'scipy', 'yaml', 'trimesh', 'torch', 'omegaconf', 'joblib'),
    'tracker': ('numpy', 'onnxruntime', 'omegaconf'),
    'collect': _SIMULATION_MODULES,
    'rgb': ('mujoco', 'numpy'),
    'replay': ('mujoco', 'numpy', 'imageio', 'PIL'),
    'preview': _SIMULATION_MODULES,
}
DOC = 'docs/troubleshooting.md'


@dataclass(frozen=True)
class Issue:
    code: str
    message: str
    hint: str
    detail: str = ''

    def __str__(self):
        text = f'[{self.code}] {self.message} {self.hint} ({DOC})'
        return f'{text}\n  {self.detail}' if self.detail else text


class RuntimeCheckError(RuntimeError):
    def __init__(self, issue: Issue):
        self.issue = issue
        super().__init__(str(issue))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def configure_env(env, backend):
    """Set OpenGL before imports. Only software profiles override device hints."""
    env['MUJOCO_GL'] = 'egl' if backend == 'egl-software' else backend
    if backend in ('egl', 'egl-software', 'osmesa'):
        env['PYOPENGL_PLATFORM'] = env['MUJOCO_GL']
    else:
        env.pop('PYOPENGL_PLATFORM', None)
    if backend != 'egl':
        env.pop('MUJOCO_EGL_DEVICE_ID', None)
    if backend == 'egl-software':
        env.update(LIBGL_ALWAYS_SOFTWARE='1', GALLIUM_DRIVER='llvmpipe', EGL_PLATFORM='surfaceless')
        paths = env.get('__EGL_VENDOR_LIBRARY_FILENAMES', '').split(os.pathsep)
        paths += [str(p) for base in ('/etc/glvnd/egl_vendor.d', '/usr/share/glvnd/egl_vendor.d')
                  for p in Path(base).glob('*.json')]
        mesa = []
        for name in dict.fromkeys(paths):
            if not name:
                continue
            try:
                if 'libEGL_mesa' in Path(name).read_text(encoding='utf-8'):
                    mesa.append(name)
            except OSError:
                continue
        if mesa:
            env['__EGL_VENDOR_LIBRARY_FILENAMES'] = os.pathsep.join(mesa)
    return env


def apply_render_env(env):
    for name in ('MUJOCO_GL', 'PYOPENGL_PLATFORM', 'MUJOCO_EGL_DEVICE_ID', 'LIBGL_ALWAYS_SOFTWARE',
                 'GALLIUM_DRIVER', 'EGL_PLATFORM', '__EGL_VENDOR_LIBRARY_FILENAMES'):
        if name in env:
            os.environ[name] = env[name]
        else:
            os.environ.pop(name, None)


def child_probe(kind, args=(), env=None, timeout=25):
    program = [sys.executable, '-m', 'scripts.check_runtime', '_probe', kind, *args]
    child_env = dict(os.environ if env is None else env)
    child_env.setdefault('OMP_NUM_THREADS', '1')
    child_env.setdefault('OPENBLAS_NUM_THREADS', '1')
    try:
        result = subprocess.run(program, env=child_env, cwd=ROOT, capture_output=True,
                                encoding='utf-8', errors='replace', timeout=timeout)
    except subprocess.TimeoutExpired:
        return {'ok': False, 'detail': f'{kind} probe timed out after {timeout}s'}
    except OSError as error:
        return {'ok': False, 'detail': str(error)}
    for line in reversed(result.stdout.splitlines()):
        if line.startswith('HUSCALE_PROBE '):
            return json.loads(line[len('HUSCALE_PROBE '):])
    return {'ok': False, 'detail': (result.stderr or result.stdout).strip()[-2200:]
            or f'{kind} probe exited with code {result.returncode}'}


def warp_cache_path(env):
    return env.get('WARP_CACHE_PATH') or str(
        Path(env.get('XDG_CACHE_HOME') or Path.home() / '.cache') / 'huscale' / 'warp'
    )


def check_cuda_ik(devices='auto', env=None):
    """Map physical nvidia-smi indices to UUIDs without expanding CUDA visibility."""
    env = dict(os.environ if env is None else env)
    env['WARP_CACHE_PATH'] = warp_cache_path(env)
    hint = ('Activate the huscale Conda environment, install requirements-cuda-ik.txt, '
            'and check the NVIDIA driver and GPU visibility. Use --ik-backend cpu for CPU IK.')

    def fail(detail):
        raise RuntimeCheckError(Issue('HS_IK_CUDA', 'CUDA IK preflight failed.', hint, detail))

    inventory = child_probe('warp_inventory', env=env, timeout=30)
    if not inventory['ok']:
        fail(inventory.get('detail', 'Warp could not enumerate CUDA devices.'))
    visible = {uuid.lower() for uuid in inventory['devices']}
    if not visible:
        fail('Warp found no visible CUDA devices. Check CUDA_VISIBLE_DEVICES or your job allocation.')
    try:
        smi = subprocess.run(
            ['nvidia-smi', '--query-gpu=index,uuid', '--format=csv,noheader'],
            env=env, check=True, capture_output=True, text=True, timeout=10,
        )
        physical = dict(tuple(col.strip() for col in line.split(',')) for line in smi.stdout.splitlines() if line.strip())
    except (OSError, subprocess.SubprocessError, ValueError) as error:
        fail(f'nvidia-smi could not read physical GPU indices: {error}')
    allowed = {key: uuid for key, uuid in physical.items() if uuid.lower() in visible}
    selected = list(allowed)[:1] if devices == 'auto' else [part.strip() for part in devices.split(',')]
    if not selected or len(set(selected)) != len(selected) or any(idx not in allowed for idx in selected):
        fail(f'GPU selection {devices!r} must use distinct visible physical indices. Visible indices: {list(allowed)}.')
    reports = {}
    for index in selected:
        uuid = allowed[index]
        report = child_probe('warp_fk', (uuid,), env=dict(env, CUDA_VISIBLE_DEVICES=uuid), timeout=90)
        if not report['ok']:
            fail(f'GPU {index}: {report.get("detail", "Warp FK probe failed.")}')
        reports[index] = report
    return reports


def is_software(renderer):
    return any(name in renderer.lower() for name in ('llvmpipe', 'softpipe', 'swrast', 'software', 'lavapipe', 'swiftshader'))


def select_renderer(request='auto', *, env=None, cpu_only=False):
    """Choose by successfully reading pixels, not by presence of nvidia-smi."""
    env = dict(os.environ if env is None else env)
    windows_or_mac = not sys.platform.startswith('linux')
    if request == 'auto':
        if windows_or_mac:
            candidates = ('glfw',)
        elif cpu_only:
            candidates = ('osmesa', 'egl-software')
        else:
            candidates = ('egl', 'osmesa', 'egl-software')
            if env.get('DISPLAY') or env.get('WAYLAND_DISPLAY'):
                candidates += ('glfw',)
    else:
        candidates = (request,)
    # An explicit device is an explicit affinity request, not a fallback hint.
    if env.get('MUJOCO_EGL_DEVICE_ID') and request == 'auto' and not cpu_only:
        candidates = ('egl',)
    failures = []
    for backend in candidates:
        if windows_or_mac and backend in ('egl', 'egl-software', 'osmesa'):
            result = {'ok': False, 'detail': f'{backend} is a Linux backend in this release'}
        elif backend == 'glfw' and not windows_or_mac and not (env.get('DISPLAY') or env.get('WAYLAND_DISPLAY')):
            result = {'ok': False, 'detail': 'No DISPLAY or WAYLAND_DISPLAY is set'}
        elif cpu_only and backend in ('egl', 'glfw'):
            result = {'ok': False, 'detail': 'CPU-only rendering requires osmesa or egl-software'}
        else:
            chosen_env = configure_env(env.copy(), backend)
            result = child_probe('gl', env=chosen_env, timeout=15)
            if result['ok'] and backend in ('osmesa', 'egl-software') and not is_software(result.get('renderer', '')):
                result = {'ok': False, 'detail': f'Software renderer not confirmed: {result.get("renderer", "unknown")}' }
            if result['ok']:
                return {'backend': backend, 'failures': failures, **result}, chosen_env
        failures.append({'backend': backend, 'detail': result.get('detail', '')})
    detail = '\n  '.join(f'{item["backend"]}: {item["detail"]}' for item in failures)
    raise RuntimeCheckError(Issue('HS_RENDER_BACKEND', 'No requested OpenGL backend rendered a test frame.',
                                 'Try Mesa software rendering or check the GPU graphics driver and container mounts.', detail))


def requested_backend(explicit=None, env=None):
    env = os.environ if env is None else env
    request = explicit or env.get('HUSCALE_RENDER_BACKEND') or env.get('MUJOCO_GL') or 'auto'
    if request not in BACKENDS:
        raise RuntimeCheckError(Issue('HS_RENDER_OPTION', f'Unknown or disabled render backend {request!r}.',
                                     'Choose one of ' + ', '.join(BACKENDS) + '.'))
    return request


def check_ffmpeg(env=None):
    report = child_probe('ffmpeg', env=env, timeout=20)
    if not report['ok']:
        raise RuntimeCheckError(Issue('HS_FFMPEG', 'MP4 encoding with ffmpeg/libx264 is unavailable.',
                                     'Install imageio-ffmpeg or point IMAGEIO_FFMPEG_EXE at a working ffmpeg with libx264.',
                                     report.get('detail', '')))
    return report


def check_output(path):
    path = Path(path).expanduser().resolve()
    ancestor = path
    while not ancestor.exists():
        ancestor = ancestor.parent
    try:
        with tempfile.NamedTemporaryFile(dir=ancestor, prefix='.huscale-write-') as stream:
            stream.write(b'check')
            stream.flush()
        free = shutil.disk_usage(ancestor).free
        if free == 0:
            raise OSError('No free bytes reported')
    except OSError as error:
        raise RuntimeCheckError(Issue('HS_OUTPUT', f'Cannot write to the output filesystem for {path}.',
                                     'Choose a writable directory and check free space and quota.', str(error))) from error
    return {'path': str(path), 'free_bytes': free}


def check_port(host, port):
    try:
        with socket.socket() as sock:
            sock.bind((host, port))
    except OSError as error:
        raise RuntimeCheckError(Issue('HS_PORT', f'{host}:{port} is unavailable.',
                                     'Keep the existing editor or choose another --port.', str(error))) from error


def probe_packages(profile, env=None):
    options = configure_env(dict(os.environ if env is None else env), 'disable')
    result = child_probe('packages', MODULES[profile], env=options, timeout=45)
    issues = []
    if not result['ok']:
        issues.append(Issue('HS_NATIVE_IMPORT', 'A dependency check did not finish.',
                            'Check the native libraries and Python environment.', result.get('detail', '')))
    for name, value in result.get('errors', {}).items():
        missing = value['missing']
        issues.append(Issue('HS_PY_PACKAGE' if missing else 'HS_NATIVE_IMPORT',
                            f'Cannot import {name}.', 'Use the same Python as your virtual environment and see the dependency guide.',
                            value['detail']))
    return result, issues


def check_base(profile, *, planner=PLANNER, output=None, verify_planner=True, env=None):
    issues = []
    if sys.version_info < (3, 11):
        issues.append(Issue('HS_PY_VERSION', f'Python {platform.python_version()} is older than 3.11.',
                            'Use a Python 3.11 virtual environment for the release dependencies.'))
    if profile in ('collect', 'preview'):
        if not sys.platform.startswith('linux'):
            issues.append(Issue('HS_PLATFORM', 'The physical rollout launcher requires Linux.',
                                'Use native Linux, WSL2 or a Linux host. Editing and offline rendering can be checked separately.'))
        else:
            missing = [cmd for cmd in ('bash', 'flock', 'tee', 'awk', 'mktemp') if not shutil.which(cmd, path=(env or os.environ).get('PATH'))]
            if missing:
                issues.append(Issue('HS_SHELL', 'Missing Linux commands: ' + ', '.join(missing) + '.',
                                    'Install the shell tools in the guide and verify PATH.'))
        try:
            if not planner.is_file():
                issues.append(Issue('HS_PLANNER_MISSING', f'SONIC planner not found: {planner}.',
                                    'Download the pinned planner or pass --planner.'))
            elif verify_planner and sha256(planner) != PLANNER_SHA:
                issues.append(Issue('HS_PLANNER_HASH', f'SONIC planner digest does not match: {planner}.',
                                    'Download the pinned file again, not the repository pointer or preview page.'))
        except OSError as error:
            issues.append(Issue('HS_PLANNER_MISSING', f'Cannot read SONIC planner: {planner}.',
                                'Check path and file permissions.', str(error)))
    packages = {}
    if sys.version_info >= (3, 11):
        packages, module_issues = probe_packages(profile, env=env)
        issues.extend(module_issues)
    if profile in ('collect', 'preview', 'tracker') and 'onnxruntime' not in packages.get('errors', {}) and packages.get('ok'):
        if 'CPUExecutionProvider' not in packages.get('ort_providers', []):
            issues.append(Issue('HS_ORT_CPU', 'ONNX Runtime has no CPU execution provider.',
                                'Install the CPU onnxruntime wheel in the active environment.'))
        elif not issues:
            tracker = child_probe('tracker', env=configure_env(dict(os.environ if env is None else env), 'disable'))
            packages['tracker_probe'] = tracker
            if not tracker['ok']:
                issues.append(Issue('HS_TRACKER', 'The bundled tracker did not complete a CPU inference.',
                                    'Restore the model and adjacent files from the same commit, and verify the CPU wheels.', tracker.get('detail', '')))
    filesystem = None
    if output is not None:
        try:
            filesystem = check_output(output)
        except RuntimeCheckError as error:
            issues.append(error.issue)
    return {'packages': packages, 'filesystem': filesystem}, issues


def require_base(profile, **options):
    report, issues = check_base(profile, **options)
    if issues:
        raise RuntimeCheckError(issues[0])
    return report


def report_error(error):
    print(str(error), file=sys.stderr, flush=True)
    return 2


def report_render(report):
    print(f'[HuScale] render_backend={report["backend"]}; GL_RENDERER={report["renderer"]}', file=sys.stderr, flush=True)
    for item in report['failures']:
        print(f'[HuScale] skipped {item["backend"]}: {item["detail"]}', file=sys.stderr, flush=True)


def _probe(kind, args):
    if kind == 'warp_inventory':
        import warp as wp
        return {'ok': True, 'devices': [device.uuid for device in wp.get_cuda_devices()]}
    if kind == 'warp_fk':
        from scripts.cuda_ik_smoke import run_probe
        return run_probe(args[0])
    if kind == 'packages':
        found, errors = {}, {}
        for name in args:
            try:
                module = importlib.import_module(name)
                found[name] = str(getattr(module, '__version__', 'imported'))
                if name == 'mujoco':
                    model = module.MjModel.from_xml_string('<mujoco><worldbody><body><freejoint/><geom size=".1"/></body></worldbody></mujoco>')
                    module.mj_step(model, module.MjData(model))
                if name == 'onnxruntime':
                    found['ort_providers'] = module.get_available_providers()
            except Exception as error:
                errors[name] = {'missing': isinstance(error, ModuleNotFoundError),
                                'detail': f'{type(error).__name__}: {error}'}
        return {'ok': True, 'modules': found, 'errors': errors, 'ort_providers': found.get('ort_providers', [])}
    if kind == 'gl':
        import mujoco
        import numpy as np
        from OpenGL.GL import GL_RENDERER, GL_VENDOR, glGetString
        model = mujoco.MjModel.from_xml_string('<mujoco><visual><global offwidth="48" offheight="48"/></visual>'
                                               '<worldbody><geom type="sphere" size=".2" rgba="1 .5 .1 1"/></worldbody></mujoco>')
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        with mujoco.Renderer(model, height=48, width=48) as renderer:
            renderer.update_scene(data)
            pixels = renderer.render()
            if pixels.shape != (48, 48, 3) or np.ptp(pixels) == 0:
                raise RuntimeError('The renderer returned an invalid or flat test frame')
            return {'ok': True, 'renderer': glGetString(GL_RENDERER).decode(errors='replace'),
                    'vendor': glGetString(GL_VENDOR).decode(errors='replace')}
    if kind == 'tracker':
        import numpy as np
        import onnxruntime as ort
        config = ort.SessionOptions()
        config.intra_op_num_threads = 1
        config.inter_op_num_threads = 1
        model = ROOT / 'models/tracker/model_14490.onnx'
        session = ort.InferenceSession(str(model), sess_options=config, providers=['CPUExecutionProvider'])
        shapes = {'actor_obs_current': (1, 1, 99), 'actor_obs_past': (1, 10, 75), 'actor_obs_future': (1, 10, 60)}
        output, = session.run(None, {key: np.zeros(shape, np.float32) for key, shape in shapes.items()})
        if output.shape != (1, 23) or not np.isfinite(output).all():
            raise RuntimeError('Tracker output was non-finite or not shaped [1,23]')
        return {'ok': True, 'provider': session.get_providers()[0], 'output_shape': list(output.shape)}
    if kind == 'ffmpeg':
        import imageio.v2 as imageio
        import imageio_ffmpeg
        import numpy as np
        executable = imageio_ffmpeg.get_ffmpeg_exe()
        with tempfile.TemporaryDirectory(prefix='huscale-codec-') as temporary:
            path = Path(temporary) / 'frame.mp4'
            with imageio.get_writer(path, fps=10, codec='libx264', pixelformat='yuv420p') as writer:
                writer.append_data(np.zeros((16, 16, 3), dtype=np.uint8))
            if not path.is_file() or not path.stat().st_size:
                raise RuntimeError('The encoder did not write a test MP4')
        return {'ok': True, 'executable': executable}
    raise ValueError(f'Unknown probe {kind}')


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == '_probe':
        try:
            result = _probe(argv[1], argv[2:])
        except Exception as error:
            result = {'ok': False, 'detail': f'{type(error).__name__}: {error}'}
        print('HUSCALE_PROBE ' + json.dumps(result, ensure_ascii=True), flush=True)
        return int(not result['ok'])
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--for', dest='profile', choices=(*PROFILES, 'all'), default='editor')
    parser.add_argument('--planner', type=Path, default=PLANNER)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--gl', choices=BACKENDS)
    parser.add_argument('--cpu-render', action='store_true')
    parser.add_argument('--ik-backend', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--gpus', default=None, help='Physical indices for CUDA IK, or auto for one visible GPU')
    parser.add_argument('--json', action='store_true')
    options = parser.parse_args(argv)
    if options.gpus is not None and options.ik_backend != 'cuda':
        parser.error('--gpus requires --ik-backend cuda')
    if options.ik_backend == 'cuda' and options.profile not in ('collect', 'all'):
        parser.error('--ik-backend cuda is a collection check; use --for collect or --for all')
    profiles = PROFILES if options.profile == 'all' else (options.profile,)
    reports = {}
    render_report = None
    ffmpeg_report = None
    for profile in profiles:
        report, issues = check_base(profile, planner=options.planner.expanduser().resolve(), output=options.output_dir)
        warnings = []
        if profile == 'collect' and options.ik_backend == 'cuda' and not issues:
            try:
                report['cuda_ik'] = check_cuda_ik(options.gpus or 'auto')
            except RuntimeCheckError as error:
                issues.append(error.issue)
        if profile in ('preview', 'rgb', 'replay') and not issues:
            if render_report is None:
                try:
                    render_report, _ = select_renderer(requested_backend(options.gl), cpu_only=options.cpu_render)
                except RuntimeCheckError as error:
                    render_report = {'ok': False, 'issue': asdict(error.issue)}
            report['render'] = render_report
            if not render_report['ok']:
                (warnings if profile == 'preview' else issues).append(Issue(**render_report['issue']))
            if profile in ('preview', 'replay') and render_report['ok']:
                if ffmpeg_report is None:
                    try:
                        ffmpeg_report = check_ffmpeg()
                    except RuntimeCheckError as error:
                        ffmpeg_report = {'ok': False, 'issue': asdict(error.issue)}
                report['ffmpeg'] = ffmpeg_report
                if not ffmpeg_report['ok']:
                    (warnings if profile == 'preview' else issues).append(Issue(**ffmpeg_report['issue']))
        reports[profile] = dict(report, ok=not issues, issues=[asdict(x) for x in issues], warnings=[asdict(x) for x in warnings])
    host = {'python': platform.python_version(), 'executable': sys.executable, 'platform': platform.platform(),
            'machine': platform.machine(), 'nvidia_smi': shutil.which('nvidia-smi'),
            'desktop_hint': bool(os.environ.get('DISPLAY') or os.environ.get('WAYLAND_DISPLAY'))}
    if options.json:
        print(json.dumps({'host': host, 'profiles': reports}, indent=2, ensure_ascii=True))
    else:
        print(f'{host["platform"]} | Python {host["python"]} ({host["executable"]})')
        for profile, report in reports.items():
            print(f'{profile}: {"ready" if report["ok"] else "unavailable"}')
            for index, gpu in report.get('cuda_ik', {}).items():
                print(f'  CUDA IK GPU {index}: {gpu["name"]} (Warp {gpu["warp"]})')
            if report.get('render', {}).get('ok'):
                print(f'  {report["render"]["backend"]}: {report["render"]["renderer"]}')
            for severity in ('issues', 'warnings'):
                for issue in report[severity]:
                    print(f'  {severity}: {Issue(**issue)}')
    return 0 if all(report['ok'] for report in reports.values()) else 2


if __name__ == '__main__':
    raise SystemExit(main())
