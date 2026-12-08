"""Fast compatibility regressions. No ML packages, Linux GPU, or display required."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import check_runtime as runtime
from collect import runtime_env


class CompatibilityTests(unittest.TestCase):
    def test_disable_clears_stale_driver_choices(self):
        env = runtime.configure_env({'MUJOCO_GL': 'egl', 'MUJOCO_EGL_DEVICE_ID': '42',
                                     'PYOPENGL_PLATFORM': 'egl', 'CUDA_VISIBLE_DEVICES': '1,2'}, 'disable')
        self.assertEqual(env, {'MUJOCO_GL': 'disable', 'CUDA_VISIBLE_DEVICES': '1,2'})

    @patch.object(runtime.sys, 'platform', 'linux')
    def test_auto_render_falls_back_to_software_without_display(self):
        def probe(kind, *, env, timeout):
            if env.get('LIBGL_ALWAYS_SOFTWARE') == '1':
                return {'ok': True, 'renderer': 'llvmpipe', 'vendor': 'Mesa'}
            return {'ok': False, 'detail': 'Driver not available'}
        with patch.object(runtime, 'child_probe', side_effect=probe):
            report, env = runtime.select_renderer(env={})
        self.assertEqual(report['backend'], 'egl-software')
        self.assertEqual([x['backend'] for x in report['failures']], ['egl', 'osmesa'])
        self.assertEqual(env['MUJOCO_GL'], 'egl')

    @patch.object(runtime.sys, 'platform', 'linux')
    def test_cpu_render_refuses_hardware_renderer(self):
        with patch.object(runtime, 'child_probe', return_value={'ok': True, 'renderer': 'NVIDIA RTX'}):
            with self.assertRaises(runtime.RuntimeCheckError) as ctx:
                runtime.select_renderer(env={}, cpu_only=True)
        self.assertEqual(ctx.exception.issue.code, 'HS_RENDER_BACKEND')
        self.assertIn('Software renderer not confirmed', ctx.exception.issue.detail)

    @patch.object(runtime.sys, 'platform', 'linux')
    def test_explicit_device_does_not_silently_fallback(self):
        with patch.object(runtime, 'child_probe', return_value={'ok': False, 'detail': 'bad device'}) as probe:
            with self.assertRaises(runtime.RuntimeCheckError) as ctx:
                runtime.select_renderer(env={'MUJOCO_EGL_DEVICE_ID': '9999'})
        self.assertEqual(ctx.exception.issue.code, 'HS_RENDER_BACKEND')
        self.assertEqual(probe.call_count, 1)

    @patch.object(runtime.sys, 'platform', 'linux')
    def test_glfw_headless_diagnostic_and_missing_ffmpeg(self):
        with self.assertRaisesRegex(runtime.RuntimeCheckError, 'No DISPLAY'):
            runtime.select_renderer('glfw', env={})
        with patch.object(runtime, 'child_probe', return_value={'ok': False, 'detail': 'No libx264'}):
            with self.assertRaisesRegex(runtime.RuntimeCheckError, r'\[HS_FFMPEG\]'):
                runtime.check_ffmpeg()

    @patch.object(runtime.sys, 'platform', 'win32')
    def test_platform_and_missing_planner_only_affect_physics(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(runtime, 'probe_packages', return_value=({}, [])):
            planner = Path(temp) / 'missing'
            _, collect = runtime.check_base('collect', planner=planner)
            _, editor = runtime.check_base('editor', planner=planner)
        self.assertIn('HS_PLATFORM', {x.code for x in collect})
        self.assertIn('HS_PLANNER_MISSING', {x.code for x in collect})
        self.assertNotIn('HS_PLANNER_MISSING', {x.code for x in editor})

    @patch.object(runtime.sys, 'platform', 'linux')
    def test_linux_shell_and_wrong_planner_are_distinct(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(runtime, 'probe_packages', return_value=({}, [])):
            planner = Path(temp) / 'planner.onnx'
            planner.write_text('not an ONNX file', encoding='utf-8')
            _, issues = runtime.check_base('collect', planner=planner, env={'PATH': temp})
        self.assertTrue({'HS_SHELL', 'HS_PLANNER_HASH'} <= {x.code for x in issues})

    def test_output_cannot_be_a_file(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'existing'
            path.touch()
            with self.assertRaisesRegex(runtime.RuntimeCheckError, r'\[HS_OUTPUT\]'):
                runtime.check_output(path / 'not_a_dir')

    def test_python_imports_classify_missing_package_and_system_library(self):
        result = {'ok': True, 'errors': {'viser': {'missing': True, 'detail': 'No module named viser'},
                                         'mujoco': {'missing': False, 'detail': 'libGL.so.1 cannot open'}}}
        with patch.object(runtime, 'child_probe', return_value=result):
            _, issues = runtime.probe_packages('editor')
        self.assertEqual([x.code for x in issues], ['HS_PY_PACKAGE', 'HS_NATIVE_IMPORT'])

    def test_native_probe_timeout_and_nonzero_exit_are_reported(self):
        with patch.object(subprocess, 'run', side_effect=subprocess.TimeoutExpired('probe', 15)):
            self.assertIn('timed out', runtime.child_probe('gl', timeout=15)['detail'])
        with patch.object(subprocess, 'run', return_value=subprocess.CompletedProcess([], -11, '', '')):
            self.assertIn('code -11', runtime.child_probe('gl')['detail'])

    def test_gpu_probe_keeps_job_visibility_and_uses_the_checked_uuid(self):
        env = {'CUDA_VISIBLE_DEVICES': 'GPU-second', 'WARP_CACHE_PATH': 'cache'}
        inventory = SimpleNamespace(stdout='0, GPU-first\n1, GPU-second\n')
        with patch.object(subprocess, 'run', return_value=inventory):
            with patch.object(runtime, 'child_probe', side_effect=[
                {'ok': True, 'devices': ['GPU-second']},
                {'ok': True, 'uuid': 'GPU-second'},
            ]) as probe:
                self.assertEqual(list(runtime.check_cuda_ik(env=env)), ['1'])
                self.assertEqual(probe.call_args.args, ('warp_fk', ('GPU-second',)))
                self.assertEqual(probe.call_args.kwargs['env']['CUDA_VISIBLE_DEVICES'], 'GPU-second')
            with patch.object(runtime, 'child_probe', return_value={'ok': True, 'devices': ['GPU-second']}) as probe:
                with self.assertRaisesRegex(runtime.RuntimeCheckError, r'\[HS_IK_CUDA\].*'):
                    runtime.check_cuda_ik('0,1', env)
                self.assertEqual(probe.call_count, 1)

    def test_gpu_probe_reports_missing_warp_and_failed_kernel(self):
        with patch.object(runtime, 'child_probe', return_value={'ok': False, 'detail': 'No module named warp'}):
            with self.assertRaises(runtime.RuntimeCheckError) as ctx:
                runtime.check_cuda_ik(env={})
        self.assertEqual(ctx.exception.issue.code, 'HS_IK_CUDA')
        self.assertIn('No module named warp', ctx.exception.issue.detail)
        with patch.object(subprocess, 'run', return_value=SimpleNamespace(stdout='0, GPU-one\n')):
            with patch.object(runtime, 'child_probe', side_effect=[
                {'ok': True, 'devices': ['GPU-one']},
                {'ok': False, 'detail': 'kernel failed to compile'},
            ]):
                with self.assertRaises(runtime.RuntimeCheckError) as ctx:
                    runtime.check_cuda_ik('0', env={})
        self.assertEqual(ctx.exception.issue.code, 'HS_IK_CUDA')
        self.assertIn('kernel failed to compile', ctx.exception.issue.detail)

    def test_public_cuda_only_changes_the_dense_ik_backend(self):
        env = {'MUJOCO_GL': 'disable', 'G1_IK_RESIDUAL_BACKEND': 'old', 'HUSCALE_BATCH_CUDA_UUIDS': 'old'}
        cpu = runtime_env(Path('planner'), Path('scratch'), env)
        cuda = runtime_env(Path('planner'), Path('scratch'), env, {'3': {'uuid': 'GPU-one'}})
        self.assertEqual(cpu['G1_IK_RESIDUAL_BACKEND'], cuda['G1_IK_RESIDUAL_BACKEND'])
        self.assertEqual(cuda['G1_PHASE_DENSE_IK_RESIDUAL_BACKEND'], 'gpu_batched_jacobian')
        self.assertEqual(cuda['MUJOCO_GL'], 'disable')
        self.assertNotIn('G1_PHASE_DENSE_IK_RESIDUAL_BACKEND', cpu)
        self.assertNotIn('HUSCALE_BATCH_CUDA_UUIDS', cpu)

    def test_cli_help_does_not_require_a_gpu_or_ml_imports(self):
        for script in ('collect.py', 'calibrate.py', 'scripts/render_g1_replay.py',
                       'scripts/run_g1_interaction_binding_physics_preview.py'):
            run = subprocess.run([sys.executable, script, '--help'], cwd=runtime.ROOT, capture_output=True,
                                 env={**os.environ, 'MUJOCO_GL': 'bad-driver'}, timeout=10)
            self.assertEqual(run.returncode, 0, (script, run.stderr))


if __name__ == '__main__':
    unittest.main()
