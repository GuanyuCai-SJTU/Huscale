# Hardware, Linux dependencies, and diagnostics

[简体中文](troubleshooting.zh-CN.md) · [Release guide](release-guide.md) · [Project overview](../README.md)

## Check the operation you want to run

Run these using the **same Python executable and inside the same host, WSL distribution, or container** that will run HuScale. The preflight runs bounded child processes. It does not install packages, download models, or modify system drivers.

```bash
python -m scripts.check_runtime --for editor
python -m scripts.check_runtime --for collect --planner /path/to/planner_sonic.onnx --output-dir runs/check
python -m scripts.check_runtime --for replay --cpu-render
python -m scripts.check_runtime --for all --json > runtime_report.json
```

| Profile | What the check does |
| --- | --- |
| `editor` | Imports UI/IK dependencies and steps a small MuJoCo model with OpenGL disabled. No planner, GPU, FFmpeg, or display required. The normal launcher also checks its port and workspace. |
| `tracker` | Runs the bundled 14490 tracker once on ONNX Runtime's CPU provider and verifies a finite `[1,23]` output. `python collect.py --check-tracker` additionally verifies the digest, ABI and timing. |
| `collect` | Checks Linux shell tools, the pinned SONIC hash, CPU tracker and native imports. Add `--ik-backend cuda` to run the Warp probe on the selected GPU(s). No graphics context needed. |
| `rgb` | Draws and reads a tiny RGB frame using MuJoCo. Lossless NPZ export does not need FFmpeg unless optional MP4 export is enabled. |
| `replay` | Runs the RGB probe plus a real H.264 encode. |
| `preview` | Checks the physical backend. Graphics/encoder issues are warnings because the editor can play a captured state replay without an MP4. |

A report exits with code **2** if a requested profile is unavailable. `--for all` can return 2 while `editor` and `collect` are still ready. Use the per-profile status. `python calibrate.py --doctor` is a shorthand for the combined JSON report.

## Pick the hardware path

**Simulation and ONNX inference are CPU-based in this release.** A working NVIDIA CUDA device does not imply a working EGL context. The graphics probe reports the actual `GL_RENDERER` instead of inferring it from `nvidia-smi`.

| Environment | Recommended command or option |
| --- | --- |
| No GPU or GL libraries | `python collect.py --task task1 --require-all --output runs/physics_only`. This intentionally disables GL. Render later from the saved state and model, on the same or another machine. |
| Headless server with GPU graphics | Use `--gl egl` with the rendering or RGB command. With no explicit backend, `auto` first tries system EGL and then software options. |
| CPU-only rendering | Use `--cpu-render` on collection with `--ego-rgb`, on the replay renderer, or on offline RGB export. It tries OSMesa, then Mesa EGL software and rejects a hardware renderer. For the Viser preview launcher use `--preview-gl osmesa` or `--preview-gl egl-software`. |
| Linux desktop | Try `--gl glfw` in a session with working X11/Wayland. An SSH terminal without a working display is not a desktop session. |
| Native Windows or macOS | `--for editor` and `--for replay` can test the local Python packages and graphics. The Bash physical pipeline is Linux-only. For the full workflow use Linux, WSL2, or port-forward to a Linux host. |

`--gl` overrides inherited settings. An explicitly requested backend does not silently switch. For explicit affinity use `MUJOCO_EGL_DEVICE_ID` with EGL. This is the **EGL device ordinal**, not necessarily the CUDA or `nvidia-smi` index. `--gl auto` without affinity can fall back. Preview normally writes a state replay even if video is unavailable. Use `--require-video` on `scripts.run_g1_interaction_binding_physics_preview` if the MP4 is mandatory, or `--no-video` to skip graphics probing entirely.

```bash
# Collect on CPU and add RGB from the saved trajectory afterwards.
python collect.py --task task1 --output runs/cpu_only
python -m scripts.augment_g1_rollout_ego_rgb_from_replay \
  --manifest runs/cpu_only/physics/batch_manifest.json --cpu-render

# Select a device only when you need to pin affinity.
MUJOCO_EGL_DEVICE_ID=0 python -m scripts.render_g1_replay \
  path/to/attempt/actual_replay.npz --gl egl --output runs/replay.mp4
```

## Read the error code

| Code or symptom | Resolution |
| --- | --- |
| `HS_PY_VERSION`, `HS_PY_PACKAGE` | Activate the `huscale` Conda environment and follow the order in the [installation guide](release-guide.md#install-on-ubuntu), installing CPU PyTorch before `requirements.txt`. Check the reported `executable` to make sure it is the same Python. |
| `HS_NATIVE_IMPORT` or `lib*.so` missing | Start with the exact library named in `detail`. On Debian/Ubuntu, common packages are `libgomp1` for `libgomp.so.1`, `libgl1` for `libGL.so.1`, or `libegl1` for `libEGL.so.1`. For `GLIBC`/`GLIBCXX` version errors, use a compatible distribution or environment instead of copying individual system libraries. For a native crash, check the wheel architecture and CPU instruction support. |
| `HS_PLATFORM`, `HS_SHELL` | Run physical collection/preview under Linux. Install missing tools named in the report. On Debian/Ubuntu these usually come from `bash`, `util-linux` (`flock`), `coreutils` (`tee`, `mktemp`) and `mawk` or `gawk`. Containers must include these tools on `PATH`. |
| `HS_ORT_CPU`, `HS_TRACKER` | Use the CPU `onnxruntime` wheel from the release requirements. Avoid mixing `onnxruntime` and `onnxruntime-gpu` in the same environment. Check `python collect.py --check-tracker`. Restore the ONNX and adjacent configuration/manifest from the same HuScale commit if the digest or ABI differs. |
| `HS_IK_CUDA` | Activate the HuScale Conda environment and install `requirements-cuda-ik.txt`. Check that the listed physical IDs are visible inside the current job and the NVIDIA driver can run the Warp kernel. If the error names the kernel cache, set `WARP_CACHE_PATH` to a writable directory. Recheck with `--for collect --ik-backend cuda` or choose `--ik-backend cpu`. |
| `HS_PLANNER_MISSING`, `HS_PLANNER_HASH` | [Download and verify the pinned SONIC planner](release-guide.md#add-the-navigation-planner-and-verify-the-runtime). If stored elsewhere, use `--planner` with `calibrate.py`, `collect.py`, or the runtime checker. The standalone binding preview instead reads `G1_SONIC_PLANNER_PATH`. Viser editing and IK preview still work without the planner. |
| `HS_RENDER_OPTION` | Remove stale `MUJOCO_GL`/`HUSCALE_RENDER_BACKEND` settings or pass `--gl auto`, `egl`, `osmesa`, `egl-software`, or `glfw`. Do not combine `--cpu-render` and `--gl egl`/`glfw`. |
| `HS_RENDER_BACKEND`, EGL initialization/device error | Run the checker inside the target environment. If `nvidia-smi` works but EGL does not, check the vendor driver and graphics libraries and try without stale `MUJOCO_EGL_DEVICE_ID`. In an NVIDIA container, CUDA/utility alone may omit EGL/OpenGL libraries. Request `graphics` when launching the container. Alternatively try `--cpu-render` or collect without RGB. |
| `HS_RENDER_BACKEND`, OSMesa or Mesa software error | On Debian/Ubuntu, `libosmesa6` supplies OSMesa. For Mesa EGL software, check `libegl1`, `libegl-mesa0` and `libgl1-mesa-dri`. Run `--for replay --gl osmesa` or `--gl egl-software` again. An OSMesa `glGetError` on `NoneType` typically means the loader did not find a usable OSMesa library. |
| `HS_RENDER_BACKEND`, GLFW display error | Use desktop GLFW only with a working display and permissions. On a headless node select EGL or software rendering. Setting an arbitrary `DISPLAY` value does not create a display. |
| `HS_FFMPEG` | Install `imageio-ffmpeg` and verify that the executable can run and has the `libx264` encoder. Remove an invalid `IMAGEIO_FFMPEG_EXE`, or point it at a known working system binary. Lossless NPZ RGB and physics-only capture do not need an encoder. |
| `HS_PORT`, `HS_OUTPUT` | Choose another Viser port or a new writable output folder. Check quotas, not just filesystem free space. Existing collections are not overwritten. |
| `HS_INPUT` when opening Viser | Check the requested skill ID and the catalog's scene, template and binding paths. Run `python calibrate.py --init-only` to list the bundled skill IDs. Fix the local workspace; a misspelled ID does not prevent reopening it. |
| `HS_INPUT`, `HS_REPLAY` when rendering | Keep `actual_replay.npz` and its matching `.mjb` together. Use the same MuJoCo version that created the `.mjb`. Manifests point at actual attempt directories. Restore their referenced paths after moving data. If preview wrote the replay but no MP4, use the Viser replay slider or re-render locally. |
| `HS_PREVIEW_RUN`, `HS_COLLECT_RUN` | Read `physics_preview.log`, `batch_manifest.json` and the attempt logs. If the process completed but grasp/contact acceptance failed, inspect the physics result. That is distinct from a hardware or dependency failure. |
| `HS_COMPOSE` | Check the scene paths, object names, published binding IDs, and template preconditions. See the [task recipe guide](task-composition.md). |

The probe creates a small context and a small video. It cannot predict memory needs at your requested resolution or worker count. If a larger run fails, try one worker, a smaller frame size, or separate physics and rendering. See [MuJoCo rendering](https://mujoco.readthedocs.io/en/latest/programming/rendering.html) and the [NVIDIA container graphics capability reference](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/docker-specialized.html#driver-capabilities).

## Reproduce the checks

`python tests/test_release_docs.py` checks internal links, section anchors and the bilingual command examples without a network connection. `python tests/test_runtime.py` checks dependency and fallback behavior without a GPU. `python tests/smoke_viser.py` exercises both editors on a configured Linux host. For an end-to-end check, [collect one Task 1 trial](release-guide.md#collect-episodes) and then [render it](release-guide.md#render-and-export-in-local-mujoco).

The compatibility smoke checks were run on Ubuntu 24.04 x86-64 with Python 3.11. A real NVIDIA EGL renderer and Mesa llvmpipe (EGL software and OSMesa) produced MP4s from a recorded trajectory. On the same host, CPU-only configurations passed one physics-only and one 320×320 RGB collection trial. A preview without a display saved a state replay even though video was unavailable. These checks do not establish native Windows/macOS/ARM graphics or AMD/Intel hardware acceleration support.
