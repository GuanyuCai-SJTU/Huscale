# HuScale release guide

[Project overview](../README.md) · [简体中文](release-guide.zh-CN.md) · [Viser controls](viser-controls.md) · [Custom skills](custom-skills.md) · [Troubleshooting](troubleshooting.md)

Use the Viser calibration interface to edit six-keypoint manipulation references, collect physical rollouts in MuJoCo with the verified **14490 whole-body tracker**, and render or export them locally.

| [01 · Calibrate in Viser](#calibrate-in-viser) | [02 · Collect physics](#collect-episodes) | [03 · Render locally](#render-and-export-in-local-mujoco) |
| :---: | :---: | :---: |
| <img src="media/workflow-calibration.webp" width="248" alt="HuScale skill calibration"> | <a href="#collect-episodes"><img src="media/room-collection-thumb.webp" width="248" alt="Robot lifting the bottle in the apartment"></a> | <a href="#render-and-export-in-local-mujoco"><img src="media/room-render-thumb.webp" width="248" alt="Replay in the office break room"></a> |
| CPU · No planner needed to edit | CPU or CUDA-batched IK · No graphics required | NVIDIA EGL or Mesa software rendering |

## Recommended environment

Use **Ubuntu 24.04 LTS x86-64, Conda with Python 3.11, and Bash**. The release pins MuJoCo **3.8.1**, CPU ONNX Runtime **1.26.0**, and Viser **1.1.1**. The CPU PyTorch **2.11.0** wheel also works with CUDA IK and EGL rendering. Navigation, MuJoCo physics and tracker inference run on the CPU. CUDA IK uses Warp and a compatible NVIDIA driver. Hardware rendering uses EGL, independently of the IK backend. For the full pipeline from a Windows laptop, use WSL2 or a Linux host and open Viser in your local browser.

| Workload | Recommended starting configuration |
| --- | --- |
| Viser editing and IK preview | CPU only. Use `--for editor` to check the Python environment. Neither SONIC nor a server-side OpenGL context is required. |
| Physical collection without RGB | CPU by default. Start with `--workers 1` and download the pinned SONIC planner before running. |
| Parallel collection with CUDA IK | NVIDIA CUDA device and the [optional Warp dependency](../requirements-cuda-ik.txt). Start at two workers per GPU and tune to measured throughput. |
| Offline RGB or MP4 on a CPU-only machine | Install Mesa OSMesa or Mesa software EGL and pass `--cpu-render`. Start with one render process. |
| Repeated RGB or MP4 rendering | Start with one GPU whose EGL driver passes `--for replay --gl egl`. Keep the Python packages on the CPU configuration. |

For a first install and a one-worker trial, **8 logical CPU threads, 16 GiB RAM and 20 GiB free on an SSD** are a planning starting point, not tested minimum requirements. The space estimate is for installation, the planner, and a short smoke run, not a dataset. Size larger collections by measuring a few completed attempts with the intended resolution and RGB settings.

### Install on Ubuntu

Install the common Linux tools and native CPU runtime. Add one graphics option only if you need to render.

```bash
sudo apt update
sudo apt install git curl ca-certificates bash coreutils findutils util-linux mawk libgomp1 libgl1

# Option A: CPU software rendering (OSMesa and Mesa EGL).
# sudo apt install libosmesa6 libegl1 libegl-mesa0 libgl1-mesa-dri

# Option B: GPU EGL user-space loader. The matching vendor driver must already work.
# sudo apt install libegl1 libopengl0
```

Install Conda if needed, then create the `huscale` environment from [`environment.yml`](../environment.yml). This file installs Python and pip. The next two commands install the pinned Python packages inside that environment. [Conda environment documentation](https://docs.conda.io/projects/conda/en/latest/user-guide/tasks/manage-environments.html)

```bash
git clone https://github.com/GuanyuCai-SJTU/Huscale.git
cd Huscale
conda env create --file environment.yml
conda activate huscale
python -m pip install torch==2.11.0+cpu --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pip check
python -m scripts.check_runtime --for editor
```

Install PyTorch from the CPU wheel index before installing the rest of the pinned dependencies from PyPI. Do not mix `onnxruntime` and `onnxruntime-gpu` in the same environment. [PyTorch CPU wheels](https://pytorch.org/get-started/previous-versions/)

### Add the navigation planner and verify the runtime

Download NVIDIA's [GEAR-SONIC kinematic planner](https://huggingface.co/nvidia/GEAR-SONIC/blob/7980b819ef25e35590be2e60b9354544399a072b/planner_sonic.onnx). It generates the walking reference. It is not the low-level controller that executes the rollout. The 774 MB planner is not stored in this repository. You can instead point `--planner` at an existing copy.

```bash
mkdir -p models/sonic
curl --fail --location \
  https://huggingface.co/nvidia/GEAR-SONIC/resolve/7980b819ef25e35590be2e60b9354544399a072b/planner_sonic.onnx \
  --output models/sonic/planner_sonic.onnx
echo '39b553e197f62f077975ba38512bc04781a3fc37c2af7c6756e04629f760edea  models/sonic/planner_sonic.onnx' | sha256sum -c -
python collect.py --check-tracker
python -m scripts.check_runtime --for collect
```

For rendering, run `python -m scripts.check_runtime --for replay --cpu-render` or `python -m scripts.check_runtime --for replay --gl egl`. These test a real MuJoCo frame and a real MP4 encode. `imageio-ffmpeg` provides the encoder by default. Use `python -m scripts.check_runtime --for all` for separate results for each component. The [hardware and troubleshooting guide](troubleshooting.md) covers graphics drivers, Linux libraries, and diagnostic codes.

## Calibrate in Viser

```bash
# Edit the bundled Task 2 whole-body IK project in English.
python calibrate.py --task task2 --lang en

# Or open the object-relative binding editor, with Task 2 grasp and placement examples.
python calibrate.py --mode binding --task task2 --port 10089 --lang en
```

Open `http://127.0.0.1:10088` for the task planner or `http://127.0.0.1:10089` for the binding workbench. Use **Language / 语言** to switch without clearing the draft. User-defined names are not translated. If Viser runs on a remote Linux host, forward the ports you use with `ssh -N -L 10088:127.0.0.1:10088 -L 10089:127.0.0.1:10089 user@host`, then open the same local addresses. Both editors copy their inputs under `runs/calibration`. Use `--workdir runs/my_calibration` to keep drafts separate.

[![Released English Viser binding editor showing the 3D scene and the segment controls](media/viser-binding-en.webp)](media/viser-binding-en.webp)

*The binding workbench shows the robot and object on the left and the workspace, language selector, and segment timeline on the right. Click to enlarge.*

See the [Viser controls reference](viser-controls.md) for button-by-button descriptions of both editors.

**Example A — edit a complete Task 2 rollout**

1. In **Current task segment**, choose the first SONIC navigation segment. Drag the root gizmo to set destination XY and heading.
2. Switch to the grasp IK segment and pick its pregrasp phase. Drag **Right hand** in the scene, then click **Solve and preview current phase IK**. The body pose of a hand-only open/close phase inherits the preceding pose.
3. Click **Preview all phases** to inspect the reference. Click **Save task and export for physical rollout** to save the editable project and get the JSON path to pass to `collect.py --target`.

Use **Edit shared Auto Route / IK default pose (29 joints)** on the first SONIC segment to adjust the default standing posture. **Save shared Auto Route / IK default pose** saves the named MuJoCo joint values for this work directory. No legacy motion converter is needed.

**Example B — edit an object-relative bottle grasp**

1. Open **Bottle grasp** in the binding editor. Choose a spatial phase and drag a keypoint. Its pose is saved relative to the bottle. To adjust closure timing, use a separate **Close hand** phase.
2. Click **Preview current phase**, then **Save binding draft**. Use **Publish binding / interaction** only when you want to write the edited geometry and phase definition to the local template.
3. Click **Run physics preview** and use the replay slider to inspect contacts. You can switch to **Box placement** in the same editor. This isolated preview is not a full-task success test. Use Example A and `collect.py` for full-task acceptance.

To go beyond the six preset tasks, follow the [custom-skill walkthrough](custom-skills.md). It shows how to publish a reusable template and compose a task from ordered template calls.

### If startup or preview fails

| What you see | What to do |
| --- | --- |
| The port is busy | Keep the existing editor, or choose another port with `--port 10090`. |
| A package import fails | Run `python -m scripts.check_runtime --for editor` in the same Python environment. The shipped Viser UI was tested on 1.0.30 and 1.1.1. |
| The SONIC planner is missing | Open and edit drafts normally. Install the planner or pass `--planner /path/to/planner_sonic.onnx` before collecting or running physics preview. |
| EGL is unavailable | Use `--preview-gl osmesa` or `--preview-gl egl-software` for CPU rendering, or `--preview-gl glfw` with a desktop display. Physics preview can still record the replay when no MP4 backend works. Use **Load latest replay** to inspect it. |
| An IK solve or physical preview runs too long | The child process times out without closing the editor. The defaults are 120 s for IK and 300 s for physics, adjustable with `--ik-timeout` and `--preview-timeout`. Check the error shown in the panel and the logs under `runs/calibration/previews`. |

On Linux, `python tests/smoke_viser.py` checks both panels, language switching, draft save and reload, missing-planner recovery and isolated IK. The test does not need the SONIC download.

## Collect episodes

[![Three snapshots of the same recorded task: approach, grasp, and lift](media/room-collection-preview.webp)](media/room-collection-preview.webp)

*From left to right, the robot approaches, grasps, and lifts the bottle. Click to enlarge the strip.*

```bash
# Start with one task and verify physical success.
python collect.py --task task1 --require-all --output runs/smoke

# One rollout for each of the six bundled layout/seed pairs.
python collect.py --task all --workers 2 --require-all --output runs/six_tasks

# One pedal-disposal rollout with synchronized 320×320 head-camera RGB (auto backend).
python collect.py --task task3 --ego-rgb --require-all --output runs/task3-rgb

# Run the target JSON shown by Viser's Save and Export button.
python collect.py --target "/path/to/exported_task.json" --output runs/custom
```

| Argument | Task |
| --- | --- |
| `task1` | Pick-and-Lift |
| `task2` | Pick-and-Place |
| `task3` | Pedal Disposal |
| `task4` | Bedside Cabinet |
| `task5` | Drawer Storage |
| `task6` | Two-Object Transport |

Choose a fresh `--output` for each run. Use `--attempts N` for multiple attempts per export. `--seed` overrides the bundled seeds for a new run. For different scene layouts, pass a calibrated task export with its MJCF, metadata, and assets using `--target`. The bundled JSON and MJCF files are input templates, not pre-recorded motion or simulated results.

Each attempt is under `OUTPUT/physics/<task>/attempt_*`. `actual_replay.npz` stores executed simulator states. The NPZ and JSON files in `rollout/` store the synchronized state and reference data at the 50 Hz control rate and include `image_ego_view` when RGB is enabled. `batch_attempt.json` records completion and physical acceptance. Use the `verified_success` attempts for a success-only collection. A saved replay alone does not establish task success.

### Parallel collection with CUDA IK

Install Warp in the same Conda environment and specify the physical GPU indices shown by `nvidia-smi`. Omit `--gpus` to use one visible device automatically. Use `--gpus 0,1` to use two visible devices.

```bash
conda activate huscale
python -m pip install -r requirements-cuda-ik.txt
python -m scripts.check_runtime --for collect --ik-backend cuda --gpus 0
python collect.py --task all --ik-backend cuda --gpus 0 \
  --workers-per-gpu 2 --attempts 2 --output runs/cuda-ik
```

The repeated finite-difference forward-kinematics evaluations for the dense IK Jacobian are batched on CUDA. SciPy handles the optimizer. MuJoCo simulation, SONIC and tracker inference still run on the CPU. Start with two workers per GPU and compare completed rollouts per minute before raising concurrency. For higher throughput, collect physics first and render RGB afterward.

CUDA mode checks the actual Warp kernel on each selected GPU and fails with `HS_IK_CUDA` if it cannot run. Use `--ik-backend cpu --workers 2` to collect without CUDA. The attempt manifest records `gpu_jacobian_batch_count` for each completed IK phase. CPU and CUDA do not guarantee identical contact-rich trajectories for a fixed seed. Compare physical acceptance on your scenes before scaling a run.

## Render and export in local MuJoCo

The same verified Task 1 grasp-and-lift rollout is re-rendered in two furnished rooms. Each image shows third-person playback on the left and synchronized head-camera RGB on the right. Click either image to enlarge.

[![Task 1 in a furnished apartment, with third-person and head-camera views](media/room-replay-apartment.webp)](media/room-replay-apartment.webp)

[![The same Task 1 rollout in an office break room, with the same head-camera view](media/room-replay-break-room.webp)](media/room-replay-break-room.webp)

The furniture and room geometry are visual additions to this offline MuJoCo replay. The original robot, bottle, table, and executed trajectory are unchanged. The example commands below replay the recorded collection scene. Both room assets are CC0. [Furnished Apartment Room](https://tevy.dev/models/apartment-room) · [Office Break Room](https://tevy.dev/models/break-room) · [Render provenance](media/room-replay-provenance.json)

*A frame from an actual `model_14490.onnx` Task 1 simulation replay. Both views are generated from the same recorded state.*

Keep the `.mjb` model and `.npz` capture together in the attempt directory. The following commands use the Task 1 output under `runs/smoke` without rerunning the policy.

```bash
REPLAY=$(find runs/smoke/physics -name actual_replay.npz -print -quit)
python -m scripts.render_g1_replay "$REPLAY" --output runs/replay.mp4 --width 1280 --height 720

# Add synchronized 320×320 camera RGB to the rollout NPZ files from a batch.
python -m scripts.augment_g1_rollout_ego_rgb_from_replay \
  --manifest runs/smoke/physics/batch_manifest.json --width 320 --height 320
```

Offline RGB export updates each selected rollout NPZ and its metadata in place. Keep a copy if you need the original files. Run the exporter with `--refresh-manifest` in a separate command if you want the batch summary to reflect the exported RGB. That option updates metadata only and does not render frames.

Add `--cpu-render` to force a tested software renderer, or `--gl egl` to require EGL. Collection without `--ego-rgb` always disables OpenGL. Test the backend first with `python -m scripts.check_runtime --for replay --cpu-render`.

## Tracker and compensation

`models/tracker/model_14490.onnx` is the low-level policy. Keep the adjacent runtime configuration and ABI manifest together with it. `--check-tracker` checks the model digest, input and output shapes, and controller timing.

SHA-256 `fb210583679bf024a89e9085b2c4274af3c75fc2ffc27fab6ea71766c3f81e3d`.

| ONNX input | Float32 shape |
| --- | --- |
| `actor_obs_current` | `[1, 1, 99]` |
| `actor_obs_past` | `[1, 10, 75]` |
| `actor_obs_future` | `[1, 10, 60]` |

The model returns a `[1, 23]` action. For direct ONNX Runtime inference, pass these three already assembled arrays to `session.run(None, inputs)`. The arrays are not raw joint positions. The shipped `motion_tracking.py` and `observations.py` build them from live state and the six-keypoint reference. The future window includes the current reference at 0 ms and the following nine steps through 180 ms.

The collector generates navigation with SONIC and solves object-relative full-body IK for manipulation. The original phase runtime measures the live error for explicitly authorized bound keypoints, accumulates the correction on the IK target, and replans while simulation time is frozen. It keeps the reference seam continuous and clears the offset when a new SONIC segment starts. This does not move the object or write a correction into the simulator joint state. Runtime records named `*_compensation_*.json` identify the replans for each attempt.

See the [repository license](../LICENSE-CC-BY-NC-4.0.md), [GEAR-SONIC model license](https://huggingface.co/nvidia/GEAR-SONIC/blob/7980b819ef25e35590be2e60b9354544399a072b/LICENSE), and [CC0 room-asset credits](media/room-replay-provenance.json).
