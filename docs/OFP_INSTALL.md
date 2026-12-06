# Installation for Adroit and DexArt

Run commands from the repository root in a dedicated Python 3.10 environment.

## Policy training

```bash
conda create -n ofp python=3.10 -y
conda activate ofp
python -m pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -e .
```

The policy and dataset loader work without simulator packages. Training on
existing demonstrations can run with `evaluation.enabled=false`. Online rollout
evaluation is enabled by default and requires the installation below.

## Simulators and rendering

On Ubuntu, install the system libraries used by MuJoCo and Vulkan:

```bash
sudo apt-get install libgl1-mesa-dev libglew-dev libosmesa6-dev \
    libglfw3 libvulkan1 mesa-vulkan-drivers vulkan-tools build-essential
```

Install [MuJoCo 2.1.0](https://github.com/google-deepmind/mujoco/releases/tag/2.1.0)
at `~/.mujoco/mujoco210`. Set the following in the shell used for installation
and evaluation:

```bash
export MUJOCO_GL=egl
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:+$LD_LIBRARY_PATH:}$HOME/.mujoco/mujoco210/bin:/usr/lib/nvidia"
```

A CUDA toolkit compatible with the installed PyTorch must be available to build
PyTorch3D (`nvcc --version` should work). Install the simulator dependencies:

```bash
bash scripts/setup_sim.sh
```

The script downloads the Gym, MJRL, Adroit, MuJoCo-Py, DexArt and PyTorch3D
sources from [ManiFlow revision ef2f116](https://github.com/geyan21/ManiFlow_Policy/tree/ef2f116f1f90163ed36e657b8c5503740bb468af)
into `external/ManiFlow/`, then installs them and SAPIEN 2.2.1. This directory
is ignored by Git. `--download-only` fetches the source without installing it;
`OFP_SIM_SOURCE_DIR` can select another local location.

The pinned Gym checkout contains its corrected dependency specification. These
adapters use Gym's four-value `step` API. The simulation point-cloud pipeline
requires PyTorch3D and a CUDA device; DexArt also requires NVIDIA Vulkan rendering.
If Vulkan does not select the NVIDIA driver automatically:

```bash
export VK_ICD_FILENAMES="$PWD/scripts/nvidia_icd.json"
```

## Assets and demonstrations

Download the [DexArt assets](https://drive.google.com/file/d/1DxRfB4087PeM3Aejd6cR-RQVgOKdNrL4/view?usp=sharing)
and extract them so that `external/ManiFlow/third_party/dexart-release/assets/`
contains the upstream robot/object meshes and annotations. Assets and
checkpoints are not bundled with this repository.

OFP reads the original ManiFlow/DP3 Zarr format directly. Put one dataset per
task in `data/`, or set `data.path` when launching training:

```text
adroit_door_expert.zarr        dexart_laptop_expert.zarr
adroit_hammer_expert.zarr      dexart_faucet_expert.zarr
adroit_pen_expert.zarr         dexart_bucket_expert.zarr
                              dexart_toilet_expert.zarr
```

Each store contains `meta/episode_ends` and `data/action`, `data/state`, plus
`data/point_cloud` for 3D or `data/img` for 2D. DexArt 3D also requires
`data/imagin_robot` with shape `[T,96,7]`. RGB may be uint8 `[0,255]` or float
`[0,1]`, with either HWC or CHW layout. Both modalities can share the same store.
The default configuration uses 10 demonstrations per Adroit task and 100 per
DexArt task.

For generating demonstrations, refer to the expert setup and generators in
[ManiFlow](https://github.com/geyan21/ManiFlow_Policy/tree/ef2f116f1f90163ed36e657b8c5503740bb468af).
Expert training and data generation are separate from the OFP training/evaluation
package provided here.

Check data, packages and an actual simulator reset/step before training:

```bash
python -m ofp.check --task adroit_door --env-smoke
python -m ofp.check --task dexart_laptop --env-smoke
```

Use `--modality image` to check RGB inputs and `--data /path/to/task.zarr` to
select a dataset. A failed check exits nonzero. Successful imports alone do not
verify rendering or rollout behavior.
