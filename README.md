# One-Step Flow Policy (OFP)

Training and evaluation code for **One-Step Flow Policy: Self-Distillation for Fast Visuomotor Policies**.
This reconstruction builds on ManiFlow and supports the seven Adroit/DexArt tasks with RGB and point-cloud observations.

[Project page](https://shaolonl-16.github.io/OFP/) · [Paper](https://arxiv.org/pdf/2603.12480) · [Installation](docs/OFP_INSTALL.md)

[![Overview of One-Step Flow Policy](assets/overview.png)](assets/overview.pdf)

The policy learns interval-averaged velocities from an EMA copy of itself. It combines boundary flow matching with self-consistency, adds self-guided regularization, and reuses previous action chunks for warm-start inference. The default sampler uses **one velocity-network evaluation per action chunk**.


## Setup

Follow [OFP_INSTALL.md](docs/OFP_INSTALL.md) for Python, MuJoCo, SAPIEN 2.2.1, PyTorch3D, assets and the existing ManiFlow/DP3 Zarr datasets. Run commands below from this repository's root after installation.

```bash
python -m pip install -e .
python -m ofp.check --task adroit_door --env-smoke
```

The policy runtime can be tested without a simulator. Full evaluation requires the simulator packages, rendering support and assets.

## Train

```bash
# 3D Adroit Door, seed 0; dataset defaults to data/adroit_door_expert.zarr
CUDA_VISIBLE_DEVICES=0 bash scripts/train_ofp.sh task=adroit_door seed=0

# 2D DexArt Laptop
CUDA_VISIBLE_DEVICES=0 bash scripts/train_ofp.sh task=dexart_laptop observation=image seed=0

# Custom data and output locations
bash scripts/train_ofp.sh task=adroit_hammer \
  data.path=/path/to/adroit_hammer_expert.zarr run_dir=outputs/hammer_seed0
```

All settings are in [config/ofp.yaml](ofp/config/ofp.yaml).

```bash
# Seven tasks, seed 0, sequentially on the selected GPU
CUDA_VISIBLE_DEVICES=0 bash scripts/train_ofp_all.sh
CUDA_VISIBLE_DEVICES=0 bash scripts/train_ofp_all.sh observation=image

# Optional: choose any set of seeds
OFP_SEEDS="0 1 2" CUDA_VISIBLE_DEVICES=0 bash scripts/train_ofp_all.sh
```

The default output is `outputs/ofp/<task>/<modality>/seed<seed>/`:

```text
config.yaml                  resolved configuration
dataset.json                 selected episodes and content fingerprint
train.jsonl                  training losses, learning rate and EMA decay
evaluations/epoch_0050.json   per-episode seeds, scores, returns and step counts
checkpoints/last.pt           resumable student, EMA, optimizer, scheduler and RNG states
checkpoints/top_epoch_*.pt    up to five selected EMA inference checkpoints
summary.json                 completion state and top-5 training-window score
```

Resume the same run with its original schedule:

```bash
bash scripts/train_ofp.sh task=adroit_door seed=0 resume=true
```

Resume checks the method configuration and actual selected data contents. It restores at the last completed checkpoint epoch. Existing runs are not silently overwritten. To run data-only training while setting up simulators, explicitly use `evaluation.enabled=false`; such runs do not produce the paper's rollout metric.

## Evaluate a saved checkpoint

```bash
python -m ofp.evaluate \
  outputs/ofp/adroit_door/pointcloud/seed0/checkpoints/last.pt \
  --episodes 20 --device cuda:0 --output outputs/door_eval.json
```

The evaluator loads EMA weights and normalization statistics from the checkpoint; demonstrations are not needed. `--nfe 4` selects four-step sampling, `--warm-start-time 0` disables warm start, and `--split unseen` selects DexArt's unseen object instances. Evaluate `top_epoch_*.pt` to inspect selected checkpoints.

The paper's per-seed result is the mean of the **top five online rollout scores over training**. Summarize any available runs with:

```bash
python -m ofp.summarize outputs/ofp/*/pointcloud/seed*/summary.json
python -m ofp.summarize outputs/ofp/*/image/seed*/summary.json
```

One or more seeds are supported. Runs with fewer than five evaluations use their available scores; runs without evaluations report `null`. The report includes the mean and population standard deviation in [0,1], run status, evaluation counts, and separate groups when protocols or datasets differ. Overall statistics include all scored runs, with mixed protocols and repeated seeds labeled explicitly.

## Code map

| File under `ofp/` | Purpose |
| --- | --- |
| `objective.py` | Flow anchoring, consistency targets, self-guidance and contraction schedule |
| `dit.py`, `encoders.py` | Interval-conditioned DiT and observation encoders |
| `policy.py` | Observation normalization, inference and warm-start state |
| `data.py` | Zarr loading, episode selection, sequence padding and fitted normalization |
| `train.py`, `runtime.py` | Training, EMA, checkpoints, exact RNG restoration and top-k selection |
| `runner.py`, `evaluate.py` | Simulator adapter, seeded rollouts and standalone checkpoint evaluation |
| `summarize.py`, `check.py` | Cross-seed aggregation and environment/data checks |


## Acknowledgements and license

Built on [ManiFlow](https://github.com/geyan21/ManiFlow_Policy), [3D Diffusion Policy](https://github.com/YanjieZe/3D-Diffusion-Policy), [Adroit](https://github.com/aravindr93/hand_dapg), and [DexArt](https://github.com/Kami-code/dexart-release). Simulator dependencies are downloaded separately at a fixed revision by [setup_sim.sh](scripts/setup_sim.sh).

The inherited [MIT license](LICENSE) and upstream copyright notices are preserved. Third-party components retain their own licenses.
