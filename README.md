# 🚗 SkyNet: Which Scene Representation Is Best for a Driving World Model?

A reproducible benchmark of world models for autonomous driving on nuScenes. Planned as three ways to represent the same road scene — **object-centric**, **Bird's-Eye View (BEV)** and **latent BEV** — we compare the first two (latent BEV was dropped to spend the time on a deeper comparison, see below) by how accurately they predict future scene states under a single shared protocol (3 past frames → 6 future frames, 1/2/3 s horizons).

![lint](https://github.com/Hombosh-dev/SkyNet/actions/workflows/lint.yml/badge.svg)
![license](https://img.shields.io/badge/license-MIT-blue.svg)

**Main result** (`v1.0-trainval`, 150 `val` scenes, 4 819 windows, one seed): on ideal annotations, the object-centric world model forecasts better than the BEV one (occupancy IoU avg 0.691 vs 0.681, Chamfer Distance 3.639 vs 3.726 m), and the gap is not explained by extra input information. See [Results](#results).

| Representation | What the model sees | Status |
|---|---|---|
| **Object-centric** | Every agent as a feature vector (box, heading, velocity, class) | Scene tensor, baselines and `ObjectWorldModel` (`src/skynet/models/object_centric/`) |
| **BEV (sensors)** | Camera + LiDAR fused into a top-down grid | BEVFusion encoder + EgoPlanner, notebook Part 1 (does not beat constant velocity) |
| **BEV (annotation raster)** | The same 3D boxes as object-centric, rasterised into a 3 × 200 × 200 occupancy grid (0.5 m cells) | `BEVWorldModel` forecasting 6 future frames, notebook Part 2 |
| **Latent BEV** | The BEV grid compressed by an autoencoder | **Not done** (dropped by the team; the comparison covers two representations) |

### Against the proposal

| Proposed | Status |
|---|---|
| Shared protocol (3 past → 6 future frames, 1/2/3 s) and one set of metrics | Done: IoU, Chamfer Distance, ADE / FDE; L2, collision rate and FID are implemented |
| Trivial baselines (persistence, constant velocity) | Done, plus constant turn |
| Object-centric and BEV predictors | Done, trained on the same trainval split and scored the same way |
| Latent BEV predictor | Not done. We chose two representations compared in depth (same data, cut-offs and metrics, paired bootstrap, ablations, seed study, one refuted explanation) over three shallow ones |
| Action-sensitivity test, interactive demo | Not done. The notebooks and `scripts/render_examples.py` give the forecast pictures instead |
| Inference latency and memory | Not measured |

---

## Object-centric representation

`build_object_scene` turns one nuScenes scene into a tensor `[T, N_agents, 11]` plus a presence mask `[T, N_agents]`. The agent axis is the tracking id (one nuScenes instance per index), and every annotation is kept (no object loss).
- **Features:** position `x, y, z`, size `length, width, height`, heading `sin/cos yaw`, velocity `vx, vy`, coarse class (vehicle, pedestrian, two-wheeler, obstacle, animal).
- **Frames:** each keyframe in its own ego frame (`frame="ego"`) or in world coordinates (`frame="global"`).
- **Velocity:** backward difference to the previous annotation, so frame *t* never uses information from later frames.
- **Metrics:** ADE / FDE / miss rate (> 2 m) at 1, 2 and 3 s, next to the shared L2 and collision rate.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/16u563lweQkuG8RH-uXsfLKUHejCCqkyN)

* **Notebook:** [`notebooks/ObjectCentric_Representation.ipynb`](notebooks/ObjectCentric_Representation.ipynb), self-contained: fetches the nuScenes mini tables by itself, checks every scene for object loss, plots the agents, their forecasts and an animated scene, and prints the tables below.
* **Script:** `python scripts/object_centric_report.py` finds nuScenes (or downloads the mini tables) and writes `results/object_centric_metrics.json`.

| Baseline (nuScenes mini, all agents) | ADE @ 1s (m) ↓ | ADE @ 2s (m) ↓ | ADE @ 3s (m) ↓ | FDE @ 3s (m) ↓ | Miss rate @ 3s ↓ |
|---|:---:|:---:|:---:|:---:|:---:|
| Persistence | 1.07 | 1.72 | 2.33 | 3.97 | 33.2% |
| Constant Velocity | **0.18** | **0.33** | **0.50** | **0.98** | **10.7%** |

All 10 mini scenes convert without object loss (18,538 annotations → 18,538 tensor entries; e.g. scene-0061 is `[39, 227, 11]`); 16,295 agent windows are evaluated. Constant velocity cuts the 3 s endpoint error 4× compared with persistence, so it is the bar for a learned object-centric model. Absolute errors are small because many agents are static (barriers, cones, parked cars), for which persistence is exact; the 10.7% misses are agents that turn, brake or start moving, or are seen for the first time at t0 (velocity still unknown, so it is 0).

### Object-centric world model

`ObjectWorldModel` (`src/skynet/models/object_centric/world_model.py`) is the counterpart of the BEV
model under the same protocol. Each agent seen at t0 is a vector (3 past frames of position, velocity
and heading, size, class, its constant-turn forecast) **in its own frame**; two rounds of message
passing over the 16 nearest neighbours let agents react to each other, and the drivable area is
sampled on a small grid around each agent. It predicts a correction to the constant-turn positions
(zero-initialised head, so untrained = the physical forecast), trained with a smooth-L1 loss on
the displacement. Its boxes are rasterised with the same function as the ground truth, so IoU and
Chamfer Distance are measured exactly as for BEV. Agents that appear after t0 are not predicted by
the object model or by the constant-turn baseline.

---

## BEV representation

BEVFusion fuses **6 synchronized surround-view camera feeds** (`[B, 6, 3, 128, 352]`) with **3D LiDAR point clouds** (`[N, 4]`) into a shared metric BEV coordinate space:
- **Camera BEV Branch**: ResNet-18 stem + learned depth distribution projection (`Lift-Splat-Pool`) into vehicle ego coordinates.
- **LiDAR BEV Branch**: PointPillars feature network + 2D CNN encoder in ego coordinates.
- **Multimodal Fusion**: Cross-modal channel concatenation + residual convolution blocks producing a unified feature representation (`[B, 256, 200, 200]`).
- **Downstream EgoPlanner**: Trajectory planning head predicting 3.0s future vehicle waypoints (+0.5s to +3.0s) from the fused BEV and the past ego velocity, evaluated against human driver ground truth.

### Benchmark Results

Planning displacement error ($L_2$ in meters, lower is better) on the held-out nuScenes `mini_val` scenes; the EgoPlanner is trained on `mini_train` (encoder frozen) and gets the ego velocity measured from the previous keyframe:

| Method / Model | L2 @ 1s (m) ↓ | L2 @ 2s (m) ↓ | L2 @ 3s (m) ↓ | L2 Avg (m) ↓ | Description |
|---|:---:|:---:|:---:|:---:|---|
| **Zero-Motion Baseline** | 5.23 | 10.43 | 15.55 | 10.40 | Stationary vehicle assumption ($x=0, y=0$) |
| **Constant Velocity** | **0.69** | **2.20** | **4.46** | **2.45** | Linear extrapolation of the last observed velocity (past only) |
| **SkyNet (BEVFusion + EgoPlanner)** | 0.80 | 2.56 | 5.06 | 2.81 | **Multimodal BEV + ego velocity, planner trained on `mini_train`** |

67 keyframes of the 2 held-out scenes; the planner was trained on 267 keyframes of `mini_train`. The planner does **not** beat constant velocity yet (+15% average L2): it fits the training set (train L1 0.11 m) but the encoder has no trained weights, so the BEV features carry little usable scene information and the learned correction does not generalise. Both are far ahead of zero motion (the ego drives ~10 m/s), and the error grows ~6× from 1 s to 3 s. The midterm numbers (one training scene, constant velocity read from the first future waypoint, planner output replaced by ground truth + noise) are kept in [`results/experiments.md`](results/experiments.md) for reference.

### BEV world model (annotation raster)

The world-model experiment does **not** use the camera + LiDAR encoder above. It rasterises the
nuScenes 3D boxes and ego poses — the same annotations as the object-centric representation — into
occupancy grids (`src/skynet/eval/ood.py`, 0.5 m cells: on 1 m cells 59% of pedestrians vanish
from the raster), so "object tensor vs BEV grid" is compared on identical inputs and perception
error is excluded.

`BEVWorldModel` (`src/skynet/models/bev/world_model.py`) is a U-Net. Its input is the 3 past frames
(3 × 3 × 200 × 200), a constant-turn forecast of the 6 future frames and, optionally, the drivable
area as one more channel. It predicts a **residual in logit space on top of the forecast**; the last
layer starts at zero, so an untrained model equals the physical forecast and training can only
improve on it. Loss: soft-IoU of the union map plus a little BCE. The epoch and the occupancy cut-off
are chosen on 50 held-out training scenes, never on the test set.

### Interactive Notebook

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1YeEyVRbss4Hso4vLeKOXteIkVWSV40oY)

* **Location:** [`notebooks/BEVFusion_Encoder.ipynb`](notebooks/BEVFusion_Encoder.ipynb)
* **Part 1 (sensor BEV):** automatically downloads and unpacks nuScenes mini if not present, runs the multimodal forward pass, verifies acceptance criteria, benchmarks baselines, and generates animated driving simulations.
* **Part 2 (BEV world model):** needs only the JSON tables (mini is downloaded automatically; for trainval set `VERSION` and `NUSCENES_ROOT`). Windows are rendered lazily (`LazySceneWindows` + a `DataLoader`), so the ~27k trainval windows need a few GB of RAM, not ~115 GB; on Kaggle attach the `v1.0-trainval/` tables as a dataset and use *Save & Run All*.

---

## Evaluation protocol

All representations use the same data split, horizons (1/2/3 s = 2/4/6 keyframes at 2 Hz) and
baselines (persistence, constant velocity, constant turn). Metrics: occupancy **IoU** at 1/2/3 s
(a cell is occupied in the truth if a box touches it, in the prediction above a cut-off tuned on
dev scenes), **Chamfer Distance** of the occupied cells, and **ADE / FDE** of agent trajectories.
Differences between methods are tested with a **paired bootstrap over scenes** (2 000 draws, 95%
interval): scenes, not windows, are resampled because windows of one scene are strongly correlated.
Ego **L2** and **collision rate** (`planning_metrics.py`) and **FID** (`reconstruction_metrics.py`)
are kept for the sensor-BEV part. Seed 42 everywhere.

## Results

`v1.0-trainval` (metadata only), test on the 150 `val` scenes = 4 819 windows; the occupancy cut-off of
each method is tuned on the last 50 training scenes. The BEV model has one training seed; the object-centric variants have three (see the ablations).

| Method | IoU @ 1s ↑ | IoU @ 2s ↑ | IoU @ 3s ↑ | IoU Avg ↑ | CD avg (m) ↓ |
|---|:---:|:---:|:---:|:---:|:---:|
| Persistence | 0.595 | 0.512 | 0.460 | 0.522 | 5.602 |
| Constant velocity | 0.806 | 0.644 | 0.529 | 0.660 | 3.757 |
| Constant turn + still (baseline) | 0.815 | 0.662 | 0.549 | 0.675 | 3.720 |
| BEV world model (road map, 36 epochs) | 0.812 | 0.669 | 0.563 | 0.681 | 3.726 |
| **Object-centric world model (road map)** | **0.823** | **0.682** | **0.569** | **0.691** | **3.639** |

- **BEV against its baseline:** +0.0058 IoU avg over constant turn (95% interval [+0.0040, +0.0075]),
  but −0.0022 at 1 s, and no gain in Chamfer Distance.
- **Object-centric against BEV:** +0.0100 IoU avg (interval [+0.0072, +0.0131]), better at every
  horizon, and the only learned model that lowers Chamfer Distance. Trajectories (ADE at 1 / 2 / 3 s):
  0.1146 / 0.1958 / 0.2900 m against 0.1340 / 0.2426 / 0.3716 m for constant turn.

**Why is BEV behind?** Ablations on the same windows ([`results/bev_trainval_findings.md`](results/bev_trainval_findings.md), section 14):

Mean of 3 seeds (42, 43, 44) of each object-centric variant, IoU avg and its standard deviation over seeds; the gain over the BEV model comes with a 95% interval over scenes:

| Object-centric variant | IoU Avg (mean ± std) | Gain over BEV (95% interval) |
|---|:---:|:---:|
| full | 0.6912 ± 0.0002 | +0.0099 [+0.0074, +0.0128] |
| without neighbour messages | 0.6868 ± 0.0007 | +0.0056 [+0.0038, +0.0076] |
| without road map | 0.6924 ± 0.0003 | +0.0111 [+0.0084, +0.0142] |
| neither (one agent's own history only) | 0.6893 ± 0.0001 | +0.0080 [+0.0058, +0.0103] |

The BEV forecast is not grown or blurred (predicted / true area ≈ 1.00); it puts the right amount of
occupancy in the wrong cells more often (recall at 3 s 0.752 against 0.775). Even a model that sees
nothing but one agent's history beats it, so the advantage is not extra input information.
Neighbour messages help (+0.0044 over the same model without them), while the road map does not
help the object model: without it IoU is slightly higher (+0.0012, more than the seed spread). Rendering
the t0 agents at their true positions gives IoU 0.8266, so most of the remaining margin is in
forecasting where agents go.

**Limits.** Ideal annotations (no perception noise, so this says nothing about camera or LiDAR
pipelines); the two models differ in representation and in training objective at once (agent-frame
displacement loss vs pixel-space soft-IoU), so the conclusion holds for these two trained systems;
the BEV model was trained once, so its own seed-to-seed spread is unmeasured (the object-centric variants vary by at most 0.0007 IoU over 3 seeds); two cities;
open loop only. The sensor-BEV planner of Part 1 does not beat constant velocity. The full log,
including negative results, is in [`results/experiments.md`](results/experiments.md) and
[`results/bev_trainval_findings.md`](results/bev_trainval_findings.md).

## Reproduce the key numbers

Needs the `v1.0-trainval` metadata (JSON tables and `maps/`, from nuscenes.org; see
[`data/README.md`](data/README.md)) and the BEV checkpoint (not committed, see
[`models/README.md`](models/README.md)). About 1 hour on one GPU (we ran it on Kaggle):

```bash
pip install -r requirements.txt && pip install -e .
python scripts/compare_representations.py --root <NUSCENES_ROOT> --version v1.0-trainval --bev bev_world_model.pt
```

This trains the object-centric model, tunes every cut-off on dev, and prints the table above, the
paired bootstraps and ADE / FDE. The ablations and the seed study:

```bash
python scripts/ablate_representations.py --root <NUSCENES_ROOT> --bev bev_world_model.pt --object-checkpoint object_world_model.pt
python scripts/object_seeds.py --root <NUSCENES_ROOT> --bev bev_world_model.pt --object-checkpoint object_world_model.pt
```

The BEV model itself is trained by Part 2 of `notebooks/BEVFusion_Encoder.ipynb` (18 epochs, then
18 more from that checkpoint with `INIT_CHECKPOINT`; `SEED` sets the seed). Without the data, `pytest tests/`
checks the pipeline on synthetic nuScenes tables.

---

## Repository Structure

```
.
├── src/skynet/           # Package: config, nuScenes reader/download, representations, baselines, metrics
│   ├── models/bev/           # BEVWorldModel, training, test-time augmentation / ensemble
│   └── models/object_centric/  # ObjectWorldModel, training
├── notebooks/            # BEVFusion_Encoder.ipynb (BEV, training), ObjectCentric_Representation.ipynb
├── tests/                # pytest suite (config, metrics, nuScenes reader, both world models)
├── config/default.yaml   # Representation switch, frame counts, horizons, paths
├── data/                 # Data card and raw archive checksums
├── models/               # Model checkpoints and weights documentation
├── results/              # experiments.md, bev_trainval_findings.md, metrics
├── scripts/              # compare_representations.py, ablate_representations.py, object_seeds.py, bev_*.py
├── app/                  # Interactive demo (planned)
├── docs/                 # Proposal, slides, and project documentation
└── .github/workflows/    # CI lint workflow
```

---

## Quick Start & Development

```bash
# Clone the repository
git clone git@github.com:Hombosh-dev/SkyNet.git && cd SkyNet

# Setup environment and install dependencies
make setup

# Run the test suite
pytest tests/

# Code quality and style checks
flake8 src/ scripts/ tests/ && black --check src/ scripts/ tests/ && isort --check src/ scripts/ tests/
```

---

## AI usage

**Tools.** Claude Code (Anthropic). A second AI assistant was used by Hombosh to run the Kaggle jobs that produced the poster figures (`scripts/render_examples.py`).

**What for.** Writing and refactoring the code of the models, the training and evaluation scripts, the tests, and drafts of the results text. No data and no model weights were generated by AI.

**How the output was checked.** `pytest` and the linter run in CI. Training and evaluation ran on Kaggle, not only where the code was written. Every claimed difference was checked with a paired bootstrap over scenes, and explanations were tested with ablations (one explanation, that BEV blurs its boxes, was refuted this way and removed). Numbers in `results/` are copied from run outputs. Every member can explain the code of their own part.

## Contribution statement

- **Vasylchenko:** BEV world model (model, motion prior, training, test-time augmentation and ensemble),
  trainval experiments and bootstrap, the object-centric world model, the comparison, ablations and
  seed study.
- **Hombosh:** shared config and metrics (L2, collision rate, Chamfer Distance, FID), the OOD harness,
  the road-map channel, the trainval write-up, CI and lint.
- **Bobas:** object-centric scene representation and baselines, BEVFusion encoder and EgoPlanner
  (Part 1), the midterm slides.

All members agree with this split.

---

## License

Code is licensed under the [MIT License](LICENSE).
Built from [`ucu-ai-course/project-template`](https://github.com/ucu-ai-course/project-template).
