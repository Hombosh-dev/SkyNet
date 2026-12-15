# BEV World Model on `v1.0-trainval`: Runs, Findings & Execution Notes

Summary of the full `nuScenes v1.0-trainval` runs of Part 2 (`BEVWorldModel`) on Kaggle Tesla T4, root-cause diagnosis of why the learned model has not yet outperformed Constant Velocity on the final test metric, and concrete fixes for the next iteration.

---

## 1. Setup & Data Split

- **Dataset:** `v1.0-trainval_meta` (JSON tables only, 850 scenes total)
- **Splits (`P=3`, `N=6`, `BEVSpec(resolution_m=0.5)`, `3 × 200 × 200` grid, `SEED=42`):**
  - `train`: 650 scenes / **20,907 windows**
  - `dev`: 50 held-out train scenes / **1,623 windows** (used for early stopping and `tune_threshold`)
  - `test` (`val`): 150 scenes / **4,819 windows**
- **Model:** `BEVWorldModel(past_frames=3, future_frames=6, width=32, depth=4)` (~7.86M parameters), `batch_size=16`, `num_workers=4`, `LazySceneWindows` + `WindowTensors` streamed via `DataLoader`.
- **Hardware:** Kaggle Tesla T4 (14.56 GB VRAM). Memory stayed well within limits throughout both runs (~3 hours for Run 1, ~6.2 hours for Run 2).

---

## 2. Benchmark Results on `val` (4,819 windows)

| Method / Run | `cut-off` | IoU @ 1s ↑ | IoU @ 2s ↑ | IoU @ 3s ↑ | IoU Avg ↑ | CD avg (m) ↓ |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **Persistence** | 0.1 | 0.595 | 0.512 | 0.460 | 0.522 | 5.781 |
| **Constant velocity** | 0.1 | **0.806** | **0.644** | **0.529** | **0.660** | **3.863** |
| **Run 1: `BEVWorldModel` (`flow=False`, `lr=3e-4`, `rotate_deg=180`)** | 0.1 | 0.806 | 0.644 | 0.529 | 0.660 | 3.863 |
| **Run 2: `BEVWorldModel` (`flow=True`, `lr=1e-4`, `rotate_deg=0`)** | 0.1 | 0.646 | 0.548 | 0.471 | 0.555 | 3.924 |

---

## 3. Training Logs Summary

### Run 1: `flow=False` (default residual logits, `lr=3e-4`, `rotate_deg=180.0`, `patience=6`)
- Runtime: ~3.0 hours (`10,808 s`).
- Stopped early at epoch 6 and **reverted to Epoch 0 weights** (= exact Constant Velocity prior):

| Epoch | `train loss` | `dev loss` | `dev IoU @ 0.3` |
|:---:|:---:|:---:|:---:|
| 1 | 0.5116 | 0.5692 | 0.4072 |
| 2 | 0.4940 | 0.5608 | 0.4200 |
| 3 | 0.4912 | 0.5582 | 0.4188 |
| 4 | 0.4903 | 0.5583 | 0.4119 |
| 5 | 0.4891 | 0.5571 | 0.4173 |
| 6 | 0.4888 | 0.5573 | 0.4215 |

*(With `flow=False`, `soft-IoU` blurs uncertain moving-agent probabilities across multiple cells, causing `dev IoU @ 0.3` to drop below Epoch 0.)*

### Run 2: `flow=True` (warping prior, `lr=1e-4`, `rotate_deg=0.0`, `epochs=15`, `patience=6`)
- Runtime: ~6.2 hours (`22,434 s`).
- **Trained cleanly and beat Epoch 0 on both `dev loss` and `dev IoU @ 0.3`:**

| Epoch | `train loss` | `dev loss` | `dev IoU @ 0.3` |
|:---:|:---:|:---:|:---:|
| 0 (prior) | — | 0.6576 | 0.4356 |
| 1 | 0.5173 | 0.6216 | 0.4391 |
| 2 | 0.5082 | 0.6175 | 0.4469 |
| 4 | 0.5042 | 0.6120 | 0.4551 |
| 5 | 0.5027 | 0.6112 | 0.4559 |
| 8 | 0.4982 | 0.6083 | 0.4577 |
| **9 (best IoU)** | **0.4968** | **0.6073** | **0.4580** |
| 10 (best loss) | 0.4955 | 0.6067 | 0.4558 |
| 15 | 0.4911 | 0.6074 | 0.4554 |

---

## 4. Root-Cause Diagnosis

### A. Threshold & Loss Mismatch Causes Box Dilation (`IoU @ 0.1` drops even when `dev IoU @ 0.3` improves)
1. In `src/skynet/models/bev/world_model.py`, `batch_iou` evaluates:
   - `pred = torch.sigmoid(logits).max(dim=2).values >= 0.3`
   - `gt = target.max(dim=2).values >= 0.1`
2. In `src/skynet/eval/ood.py`, `boxes_to_bev` renders soft edges (`soft_scale = 0.35 * resolution_m`, cut off at `3.0 * soft_scale`). Thus box fringes lie between `0.05` and `0.30`.
3. To make `pred >= 0.3` cover `gt >= 0.1` (and maximize `bev_loss` soft Jaccard against `target`), `BEVWorldModel` with `flow=True` learns an outward flow field that **dilates every agent box by ~1 cell** (confirmed visually in the qualitative forecast plot).
4. On `dev IoU @ 0.3`, dilation looks like a `+2.2%` gain (`0.4356 -> 0.4580`). However, `tune_threshold` in `src/skynet/eval/bev_metrics.py` searches `grid = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6)` and selects `0.1` (because `gt_threshold = 0.1` in `occupancy_iou` matches the prior best at `0.1`). At `cut-off = 0.1`, those dilated boxes produce bloated footprints around static and moving vehicles, dropping test `IoU @ 1s` from `0.806` to `0.646` (`IoU Avg: 0.660 -> 0.555`), while `CD avg` remains close (`3.924 m` vs `3.863 m`).

### B. Packaging / Notebook Execution Bugs Found on Kaggle
1. **`skynet.__file__` is `None` in fresh environments:** `src/skynet/` has no `__init__.py`, so Python imports it as a PEP 420 namespace package. Cell 1 of Part 2 in `notebooks/BEVFusion_Encoder.ipynb` calls `os.path.dirname(skynet.__file__)`, which raises `TypeError: expected str, bytes or os.PathLike object, not NoneType`.
   - **Fix:** Add an empty `src/skynet/__init__.py` (or use `skynet.__file__ or list(skynet.__path__)[0]` in the notebook).
2. **Missing `kernelspec` in `notebooks/BEVFusion_Encoder.ipynb`:** Exported Colab metadata omits `metadata.kernelspec`, causing Kaggle `papermill` execution to fail with `ValueError: No kernel name found in notebook and no override provided.`
   - **Fix:** Add `"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}` to notebook metadata.
3. **Part 1 bottleneck on full `v1.0-trainval`:** In Part 1 (`EgoPlanner`), single-threaded keyframe encoding (`23,230` train + `~5,000` val samples reading 6 JPEGs + LiDAR per sample) runs at `>1.45 s/sample` on Kaggle (`>11 h` for Part 1 alone), preventing Part 2 from starting within Kaggle's 12-hour session limit when run in the same notebook. Running Part 2 standalone with only `v1.0-trainval_meta` takes ~3–6 h.

---

## 5. Recommended Next Steps for `v4`

1. **Align thresholds across loss, validation, and test (`src/skynet/models/bev/world_model.py`, `src/skynet/eval/bev_metrics.py`):**
   - Use the **same** occupancy threshold for `pred` and `gt` (e.g., `0.5` at `0.5 m` resolution — per the docstring in `world_model.py`, 99% of pedestrians survive `0.5` at `0.5 m` cells — or consistent `0.1` / `0.1`), and align `batch_iou` with `evaluate_bev_iou` so checkpoint selection optimizes the actual test metric instead of rewarding box dilation.
   - In `bev_loss`, binarize or sharpen `target` (e.g. `(target >= gt_threshold).float()` for the Jaccard term) so soft box edges don't incentivize expanding static vehicles.
2. **Regularize `flow` (`flow=True`):** Add a small L2 penalty on `flow` (e.g. `1e-3 * flow.pow(2).mean()`) so static background / parked cars keep near-zero flow and only genuine non-linear motion (turns, braking, acceleration) moves.
3. **Fix packaging & notebook metadata:** Add `src/skynet/__init__.py` and `kernelspec` in `notebooks/BEVFusion_Encoder.ipynb`.

---

## 6. Fix applied (branch `fix/bev-aligned-thresholds`)

Diagnosis in section 4A confirmed and reproduced on `v1.0-mini` with the previous code: the
constant-velocity map covers only 61% of the ground-truth area when cut at 0.3 (ground truth at
0.1), `flow=True` raised dev IoU @ 0.3 (0.549 -> 0.56) yet scored 0.696 on test at the tuned
cut-off, below constant velocity (0.723); `flow=False` lost dev IoU every epoch.

Changes (`src/skynet/models/bev/world_model.py`):

- One occupancy definition: ground truth occupied at >= `OCC_THRESHOLD` (0.1), prediction occupied
  at p >= 0.5. The base map is shifted so p = 0.5 is the prior's 0.1 level, so an untrained model
  gives exactly the constant-velocity cells at the 0.1 cut-off.
- `bev_loss` and `batch_iou` binarise the target at 0.1 and cut predictions at 0.5, so growing a box
  earns nothing and checkpoint selection optimises the test metric.
- `src/skynet/__init__.py` added (`skynet.__file__` was `None`); `kernelspec` added to the notebook.

Check on mini (same split, same seeds): predicted area / ground-truth area = 1.0 (no dilation);
test IoU avg 0.723 for both `flow=False` and `flow=True`, i.e. level with constant velocity at its
best cut-off instead of below it. Mini (~130 training windows) cannot show a gain over constant
velocity; that needs a trainval rerun. The optional L2 penalty on `flow` (section 5.2) was not
added: it is only worth trying if the aligned metric still shows dilation on trainval.

---

## 7. Stronger motion prior: constant turn + still (branch `feat/bev-turn-prior`)

No training involved. A moving vehicle keeps its last yaw rate and agents slower than 0.8 m/s
are held still (parameters chosen on `mini_train`). Occupancy IoU avg at cut-off 0.1:

| Prior | `mini_train` | `mini_val` |
|---|---|---|
| Constant velocity | 0.625 | 0.723 |
| Constant turn + still | 0.633 | 0.737 |

It is a baseline in its own right (`ConstantTurnBEVPredictor`), so the learned model has to beat
it too, and an opt-in prior for the model (`BEVWorldModel(prior_kind="ctrv")`, the notebook's
default). Not yet measured on trainval. Older checkpoints were trained on `"cv"` (the class
default) and must be loaded with it.

## 8. Epoch selection and Chamfer cut-off

First trainval run on the turn prior (6 epochs, early stop): IoU avg 0.675, equal to the prior,
because epoch 0 was restored.

- Epochs were selected by dev IoU at a fixed 0.5, while the final score tunes the cut-off on dev.
  The earlier `cv` model was best at 0.2. Selection now takes the best cut-off of the same grid.
  Whether this lets the model beat 0.675 is **not yet measured**.
- CD used a different cut-off per predictor, so the model's 3.720 m vs the prior's 3.819 m was not
  a training gain. All clouds are now cut at the method's tuned cut-off (`ThresholdedPredictor`).
  CD numbers in the sections above were computed the old way.
- Trainval: 18 epochs (was 24) and patience 10 (was 6), to leave room under Kaggle's 12 h limit.

## 9. Trainval result of the turn-prior model (checkpoint of commit 00cec2c)

`BEVWorldModel(prior_kind="ctrv")`, width 32, depth 4, 18 epochs, model cut-off 0.1 (the lowest of
the grid), tested on `val` (150 scenes, 4 819 windows). Occupancy IoU and Chamfer Distance:

| Method | IoU @ 1 s | IoU @ 2 s | IoU @ 3 s | IoU avg | CD avg (m) |
|---|---|---|---|---|---|
| Persistence | 0.595 | 0.512 | 0.460 | 0.522 | 5.602 |
| Constant velocity | 0.806 | 0.644 | 0.529 | 0.660 | 3.757 |
| Constant turn + still | **0.815** | 0.662 | 0.549 | 0.675 | **3.720** |
| BEVWorldModel (ctrv) | 0.809 | **0.663** | **0.558** | **0.677** | 3.758 |

Paired bootstrap over scenes (`scripts/bev_bootstrap.py`, 2 000 draws), IoU gain of the model
with a 95% interval:

| Model minus | 1 s | 2 s | 3 s | avg |
|---|---|---|---|---|
| Constant turn + still | -0.0061 [-0.0071, -0.0051] | +0.0009 [-0.0004, +0.0022] | **+0.0087 [+0.0059, +0.0115]** | +0.0012 [-0.0003, +0.0026] |
| Constant velocity | +0.0023 [-0.0001, +0.0047] | **+0.0193 [+0.0157, +0.0228]** | **+0.0291 [+0.0241, +0.0338]** | **+0.0169 [+0.0135, +0.0201]** |

What this supports:

- The model is clearly better than **constant velocity** (avg +0.017, significant), but most of
  that is the turn prior it starts from, which alone gives +0.015.
- Over **constant turn + still** the average gain (+0.0012) is **within noise**. The gain is real
  only at 3 s (+0.009), and at 1 s the model is significantly *worse* (-0.006): it trades
  short-horizon accuracy for long-horizon accuracy.
- Chamfer Distance was not bootstrapped; the model is not better than the prior there
  (3.758 vs 3.720 m).

So the learned part adds a small, long-horizon correction on top of the physical prior. It does
not beat the prior overall. Epoch selection at the tuned cut-off (section 8) is what made the
model improve on its starting point at all.

## 10. Road map channel on trainval

Drivable area as one extra input channel (`use_map=True`), turn prior, 18 epochs, cut-off 0.4,
one seed. IoU 1 / 2 / 3 s 0.812 / 0.667 / 0.562, avg **0.681**, CD 3.728 m. Paired bootstrap
against constant turn + still: 1 s -0.0028 [-0.0036, -0.0021], 2 s +0.0052 [+0.0037, +0.0066],
3 s +0.0132 [+0.0106, +0.0159], avg **+0.0052 [+0.0038, +0.0065]**. The average gain is now
significant; CD is still not better than the prior (3.720 m). The best epoch was the 17th of 18,
so the run had probably not converged.

## 11. Getting more out of the checkpoints (`feat/bev-boost`)

- `BoostedPredictor` / `scripts/bev_boost.py`: flip and rotation averaging, optional ensemble of
  several checkpoints, and a per-step blend with the turn prior (weight and cut-off from dev).
- Warm start (`INIT_CHECKPOINT` in the notebook) and saving on every improved epoch.

Checked only on `mini_val` (65 windows) with the no-map trainval checkpoint and 64 dev windows:
IoU avg 0.7400 against 0.7395 for the checkpoint alone and 0.7370 for the prior. The 1 s deficit
disappears (the blend picks the prior there), while 3 s loses 0.003, most likely because the
cut-offs were tuned on only two dev scenes. **Not yet measured on trainval**, and the ensemble of
the map and no-map checkpoints has not been run at all.

## 12. Trainval result of section 11: the gains are tiny, training has plateaued

Same `val` split (150 scenes, 4 819 windows), one seed.

| Method | cut-off | IoU @ 1 s | IoU @ 2 s | IoU @ 3 s | IoU avg | CD avg (m) |
|---|---|---|---|---|---|---|
| Constant turn + still | 0.1 | 0.8146 | 0.6622 | 0.5492 | 0.6753 | 3.720 |
| Map model, 18 epochs | 0.4 | 0.8118 | 0.6674 | 0.5624 | 0.6806 | 3.728 |
| Boosted (map + no-map, averaging, blend) | per step | 0.8146 | 0.6672 | 0.5619 | 0.6812 | 3.773 |
| Map model, 36 epochs (warm start) | 0.3 | 0.8124 | 0.6685 | 0.5625 | 0.6812 | 3.726 |

- Boosting adds +0.0006 IoU avg over the map model and makes CD worse. All of its IoU gain is at
  1 s, where the blend takes the prior.
- 18 more epochs add +0.0006 (dev IoU 0.5763 -> 0.5779, flat over the last epochs). More training
  of this model is not worth the GPU time.
- **Model to report:** the 36-epoch map model (the better one on dev).

Paired scene bootstrap of that model (cut-off 0.3, 2 000 draws), IoU gain with a 95% interval:

| Model minus | 1 s | 2 s | 3 s | avg |
|---|---|---|---|---|
| Constant turn + still | -0.0022 [-0.0031, -0.0013] | +0.0063 [+0.0043, +0.0083] | +0.0133 [+0.0101, +0.0163] | **+0.0058 [+0.0040, +0.0075]** |
| Constant velocity | +0.0062 [+0.0038, +0.0086] | +0.0247 [+0.0208, +0.0286] | +0.0338 [+0.0288, +0.0385] | **+0.0216 [+0.0180, +0.0250]** |

All eight differences are significant, including the loss to the prior at 1 s. The gain over
constant turn is small (+0.0058), comes with the road map as an extra input the baselines do not
have, rests on one training seed, and does not extend to Chamfer Distance (3.726 vs 3.720 m, no
interval computed).

## 13. Object-centric against BEV (`scripts/compare_representations.py`)

`ObjectWorldModel` (`src/skynet/models/object_centric/world_model.py`) is the counterpart of the BEV
model: same 3 past frames and annotations, same constant-turn prior with a zero-initialised head,
the same road map when the BEV checkpoint uses it, and its forecast boxes are rasterised with the
same function as the ground truth. The script reports IoU, CD, paired scene bootstrap and ADE / FDE
on the same windows.

### Trainval result

Run by a teammate on Kaggle (62 min), `val`: 150 scenes, 4 819 windows, road map on for both
learned models, one seed each. The BEV model is the 36-epoch map model of section 12.

| Method | cut-off | IoU @ 1 s | IoU @ 2 s | IoU @ 3 s | IoU avg | CD avg (m) |
|---|---|---|---|---|---|---|
| Constant turn + still | 0.1 | 0.8146 | 0.6622 | 0.5492 | 0.6753 | 3.720 |
| BEV (map, 36 epochs) | 0.3 | 0.8124 | 0.6685 | 0.5625 | 0.6812 | 3.726 |
| Object-centric (map) | 0.1 | **0.8232** | **0.6816** | **0.5691** | **0.6913** | **3.639** |

- Paired scene bootstrap, BEV minus object-centric: avg -0.0100 [-0.0131, -0.0072]. The
  object-centric model is better at every horizon (all intervals reported as significant) and is
  the only learned model that also lowers Chamfer Distance (3.639 m against 3.720 m for the prior).
- It beats constant turn already at 1 s (+0.0084), where the BEV model is significantly worse
  (-0.0022).
- Trajectories (ADE at 1 / 2 / 3 s, FDE at 3 s, metres): constant turn 0.1340 / 0.2426 / 0.3716,
  FDE 0.7504; object-centric 0.1146 / 0.1958 / 0.2900, FDE 0.5654. ADE drops by 14% / 19% / 22%.

What this does and does not show:

- On ideal annotations (no perception noise), with one seed and the same input, prior and metric,
  the object-centric representation forecasts occupancy better than the BEV raster, although its
  model is the first untuned version and the BEV one was tuned over many runs.
- The comparison is not neutral: the object model gets each agent's box size and history and
  rasterises its boxes with the ground-truth function. Section 14 tests whether that explains the
  gap; it does not (the BEV forecast has the right area), the cause is where agents are placed.
- Its cut-off is the lowest of the grid (0.1), like the prior's, so it sits on the grid edge.
- Per-horizon intervals and the object-centric minus constant-turn intervals were not recorded
  from the run output; only the values above were.
- Latent BEV and a perception front end are not tested, so this answers the question for
  annotation-level inputs only.

## 14. Ablations: why is BEV behind? (`scripts/ablate_representations.py`)

Section 13 leaves the cause open. The BEV model already receives the constant-turn forecast as an
input raster, so it does not have to infer velocity from pixel shifts. What differs is the output
and the objective: the BEV model adds a residual to occupancy logits under a soft-IoU loss, the
object model moves each agent's box under a displacement loss. The script runs, on the same
windows and cut-off tuning as section 13:

1. **Rendering ceiling.** `oracle positions` draws the t0 agents at their true positions with the
   prior's headings, like the object model draws its own. It bounds what any such model can score
   and shows how much of the 0.691 is still open.
2. **Where BEV loses.** Precision, recall and predicted / true area of the occupied cells for
   constant turn, BEV and the object model. An area ratio above 1 with low precision means a grown
   or blurred forecast; a misplaced one loses precision and recall together.
3. **Information.** The object model retrained without neighbour messages (`no-neighbours`),
   without the road map (`no-map`) and without both (`neither`, one agent's own history).
   If `neither` still beats BEV, the gap comes from the representation and the loss, not from
   what the models see.

### Trainval result

Run by a teammate on Kaggle, same `val` windows (150 scenes, 4 819), road map on, one seed per
model. Only the values read from the run summary are recorded.

**1. Rendering ceiling.** `oracle positions`: IoU avg **0.8266**, CD 3.398 m. BEV (0.6812) and
every object model (0.6862 to 0.6920) are far below it, so the open margin is in forecasting where
agents go, not in drawing them. The ceiling is not 1 and its CD is not 0: headings come from the
prior and agents that appear after t0 are never drawn. It also assumes a known future, so part of
the margin is not reachable by any deterministic forecast.

**2. Where BEV loses.** The BEV forecast does not grow or blur: its predicted / true area is about
1.00. At 3 s its precision is 0.758 and its recall 0.752. The object model has the higher recall
(0.915 / 0.841 / 0.775 at 1 / 2 / 3 s) and, at 1 s and 2 s, the higher precision (0.913 / 0.827).
So BEV puts the right amount of occupancy in the wrong cells more often; it is not inflating boxes.

**3. Information.** IoU and CD on `val`; the gain is over BEV, 95% interval over scenes.

| Variant | IoU @ 1 s | IoU @ 2 s | IoU @ 3 s | IoU avg | CD (m) | Gain over BEV (avg) |
|---|---|---|---|---|---|---|
| BEV (36 epochs + map) | 0.8124 | 0.6685 | 0.5625 | 0.6812 | 3.726 | - |
| object full | 0.8232 | 0.6816 | 0.5691 | 0.6913 | 3.639 | +0.0100 [+0.0072, +0.0131] |
| object no-neighbours | 0.8197 | 0.6760 | 0.5629 | 0.6862 | 3.654 | +0.0050 [+0.0032, +0.0069] |
| object no-map | 0.8231 | 0.6824 | 0.5706 | 0.6920 | 3.636 | +0.0108 [+0.0079, +0.0139] |
| object neither | 0.8239 | 0.6790 | 0.5652 | 0.6894 | 3.664 | +0.0081 [+0.0059, +0.0104] |

- `neither` sees only one agent's own history, no neighbours and no map, yet it beats the BEV model
  (which sees the whole scene and the map): +0.0081 avg, +0.0113 at 1 s, +0.0103 at 2 s; at 3 s the
  gain (+0.0025) is within noise. The advantage is therefore not extra input information.
- Neighbour messages help (full 0.6913 against no-neighbours 0.6862). The road map does not help
  the object model (no-map 0.6920 against full 0.6913); the seed study below settles that this
  small difference is real.

What this settles and what it does not:

- It rules out "the object model just sees more" and "BEV blurs or grows its boxes".
- It cannot separate the representation from the objective: the object model is trained on agent
  displacements in each agent's own frame, the BEV model on a pixel-space soft-IoU. Both differ at
  once, so "object-centric is the better representation" holds for these two trained systems, and
  a BEV trained with another objective is not tested.
- One seed per model, ideal annotations, no perception noise.

### Seed study (`scripts/object_seeds.py`)

Each object variant trained with seeds 42, 43, 44 (Kaggle, 2 h 7 min); same `val` windows, road map
on. IoU avg per seed, mean and standard deviation over seeds, gain over the BEV model (min..max over
seeds), and the scene bootstrap of the seed average against BEV (95% interval):

| Variant | s42 | s43 | s44 | mean | std | Gain over BEV (min..max) | Bootstrap, avg |
|---|---|---|---|---|---|---|---|
| full | 0.6913 | 0.6913 | 0.6910 | 0.6912 | 0.0002 | +0.0100 (+0.0099..+0.0102) | +0.0099 [+0.0074, +0.0128] |
| no-neighbours | 0.6862 | 0.6867 | 0.6875 | 0.6868 | 0.0007 | +0.0056 (+0.0050..+0.0063) | +0.0056 [+0.0038, +0.0076] |
| no-map | 0.6920 | 0.6927 | 0.6925 | 0.6924 | 0.0003 | +0.0112 (+0.0109..+0.0115) | +0.0111 [+0.0084, +0.0142] |
| neither | 0.6894 | 0.6892 | 0.6892 | 0.6893 | 0.0001 | +0.0081 (+0.0080..+0.0082) | +0.0080 [+0.0058, +0.0103] |

(BEV 0.6812, constant turn 0.6753.) By horizon, the gain over BEV is significant at 1 s and 2 s for
all four variants; at 3 s it is significant for full (+0.0065 [+0.0028, +0.0106]) and no-map
(+0.0081 [+0.0042, +0.0127]) and within noise for no-neighbours (+0.0010) and neither (+0.0025).

- **The variants are not noise.** The spread over seeds (0.0001 to 0.0007) is an order of magnitude
  below the gaps between variants and BEV (+0.0056 to +0.0112), so the object-centric advantage
  and the ordering of the variants hold.
- **Neighbour messages help** (full 0.6912 against no-neighbours 0.6868, a gap six times the largest
  std) and mostly at 3 s, where only the variants with messages (and no-map, which has them) beat BEV.
- **The road map slightly hurts the object model:** no-map is above full (+0.0012) and neither is
  above no-neighbours (+0.0025), both larger than the seed spread. The BEV model uses the map.
- **Not measured:** the BEV model's own seed-to-seed spread (one training run, hours per seed). The
  +0.0100 therefore carries the scene uncertainty of its interval, but not BEV's training noise.
