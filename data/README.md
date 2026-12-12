# data/ — data card

## Name and source

**nuScenes** (Caesar et al., 2019), a public autonomous-driving dataset by Motional:
<https://www.nuscenes.org/nuscenes>. 1,000 scenes of ~20 s recorded in Boston and
Singapore, with 6 cameras, 1 LiDAR, 5 radars, HD maps, ego poses and 3D box
annotations of every agent, tracked across frames (instances).

## License and terms of use

CC BY-NC-SA 4.0 plus Motional's additional terms: free for non-commercial use, no
redistribution of the data in this repository. Cite the dataset as:

> H. Caesar et al. *nuScenes: A multimodal dataset for autonomous driving.* CVPR 2020
> (arXiv:1903.11027).

## Versions and splits

| Version | Scenes | Use in this project |
|---|---|---|
| `v1.0-mini` | 10 (`mini_train` 8, `mini_val` 2) | Development, notebook, all current results |
| `v1.0-trainval` | 850 (700 train, 150 val) | Final experiments |

The test split (150 scenes) has no public annotations and is not used. Keyframes
(annotated samples) come at 2 Hz, so the 1/2/3 s horizons are 2/4/6 frames; the
official mini splits are listed in `src/skynet/data/nuscenes.py`.

## How each representation uses the data

- **Object-centric:** `sample_annotation` boxes, linked into tracks by `instance`,
  converted by `src/skynet/models/object_centric/scene_repr.py`.
- **BEV, sensor version (notebook Part 1):** the 6 keyframe camera images and the
  LIDAR_TOP point cloud (`.pcd.bin`, 5 floats per point), fused by the BEVFusion encoder.
- **BEV, annotation raster (notebook Part 2, the world model):** the same
  `sample_annotation` boxes as object-centric, rasterised in the t0 ego frame into a
  3 × 200 × 200 occupancy grid (0.5 m cells). No camera or LiDAR file is read, so the JSON
  tables are enough — for trainval too.
- **All:** ego poses for trajectories and for moving data between ego and world frames.

Only keyframe records (`is_key_frame = true`) are used; `sample_data.json` also
contains non-annotated sweeps between keyframes.

## How to get it

Nothing to do by hand for mini: both notebooks download it themselves, and
`scripts/object_centric_report.py` looks for it in `--data-root`, `$NUSCENES_ROOT`,
`paths.data_root` (`data/nuscenes`, gitignored) and the usual Colab / Kaggle folders,
and otherwise streams the archive and keeps only the JSON tables (~40 MB). For the
full dataset, register at nuscenes.org, extract the archives into one folder with
`samples/`, `sweeps/`, `maps/` and `v1.0-*/`, and point `$NUSCENES_ROOT` to it.

For the annotation-raster BEV and the object-centric representation only the tables are
needed: download **`v1.0-trainval_meta`** (JSON only, no sensor data) instead of the ten
sensor blobs, extract it so that `<root>/v1.0-trainval/sample.json` exists, and set
`NUSCENES_ROOT=<root>`. Downloading needs a nuscenes.org account, so this cannot be automated
(`find_or_download` fetches mini only). The official splits are
`tables.split_scene_names("train")` / `("val")` (700 / 150 scenes,
`src/skynet/data/splits.py`); `mini_train` / `mini_val` remain for mini.

On trainval build windows with `LazySceneWindows` (stores `(scene, t0)` and renders a window
when read), not `extract_scene_windows`: at 0.5 m a window's rasters take 4.3 MB, so the
~27k trainval windows would need ~115 GB up front. On Kaggle, upload the extracted
`v1.0-trainval/` folder as a private dataset; the notebook finds it under `/kaggle/input`. Raw
archives are never committed; their checksums go to `data/raw/CHECKSUMS.txt`.

## Personal data

Camera images show people and licence plates in public spaces; nuScenes blurs faces
and plates. We use images only as model inputs and do not publish them beyond
illustrative figures.

## Risks of application

A driving world model is a safety-critical component if it is ever used for planning. Ours is a
research benchmark: open loop (it forecasts, nothing is controlled), on annotated boxes without
perception noise, trained and tested on two cities. Its numbers must not be read as evidence that
it is safe on the road. It also forecasts only the agents seen at t0 (an agent appearing from behind
an obstacle is missed) and beats a physical baseline by a small margin, so it should not replace one.
nuScenes is licensed for non-commercial use (CC BY-NC-SA 4.0), and so are models trained on it.

## Known limitations and biases

- Mini has 10 scenes: every number on it is a pipeline check, not a scientific result.
- Two cities only, left- and right-hand traffic; most scenes are routine driving,
  which makes simple baselines (e.g. constant velocity) strong — open-loop results
  must always be compared against them.
- Annotations are 2 Hz keyframes; motion between keyframes is not observed.
