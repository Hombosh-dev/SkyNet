# models/

Checkpoints of the world models (object-centric, BEV, latent BEV) go here locally.
They are **not committed**: the pre-commit `check-added-large-files` hook stops files
over 1000 KB, GitHub rejects files over 100 MB, and a file removed later still stays
in git history.

| Representation | Code | Checkpoint |
|---|---|---|
| Object-centric | `src/skynet/models/object_centric/` (`ObjectWorldModel`) | `object_world_model.pt`, written by `scripts/compare_representations.py`; not committed |
| BEV | `src/skynet/models/bev/` (`BEVWorldModel`), trained by `notebooks/BEVFusion_Encoder.ipynb` | `bev_world_model.pt` (road map, 36 epochs); not committed; kept by the team from the Kaggle run, retrain with the notebook |
| Latent BEV | not done | — |

Both checkpoints are small (about 30 MB) and store `state_dict` and `model_kw`, which is enough to
rebuild the model. Trained on `v1.0-trainval` `train` (700 scenes), seed 42; they inherit the
non-commercial license of nuScenes.

To share weights, upload them to the Hugging Face Hub or a GitHub Release and record
the link, the commit and the config they were trained with here. A model card should
state the training split, the metrics from `results/` and the known limitations.
