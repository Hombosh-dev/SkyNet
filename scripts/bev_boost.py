"""Score checkpoints with test-time augmentation, ensembling and a per-step prior blend.

    python scripts/bev_boost.py --checkpoint map.pt [no_map.pt ...] --root /kaggle/input/... \
        --version v1.0-trainval

The blend weights and cut-offs come from the dev scenes (the last 50 training scenes); the
test scenes are only scored. Prints IoU, Chamfer Distance and the paired scene bootstrap of
the boosted forecast against constant turn and against the first checkpoint on its own.
"""

from __future__ import annotations

import argparse

import numpy as np
import torch

from skynet.baselines.bev import ConstantTurnBEVPredictor
from skynet.data.nuscenes import NuScenesTables
from skynet.eval.bev_metrics import (
    ThresholdedPredictor,
    occupancy_iou,
    paired_bootstrap,
    tune_threshold,
)
from skynet.eval.ood import LazySceneWindows, chamfer_distance
from skynet.eval.planning_metrics import HORIZON_STEPS
from skynet.models.bev import BEV_SPEC, BEVPredictor, BEVWorldModel
from skynet.models.bev.boost import BoostedPredictor


def load(path: str) -> BEVWorldModel:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = BEVWorldModel(**ckpt["model_kw"])
    model.load_state_dict(ckpt["state_dict"])
    return model


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True, nargs="+")
    ap.add_argument("--root", required=True, help="folder that contains <version>/sample.json")
    ap.add_argument("--version", default="v1.0-trainval")
    ap.add_argument("--no-tta", action="store_true")
    ap.add_argument("--samples", type=int, default=2000)
    args = ap.parse_args()

    models = [load(p) for p in args.checkpoint]
    tables = NuScenesTables(args.root, args.version)
    mini = args.version == "v1.0-mini"
    train = tables.split_scene_names("mini_train" if mini else "train")
    test = tables.split_scene_names("mini_val" if mini else "val")
    use_map = any(m.use_map for m in models)
    if use_map and tables.preload_maps(train + test) == 0:
        raise FileNotFoundError("a checkpoint needs the road map but no map PNG was found")

    def windows(names):
        m = models[0]
        return LazySceneWindows(
            tables, names, m.past_frames, m.future_frames, BEV_SPEC, with_map=use_map
        )

    dev, held_out = windows(train[-(2 if mini else 50) :]), windows(test)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    boosted = BoostedPredictor(models, BEV_SPEC, device, tta=not args.no_tta)
    boosted.fit(dev)
    print(f"{len(dev)} dev windows -> model share {boosted.weights}, cut-off {boosted.cutoffs}")
    plain = BEVPredictor(models[0], BEV_SPEC, device)
    plain_cutoff = tune_threshold(plain, dev)

    contenders = {
        "boosted": ThresholdedPredictor(boosted, 0.5, BEV_SPEC),
        "first checkpoint": ThresholdedPredictor(plain, plain_cutoff, BEV_SPEC),
        "constant turn": ThresholdedPredictor(ConstantTurnBEVPredictor(BEV_SPEC), 0.1, BEV_SPEC),
    }
    scenes = []
    iou = {k: [] for k in contenders}
    cd = {k: [[] for _ in HORIZON_STEPS] for k in contenders}
    for win in held_out:
        scenes.append(win.scene_name)
        for name, predictor in contenders.items():
            points, pred = predictor.predict_window(win)
            row = []
            for h, n in enumerate(HORIZON_STEPS.values()):
                value = occupancy_iou(pred[n - 1], win.gt_bev[n - 1], predictor.threshold)
                row.append(float("nan") if value is None else value)
                if len(win.gt_points[n - 1]):
                    cd[name][h].append(chamfer_distance(points[n - 1], win.gt_points[n - 1]))
            iou[name].append(row)

    print(f"\ntest: {len(test)} scenes, {len(held_out)} windows")
    print(f"{'method':20s}  IoU 1s  IoU 2s  IoU 3s  IoU avg  CD avg (m)")
    for name in contenders:
        per_h = np.nanmean(np.asarray(iou[name]), axis=0)
        dist = np.mean([np.mean(v) for v in cd[name]])
        cells = "  ".join(f"{v:.4f}" for v in per_h)
        print(f"{name:20s}  {cells}  {per_h.mean():.4f}   {dist:.3f}")
    for other in ("constant turn", "first checkpoint"):
        res = paired_bootstrap(
            scenes, np.asarray(iou["boosted"]), np.asarray(iou[other]), args.samples
        )
        print(f"\nboosted - {other}  (IoU gain, 95% interval over scenes)")
        for horizon, (gain, low, high) in res.items():
            verdict = "significant" if low > 0 or high < 0 else "within noise"
            print(f"  {horizon:>3}: {gain:+.4f}  [{low:+.4f}, {high:+.4f}]  {verdict}")


if __name__ == "__main__":
    main()
