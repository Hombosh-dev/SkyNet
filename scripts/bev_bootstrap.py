"""Is the trained BEV world model really better than its prior? Paired scene bootstrap.

    python scripts/bev_bootstrap.py --checkpoint bev_world_model.pt --root /kaggle/input/... \
        --version v1.0-trainval --cutoff 0.1

Scores the checkpoint and the constant-turn / constant-velocity baselines on the same test
windows, then prints the IoU gain of the model with a 95% interval over resampled scenes.
"""

from __future__ import annotations

import argparse

import torch

from skynet.baselines.bev import ConstantTurnBEVPredictor, ConstantVelocityBEVPredictor
from skynet.data.nuscenes import NuScenesTables
from skynet.eval.bev_metrics import paired_bootstrap, per_window_iou
from skynet.eval.ood import LazySceneWindows
from skynet.models.bev import BEV_SPEC, BEVPredictor, BEVWorldModel


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--root", required=True, help="folder that contains <version>/sample.json")
    ap.add_argument("--version", default="v1.0-trainval")
    ap.add_argument("--cutoff", type=float, default=0.1, help="model cut-off (tuned on dev)")
    ap.add_argument("--max-scenes", type=int, default=0, help="0 = all test scenes")
    ap.add_argument("--samples", type=int, default=2000)
    args = ap.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = BEVWorldModel(**ckpt["model_kw"])
    model.load_state_dict(ckpt["state_dict"])
    tables = NuScenesTables(args.root, args.version)
    split = "mini_val" if args.version == "v1.0-mini" else "val"
    names = tables.split_scene_names(split)
    if args.max_scenes:
        names = names[: args.max_scenes]
    windows = LazySceneWindows(
        tables, names, model.past_frames, model.future_frames, BEV_SPEC, with_map=model.use_map
    )
    print(f"{len(names)} scenes, {len(windows)} windows")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    contenders = {
        "model": (BEVPredictor(model, BEV_SPEC, device), args.cutoff),
        "constant turn": (ConstantTurnBEVPredictor(BEV_SPEC), 0.1),
        "constant velocity": (ConstantVelocityBEVPredictor(BEV_SPEC), 0.1),
    }
    scores = {k: per_window_iou(p, windows, th) for k, (p, th) in contenders.items()}
    scenes, model_iou = scores["model"]
    for other in ("constant turn", "constant velocity"):
        res = paired_bootstrap(scenes, model_iou, scores[other][1], args.samples)
        print(f"\nmodel - {other}  (IoU gain, 95% interval over scenes)")
        for horizon, (gain, low, high) in res.items():
            verdict = "significant" if low > 0 or high < 0 else "within noise"
            print(f"  {horizon:>3}: {gain:+.4f}  [{low:+.4f}, {high:+.4f}]  {verdict}")


if __name__ == "__main__":
    main()
