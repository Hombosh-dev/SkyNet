"""Object-centric against BEV on the same test windows with the same metrics.

    python scripts/compare_representations.py --root /kaggle/input/... \
        --version v1.0-trainval --bev bev_world_model.pt

Trains the object-centric model (or loads ``--object-checkpoint``), tunes every method's
occupancy cut-off on the dev scenes (the last 50 training scenes, as for BEV) and scores
constant turn, the object-centric model and the BEV checkpoint on ``val``: occupancy IoU,
Chamfer Distance, paired scene bootstrap, and ADE / FDE of the trajectories. Both learned
models get the road map if the BEV checkpoint was trained with it.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from skynet.baselines.bev import ConstantTurnBEVPredictor, constant_turn_tracks
from skynet.data.nuscenes import NuScenesTables
from skynet.eval.bev_metrics import (
    ThresholdedPredictor,
    format_bootstrap,
    format_scores,
    paired_bootstrap,
    score_contenders,
    tune_threshold,
)
from skynet.eval.object_metrics import displacement_errors
from skynet.eval.ood import LazySceneWindows
from skynet.models.bev import BEV_SPEC, BEVPredictor, BEVWorldModel
from skynet.models.object_centric.world_model import (
    ObjectPredictor,
    ObjectWorldModel,
    cache_agent_windows,
    train_object_model,
)


def trajectory_errors(predictor: ObjectPredictor, windows) -> dict[str, dict]:
    """ADE / FDE of the model and of constant turn, over agents that start inside the grid."""
    tracks = {"constant turn": [], "object-centric": []}
    truth, valid = [], []
    for win in windows:
        if len(win.past_agents) == 0:
            continue
        inside = (win.past_agents[:, -1, :2].abs() <= 50.0).all(dim=1)
        tracks["constant turn"].append(constant_turn_tracks(win)[0][inside])
        tracks["object-centric"].append(predictor.predict_tracks(win)[0][inside])
        truth.append(win.future_agent_xy[inside])
        valid.append(win.future_agent_valid[inside])
    gt, mask = torch.cat(truth), torch.cat(valid)
    return {k: displacement_errors(torch.cat(v), gt, mask) for k, v in tracks.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="folder that contains <version>/sample.json")
    ap.add_argument("--version", default="v1.0-trainval")
    ap.add_argument("--bev", required=True, help="BEVWorldModel checkpoint")
    ap.add_argument("--object-checkpoint", help="skip training and load this one")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--samples", type=int, default=2000)
    ap.add_argument("--out", default="object_world_model.pt")
    args = ap.parse_args()

    ckpt = torch.load(args.bev, map_location="cpu", weights_only=False)
    bev = BEVWorldModel(**ckpt["model_kw"])
    bev.load_state_dict(ckpt["state_dict"])
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tables = NuScenesTables(args.root, args.version)
    mini = args.version == "v1.0-mini"
    train_names = tables.split_scene_names("mini_train" if mini else "train")
    test_names = tables.split_scene_names("mini_val" if mini else "val")
    held = 2 if mini else 50
    if bev.use_map and tables.preload_maps(train_names + test_names) == 0:
        raise FileNotFoundError("the BEV checkpoint needs the road map but no map PNG was found")

    def windows(names):
        return LazySceneWindows(tables, names, 3, 6, BEV_SPEC, with_map=bev.use_map)

    dev, test = windows(train_names[-held:]), windows(test_names)

    if args.object_checkpoint:
        saved = torch.load(args.object_checkpoint, map_location="cpu", weights_only=False)
        model = ObjectWorldModel(**saved["model_kw"])
        model.load_state_dict(saved["state_dict"])
        if model.use_map != bev.use_map:
            raise ValueError("one checkpoint uses the road map and the other does not")
    else:
        model_kw = {"use_map": bev.use_map}
        torch.manual_seed(42)
        model = ObjectWorldModel(**model_kw)
        print("preparing agent tensors ...", flush=True)
        train_items = cache_agent_windows(
            windows(train_names[:-held]), bev.use_map, BEV_SPEC, args.workers
        )
        dev_items = cache_agent_windows(dev, bev.use_map, BEV_SPEC, args.workers)
        train_object_model(
            model,
            train_items,
            dev_items,
            epochs=args.epochs,
            device=device,
            log=lambda line: print(line, flush=True),
        )
        torch.save({"state_dict": model.state_dict(), "model_kw": model_kw}, Path(args.out))
        print("saved", args.out)

    objects = ObjectPredictor(model, BEV_SPEC, device)
    predictors = {
        "constant turn": ConstantTurnBEVPredictor(BEV_SPEC),
        "object-centric": objects,
        "BEV": BEVPredictor(bev, BEV_SPEC, device),
    }
    contenders = {
        name: ThresholdedPredictor(p, tune_threshold(p, dev), BEV_SPEC)
        for name, p in predictors.items()
    }
    print("cut-offs from dev:", {k: v.threshold for k, v in contenders.items()})

    scenes, iou, cd = score_contenders(contenders, test)
    print(f"\ntest: {len(test_names)} scenes, {len(test)} windows, road map: {bev.use_map}")
    print(format_scores(iou, cd))
    for a, b in (
        ("object-centric", "constant turn"),
        ("BEV", "constant turn"),
        ("BEV", "object-centric"),
    ):
        print(
            format_bootstrap(f"{a} - {b}", paired_bootstrap(scenes, iou[a], iou[b], args.samples))
        )

    print(f"\n{'trajectories':24s}  ADE 1s  ADE 2s  ADE 3s  FDE 3s  (metres)")
    for name, err in trajectory_errors(objects, test).items():
        ade = "  ".join(f"{err['ade'][h]:.4f}" for h in ("1s", "2s", "3s"))
        print(f"{name:24s}  {ade}  {err['fde']['3s']:.4f}")


if __name__ == "__main__":
    main()
