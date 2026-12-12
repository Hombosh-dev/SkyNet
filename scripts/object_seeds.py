"""How much of the differences between the object-centric variants is just the seed?

    python scripts/object_seeds.py --root /kaggle/input/... --version v1.0-trainval \
        --bev bev_world_model.pt --object-checkpoint object_world_model.pt

Trains every variant of ``ablate_representations.py`` with several seeds (cheap: the BEV model
is trained once, see the ``SEED`` variable of the notebook for more) and prints, per variant, the
IoU of each seed, their mean and standard deviation, and the gain over the BEV checkpoint. The
spread between seeds is the noise floor: a difference between two variants, or between the
object model and BEV, that is smaller than it says nothing.

Checkpoints are named like those of ``ablate_representations.py`` for seed 42
(``ablation_<name>.pt``, the full model from ``--object-checkpoint``) so that run is reused, and
``seed_<name>_<seed>.pt`` for the others. Anything that exists is loaded, so an interrupted
run continues.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from ablate_representations import VARIANTS

from skynet.baselines.bev import ConstantTurnBEVPredictor
from skynet.data.nuscenes import NuScenesTables
from skynet.eval.bev_metrics import (
    ThresholdedPredictor,
    format_bootstrap,
    paired_bootstrap,
    score_contenders,
    tune_threshold,
)
from skynet.eval.ood import LazySceneWindows
from skynet.models.bev import BEV_SPEC, BEVPredictor, BEVWorldModel
from skynet.models.object_centric.world_model import (
    ObjectPredictor,
    ObjectWorldModel,
    cache_agent_windows,
    train_object_model,
)

FIRST_SEED = 42  # the seed of the earlier runs, whose checkpoints are reused


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="folder that contains <version>/sample.json")
    ap.add_argument("--version", default="v1.0-trainval")
    ap.add_argument("--bev", required=True, help="BEVWorldModel checkpoint")
    ap.add_argument("--object-checkpoint", help="the full object model of seed 42")
    ap.add_argument(
        "--extra-bev",
        nargs="*",
        default=[],
        help="more BEV checkpoints (other seeds of the same recipe) for the BEV noise floor",
    )
    ap.add_argument("--variants", nargs="*", default=list(VARIANTS), choices=list(VARIANTS))
    ap.add_argument("--seeds", nargs="*", type=int, default=[42, 43, 44])
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--samples", type=int, default=2000)
    ap.add_argument("--out-dir", default=".")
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
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache: dict[str, list] = {}

    def path_of(name: str, seed: int) -> Path:
        if seed == FIRST_SEED:
            if name == "full" and args.object_checkpoint:
                return Path(args.object_checkpoint)
            return out_dir / f"ablation_{name}.pt"
        return out_dir / f"seed_{name}_{seed}.pt"

    def object_model(name: str, seed: int) -> ObjectWorldModel:
        path = path_of(name, seed)
        if path.exists():
            saved = torch.load(path, map_location="cpu", weights_only=False)
            model = ObjectWorldModel(**saved["model_kw"])
            model.load_state_dict(saved["state_dict"])
            print(f"loaded {path}", flush=True)
            return model
        if not cache:
            print("preparing agent tensors ...", flush=True)
            cache["train"] = cache_agent_windows(
                windows(train_names[:-held]), bev.use_map, BEV_SPEC, args.workers
            )
            cache["dev"] = cache_agent_windows(dev, bev.use_map, BEV_SPEC, args.workers)
        kw = {"use_map": bev.use_map, **VARIANTS[name]}
        torch.manual_seed(seed)
        model = ObjectWorldModel(**kw)
        print(f"training {name} seed {seed} {kw}", flush=True)
        train_object_model(
            model,
            cache["train"],
            cache["dev"],
            epochs=args.epochs,
            seed=seed,
            device=device,
            log=lambda line: print(line, flush=True),
        )
        torch.save({"state_dict": model.state_dict(), "model_kw": kw}, path)
        print("saved", path, flush=True)
        return model

    predictors = {
        "constant turn": ConstantTurnBEVPredictor(BEV_SPEC),
        "BEV": BEVPredictor(bev, BEV_SPEC, device),
    }
    for path in args.extra_bev:
        saved = torch.load(path, map_location="cpu", weights_only=False)
        if saved["model_kw"].get("use_map", False) != bev.use_map:
            raise ValueError(f"{path} and --bev differ in the road map input")
        other = BEVWorldModel(**saved["model_kw"])
        other.load_state_dict(saved["state_dict"])
        predictors[f"BEV {Path(path).stem}"] = BEVPredictor(other, BEV_SPEC, device)
    for name in args.variants:
        for seed in args.seeds:
            model = object_model(name, seed)
            predictors[f"{name} s{seed}"] = ObjectPredictor(model, BEV_SPEC, device)

    contenders = {
        name: ThresholdedPredictor(p, tune_threshold(p, dev), BEV_SPEC)
        for name, p in predictors.items()
    }
    scenes, iou, _ = score_contenders(contenders, test)

    def avg(name: str) -> float:
        return float(np.nanmean(iou[name], axis=0).mean())

    bev_avg, prior_avg = avg("BEV"), avg("constant turn")
    print(f"\ntest: {len(test_names)} scenes, {len(test)} windows, road map: {bev.use_map}")
    print(f"IoU avg: constant turn {prior_avg:.4f}, BEV {bev_avg:.4f}")
    if args.extra_bev:
        runs = [bev_avg] + [avg(f"BEV {Path(p).stem}") for p in args.extra_bev]
        spread = f"std {np.std(runs, ddof=1):.4f}"
        print("BEV checkpoints " + ", ".join(f"{v:.4f}" for v in runs) + f" ({spread})")
    print()
    header = "".join(f"  s{s:<6d}" for s in args.seeds)
    print(f"{'variant':16s}{header}  {'mean':>7s}  {'std':>6s}  {'gain over BEV (min..max)':>26s}")
    for name in args.variants:
        values = np.array([avg(f"{name} s{s}") for s in args.seeds])
        std = values.std(ddof=1) if len(values) > 1 else float("nan")
        gains = values - bev_avg
        cells = "".join(f"  {v:.4f} " for v in values)
        span = f"{gains.mean():+.4f} ({gains.min():+.4f}..{gains.max():+.4f})"
        print(f"{name:16s}{cells}  {values.mean():.4f}  {std:.4f}  {span:>26s}")

    print("\nscene bootstrap of the seed average against BEV (scene noise only, seeds averaged)")
    for name in args.variants:
        mean_iou = np.mean([iou[f"{name} s{s}"] for s in args.seeds], axis=0)
        print(format_bootstrap(name, paired_bootstrap(scenes, mean_iou, iou["BEV"], args.samples)))


if __name__ == "__main__":
    main()
