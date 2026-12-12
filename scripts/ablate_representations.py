"""Why is the BEV model behind the object-centric one? Ablations on the same test windows.

    python scripts/ablate_representations.py --root /kaggle/input/... \
        --version v1.0-trainval --bev bev_world_model.pt \
        --object-checkpoint object_world_model.pt

Three questions, one table each:

1. *Rendering ceiling.* The object model moves the boxes of the agents seen at t0 and draws
   them with the ground-truth rasteriser. "oracle positions" does the same with the true
   positions: the best any such model can score (below 1: headings come from the prior and
   agents that appear after t0 are not drawn). The distance from the object model to this
   ceiling is what is left to gain by moving agents better; it is not the BEV model's gap.
2. *Where the BEV model loses.* Precision, recall and predicted / true area of the occupied
   cells: a grown or blurred forecast has many false positives, a misplaced one both kinds.
3. *Information.* The object model is retrained without neighbour messages ``no-neighbours``,
   without the road map ``no-map`` and without both ``neither``. If even ``neither`` (one
   agent's own history only) beats the BEV model, the gap is the representation, not the
   information the models see.

A trained variant is saved as ``<out-dir>/ablation_<name>.pt`` and loaded when it exists, so
an interrupted run continues where it stopped.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from skynet.baselines.bev import ConstantTurnBEVPredictor, OraclePositionPredictor
from skynet.data.nuscenes import NuScenesTables
from skynet.eval.bev_metrics import (
    ThresholdedPredictor,
    cell_counts,
    format_bootstrap,
    format_cell_counts,
    format_scores,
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

# name -> overrides of the object model's settings (``use_map`` False drops the road map)
VARIANTS = {
    "full": {},
    "no-neighbours": {"layers": 0},
    "no-map": {"use_map": False},
    "neither": {"layers": 0, "use_map": False},
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="folder that contains <version>/sample.json")
    ap.add_argument("--version", default="v1.0-trainval")
    ap.add_argument("--bev", required=True, help="BEVWorldModel checkpoint")
    ap.add_argument("--object-checkpoint", help="the full object model of compare_representations")
    ap.add_argument(
        "--variants",
        nargs="*",
        default=["no-neighbours", "no-map", "neither"],
        choices=[v for v in VARIANTS if v != "full"],
        help="object-model variants to train; none = only questions 1 and 2",
    )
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
    cache: dict[str, list] = {}  # agent tensors, built once and shared by all variants

    def object_model(name: str) -> ObjectWorldModel:
        kw = {"use_map": bev.use_map, **VARIANTS[name]}
        path = Path(args.object_checkpoint) if name == "full" and args.object_checkpoint else None
        path = path or out_dir / f"ablation_{name}.pt"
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
        torch.manual_seed(42)
        model = ObjectWorldModel(**kw)
        print(f"training {name} {kw}", flush=True)
        train_object_model(
            model,
            cache["train"],
            cache["dev"],
            epochs=args.epochs,
            device=device,
            log=lambda line: print(line, flush=True),
        )
        torch.save({"state_dict": model.state_dict(), "model_kw": kw}, path)
        print("saved", path, flush=True)
        return model

    predictors = {
        "constant turn": ConstantTurnBEVPredictor(BEV_SPEC),
        "oracle positions": OraclePositionPredictor(BEV_SPEC),
        "BEV": BEVPredictor(bev, BEV_SPEC, device),
    }
    for name in ["full", *args.variants]:
        predictors[f"object {name}"] = ObjectPredictor(object_model(name), BEV_SPEC, device)

    contenders = {
        name: ThresholdedPredictor(p, tune_threshold(p, dev), BEV_SPEC)
        for name, p in predictors.items()
    }
    print("cut-offs from dev:", {k: v.threshold for k, v in contenders.items()})

    scenes, iou, cd = score_contenders(contenders, test)
    print(f"\ntest: {len(test_names)} scenes, {len(test)} windows, road map: {bev.use_map}")
    print("\n1. IoU and Chamfer Distance (oracle positions = rendering ceiling)")
    print(format_scores(iou, cd))

    print("\n2. occupied cells against the truth, pooled over the test windows")
    shown = {k: v for k, v in contenders.items() if k in ("constant turn", "BEV", "object full")}
    print(format_cell_counts(cell_counts(shown, test)))

    if args.variants:
        print("\n3. information: object-centric variants against BEV and the prior")
        for name in ["full", *args.variants]:
            for other in ("BEV", "constant turn"):
                gain = paired_bootstrap(scenes, iou[f"object {name}"], iou[other], args.samples)
                print(format_bootstrap(f"object {name} - {other}", gain))


if __name__ == "__main__":
    main()
