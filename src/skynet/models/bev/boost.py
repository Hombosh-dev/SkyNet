"""Squeeze more out of trained ``BEVWorldModel`` checkpoints, without any training.

* test-time augmentation: average the forecast over the 8 flips / 90 degree rotations of the
  scene (the dynamics have no preferred direction, and the model was trained that way);
* ensemble: average the probabilities of several checkpoints;
* per-step blend with the physical prior: each of the future steps picks its own mix of
  model and constant-turn forecast, and its own occupancy cut-off, on **dev** scenes. Weight 0
  is the pure prior, so a step where the model only adds noise (1 s) falls back to physics.
"""

from __future__ import annotations

from typing import Sequence

import torch

from skynet.baselines.bev import PRIORS, constant_turn_bev
from skynet.eval.bev_metrics import GT_THRESHOLD
from skynet.eval.ood import BEVSpec, SceneWindow, bev_to_point_cloud
from skynet.models.bev.world_model import BEV_SPEC, BEVWorldModel, _base_logits

WEIGHTS = (0.0, 0.25, 0.5, 0.75, 1.0)  # share of the model in the blend
CUTOFFS = (0.02, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.6)
SYMMETRIES = tuple((turns, flip) for turns in range(4) for flip in (False, True))


def _transform(x: torch.Tensor, turns: int, flip: bool) -> torch.Tensor:
    return torch.rot90(x.flip(-1) if flip else x, turns, (-2, -1))


def _inverse(x: torch.Tensor, turns: int, flip: bool) -> torch.Tensor:
    x = torch.rot90(x, -turns, (-2, -1))
    return x.flip(-1) if flip else x


class BoostedPredictor:
    """An ``OODPredictor`` over one or more models. Call :meth:`fit` on dev windows first.

    ``predict_window`` returns **binary** maps (the per-step cut-offs are already applied), so
    evaluate them at any cut-off, e.g. 0.5.
    """

    def __init__(
        self,
        models: Sequence[BEVWorldModel],
        spec: BEVSpec = BEV_SPEC,
        device: str = "cpu",
        tta: bool = True,
    ):
        if not models:
            raise ValueError("need at least one model")
        if tta and spec.height != spec.width:
            raise ValueError("test-time rotations need a square grid")
        self.models = [m.to(device).eval() for m in models]
        self.spec = spec
        self.device = device
        self.symmetries = SYMMETRIES if tta else SYMMETRIES[:1]
        self.weights: list[float] | None = None
        self.cutoffs: list[float] | None = None

    @torch.no_grad()
    def probabilities(self, window: SceneWindow) -> tuple[torch.Tensor, torch.Tensor]:
        """``(model, prior)`` probability maps ``(N, 3, H, W)``; ``prior >= 0.5`` is occupied."""
        past = window.past_bev.unsqueeze(0).to(self.device)
        total = 0.0
        for model in self.models:
            prior = road = None
            if model.use_prior:
                prior = PRIORS[model.prior_kind](window, self.spec).unsqueeze(0).to(self.device)
            if model.use_map:
                if window.road_map is None:
                    raise ValueError("window.road_map is None; build windows with with_map=True")
                road = window.road_map.unsqueeze(0).to(self.device)
            for turns, flip in self.symmetries:
                logits = model(
                    _transform(past, turns, flip),
                    None if prior is None else _transform(prior, turns, flip),
                    None if road is None else _transform(road, turns, flip),
                )
                total = total + _inverse(torch.sigmoid(logits), turns, flip)[0]
        mean = total / (len(self.models) * len(self.symmetries))
        physics = constant_turn_bev(window, self.spec).to(self.device)
        return mean, torch.sigmoid(_base_logits(physics))

    def fit(self, windows: Sequence[SceneWindow]) -> None:
        """Choose the blend weight and the cut-off of every future step on ``windows``."""
        if len(windows) == 0:
            raise ValueError("windows must not be empty")
        total = count = 0.0
        for win in windows:
            model, prior = self.probabilities(win)
            gt = win.gt_bev.to(self.device).amax(dim=1) >= GT_THRESHOLD  # (N, H, W)
            ious = []
            for weight in WEIGHTS:
                occ = (weight * model + (1.0 - weight) * prior).amax(dim=1)
                pred = torch.stack([occ >= th for th in CUTOFFS])  # (C, N, H, W)
                inter = (pred & gt).sum(dim=(-2, -1)).float()
                union = (pred | gt).sum(dim=(-2, -1)).float()
                ious.append(torch.where(union > 0, inter / union, float("nan")))
            ious = torch.stack(ious).cpu()  # (weights, cut-offs, N)
            total = total + ious.nan_to_num(0.0)
            count = count + (~ious.isnan()).float()
        mean = total / count.clamp(min=1.0)
        self.weights, self.cutoffs = [], []
        for step in range(mean.shape[-1]):
            best = int(mean[..., step].argmax())  # ties go to the smaller model share
            self.weights.append(WEIGHTS[best // len(CUTOFFS)])
            self.cutoffs.append(CUTOFFS[best % len(CUTOFFS)])

    def predict_window(self, window: SceneWindow) -> tuple[list[torch.Tensor], torch.Tensor]:
        if self.weights is None:
            raise RuntimeError("call fit(dev_windows) before predicting")
        model, prior = self.probabilities(window)
        weight = torch.tensor(self.weights, device=self.device).view(-1, 1, 1, 1)
        cutoff = torch.tensor(self.cutoffs, device=self.device).view(-1, 1, 1, 1)
        pred = (weight * model + (1.0 - weight) * prior >= cutoff).float().cpu()
        return [bev_to_point_cloud(f, self.spec, threshold=0.5) for f in pred], pred
