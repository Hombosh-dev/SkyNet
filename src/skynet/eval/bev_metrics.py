"""Occupancy metrics for forecast BEV frames: IoU per horizon."""

from __future__ import annotations

from typing import Sequence

import torch

from skynet.eval.ood import OODPredictor, SceneWindow
from skynet.eval.planning_metrics import HORIZON_STEPS

GT_THRESHOLD = 0.1  # a cell is occupied in the ground truth if any box touches it


def occupancy_iou(
    pred: torch.Tensor,
    gt: torch.Tensor,
    threshold: float = 0.5,
    gt_threshold: float = GT_THRESHOLD,
) -> float | None:
    """IoU of the occupied cells (any class) of two ``(3, H, W)`` maps; None if both empty.

    The ground truth is binarised at ``gt_threshold``, not at ``threshold``: with 1 m cells a
    pedestrian never fills a cell centre, so its soft occupancy stays below 0.5 and would
    silently vanish from the ground truth of any metric that cuts at 0.5.
    """
    p = pred.max(dim=0).values >= threshold
    g = gt.max(dim=0).values >= gt_threshold
    union = (p | g).sum().item()
    if union == 0:
        return None
    return (p & g).sum().item() / union


def evaluate_bev_iou(
    predictor: OODPredictor, windows: Sequence[SceneWindow], threshold: float = 0.5
) -> dict[str, float]:
    """Mean occupancy IoU at 1 s, 2 s, 3 s and their average (windows with empty maps skipped)."""
    if not windows:
        raise ValueError("windows must not be empty")
    per_step: list[list[float]] = [[] for _ in range(windows[0].gt_bev.shape[0])]
    for win in windows:
        _, pred_bev = predictor.predict_window(win)
        for step, (p, g) in enumerate(zip(pred_bev, win.gt_bev)):
            value = occupancy_iou(p, g, threshold)
            if value is not None:
                per_step[step].append(value)
    out = {}
    for name, n in HORIZON_STEPS.items():
        vals = per_step[n - 1]
        out[name] = sum(vals) / len(vals) if vals else float("nan")
    out["avg"] = sum(out[k] for k in HORIZON_STEPS) / len(HORIZON_STEPS)
    return out


def tune_threshold(
    predictor: OODPredictor,
    windows: Sequence[SceneWindow],
    grid: Sequence[float] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6),
) -> float:
    """Occupancy threshold with the best average IoU on ``windows`` (use held-out dev scenes).

    A forecaster that is uncertain about where an agent will be spreads probability over
    several cells, and a fixed 0.5 cut-off punishes that; a deterministic baseline is
    insensitive to the cut-off. Tuning it per method on dev scenes keeps the comparison fair.
    """
    return max(grid, key=lambda th: evaluate_bev_iou(predictor, windows, th)["avg"])
