"""Occupancy metrics for forecast BEV frames: IoU per horizon."""

from __future__ import annotations

from typing import Sequence

import torch

from skynet.eval.ood import BEVSpec, OODPredictor, SceneWindow, bev_to_point_cloud
from skynet.eval.planning_metrics import HORIZON_STEPS

GT_THRESHOLD = 0.1  # a cell is occupied in the ground truth if any box touches it
THRESHOLD_GRID = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6)  # cut-offs a prediction is tuned over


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


def evaluate_bev_iou_thresholds(
    predictor: OODPredictor, windows: Sequence[SceneWindow], thresholds: Sequence[float]
) -> dict[float, dict[str, float]]:
    """``evaluate_bev_iou`` for several cut-offs in one pass over the windows.

    Each window is built and predicted once, which matters for ``LazySceneWindows``.
    """
    if len(windows) == 0:
        raise ValueError("windows must not be empty")
    per: dict[float, list[list[float]]] = {}
    for win in windows:
        _, pred_bev = predictor.predict_window(win)
        for th in thresholds:
            steps = per.setdefault(th, [[] for _ in range(win.gt_bev.shape[0])])
            for step, (p, g) in enumerate(zip(pred_bev, win.gt_bev)):
                value = occupancy_iou(p, g, th)
                if value is not None:
                    steps[step].append(value)
    out: dict[float, dict[str, float]] = {}
    for th in thresholds:
        res = {}
        for name, n in HORIZON_STEPS.items():
            vals = per[th][n - 1]
            res[name] = sum(vals) / len(vals) if vals else float("nan")
        res["avg"] = sum(res[k] for k in HORIZON_STEPS) / len(HORIZON_STEPS)
        out[th] = res
    return out


def evaluate_bev_iou(
    predictor: OODPredictor, windows: Sequence[SceneWindow], threshold: float = 0.5
) -> dict[str, float]:
    """Mean occupancy IoU at 1 s, 2 s, 3 s and their average (windows with empty maps skipped)."""
    return evaluate_bev_iou_thresholds(predictor, windows, [threshold])[threshold]


def tune_threshold(
    predictor: OODPredictor,
    windows: Sequence[SceneWindow],
    grid: Sequence[float] = THRESHOLD_GRID,
) -> float:
    """Occupancy threshold with the best average IoU on ``windows`` (use held-out dev scenes).

    A forecaster that is uncertain about where an agent will be spreads probability over
    several cells, and a fixed 0.5 cut-off punishes that; a deterministic baseline is
    insensitive to the cut-off. Tuning it per method on dev scenes keeps the comparison fair.
    """
    scores = evaluate_bev_iou_thresholds(predictor, windows, grid)
    return max(grid, key=lambda th: scores[th]["avg"])


class ThresholdedPredictor:
    """``predictor`` with its point clouds cut at ``threshold``.

    Chamfer Distance then sees the same occupied cells as the IoU at that cut-off. Without
    this, each predictor cuts its clouds at a level of its own and CD is not comparable.
    """

    def __init__(self, predictor: OODPredictor, threshold: float, spec: BEVSpec):
        self.predictor = predictor
        self.threshold = threshold
        self.spec = spec

    def predict_window(self, window: SceneWindow) -> tuple[list[torch.Tensor], torch.Tensor]:
        _, pred = self.predictor.predict_window(window)
        return [bev_to_point_cloud(f, self.spec, threshold=self.threshold) for f in pred], pred
