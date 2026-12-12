"""Occupancy metrics for forecast BEV frames: IoU per horizon."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch

from skynet.eval.ood import (
    BEVSpec,
    OODPredictor,
    SceneWindow,
    bev_to_point_cloud,
    chamfer_distance,
)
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


def per_window_iou(
    predictor: OODPredictor, windows: Sequence[SceneWindow], threshold: float
) -> tuple[list[str], np.ndarray]:
    """Scene name of every window and its IoU ``(W, 3)`` at 1 s, 2 s, 3 s (NaN if both empty)."""
    scenes, rows = [], []
    for win in windows:
        _, pred = predictor.predict_window(win)
        row = []
        for n in HORIZON_STEPS.values():
            value = occupancy_iou(pred[n - 1], win.gt_bev[n - 1], threshold)
            row.append(float("nan") if value is None else value)
        scenes.append(win.scene_name)
        rows.append(row)
    return scenes, np.asarray(rows, dtype=np.float64)


def paired_bootstrap(
    scenes: Sequence[str],
    iou_a: np.ndarray,
    iou_b: np.ndarray,
    samples: int = 2000,
    seed: int = 0,
) -> dict[str, tuple[float, float, float]]:
    """Mean IoU gain of ``a`` over ``b`` with a 95% interval, resampling whole scenes.

    Windows of one scene are strongly correlated, so the scene is the unit that is drawn
    again. Returns ``{"1s"|"2s"|"3s"|"avg": (gain, low, high)}``; the gain is the same
    average as ``evaluate_bev_iou`` (mean per horizon, then over horizons).
    """
    diff = iou_a - iou_b
    names = sorted(set(scenes))
    index = {name: i for i, name in enumerate(names)}
    ids = np.array([index[s] for s in scenes])
    valid = ~np.isnan(diff)
    total = np.zeros((len(names), diff.shape[1]))
    count = np.zeros_like(total)
    for h in range(diff.shape[1]):
        np.add.at(total[:, h], ids[valid[:, h]], diff[valid[:, h], h])
        np.add.at(count[:, h], ids[valid[:, h]], 1.0)

    def gain(weights: np.ndarray) -> np.ndarray:  # (3,) per-horizon mean gain + the average
        per_h = (weights @ total) / (weights @ count)
        return np.append(per_h, per_h.mean())

    rng = np.random.default_rng(seed)
    draws = np.stack(
        [
            gain(np.bincount(rng.integers(0, len(names), len(names)), minlength=len(names)))
            for _ in range(samples)
        ]
    )
    point = gain(np.ones(len(names)))
    low, high = np.percentile(draws, [2.5, 97.5], axis=0)
    labels = [*HORIZON_STEPS, "avg"]
    return {k: (float(point[i]), float(low[i]), float(high[i])) for i, k in enumerate(labels)}


def score_contenders(
    contenders: dict[str, ThresholdedPredictor], windows: Sequence[SceneWindow]
) -> tuple[list[str], dict[str, np.ndarray], dict[str, float]]:
    """Score several predictors in one pass, each at its own cut-off.

    Returns the scene name of every window, ``{name: IoU (W, 3)}`` at 1 / 2 / 3 s (for
    ``paired_bootstrap``) and ``{name: mean Chamfer Distance over the horizons}``.
    """
    scenes: list[str] = []
    iou: dict[str, list[list[float]]] = {k: [] for k in contenders}
    dist: dict[str, list[list[float]]] = {k: [[] for _ in HORIZON_STEPS] for k in contenders}
    for win in windows:
        scenes.append(win.scene_name)
        for name, predictor in contenders.items():
            points, pred = predictor.predict_window(win)
            row = []
            for h, n in enumerate(HORIZON_STEPS.values()):
                value = occupancy_iou(pred[n - 1], win.gt_bev[n - 1], predictor.threshold)
                row.append(float("nan") if value is None else value)
                if len(win.gt_points[n - 1]):
                    dist[name][h].append(chamfer_distance(points[n - 1], win.gt_points[n - 1]))
            iou[name].append(row)
    cd = {k: float(np.mean([np.mean(v) for v in per_h])) for k, per_h in dist.items()}
    return scenes, {k: np.asarray(v, dtype=np.float64) for k, v in iou.items()}, cd


def cell_counts(
    contenders: dict[str, ThresholdedPredictor], windows: Sequence[SceneWindow]
) -> dict[str, np.ndarray]:
    """Occupied cells of every method against the truth, pooled over ``windows``.

    Returns ``{name: (3, 3) int}``: rows are 1 s, 2 s, 3 s, columns are true positives, false
    positives (predicted but empty) and false negatives (occupied but missed). They tell a
    blurred or grown forecast (many false positives) from a misplaced one (both kinds).
    """
    counts = {k: np.zeros((len(HORIZON_STEPS), 3), dtype=np.int64) for k in contenders}
    for win in windows:
        for name, predictor in contenders.items():
            _, pred = predictor.predict_window(win)
            for h, n in enumerate(HORIZON_STEPS.values()):
                p = pred[n - 1].max(dim=0).values >= predictor.threshold
                g = win.gt_bev[n - 1].max(dim=0).values >= GT_THRESHOLD
                counts[name][h] += [
                    (p & g).sum().item(),
                    (p & ~g).sum().item(),
                    (~p & g).sum().item(),
                ]
    return counts


def format_cell_counts(counts: dict[str, np.ndarray]) -> str:
    """Precision, recall and predicted / true area (1 = right size) at 1 s, 2 s, 3 s."""
    lines = [f"{'':24s}  {'precision':>20s}  {'recall':>20s}  {'area ratio':>20s}"]
    for name, c in counts.items():
        tp, fp, fn = (c[:, i].astype(float) for i in range(3))
        columns = (tp / (tp + fp), tp / (tp + fn), (tp + fp) / (tp + fn))
        cells = ["  ".join(f"{v:.3f}" for v in col) for col in columns]
        lines.append(f"{name:24s}  {cells[0]:>20s}  {cells[1]:>20s}  {cells[2]:>20s}")
    return "\n".join(lines)


def format_scores(iou: dict[str, np.ndarray], cd: dict[str, float]) -> str:
    """The table of ``score_contenders``."""
    lines = [f"{'method':24s}  IoU 1s  IoU 2s  IoU 3s  IoU avg  CD avg (m)"]
    for name, values in iou.items():
        per_h = np.nanmean(values, axis=0)
        cells = "  ".join(f"{v:.4f}" for v in per_h)
        lines.append(f"{name:24s}  {cells}  {per_h.mean():.4f}   {cd[name]:.3f}")
    return "\n".join(lines)


def format_bootstrap(title: str, result: dict[str, tuple[float, float, float]]) -> str:
    """The printout of ``paired_bootstrap``."""
    lines = [f"\n{title}  (IoU gain, 95% interval over scenes)"]
    for horizon, (gain, low, high) in result.items():
        verdict = "significant" if low > 0 or high < 0 else "within noise"
        lines.append(f"  {horizon:>3}: {gain:+.4f}  [{low:+.4f}, {high:+.4f}]  {verdict}")
    return "\n".join(lines)
