"""BEV baselines: the minimum a learned BEV world model has to beat.

* ``PersistencePredictor``: the scene stays as in the last observed frame.
* ``ConstantVelocityBEVPredictor``: every agent seen at t0 keeps its last velocity and is
  rasterized again at each future timestamp.

Both implement ``OODPredictor`` (``predict_window``).
"""

from __future__ import annotations

import torch

from skynet.eval.ood import BEVSpec, SceneWindow, bev_to_point_cloud, boxes_to_bev


class PersistencePredictor:
    def __init__(self, spec: BEVSpec = BEVSpec()):
        self.spec = spec

    def predict_window(self, window: SceneWindow) -> tuple[list[torch.Tensor], torch.Tensor]:
        steps = window.gt_bev.shape[0]
        last = window.past_bev[-1]
        pred = last.unsqueeze(0).repeat(steps, 1, 1, 1)
        cloud = bev_to_point_cloud(last, self.spec)
        return [cloud.clone() for _ in range(steps)], pred


def constant_velocity_bev(window: SceneWindow, spec: BEVSpec = BEVSpec()) -> torch.Tensor:
    """Constant-velocity forecast ``(N, 3, H, W)``: agents seen at t0 keep their velocity."""
    agents = window.past_agents[:, -1]  # (A, 9): x, y, l, w, sin, cos, vx, vy, class
    frames = []
    for dt in window.future_dt.tolist():
        if len(agents) == 0:
            boxes = torch.empty((0, 6))
        else:
            x = agents[:, 0] + agents[:, 6] * dt
            y = agents[:, 1] + agents[:, 7] * dt
            yaw = torch.atan2(agents[:, 4], agents[:, 5])
            boxes = torch.stack([x, y, agents[:, 2], agents[:, 3], yaw, agents[:, 8]], dim=1)
        frames.append(boxes_to_bev(boxes, spec))
    return torch.stack(frames)


class ConstantVelocityBEVPredictor:
    def __init__(self, spec: BEVSpec = BEVSpec()):
        self.spec = spec

    def predict_window(self, window: SceneWindow) -> tuple[list[torch.Tensor], torch.Tensor]:
        pred = constant_velocity_bev(window, self.spec)
        return [bev_to_point_cloud(frame, self.spec) for frame in pred], pred
