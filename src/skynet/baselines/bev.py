"""BEV baselines: the minimum a learned BEV world model has to beat.

* ``PersistencePredictor``: the scene stays as in the last observed frame.
* ``ConstantVelocityBEVPredictor``: every agent seen at t0 keeps its last velocity and is
  rasterized again at each future timestamp.

* ``ConstantTurnBEVPredictor``: like constant velocity, but a moving vehicle keeps turning at
  its last yaw rate, and agents slower than ``STILL_SPEED`` are held still.

All implement ``OODPredictor`` (``predict_window``).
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


STILL_SPEED = 0.8  # m/s; slower is mostly annotation jitter of a parked or standing agent
TURN_MIN_SPEED = 1.0  # m/s; the heading of slower vehicles is too noisy to extrapolate
MAX_YAW_RATE = 0.8  # rad/s; larger jumps are annotation flips, not driving


def constant_turn_bev(window: SceneWindow, spec: BEVSpec = BEVSpec()) -> torch.Tensor:
    """Constant turn rate and speed forecast ``(N, 3, H, W)``.

    The yaw rate comes from the last two observed headings of a vehicle; other agents, and
    vehicles without a previous observation, move straight. Parameters were chosen on
    ``mini_train``.
    """
    agents = window.past_agents[:, -1]  # (A, 9): x, y, l, w, sin, cos, vx, vy, class
    if len(agents) == 0:
        return torch.zeros((len(window.future_dt), *spec.shape))
    yaw = torch.atan2(agents[:, 4], agents[:, 5])
    velocity = agents[:, 6:8].clone()
    speed = velocity.norm(dim=1)
    rate = torch.zeros_like(yaw)
    if window.past_agents.shape[1] > 1:
        before = window.past_agents[:, -2]
        turned = yaw - torch.atan2(before[:, 4], before[:, 5])
        turned = torch.atan2(turned.sin(), turned.cos())
        rate = turned / float(window.future_dt[0])  # keyframes are evenly spaced
        steer = window.past_valid[:, -2] & (speed > TURN_MIN_SPEED) & (agents[:, 8] == 0)
        rate = torch.where(steer & (rate.abs() < MAX_YAW_RATE), rate, torch.zeros_like(rate))
    velocity[speed < STILL_SPEED] = 0.0

    xy, heading, elapsed, frames = agents[:, :2].clone(), yaw, 0.0, []
    for dt in window.future_dt.tolist():
        step, elapsed = dt - elapsed, dt
        half = rate * step / 2
        middle = _rotate_vectors(velocity, half)  # velocity half way through the step
        xy = xy + middle * step
        velocity = _rotate_vectors(velocity, 2 * half)
        heading = heading + 2 * half
        boxes = torch.stack(
            [xy[:, 0], xy[:, 1], agents[:, 2], agents[:, 3], heading, agents[:, 8]], dim=1
        )
        frames.append(boxes_to_bev(boxes, spec))
    return torch.stack(frames)


def _rotate_vectors(v: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    cos, sin = angle.cos(), angle.sin()
    return torch.stack((cos * v[:, 0] - sin * v[:, 1], sin * v[:, 0] + cos * v[:, 1]), dim=1)


PRIORS = {"cv": constant_velocity_bev, "ctrv": constant_turn_bev}


class ConstantTurnBEVPredictor:
    def __init__(self, spec: BEVSpec = BEVSpec()):
        self.spec = spec

    def predict_window(self, window: SceneWindow) -> tuple[list[torch.Tensor], torch.Tensor]:
        pred = constant_turn_bev(window, self.spec)
        return [bev_to_point_cloud(frame, self.spec) for frame in pred], pred


class ConstantVelocityBEVPredictor:
    def __init__(self, spec: BEVSpec = BEVSpec()):
        self.spec = spec

    def predict_window(self, window: SceneWindow) -> tuple[list[torch.Tensor], torch.Tensor]:
        pred = constant_velocity_bev(window, self.spec)
        return [bev_to_point_cloud(frame, self.spec) for frame in pred], pred
