"""A small U-Net that forecasts future BEV occupancy frames.

Input: ``P`` past frames ``(P, 3, H, W)`` and, optionally, a *prior* forecast ``(N, 3, H, W)``
(the constant-velocity rasterisation); output: ``N`` future frames ``(N, 3, H, W)``, all in the
ego frame at t0 (the frame ``extract_scene_windows`` uses), so the static background does not
move and the network only has to predict the motion of agents.

The network predicts a residual in logit space on top of its base map (the prior, or the last
observed frame when there is none) and its last layer starts at zero, so an untrained model
reproduces that base map exactly and training can only improve on it.
"""

from __future__ import annotations

import copy
import math
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from skynet.baselines.bev import constant_velocity_bev
from skynet.eval.ood import BEVSpec, SceneWindow, bev_to_point_cloud

EPS = 1e-3

# The BEV grid of the world model: 100 x 100 m at 0.5 m cells (same cell size as the
# BEVFusion encoder). With 1 m cells 59% of pedestrians never fill a cell centre and vanish at
# the 0.5 threshold; at 0.5 m 99% survive and the footprint area is reproduced within 5%.
BEV_SPEC = BEVSpec(resolution_m=0.5)


def _block(in_ch: int, out_ch: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
        nn.GroupNorm(4, out_ch),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
        nn.GroupNorm(4, out_ch),
        nn.ReLU(inplace=True),
    )


class BEVWorldModel(nn.Module):
    """U-Net with ``depth`` down-sampling stages (any grid size works).

    A deeper net sees further: agents move 10+ m per keyframe, so the receptive field has
    to cover the whole 3 s displacement.
    """

    def __init__(
        self,
        past_frames: int = 3,
        future_frames: int = 6,
        channels: int = 3,
        width: int = 32,
        depth: int = 4,
        use_prior: bool = True,
        flow: bool = False,
    ):
        super().__init__()
        self.past_frames = past_frames
        self.future_frames = future_frames
        self.channels = channels
        self.use_prior = use_prior
        self.flow = flow
        if flow and not use_prior:
            raise ValueError("flow=True warps the prior forecast, so use_prior must be True")
        in_ch = (past_frames + (future_frames if use_prior else 0)) * channels
        widths = [width * 2**i for i in range(depth + 1)]
        self.encoders = nn.ModuleList(
            [_block(in_ch if i == 0 else widths[i - 1], widths[i]) for i in range(depth + 1)]
        )
        self.decoders = nn.ModuleList(
            [_block(widths[i + 1] + widths[i], widths[i]) for i in reversed(range(depth))]
        )
        self.head = nn.Conv2d(widths[0], future_frames * (2 if flow else channels), 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, past: torch.Tensor, prior: torch.Tensor | None = None) -> torch.Tensor:
        """``past`` (B, P, C, H, W), ``prior`` (B, N, C, H, W), both in [0, 1] -> logits."""
        if past.ndim != 5 or past.shape[1] != self.past_frames:
            raise ValueError(f"expected (B, {self.past_frames}, C, H, W), got {tuple(past.shape)}")
        if self.use_prior and prior is None:
            raise ValueError("this model needs a prior forecast")
        batch, _, ch, height, width = past.shape
        inputs = [past.reshape(batch, -1, height, width)]
        if self.use_prior:
            inputs.append(prior.reshape(batch, -1, height, width))
        x = torch.cat(inputs, dim=1)

        skips = []
        for i, enc in enumerate(self.encoders):
            x = enc(x if i == 0 else F.max_pool2d(x, 2))
            skips.append(x)
        x = skips.pop()
        for dec in self.decoders:
            skip = skips.pop()
            up = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = dec(torch.cat([up, skip], dim=1))
        out = self.head(x)
        if self.flow:
            return self._warp(prior, out.reshape(batch, self.future_frames, 2, height, width))
        delta = out.reshape(batch, self.future_frames, ch, height, width)
        if self.use_prior:
            base = prior
        else:
            base = past[:, -1:].expand(-1, self.future_frames, -1, -1, -1)
        return torch.logit(base.clamp(EPS, 1.0 - EPS)) + delta

    @staticmethod
    def _warp(prior: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
        """Move the prior forecast by a per-pixel flow (in cells; zero flow = the prior).

        Warping keeps the shapes sharp, so the model corrects *where* agents go instead of
        blurring the map, which is what a threshold-free loss would otherwise reward.
        """
        batch, steps, ch, height, width = prior.shape
        ys = (torch.arange(height, device=prior.device, dtype=prior.dtype) + 0.5) * 2 / height - 1
        xs = (torch.arange(width, device=prior.device, dtype=prior.dtype) + 0.5) * 2 / width - 1
        base_y, base_x = torch.meshgrid(ys, xs, indexing="ij")
        grid = torch.stack((base_x, base_y), dim=-1)  # (H, W, 2) as (x=col, y=row)
        scale = torch.tensor([2.0 / width, 2.0 / height], device=prior.device, dtype=prior.dtype)
        grid = grid + flow.permute(0, 1, 3, 4, 2) * scale  # flow channels: (d col, d row)
        grid = grid.reshape(batch * steps, height, width, 2)
        warped = F.grid_sample(
            prior.reshape(batch * steps, ch, height, width),
            grid,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=False,
        ).reshape(batch, steps, ch, height, width)
        return torch.logit(warped.clamp(EPS, 1.0 - EPS))


def bev_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    iou_weight: float = 1.0,
    bce_weight: float = 0.1,
    pos_weight: float = 1.0,
) -> torch.Tensor:
    """Soft-IoU of the union occupancy map (what the IoU metric measures) plus a little BCE.

    BCE alone, or with a per-class Dice, rewards blurred probabilities: they lower the loss
    but disappear at the 0.5 threshold and the IoU drops. The soft Jaccard of the union over
    classes is aligned with the metric; the BCE term only keeps the gradients well behaved.
    """
    weight = torch.tensor(pos_weight, device=logits.device)
    bce = F.binary_cross_entropy_with_logits(logits, target, pos_weight=weight)
    prob = torch.sigmoid(logits).max(dim=2).values  # (B, N, H, W)
    gt = target.max(dim=2).values
    inter = (prob * gt).sum(dim=(-2, -1))
    union = prob.sum(dim=(-2, -1)) + gt.sum(dim=(-2, -1)) - inter
    jaccard = 1.0 - (inter + 1.0) / (union + 1.0)
    return bce_weight * bce + iou_weight * jaccard.mean()


@torch.no_grad()
def batch_iou(
    logits: torch.Tensor, target: torch.Tensor, threshold: float = 0.3, gt_threshold: float = 0.1
) -> float:
    """Mean occupancy IoU over the batch and the steps at 1 s, 2 s and 3 s (steps 2, 4, 6)."""
    pred = torch.sigmoid(logits).max(dim=2).values >= threshold
    gt = target.max(dim=2).values >= gt_threshold
    values = []
    for step in (1, 3, 5):
        inter = (pred[:, step] & gt[:, step]).sum(dim=(-2, -1)).float()
        union = (pred[:, step] | gt[:, step]).sum(dim=(-2, -1)).float()
        keep = union > 0
        if keep.any():
            values.append((inter[keep] / union[keep]).mean().item())
    return sum(values) / len(values) if values else 0.0


class BEVPredictor:
    """Wraps a trained ``BEVWorldModel`` as an ``OODPredictor``."""

    def __init__(self, model: BEVWorldModel, spec: BEVSpec = BEV_SPEC, device: str = "cpu"):
        self.model = model.to(device).eval()
        self.spec = spec
        self.device = device

    @torch.no_grad()
    def predict_window(self, window: SceneWindow) -> tuple[list[torch.Tensor], torch.Tensor]:
        past = window.past_bev.unsqueeze(0).to(self.device)
        prior = None
        if self.model.use_prior:
            prior = constant_velocity_bev(window, self.spec).unsqueeze(0).to(self.device)
        pred = torch.sigmoid(self.model(past, prior))[0].cpu()
        points = [bev_to_point_cloud(frame, self.spec) for frame in pred]
        return points, pred


def stack_windows(
    windows: Sequence[SceneWindow], spec: BEVSpec = BEV_SPEC, with_prior: bool = True
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """``(past (W, P, C, H, W), future (W, N, C, H, W), prior or None)`` for a window list."""
    past = torch.stack([w.past_bev for w in windows])
    future = torch.stack([w.gt_bev for w in windows])
    prior = None
    if with_prior:
        prior = torch.stack([constant_velocity_bev(w, spec) for w in windows])
    return past, future, prior


@torch.no_grad()
def _validate(model, data, device, bs: int, loss_kw: dict) -> tuple[float, float]:
    """Mean loss and mean occupancy IoU on a stacked dataset."""
    model.eval()
    past, future, prior = data
    loss_sum, iou_sum = 0.0, 0.0
    for i in range(0, len(past), bs):
        pr = prior[i : i + bs].to(device) if prior is not None else None
        logits = model(past[i : i + bs].to(device), pr)
        fut = future[i : i + bs].to(device)
        loss_sum += float(bev_loss(logits, fut, **loss_kw)) * len(logits)
        iou_sum += batch_iou(logits, fut) * len(logits)
    return loss_sum / len(past), iou_sum / len(past)


def _rotate(tensors: Sequence[torch.Tensor], max_deg: float) -> list[torch.Tensor]:
    """Rotate maps ``(B, K, C, H, W)`` about the grid centre by one random angle per sample.

    The same angle is applied to the past, future and prior of a sample: the dynamics are
    rotation-equivariant, so this is a cheap way to multiply the (very small) training set.
    """
    batch, _, _, height, width = tensors[0].shape
    angle = (torch.rand(batch) * 2 - 1) * math.radians(max_deg)
    cos, sin = angle.cos(), angle.sin()
    theta = torch.zeros(batch, 2, 3)
    theta[:, 0, 0], theta[:, 0, 1] = cos, -sin
    theta[:, 1, 0], theta[:, 1, 1] = sin, cos
    out = []
    for t in tensors:
        flat = t.reshape(batch, -1, height, width)
        grid = F.affine_grid(theta, tuple(flat.shape), align_corners=False)
        rotated = F.grid_sample(flat, grid, align_corners=False, padding_mode="zeros")
        out.append(rotated.reshape(t.shape))
    return out


def _score(model, data, device, bs, loss_kw, monitor) -> tuple[float, None]:
    loss, iou = _validate(model, data, device, bs, loss_kw)
    return (-iou if monitor == "iou" else loss), None


def train_world_model(
    model: BEVWorldModel,
    train_windows: Sequence[SceneWindow],
    val_windows: Sequence[SceneWindow],
    spec: BEVSpec = BEV_SPEC,
    epochs: int = 40,
    lr: float = 3e-4,
    batch_size: int = 8,
    patience: int = 8,
    device: str = "cpu",
    seed: int = 42,
    iou_weight: float = 1.0,
    bce_weight: float = 0.1,
    pos_weight: float = 1.0,
    monitor: str = "iou",
    rotate_deg: float = 180.0,
    weight_decay: float = 1e-2,
) -> dict[str, list[float]]:
    """Train with random lateral flips and rotations (up to ``rotate_deg``).

    The weights of the best epoch on ``val_windows`` are restored; epoch 0 (the untrained
    model, i.e. its base map) is a candidate too.

    ``monitor`` is ``"iou"`` (default: the metric we report) or ``"loss"``. Pass held-out
    *training* scenes as ``val_windows`` so that the test scenes never pick the epoch.
    """
    torch.manual_seed(seed)
    model.to(device)
    train_past, train_future, train_prior = stack_windows(train_windows, spec, model.use_prior)
    val_data = stack_windows(val_windows, spec, model.use_prior)
    loss_kw = {"iou_weight": iou_weight, "bce_weight": bce_weight, "pos_weight": pos_weight}
    optim = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=epochs)

    history: dict[str, list[float]] = {"train": [], "val": [], "val_iou": []}
    # epoch 0 = the untrained model, i.e. its base map (the prior or persistence)
    best, _ = _score(model, val_data, device, batch_size, loss_kw, monitor)
    best_state, stale = copy.deepcopy(model.state_dict()), 0
    for _ in range(epochs):
        model.train()
        order = torch.randperm(len(train_past))
        running = 0.0
        for i in range(0, len(order), batch_size):
            idx = order[i : i + batch_size]
            past, future = train_past[idx], train_future[idx]
            prior = train_prior[idx] if train_prior is not None else None
            if rotate_deg > 0 and past.shape[-1] == past.shape[-2]:
                parts = _rotate([past, future] + ([prior] if prior is not None else []), rotate_deg)
                past, future = parts[0], parts[1]
                prior = parts[2] if prior is not None else None
            if torch.rand(()) < 0.5:  # mirror the lateral (y) axis: still a valid scene
                past, future = past.flip(-1), future.flip(-1)
                prior = prior.flip(-1) if prior is not None else None
            logits = model(past.to(device), prior.to(device) if prior is not None else None)
            loss = bev_loss(logits, future.to(device), **loss_kw)
            optim.zero_grad()
            loss.backward()
            optim.step()
            running += loss.item() * len(idx)
        sched.step()
        history["train"].append(running / len(order))
        val, val_iou = _validate(model, val_data, device, batch_size, loss_kw)
        history["val"].append(val)
        history["val_iou"].append(val_iou)
        score = -val_iou if monitor == "iou" else val
        if score < best:
            best, best_state, stale = score, copy.deepcopy(model.state_dict()), 0
        else:
            stale += 1
            if stale >= patience:
                break
    model.load_state_dict(best_state)
    return history
