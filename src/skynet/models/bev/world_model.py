"""A small U-Net that forecasts future BEV occupancy frames.

Input: ``P`` past frames ``(P, 3, H, W)`` and, optionally, a *prior* forecast ``(N, 3, H, W)``
(the constant-velocity rasterisation); output: ``N`` future frames ``(N, 3, H, W)``, all in the
ego frame at t0 (the frame ``extract_scene_windows`` uses), so the static background does not
move and the network only has to predict the motion of agents.

The network predicts a residual in logit space on top of its base map (the prior, or the last
observed frame when there is none) and its last layer starts at zero, so an untrained model
reproduces that base map exactly and training can only improve on it.

One occupancy definition runs through the model, the loss and the metric: a cell is occupied
if the ground truth is >= ``OCC_THRESHOLD`` (0.1, where the soft edge of a box ends) and a
prediction is occupied at probability 0.5. The base map is shifted so that its 0.5 level is
that 0.1 level (the untrained model's occupied cells are the constant-velocity cells at the
0.1 cut-off), and the loss and ``batch_iou`` use the same binarised ground truth. With a
0.3 cut-off on the prediction against 0.1 on the ground truth, the best "improvement" is to
grow every box a little, which looks better on dev and is worse on the test cut-off.
"""

from __future__ import annotations

import copy
import math
from typing import Callable, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from skynet.baselines.bev import PRIORS
from skynet.eval.bev_metrics import GT_THRESHOLD, THRESHOLD_GRID
from skynet.eval.ood import BEVSpec, SceneWindow, bev_to_point_cloud

EPS = 1e-3
OCC_THRESHOLD = GT_THRESHOLD  # ground-truth cells at or above this are occupied
_BASE_SHIFT = math.log(OCC_THRESHOLD / (1.0 - OCC_THRESHOLD))  # logit(OCC_THRESHOLD)


def _base_logits(prob: torch.Tensor) -> torch.Tensor:
    """Logits of a soft occupancy map, shifted so that ``OCC_THRESHOLD`` maps to p = 0.5."""
    return torch.logit(prob.clamp(EPS, 1.0 - EPS)) - _BASE_SHIFT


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
        prior_kind: str = "cv",
        use_map: bool = False,
    ):
        super().__init__()
        self.past_frames = past_frames
        self.future_frames = future_frames
        self.channels = channels
        self.use_prior = use_prior
        self.flow = flow
        self.use_map = use_map
        if prior_kind not in PRIORS:
            raise ValueError(f"prior_kind must be one of {sorted(PRIORS)}, got {prior_kind!r}")
        self.prior_kind = prior_kind  # which forecast the caller must pass as ``prior``
        if flow and not use_prior:
            raise ValueError("flow=True warps the prior forecast, so use_prior must be True")
        in_ch = (past_frames + (future_frames if use_prior else 0)) * channels + int(use_map)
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

    def forward(
        self,
        past: torch.Tensor,
        prior: torch.Tensor | None = None,
        road_map: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """``past`` (B, P, C, H, W), ``prior`` (B, N, C, H, W), optional ``road_map``."""
        if past.ndim != 5 or past.shape[1] != self.past_frames:
            raise ValueError(f"expected (B, {self.past_frames}, C, H, W), got {tuple(past.shape)}")
        if self.use_prior and prior is None:
            raise ValueError("this model needs a prior forecast")
        batch, _, ch, height, width = past.shape
        inputs = [past.reshape(batch, -1, height, width)]
        if self.use_prior:
            inputs.append(prior.reshape(batch, -1, height, width))
        if self.use_map:
            if road_map is None or road_map.shape != (batch, 1, height, width):
                got = None if road_map is None else tuple(road_map.shape)
                raise ValueError(f"expected road_map (B, 1, {height}, {width}), got {got}")
            inputs.append(road_map)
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
        return _base_logits(base) + delta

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
        return _base_logits(warped)


def bev_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    iou_weight: float = 1.0,
    bce_weight: float = 0.1,
    pos_weight: float = 1.0,
) -> torch.Tensor:
    """Soft-IoU of the union occupancy map (what the IoU metric measures) plus a little BCE.

    ``target`` (soft box maps) is binarised at ``OCC_THRESHOLD`` first, like the metric does.

    BCE alone, or with a per-class Dice, rewards blurred probabilities: they lower the loss
    but disappear at the 0.5 threshold and the IoU drops. The soft Jaccard of the union over
    classes is aligned with the metric; the BCE term only keeps the gradients well behaved.
    """
    target = (target >= OCC_THRESHOLD).to(logits.dtype)  # the soft box edge is not a target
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
    logits: torch.Tensor,
    target: torch.Tensor,
    threshold: float = 0.5,
    gt_threshold: float = OCC_THRESHOLD,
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
            prior = PRIORS[self.model.prior_kind](window, self.spec).unsqueeze(0).to(self.device)
        road_map = None
        if self.model.use_map:
            if window.road_map is None:
                raise ValueError("window.road_map is None; build windows with with_map=True")
            road_map = window.road_map.unsqueeze(0).to(self.device)
        pred = torch.sigmoid(self.model(past, prior, road_map))[0].cpu()
        points = [bev_to_point_cloud(frame, self.spec, threshold=0.5) for frame in pred]
        return points, pred


class WindowTensors(Dataset):
    """``(past, future, prior, road_map)`` tensors of each window, rendered when loaded.

    Wrap a ``LazySceneWindows`` (or any window sequence) and feed it to a ``DataLoader``: only
    the batches in flight are in memory, never the whole dataset. Optional tensors are
    returned empty when unused (``DataLoader`` cannot collate ``None``).
    """

    def __init__(
        self,
        windows: Sequence[SceneWindow],
        spec: BEVSpec = BEV_SPEC,
        with_prior: bool = True,
        prior_kind: str = "cv",
        with_map: bool = False,
    ):
        self.windows = windows
        self.spec = spec
        self.with_prior = with_prior
        self.prior_kind = prior_kind
        self.with_map = with_map

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        win = self.windows[i]
        prior = torch.empty(0)
        if self.with_prior:
            prior = PRIORS[self.prior_kind](win, self.spec)
        road_map = torch.empty(0)
        if self.with_map:
            if win.road_map is None:
                raise ValueError("window.road_map is None; build windows with with_map=True")
            road_map = win.road_map
        return win.past_bev, win.gt_bev, prior, road_map


def stack_windows(
    windows: Sequence[SceneWindow], spec: BEVSpec = BEV_SPEC, with_prior: bool = True
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """``(past (W, P, C, H, W), future (W, N, C, H, W), prior or None)`` for a few windows.

    Everything ends up in memory: for tests and visualisation, not for a training set.
    """
    items = [WindowTensors(windows, spec, with_prior)[i] for i in range(len(windows))]
    past = torch.stack([it[0] for it in items])
    future = torch.stack([it[1] for it in items])
    prior = torch.stack([it[2] for it in items]) if with_prior else None
    return past, future, prior


def _loader(dataset, batch_size, shuffle, num_workers, seed) -> DataLoader:
    gen = torch.Generator().manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        generator=gen,
        persistent_workers=num_workers > 0,
        pin_memory=torch.cuda.is_available(),
    )


def _unpack(
    batch,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    past, future, prior, road_map = batch
    return (
        past,
        future,
        (prior if prior.numel() > 0 else None),
        (road_map if road_map.numel() > 0 else None),
    )


@torch.no_grad()
def _validate(model, loader, device, loss_kw: dict) -> tuple[float, float]:
    """Mean loss and occupancy IoU over a loader of windows.

    The IoU is taken at the best cut-off of ``THRESHOLD_GRID``, as the final evaluation does
    (``tune_threshold``). At a fixed 0.5 an epoch whose probabilities are only better ranked
    looks worse than the untrained model and is thrown away.
    """
    model.eval()
    loss_sum, count = 0.0, 0
    iou_sums = [0.0] * len(THRESHOLD_GRID)
    for batch in loader:
        past, future, prior, road_map = _unpack(batch)
        pr = prior.to(device) if prior is not None else None
        rm = road_map.to(device) if road_map is not None else None
        logits = model(past.to(device), pr, rm)
        fut = future.to(device)
        loss_sum += float(bev_loss(logits, fut, **loss_kw)) * len(logits)
        for i, th in enumerate(THRESHOLD_GRID):
            iou_sums[i] += batch_iou(logits, fut, threshold=th) * len(logits)
        count += len(logits)
    return loss_sum / count, max(iou_sums) / count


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
    num_workers: int = 0,
    log_every: int = 0,
    on_improve: Callable[[BEVWorldModel], None] | None = None,
) -> dict[str, list[float]]:
    """Train with random lateral flips and rotations (up to ``rotate_deg``).

    The windows are streamed through a ``DataLoader`` (``num_workers`` processes render them),
    so ``LazySceneWindows`` of the full v1.0-trainval fit in memory. The weights of the best
    epoch on ``val_windows`` are restored; epoch 0 (the untrained model, i.e. its base map)
    is a candidate too.

    ``monitor`` is ``"iou"`` (default: the reported IoU, at its best cut-off) or ``"loss"``.
    Pass held-out *training* scenes as ``val_windows`` so that the test scenes never pick the epoch.
    ``on_improve(model)`` is called whenever an epoch becomes the best one, e.g. to save it
    before a time limit kills the run. To continue an earlier run, load its weights into
    ``model`` first: they are the epoch-0 candidate, so dev cannot get worse.
    ``log_every > 0`` prints a line every that many epochs (for long background runs).
    """
    torch.manual_seed(seed)
    model.to(device)
    if model.use_map and hasattr(train_windows, "tables"):
        train_windows.tables.preload_maps()
    train_loader = _loader(
        WindowTensors(train_windows, spec, model.use_prior, model.prior_kind, model.use_map),
        batch_size,
        True,
        num_workers,
        seed,
    )
    val_loader = _loader(
        WindowTensors(val_windows, spec, model.use_prior, model.prior_kind, model.use_map),
        batch_size,
        False,
        num_workers,
        seed,
    )
    loss_kw = {"iou_weight": iou_weight, "bce_weight": bce_weight, "pos_weight": pos_weight}
    optim = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=epochs)

    def score(val: float, val_iou: float) -> float:
        return -val_iou if monitor == "iou" else val

    history: dict[str, list[float]] = {"train": [], "val": [], "val_iou": []}
    # epoch 0 = the untrained model, i.e. its base map (the prior or persistence)
    best = score(*_validate(model, val_loader, device, loss_kw))
    best_state, stale = copy.deepcopy(model.state_dict()), 0
    for epoch in range(1, epochs + 1):
        model.train()
        running, seen = 0.0, 0
        for batch in train_loader:
            past, future, prior, road_map = _unpack(batch)
            if rotate_deg > 0 and past.shape[-1] == past.shape[-2]:
                extras = ([prior] if prior is not None else []) + (
                    [road_map.unsqueeze(1)] if road_map is not None else []
                )
                parts = _rotate([past, future] + extras, rotate_deg)
                past, future = parts[0], parts[1]
                idx = 2
                if prior is not None:
                    prior = parts[idx]
                    idx += 1
                if road_map is not None:
                    road_map = parts[idx].squeeze(1)
            if torch.rand(()) < 0.5:  # mirror the lateral (y) axis: still a valid scene
                past, future = past.flip(-1), future.flip(-1)
                prior = prior.flip(-1) if prior is not None else None
                road_map = road_map.flip(-1) if road_map is not None else None
            logits = model(
                past.to(device),
                prior.to(device) if prior is not None else None,
                road_map.to(device) if road_map is not None else None,
            )
            loss = bev_loss(logits, future.to(device), **loss_kw)
            optim.zero_grad()
            loss.backward()
            optim.step()
            running += loss.item() * len(past)
            seen += len(past)
        sched.step()
        history["train"].append(running / seen)
        val, val_iou = _validate(model, val_loader, device, loss_kw)
        history["val"].append(val)
        history["val_iou"].append(val_iou)
        if log_every and epoch % log_every == 0:
            print(
                f"epoch {epoch}: train {running / seen:.4f}  dev {val:.4f}  dev IoU {val_iou:.4f}",
                flush=True,
            )
        if score(val, val_iou) < best:
            best, best_state, stale = score(val, val_iou), copy.deepcopy(model.state_dict()), 0
            if on_improve is not None:
                on_improve(model)
        else:
            stale += 1
            if stale >= patience:
                break
    model.load_state_dict(best_state)
    return history
