"""A small object-centric world model, the counterpart of ``BEVWorldModel``.

Input: the agents seen at t0 as a set of vectors (past motion, size, class, neighbours and,
optionally, the drivable area around each of them). Output: their positions at the 6 future
keyframes, as a correction of the constant-turn forecast. The last layer starts at zero, so
an untrained model *is* constant turn, exactly like the BEV model, and a difference between
the two comes from the representation.

Everything is expressed in the frame of the agent (position and heading at t0), and
neighbours relative to it, so the model does not depend on where the ego is or how the scene
is turned.

Its forecast is rasterised with the same ``boxes_to_bev`` as the ground truth, so occupancy
IoU and Chamfer Distance are measured on identical terms; ADE / FDE come for free.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Callable, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from skynet.baselines.bev import constant_turn_tracks, rasterise_tracks
from skynet.eval.ood import BEVSpec, SceneWindow, bev_to_point_cloud
from skynet.models.object_centric.scene_repr import CLASSES

NEIGHBOURS = 16
MAP_AHEAD = (-4.0, 0.0, 4.0, 8.0, 12.0, 18.0, 24.0, 32.0)  # metres along the heading
MAP_ASIDE = (-12.0, -7.0, -3.0, 0.0, 3.0, 7.0, 12.0)  # metres to the left
MAP_POINTS = len(MAP_AHEAD) * len(MAP_ASIDE)
EDGE_FEATURES = 9
SPEC = BEVSpec(resolution_m=0.5)


def agent_feature_size(past_frames: int = 3, future_frames: int = 6) -> int:
    # per past frame: x, y, vx, vy, sin, cos, valid; then size, speed, class, prior track
    return past_frames * 7 + 3 + len(CLASSES) + future_frames * 2


@dataclass
class AgentWindow:
    """One window as tensors of its ``A`` agents (also used for a concatenated batch)."""

    feats: torch.Tensor  # (A, F)
    road: torch.Tensor  # (A, MAP_POINTS), zeros without a map
    neighbour: torch.Tensor  # (A, NEIGHBOURS) long, index of the neighbour
    edge: torch.Tensor  # (A, NEIGHBOURS, EDGE_FEATURES)
    edge_valid: torch.Tensor  # (A, NEIGHBOURS) bool
    heading: torch.Tensor  # (A,) at t0, ego frame
    prior: torch.Tensor  # (A, N, 2) constant-turn positions, ego frame
    target: torch.Tensor  # (A, N, 2) truth minus prior, agent frame
    valid: torch.Tensor  # (A, N) bool: step annotated and the agent starts near the grid


def to_agent_frame(vectors: torch.Tensor, heading: torch.Tensor) -> torch.Tensor:
    """Rotate ego-frame ``(A, ..., 2)`` vectors so that ``x`` points along each heading."""
    shape = (-1,) + (1,) * (vectors.ndim - 2)
    cos, sin = heading.cos().view(shape), heading.sin().view(shape)
    x, y = vectors[..., 0], vectors[..., 1]
    return torch.stack((cos * x + sin * y, -sin * x + cos * y), dim=-1)


def to_ego_frame(vectors: torch.Tensor, heading: torch.Tensor) -> torch.Tensor:
    return to_agent_frame(vectors, -heading)


def sample_road(
    road_map: torch.Tensor, xy: torch.Tensor, heading: torch.Tensor, spec: BEVSpec
) -> torch.Tensor:
    """Drivable area ``(A, MAP_POINTS)`` at fixed points around each agent (0 off the grid)."""
    ahead, aside = torch.meshgrid(torch.tensor(MAP_AHEAD), torch.tensor(MAP_ASIDE), indexing="ij")
    offsets = torch.stack((ahead.flatten(), aside.flatten()), dim=-1)  # (M, 2)
    points = xy[:, None] + to_ego_frame(offsets.expand(len(xy), -1, -1), heading)
    # grid_sample wants (column, row) in [-1, 1]; columns run along y, rows along x
    col = (points[..., 1] - spec.y_range[0]) / (spec.y_range[1] - spec.y_range[0]) * 2 - 1
    row = (points[..., 0] - spec.x_range[0]) / (spec.x_range[1] - spec.x_range[0]) * 2 - 1
    grid = torch.stack((col, row), dim=-1)[None]
    return F.grid_sample(road_map[None], grid, align_corners=False, padding_mode="zeros")[0, 0]


def agent_window(window: SceneWindow, use_map: bool = False, spec: BEVSpec = SPEC) -> AgentWindow:
    """The tensors of the agents seen at t0."""
    past, valid = window.past_agents, window.past_valid
    count, steps = len(past), len(window.future_dt)
    now = past[:, -1] if count else past.new_zeros((0, 9))
    xy, velocity = now[:, :2], now[:, 6:8]
    heading = torch.atan2(now[:, 4], now[:, 5])
    prior, _ = constant_turn_tracks(window)
    turn = torch.atan2(past[..., 4], past[..., 5]) - heading[:, None]
    mask = valid[..., None].float()
    history = torch.cat(
        [
            to_agent_frame(past[..., :2] - xy[:, None], heading) / 10 * mask,
            to_agent_frame(past[..., 6:8], heading) / 10 * mask,
            turn.sin()[..., None] * mask,
            turn.cos()[..., None] * mask,
            mask,
        ],
        dim=-1,
    )
    feats = torch.cat(
        [
            history.flatten(1),
            now[:, 2:4] / 5,
            velocity.norm(dim=1, keepdim=True) / 10,
            F.one_hot(now[:, 8].long(), len(CLASSES)).float(),
            (to_agent_frame(prior - xy[:, None], heading) / 10).flatten(1),
        ],
        dim=-1,
    )
    road = torch.zeros((count, MAP_POINTS))
    if use_map:
        if window.road_map is None:
            raise ValueError("window.road_map is None; build windows with with_map=True")
        if count:
            road = sample_road(window.road_map, xy, heading, spec)

    neighbour = torch.zeros((count, NEIGHBOURS), dtype=torch.long)
    edge = torch.zeros((count, NEIGHBOURS, EDGE_FEATURES))
    edge_valid = torch.zeros((count, NEIGHBOURS), dtype=torch.bool)
    k = min(NEIGHBOURS, count - 1)
    if k > 0:
        dist = torch.cdist(xy, xy)
        dist.fill_diagonal_(float("inf"))
        near = dist.topk(k, largest=False)
        index = near.indices
        rel = to_agent_frame(xy[index] - xy[:, None], heading)
        rel_v = to_agent_frame(velocity[index] - velocity[:, None], heading)
        rel_h = heading[index] - heading[:, None]
        neighbour[:, :k] = index
        edge[:, :k] = torch.cat(
            [
                rel / 10,
                rel_v / 10,
                rel_h.sin()[..., None],
                rel_h.cos()[..., None],
                near.values[..., None] / 10,
                now[index, 2:4] / 5,
            ],
            dim=-1,
        )
        edge_valid[:, :k] = near.values < 50.0

    truth = window.future_agent_xy
    target = to_agent_frame(truth - prior, heading) if count else torch.zeros((0, steps, 2))
    limit = max(abs(v) for v in (*spec.x_range, *spec.y_range)) + 10.0
    inside = (xy.abs() <= limit).all(dim=1)
    usable = window.future_agent_valid & inside[:, None]
    target = torch.where(usable[..., None], target, torch.zeros_like(target))
    return AgentWindow(
        feats, road, neighbour, edge, edge_valid, heading, prior, target, usable.clone()
    )


def collate(items: Sequence[AgentWindow]) -> AgentWindow:
    """Concatenate windows along the agent axis, shifting the neighbour indices."""
    offset, shifted = 0, []
    for item in items:
        shifted.append(item.neighbour + offset)
        offset += len(item.feats)
    names = ("feats", "road", "edge", "edge_valid", "heading", "prior", "target", "valid")
    joined = {n: torch.cat([getattr(i, n) for i in items]) for n in names}
    return AgentWindow(neighbour=torch.cat(shifted), **joined)


def mirror(batch: AgentWindow) -> AgentWindow:
    """Left-right mirror in every agent frame (``heading`` / ``prior`` are not model inputs)."""
    steps = batch.target.shape[1]
    sign = torch.ones(batch.feats.shape[1])
    past = (batch.feats.shape[1] - 3 - len(CLASSES) - 2 * steps) // 7
    for p in range(past):
        sign[[7 * p + 1, 7 * p + 3, 7 * p + 4]] = -1  # y, vy, sin
    sign[-2 * steps + 1 :: 2] = -1  # y of the prior track
    edge_sign = torch.ones(EDGE_FEATURES)
    edge_sign[[1, 3, 4]] = -1
    road = batch.road.reshape(-1, len(MAP_AHEAD), len(MAP_ASIDE)).flip(-1).reshape(batch.road.shape)
    return AgentWindow(
        batch.feats * sign,
        road,
        batch.neighbour,
        batch.edge * edge_sign,
        batch.edge_valid,
        batch.heading,
        batch.prior,
        batch.target * torch.tensor([1.0, -1.0]),
        batch.valid,
    )


def _mlp(*sizes: int) -> nn.Sequential:
    layers: list[nn.Module] = []
    for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
        layers.append(nn.Linear(a, b))
        if i < len(sizes) - 2:
            layers += [nn.LayerNorm(b), nn.ReLU(inplace=True)]
    return nn.Sequential(*layers)


class ObjectWorldModel(nn.Module):
    """Agent encoder, ``layers`` rounds of messages from the nearest neighbours, zero head."""

    def __init__(
        self,
        past_frames: int = 3,
        future_frames: int = 6,
        hidden: int = 128,
        layers: int = 2,
        use_map: bool = False,
    ):
        super().__init__()
        self.past_frames = past_frames
        self.future_frames = future_frames
        self.use_map = use_map
        inputs = agent_feature_size(past_frames, future_frames) + (MAP_POINTS if use_map else 0)
        self.encoder = _mlp(inputs, hidden, hidden)
        self.messages = nn.ModuleList(
            [_mlp(2 * hidden + EDGE_FEATURES, hidden, hidden) for _ in range(layers)]
        )
        self.updates = nn.ModuleList([_mlp(2 * hidden, hidden, hidden) for _ in range(layers)])
        self.head = _mlp(hidden, hidden, future_frames * 2)
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, batch: AgentWindow) -> torch.Tensor:
        """Correction ``(A, N, 2)`` of the prior, in metres in each agent's frame."""
        x = torch.cat([batch.feats, batch.road], dim=-1) if self.use_map else batch.feats
        h = self.encoder(x)
        for message, update in zip(self.messages, self.updates):
            other = h[batch.neighbour]  # (A, K, hidden)
            mine = h[:, None].expand_as(other)
            msg = message(torch.cat([mine, other, batch.edge], dim=-1))
            msg = msg.masked_fill(~batch.edge_valid[..., None], float("-inf")).amax(dim=1)
            msg = torch.where(torch.isfinite(msg), msg, torch.zeros_like(msg))
            h = h + update(torch.cat([h, msg], dim=-1))
        return self.head(h).reshape(len(h), self.future_frames, 2)


class AgentTensors(Dataset):
    def __init__(self, windows: Sequence[SceneWindow], use_map: bool, spec: BEVSpec = SPEC):
        self.windows, self.use_map, self.spec = windows, use_map, spec

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, i: int) -> AgentWindow:
        return agent_window(self.windows[i], self.use_map, self.spec)


def _unbatched(item: AgentWindow) -> AgentWindow:  # module level: workers pickle it
    return item


def cache_agent_windows(
    windows: Sequence[SceneWindow], use_map: bool, spec: BEVSpec = SPEC, num_workers: int = 0
) -> list[AgentWindow]:
    """All windows as agent tensors in memory (~1 GB for v1.0-trainval)."""
    loader = DataLoader(
        AgentTensors(windows, use_map, spec),
        batch_size=None,
        num_workers=num_workers,
        collate_fn=_unbatched,
    )
    return [item for item in loader if len(item.feats)]


def _loss(model: ObjectWorldModel, batch: AgentWindow) -> torch.Tensor:
    error = F.smooth_l1_loss(model(batch), batch.target, reduction="none", beta=0.5).sum(dim=-1)
    return (error * batch.valid).sum() / batch.valid.sum().clamp(min=1)


def _to(batch: AgentWindow, device: str) -> AgentWindow:
    return AgentWindow(**{k: v.to(device) for k, v in vars(batch).items()})


def train_object_model(
    model: ObjectWorldModel,
    train: Sequence[AgentWindow],
    dev: Sequence[AgentWindow],
    epochs: int = 30,
    lr: float = 1e-3,
    batch_size: int = 32,
    patience: int = 8,
    device: str = "cpu",
    seed: int = 42,
    log: Callable[[str], None] | None = None,
) -> dict[str, list[float]]:
    """Train with random mirroring; keep the epoch with the lowest dev loss (0 = prior)."""
    torch.manual_seed(seed)
    model.to(device)
    loader = DataLoader(
        list(train),
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate,
        generator=torch.Generator().manual_seed(seed),
    )
    optim = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=epochs)

    @torch.no_grad()
    def validate() -> float:
        model.eval()
        total, count = 0.0, 0
        for i in range(0, len(dev), batch_size):
            batch = _to(collate(dev[i : i + batch_size]), device)
            n = int(batch.valid.sum())
            total += float(_loss(model, batch)) * n
            count += n
        return total / max(count, 1)

    history: dict[str, list[float]] = {"train": [], "dev": []}
    best, best_state, stale = validate(), copy.deepcopy(model.state_dict()), 0
    if log:
        log(f"epoch 0 (constant turn): dev {best:.4f}")
    for epoch in range(1, epochs + 1):
        model.train()
        total, count = 0.0, 0
        for batch in loader:
            if torch.rand(()) < 0.5:
                batch = mirror(batch)
            batch = _to(batch, device)
            loss = _loss(model, batch)
            optim.zero_grad()
            loss.backward()
            optim.step()
            total += loss.item() * int(batch.valid.sum())
            count += int(batch.valid.sum())
        sched.step()
        history["train"].append(total / max(count, 1))
        history["dev"].append(validate())
        if log:
            log(f"epoch {epoch}: train {history['train'][-1]:.4f}  dev {history['dev'][-1]:.4f}")
        if history["dev"][-1] < best:
            best, best_state, stale = history["dev"][-1], copy.deepcopy(model.state_dict()), 0
        else:
            stale += 1
            if stale >= patience:
                break
    model.load_state_dict(best_state)
    return history


class ObjectPredictor:
    """An ``ObjectWorldModel`` as an ``OODPredictor``: its boxes rasterised like the truth."""

    def __init__(self, model: ObjectWorldModel, spec: BEVSpec = SPEC, device: str = "cpu"):
        self.model = model.to(device).eval()
        self.spec = spec
        self.device = device

    @torch.no_grad()
    def predict_tracks(self, window: SceneWindow) -> tuple[torch.Tensor, torch.Tensor]:
        """Positions ``(A, N, 2)`` and headings ``(A, N)``; headings are those of the prior."""
        prior, headings = constant_turn_tracks(window)
        if len(window.past_agents) == 0:
            return prior, headings
        item = agent_window(window, self.model.use_map, self.spec)
        delta = self.model(_to(item, self.device)).cpu()
        return prior + to_ego_frame(delta, item.heading), headings

    def predict_window(self, window: SceneWindow) -> tuple[list[torch.Tensor], torch.Tensor]:
        pred = rasterise_tracks(window, *self.predict_tracks(window), self.spec)
        return [bev_to_point_cloud(f, self.spec) for f in pred], pred
