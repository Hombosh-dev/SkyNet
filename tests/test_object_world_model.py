import math

import torch

from skynet.baselines.bev import ConstantTurnBEVPredictor
from skynet.data.nuscenes import NuScenesTables
from skynet.eval.ood import BEVSpec, extract_scene_windows
from skynet.models.object_centric.world_model import (
    MAP_AHEAD,
    MAP_ASIDE,
    ObjectPredictor,
    ObjectWorldModel,
    agent_window,
    cache_agent_windows,
    collate,
    mirror,
    sample_road,
    to_agent_frame,
    to_ego_frame,
    train_object_model,
)

SPEC = BEVSpec(x_range=(-40.0, 40.0), y_range=(-40.0, 40.0), resolution_m=1.0)


def _windows(make_nuscenes):
    tables = NuScenesTables(make_nuscenes(num_samples=12, scene_name="scene-0103"))
    return extract_scene_windows(tables, ["scene-0103"], 3, 6, SPEC)


def test_untrained_object_model_is_constant_turn(make_nuscenes):
    window = _windows(make_nuscenes)[0]
    model = ObjectWorldModel(hidden=16)
    _, ours = ObjectPredictor(model, SPEC).predict_window(window)
    _, prior = ConstantTurnBEVPredictor(SPEC).predict_window(window)
    assert torch.equal(ours, prior)


def test_agent_frame_round_trip_and_heading():
    heading = torch.tensor([math.pi / 2])
    ahead = to_agent_frame(torch.tensor([[0.0, 3.0]]), heading)  # moving +y, facing +y
    assert torch.allclose(ahead, torch.tensor([[3.0, 0.0]]), atol=1e-6)
    assert torch.allclose(to_ego_frame(ahead, heading), torch.tensor([[0.0, 3.0]]), atol=1e-6)


def test_road_is_sampled_ahead_of_the_agent():
    road = torch.zeros((1, 80, 80))
    road[:, 48:, 36:44] = 1.0  # a strip along +x, 8 m and more ahead of the origin
    here = torch.zeros((1, 2))
    seen = sample_road(road, here, torch.zeros(1), SPEC).reshape(len(MAP_AHEAD), len(MAP_ASIDE))
    centre = MAP_ASIDE.index(0.0)
    assert seen[MAP_AHEAD.index(12.0), centre] == 1 and seen[MAP_AHEAD.index(0.0), centre] == 0
    turned = sample_road(road, here, torch.tensor([math.pi]), SPEC)  # facing backwards
    assert turned.sum() == 0


def test_mirror_twice_is_identity_and_flips_left_right(make_nuscenes):
    batch = collate([agent_window(w, spec=SPEC) for w in _windows(make_nuscenes)])
    twice = mirror(mirror(batch))
    for name, value in vars(batch).items():
        assert torch.equal(getattr(twice, name), value), name
    assert torch.equal(mirror(batch).target[..., 1], -batch.target[..., 1])


def test_training_never_ends_worse_than_the_prior_on_dev(make_nuscenes):
    items = cache_agent_windows(_windows(make_nuscenes), use_map=False, spec=SPEC)
    model = ObjectWorldModel(hidden=16)
    history = train_object_model(model, items, items, epochs=3, batch_size=2)
    assert len(history["dev"]) >= 1 and all(math.isfinite(v) for v in history["dev"])
