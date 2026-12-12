"""Offline tests for the BEV world model, its baselines and the occupancy metric."""

import dataclasses
import json
import math

import numpy as np
import pytest
import torch
from PIL import Image

from skynet.baselines.bev import (
    ConstantTurnBEVPredictor,
    ConstantVelocityBEVPredictor,
    PersistencePredictor,
    constant_turn_bev,
    constant_velocity_bev,
)
from skynet.data.nuscenes import NuScenesTables
from skynet.eval.bev_metrics import (
    ThresholdedPredictor,
    evaluate_bev_iou,
    evaluate_bev_iou_thresholds,
    occupancy_iou,
    paired_bootstrap,
    tune_threshold,
)
from skynet.eval.ood import (
    CLASS_TO_CHANNEL,
    BEVSpec,
    LazySceneWindows,
    _grid_centers,
    boxes_to_bev,
    evaluate_ood_shift,
    evaluate_predictor_windows,
    extract_scene_windows,
    road_map_to_bev,
)
from skynet.models.bev import (
    BEV_SPEC,
    BEVPredictor,
    BEVWorldModel,
    batch_iou,
    bev_loss,
    train_world_model,
)
from skynet.models.bev.boost import SYMMETRIES, BoostedPredictor, _inverse, _transform
from skynet.models.bev.world_model import OCC_THRESHOLD, _rotate, stack_windows

SPEC = BEVSpec(x_range=(-20.0, 60.0), y_range=(-20.0, 20.0), resolution_m=1.0)


@pytest.fixture
def windows(make_nuscenes):
    root = make_nuscenes(num_samples=12, scene_name="scene-0103")
    tables = NuScenesTables(root)
    return tables, extract_scene_windows(tables, ["scene-0103"], 3, 6, SPEC)


def test_untrained_model_reproduces_its_base_map(windows):
    _, wins = windows
    past, _, prior = stack_windows(wins[:2], SPEC)

    # the base map keeps the prior's occupied cells: prior >= 0.1 is exactly p >= 0.5
    with_prior = BEVWorldModel(width=8, depth=2).eval()
    with torch.no_grad():
        pred = torch.sigmoid(with_prior(past, prior))
    assert pred.shape == (2, 6, 3, SPEC.height, SPEC.width)
    assert torch.equal(pred >= 0.5, prior >= OCC_THRESHOLD)

    no_prior = BEVWorldModel(width=8, depth=2, use_prior=False).eval()
    with torch.no_grad():
        pred = torch.sigmoid(no_prior(past))
    last = (past[:, -1] >= OCC_THRESHOLD).unsqueeze(1).expand_as(pred)
    assert torch.equal(pred >= 0.5, last)


def test_flow_model_with_zero_flow_is_the_prior(windows):
    _, wins = windows
    past, _, prior = stack_windows(wins[:2], SPEC)
    model = BEVWorldModel(width=8, depth=2, flow=True).eval()
    with torch.no_grad():
        pred = torch.sigmoid(model(past, prior))
    assert torch.equal(pred >= 0.5, prior >= OCC_THRESHOLD)
    with pytest.raises(ValueError):
        BEVWorldModel(use_prior=False, flow=True)


def test_model_input_validation():
    with pytest.raises(ValueError):
        BEVWorldModel(past_frames=3)(torch.zeros(1, 2, 3, 16, 16))
    with pytest.raises(ValueError):
        BEVWorldModel(past_frames=3, use_prior=True)(torch.zeros(1, 3, 3, 16, 16))


def test_bev_loss_prefers_the_right_map():
    target = torch.zeros(1, 1, 3, 8, 8)
    target[..., 2:4, 2:4] = 1.0
    good = (target * 2 - 1) * 6
    assert bev_loss(good, target) < bev_loss(-good, target)
    assert batch_iou(torch.cat([good] * 6, dim=1), torch.cat([target] * 6, dim=1)) == 1.0


def test_loss_and_validation_ignore_the_soft_box_edge():
    """Targets are binarised at the occupancy threshold, so growing a box earns nothing."""
    target = torch.zeros(1, 6, 3, 12, 12)
    target[..., 4:8, 4:8] = 1.0
    target[..., 3, 4:8] = 0.05  # the soft fringe of the box: below the threshold, so empty
    exact = (target >= OCC_THRESHOLD).float()
    dilated = exact.clone()
    dilated[..., 3, 4:8] = 1.0
    to_logits = lambda occ: (occ * 2 - 1) * 6  # noqa: E731
    assert bev_loss(to_logits(exact), target) < bev_loss(to_logits(dilated), target)
    assert batch_iou(to_logits(exact), target) == 1.0
    assert batch_iou(to_logits(dilated), target) < 1.0


def test_rotation_augmentation_keeps_shapes_and_moves_the_same_way():
    past = torch.zeros(2, 3, 3, 20, 20)
    future = torch.zeros(2, 6, 3, 20, 20)
    past[..., 14:16, 10:12] = 1.0
    future[..., 14:16, 10:12] = 1.0
    out_past, out_future = _rotate([past, future], max_deg=180.0)
    assert out_past.shape == past.shape and out_future.shape == future.shape
    # the same angle is applied to every tensor of a sample, so they stay aligned
    assert torch.allclose(out_past[:, 0], out_future[:, 0], atol=1e-6)
    assert torch.allclose(_rotate([past], max_deg=0.0)[0], past, atol=1e-5)


def test_training_runs_and_never_ends_worse_than_the_base_map(windows):
    _, wins = windows
    model = BEVWorldModel(width=8, depth=2)
    history = train_world_model(
        model, wins[:3], wins[3:], spec=SPEC, epochs=3, batch_size=2, patience=3
    )
    assert len(history["train"]) == len(history["val"]) == len(history["val_iou"]) >= 1
    assert all(math.isfinite(v) for v in history["train"] + history["val"])
    # epoch 0 (the untrained model = the prior) is a candidate, so the result cannot be
    # worse on the monitored windows than the constant-velocity prior
    dev = stack_windows(wins[3:], SPEC)
    with torch.no_grad():
        trained = batch_iou(model.eval()(dev[0], dev[2]), dev[1])
        base = batch_iou(BEVWorldModel(width=8, depth=2).eval()(dev[0], dev[2]), dev[1])
    assert trained >= base - 1e-6


def test_occupancy_iou_binarises_the_ground_truth_at_its_own_threshold():
    a = torch.zeros(3, 4, 4)
    a[0, :2, :2] = 1.0
    b = torch.zeros(3, 4, 4)
    b[1, :2, :4] = 1.0
    assert occupancy_iou(a, a) == pytest.approx(1.0)
    assert occupancy_iou(a, b) == pytest.approx(4 / 8)
    assert occupancy_iou(torch.zeros(3, 4, 4), torch.zeros(3, 4, 4)) is None
    faint = torch.zeros(3, 4, 4)
    faint[0, 0, 0] = 0.2  # a small object: below 0.5 but still present in the ground truth
    assert occupancy_iou(torch.ones(3, 4, 4), faint, threshold=0.5) == pytest.approx(1 / 16)


def test_small_agents_survive_on_the_fine_grid():
    """Why the world model uses 0.5 m cells: a pedestrian must not vanish from the raster."""

    def visible(res):
        spec = BEVSpec(x_range=(-10.0, 10.0), y_range=(-10.0, 10.0), resolution_m=res)
        hits = 0
        for k in range(40):
            x, y = -5.0 + 0.173 * k % 7, -5.0 + 0.291 * k % 7
            box = torch.tensor([[x, y, 0.6, 0.6, 0.1 * k, 1.0]])
            hits += int(boxes_to_bev(box, spec).max() >= 0.5)
        return hits / 40

    assert visible(0.5) >= 0.95
    assert visible(0.5) > visible(1.0)
    assert BEV_SPEC.resolution_m == 0.5 and BEV_SPEC.shape == (3, 200, 200)


def test_tune_threshold_picks_the_sharper_cutoff(windows):
    _, wins = windows
    best = tune_threshold(PersistencePredictor(SPEC), wins)
    assert best in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6)


def test_baselines_and_model_work_as_ood_predictors(windows):
    tables, wins = windows
    predictors = {
        "persistence": PersistencePredictor(SPEC),
        "constant_velocity": ConstantVelocityBEVPredictor(SPEC),
        "world_model": BEVPredictor(BEVWorldModel(width=8, depth=2), SPEC),
    }
    for predictor in predictors.values():
        iou = evaluate_bev_iou(predictor, wins)
        assert set(iou) == {"1s", "2s", "3s", "avg"}
        assert all(0.0 <= v <= 1.0 for v in iou.values())

    results = evaluate_ood_shift(
        predictors,
        tables,
        ["scene-0103"],
        spec=SPEC,
        fid_fn=lambda real, fake: float((real.mean() - fake.mean()).abs()) + 1.0,
    )
    assert set(results) == set(predictors)
    for entry in results.values():
        assert math.isfinite(entry["baseline"]["cd"]["avg"])


def test_constant_velocity_tracks_a_moving_agent(windows):
    _, wins = windows
    win = wins[0]
    assert len(win.past_agents) > 0
    pred = constant_velocity_bev(win, SPEC)
    assert pred.shape == win.gt_bev.shape
    assert pred.max() > 0.5


def _full_grid_bev(boxes, spec):
    """Reference rasteriser: every box evaluated on the whole grid (the pre-crop version)."""
    bev = torch.zeros(spec.shape)
    gx, gy = _grid_centers(spec)
    soft = 0.35 * spec.resolution_m
    for bx, by, length, width, yaw, cls in boxes.tolist():
        if not (
            spec.x_range[0] - length <= bx <= spec.x_range[1] + length
            and spec.y_range[0] - width <= by <= spec.y_range[1] + width
        ):
            continue
        dx, dy = gx - bx, gy - by
        lx = math.cos(yaw) * dx + math.sin(yaw) * dy
        ly = -math.sin(yaw) * dx + math.cos(yaw) * dy
        margin = torch.maximum(lx.abs() - 0.5 * length, ly.abs() - 0.5 * width)
        occ = torch.where(margin <= 3 * soft, torch.sigmoid(-margin / soft), torch.zeros(()))
        ch = CLASS_TO_CHANNEL[int(cls)]
        bev[ch] = torch.maximum(bev[ch], occ)
    return bev


def test_cropped_rasteriser_matches_the_full_grid():
    gen = torch.Generator().manual_seed(1)
    n = 200
    boxes = torch.stack(
        [
            torch.rand(n, generator=gen) * 120 - 60,  # some boxes off or across the border
            torch.rand(n, generator=gen) * 120 - 60,
            torch.rand(n, generator=gen) * 12 + 0.3,
            torch.rand(n, generator=gen) * 3 + 0.3,
            torch.rand(n, generator=gen) * 2 * math.pi,
            torch.randint(0, 5, (n,), generator=gen).float(),
        ],
        dim=1,
    )
    for spec in (BEV_SPEC, SPEC):
        assert torch.allclose(boxes_to_bev(boxes, spec), _full_grid_bev(boxes, spec), atol=1e-6)


def test_lazy_windows_equal_the_eager_ones(windows):
    tables, wins = windows
    lazy = LazySceneWindows(tables, ["scene-0103"], 3, 6, SPEC)
    assert len(lazy) == len(wins)
    assert [w.sample_token for w in lazy[1:3]] == [w.sample_token for w in wins[1:3]]
    for eager, built in zip(wins, lazy):
        assert eager.sample_token == built.sample_token
        assert torch.equal(eager.past_bev, built.past_bev)
        assert torch.equal(eager.gt_bev, built.gt_bev)
        assert torch.equal(eager.past_agents, built.past_agents)
    with pytest.raises(IndexError):
        lazy[len(lazy)]


def test_training_streams_lazy_windows(windows):
    tables, _ = windows
    lazy = LazySceneWindows(tables, ["scene-0103"], 3, 6, SPEC)
    model = BEVWorldModel(width=8, depth=2)
    history = train_world_model(
        model,
        lazy[:3],
        LazySceneWindows(tables, ["scene-0103"], 3, 6, SPEC),
        spec=SPEC,
        epochs=2,
        batch_size=2,
    )
    assert len(history["val_iou"]) >= 1
    no_prior = BEVWorldModel(width=8, depth=2, use_prior=False)
    train_world_model(no_prior, lazy, lazy, spec=SPEC, epochs=1, batch_size=3)


def test_threshold_sweep_matches_single_runs_and_cd_keeps_no_maps(windows):
    _, wins = windows
    predictor = ConstantVelocityBEVPredictor(SPEC)
    sweep = evaluate_bev_iou_thresholds(predictor, wins, (0.2, 0.5))
    for th in (0.2, 0.5):
        assert sweep[th] == pytest.approx(evaluate_bev_iou(predictor, wins, th), nan_ok=True)
    res = evaluate_predictor_windows(predictor, wins, fid_feature=None)
    assert res["fid"] is None and math.isfinite(res["cd"]["avg"])


def _one_agent(window, speed, yaw_before, yaw_now):
    """The window with a single vehicle at the origin heading ``yaw_now``."""
    past = torch.zeros(1, 3, 9)
    for k, yaw in ((1, yaw_before), (2, yaw_now)):
        v = (speed * math.cos(yaw), speed * math.sin(yaw))
        past[0, k] = torch.tensor([0, 0, 4.0, 2.0, math.sin(yaw), math.cos(yaw), *v, 0])
    return dataclasses.replace(window, past_agents=past, past_valid=torch.ones(1, 3).bool())


def test_turn_prior_curves_a_turning_car_and_freezes_jitter(windows):
    _, wins = windows

    def centre_y(frames):
        rows, cols = torch.nonzero(frames[-1][0] >= 0.5, as_tuple=True)
        return float(SPEC.y_range[0] + (cols.float().mean() + 0.5) * SPEC.resolution_m)

    straight = _one_agent(wins[0], 8.0, 0.0, 0.0)
    assert torch.allclose(
        constant_turn_bev(straight, SPEC), constant_velocity_bev(straight, SPEC), atol=1e-4
    )
    turning = _one_agent(wins[0], 8.0, -0.1, 0.0)  # +0.2 rad/s
    assert centre_y(constant_turn_bev(turning, SPEC)) > 2.0
    assert abs(centre_y(constant_velocity_bev(turning, SPEC))) < 0.6
    jitter = constant_turn_bev(_one_agent(wins[0], 0.5, 0.0, 0.0), SPEC)
    assert torch.equal(jitter[0], jitter[-1])


def test_model_uses_the_prior_it_was_built_with(windows):
    _, wins = windows
    model = BEVWorldModel(width=8, depth=2, prior_kind="ctrv")
    _, pred = BEVPredictor(model, SPEC).predict_window(wins[0])
    base = ConstantTurnBEVPredictor(SPEC).predict_window(wins[0])[1]
    assert torch.equal(pred >= 0.5, base >= OCC_THRESHOLD)
    train_world_model(model, wins[:2], wins[2:3], spec=SPEC, epochs=1, batch_size=2)
    with pytest.raises(ValueError):
        BEVWorldModel(prior_kind="magic")


def test_thresholded_predictor_cuts_clouds_at_its_threshold():
    spec = BEVSpec(x_range=(-4.0, 4.0), y_range=(-4.0, 4.0), resolution_m=1.0)
    pred = torch.zeros(6, 3, 8, 8)
    pred[:, 0, 1, 1], pred[:, 0, 5, 5] = 0.2, 0.9

    class Fixed:
        def predict_window(self, window):
            return [], pred

    low, _ = ThresholdedPredictor(Fixed(), 0.1, spec).predict_window(None)
    high, _ = ThresholdedPredictor(Fixed(), 0.5, spec).predict_window(None)
    assert len(low[0]) == 2 and len(high[0]) == 1


def test_paired_bootstrap_detects_a_consistent_gain_and_ignores_noise():
    rng = np.random.default_rng(0)
    scenes = [f"s{i // 10}" for i in range(200)]  # 20 scenes of 10 windows
    base = rng.uniform(0.4, 0.8, size=(200, 3))
    better = paired_bootstrap(scenes, base + 0.05, base, samples=200)
    assert better["avg"][1] > 0 and abs(better["avg"][0] - 0.05) < 1e-9
    noise = base + rng.normal(0, 0.05, size=base.shape)
    same = paired_bootstrap(scenes, noise, base, samples=200)
    assert same["avg"][1] < 0 < same["avg"][2]
    base[::7, 1] = np.nan  # windows empty at 2 s are skipped, not propagated
    assert not np.isnan(paired_bootstrap(scenes, base + 0.05, base, samples=50)["2s"][0])


def test_road_map_to_bev_aligns_ego_and_rotates():
    spec = BEVSpec(x_range=(-4.0, 4.0), y_range=(-4.0, 4.0), resolution_m=1.0)
    mask = np.zeros((1000, 1000), dtype=bool)
    # Global box wx in [20, 26], wy in [29, 32] -> px in [200, 260], py in [680, 710]
    mask[680:711, 200:261] = True
    trans0 = np.array([20.0, 30.0, 0.0])

    # Facing +x: +x_ego points along +wx, so forward cells (rows >= 4) hit the road
    road_x = road_map_to_bev((mask, 1000, 1), np.eye(3), trans0, spec)
    assert road_x.shape == (1, 8, 8)
    assert road_x[0, 6, 4] == 1.0  # ego (2.5, 0.5) -> global (22.5, 30.5) inside road
    assert road_x[0, 1, 4] == 0.0  # ego (-2.5, 0.5) -> global (17.5, 30.5) behind road

    # Facing +y (90 deg CCW): -y_ego points along +wx, so right-side cols (cols < 4) hit the road
    rot_y = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    road_y = road_map_to_bev((mask, 1000, 1), rot_y, trans0, spec)
    assert road_y[0, 4, 1] == 1.0  # ego (0.5, -2.5) -> global (22.5, 30.5) inside road
    assert road_y[0, 4, 6] == 0.0  # ego (0.5, +2.5) -> global (17.5, 30.5) outside road
    assert torch.equal(road_map_to_bev(None, np.eye(3), trans0, spec), torch.zeros(1, 8, 8))


def test_world_model_with_road_map_trains_and_predicts(make_nuscenes):
    root = make_nuscenes(num_samples=10, scene_name="scene-0103")
    meta = root / "v1.0-mini"
    scenes = json.loads((meta / "scene.json").read_text())
    scenes[0]["log_token"] = "log-0"
    (meta / "scene.json").write_text(json.dumps(scenes))
    (root / "maps").mkdir()
    Image.fromarray(np.full((1000, 1000), 255, dtype=np.uint8)).save(root / "maps" / "city.png")
    (meta / "map.json").write_text(
        json.dumps([{"token": "m0", "filename": "maps/city.png", "log_tokens": ["log-0"]}])
    )

    tables = NuScenesTables(root)
    wins = LazySceneWindows(tables, ["scene-0103"], 3, 6, SPEC, with_map=True)
    assert wins[0].road_map is not None and wins[0].road_map.shape == (1, SPEC.height, SPEC.width)

    model = BEVWorldModel(width=8, depth=2, prior_kind="ctrv", use_map=True)
    with pytest.raises(ValueError, match="road_map"):
        model(wins[0].past_bev.unsqueeze(0), wins[0].gt_bev.unsqueeze(0))
    _, pred = BEVPredictor(model, SPEC).predict_window(wins[0])
    base = ConstantTurnBEVPredictor(SPEC).predict_window(wins[0])[1]
    assert torch.equal(pred >= 0.5, base >= OCC_THRESHOLD)

    history = train_world_model(model, wins[:1], wins[1:2], spec=SPEC, epochs=1, batch_size=1)
    assert len(history["val_iou"]) == 1


def test_boosted_predictor_symmetries_are_inverted_and_it_never_loses_to_the_prior_on_dev(windows):
    x = torch.rand(2, 3, 8, 8)
    for turns, flip in SYMMETRIES:
        assert torch.equal(_inverse(_transform(x, turns, flip), turns, flip), x)

    spec = BEVSpec(x_range=(-20.0, 20.0), y_range=(-20.0, 20.0), resolution_m=1.0)
    windows = extract_scene_windows(windows[0], ["scene-0103"], 3, 6, spec)  # a square grid
    model = BEVWorldModel(width=4, depth=1, prior_kind="ctrv")
    boosted = BoostedPredictor([model, model], spec)
    with pytest.raises(RuntimeError):
        boosted.predict_window(windows[0])
    boosted.fit(windows)
    assert len(boosted.weights) == len(boosted.cutoffs) == 6

    prior = ConstantTurnBEVPredictor(spec)
    ours = evaluate_bev_iou(boosted, windows, threshold=0.5)
    theirs = evaluate_bev_iou(prior, windows, threshold=0.1)
    for horizon in ("1s", "2s", "3s"):
        assert ours[horizon] >= theirs[horizon] - 1e-6
