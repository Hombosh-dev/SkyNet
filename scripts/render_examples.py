"""Pictures of forecasts for the poster: what was, what happened, the BEV map, the object list.

    python scripts/render_examples.py --root /kaggle/input/... --version v1.0-trainval \
        --bev bev_world_model.pt --object-checkpoint object_world_model.pt --out-dir examples

Looks at ``--search`` evenly spaced test windows and picks three of them, without cherry-picking:
the one where the object-centric model beats BEV the most at 3 s, the one where the two are
closest, and the one where BEV beats it the most. For each it writes four PNGs (no text, so the
poster or slides add their own captions) and a strip with all four, plus ``summary.txt`` with the
scene names and the IoU at 3 s.

Colours in the two forecast panels: dark orange = the forecast hit an occupied cell, light orange
= the forecast put something where nothing was, grey = something was there and the forecast
missed it. Forward is up and the left of the car is on the left. Only Pillow and the repository
code are needed.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from skynet.data.nuscenes import NuScenesTables
from skynet.eval.bev_metrics import GT_THRESHOLD, occupancy_iou
from skynet.eval.ood import LazySceneWindows, SceneWindow
from skynet.models.bev import BEV_SPEC, BEVPredictor, BEVWorldModel
from skynet.models.object_centric.world_model import ObjectPredictor, ObjectWorldModel

OFFROAD = (243, 238, 228)
ROAD = (221, 211, 192)
INK = (31, 27, 22)
SLATE = (62, 74, 92)
HIT = (176, 106, 0)
EXTRA = (240, 182, 70)
MISSED = (154, 148, 139)
PANELS = ("1_past", "2_truth", "3_bev", "4_list")


def crop_box(spec, crop_m: float) -> tuple[int, int]:
    """Rows / columns of the grid on each side of the car that are drawn."""
    return int(round(crop_m / spec.resolution_m)), int(round(crop_m / spec.resolution_m))


def to_image(rgb: np.ndarray, spec, crop_m: float, ego: bool, zoom: int) -> Image.Image:
    """Crop around the car, put forward at the top and the left side on the left, enlarge."""
    r = int(round(crop_m / spec.resolution_m))
    cx, cy = rgb.shape[0] // 2, rgb.shape[1] // 2
    rgb = rgb[cx - r : cx + r, cy - r : cy + r][::-1, ::-1]
    img = Image.fromarray(rgb.astype(np.uint8)).resize((2 * r * zoom, 2 * r * zoom), Image.NEAREST)
    if ego:  # the car: 4.5 m long, 1.9 m wide, pointing up
        d = ImageDraw.Draw(img)
        cx_px = r * zoom
        half_w = 0.95 / spec.resolution_m * zoom
        half_l = 2.25 / spec.resolution_m * zoom
        d.rectangle(
            [cx_px - half_w, cx_px - half_l, cx_px + half_w, cx_px + half_l],
            fill=INK,
        )
    return img


def base(window: SceneWindow, spec) -> np.ndarray:
    rgb = np.empty((spec.height, spec.width, 3), dtype=np.uint8)
    rgb[:] = OFFROAD
    if window.road_map is not None:
        rgb[window.road_map[0].numpy() > 0.5] = ROAD
    return rgb


def mask_of(frame: torch.Tensor, threshold: float) -> np.ndarray:
    return (frame.max(dim=0).values >= threshold).numpy()


def draw_panels(window, pred_bev, pred_obj, cut_bev, cut_obj, spec, crop_m, zoom):
    truth = mask_of(window.gt_bev[5], GT_THRESHOLD)
    past = mask_of(window.past_bev[-1], GT_THRESHOLD)

    plain = base(window, spec)
    plain_past = plain.copy()
    plain_past[past] = SLATE
    plain_truth = plain.copy()
    plain_truth[truth] = INK
    images = [
        to_image(plain_past, spec, crop_m, True, zoom),
        to_image(plain_truth, spec, crop_m, True, zoom),
    ]
    for pred, cut in ((pred_bev, cut_bev), (pred_obj, cut_obj)):
        p = mask_of(pred[5], cut)
        rgb = base(window, spec)
        rgb[truth & ~p] = MISSED
        rgb[p & ~truth] = EXTRA
        rgb[p & truth] = HIT
        images.append(to_image(rgb, spec, crop_m, True, zoom))
    return images


def strip(images: list[Image.Image], gap: int = 24) -> Image.Image:
    w, h = images[0].size
    out = Image.new("RGB", (len(images) * w + (len(images) - 1) * gap, h), (247, 244, 238))
    for i, im in enumerate(images):
        out.paste(im, (i * (w + gap), 0))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="folder that contains <version>/sample.json")
    ap.add_argument("--version", default="v1.0-trainval")
    ap.add_argument("--bev", required=True, help="BEVWorldModel checkpoint")
    ap.add_argument("--object-checkpoint", required=True)
    ap.add_argument("--out-dir", default="examples")
    ap.add_argument("--cutoff-bev", type=float, default=0.3, help="occupancy cut-off tuned on dev")
    ap.add_argument("--cutoff-object", type=float, default=0.1)
    ap.add_argument("--search", type=int, default=300, help="test windows to look at")
    ap.add_argument("--scene", help="only look at this scene (e.g. scene-0061)")
    ap.add_argument(
        "--crop-m", type=float, default=40.0, help="metres shown on each side of the car"
    )
    ap.add_argument("--zoom", type=int, default=4, help="pixels per grid cell")
    ap.add_argument("--min-cells", type=int, default=150, help="skip near-empty 3 s scenes")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(args.bev, map_location="cpu", weights_only=False)
    bev = BEVWorldModel(**ckpt["model_kw"])
    bev.load_state_dict(ckpt["state_dict"])
    saved = torch.load(args.object_checkpoint, map_location="cpu", weights_only=False)
    obj = ObjectWorldModel(**saved["model_kw"])
    obj.load_state_dict(saved["state_dict"])
    if obj.use_map != bev.use_map:
        raise ValueError("one checkpoint uses the road map and the other does not")

    tables = NuScenesTables(args.root, args.version)
    names = tables.split_scene_names("mini_val" if args.version == "v1.0-mini" else "val")
    if args.scene:
        names = [args.scene]
    if bev.use_map and tables.preload_maps(names) == 0:
        raise FileNotFoundError("the checkpoints need the road map but no map PNG was found")
    windows = LazySceneWindows(tables, names, 3, 6, BEV_SPEC, with_map=bev.use_map)
    bev_p = BEVPredictor(bev, BEV_SPEC, device)
    obj_p = ObjectPredictor(obj, BEV_SPEC, device)

    picks = np.unique(np.linspace(0, len(windows) - 1, min(args.search, len(windows))).astype(int))
    rows = []
    for k, i in enumerate(picks):
        win = windows[int(i)]
        if (win.gt_bev[5].max(dim=0).values >= GT_THRESHOLD).sum() < args.min_cells:
            continue
        iou_b = occupancy_iou(bev_p.predict_window(win)[1][5], win.gt_bev[5], args.cutoff_bev)
        iou_o = occupancy_iou(obj_p.predict_window(win)[1][5], win.gt_bev[5], args.cutoff_object)
        if iou_b is None or iou_o is None:
            continue
        rows.append((int(i), iou_b, iou_o))
        if k % 50 == 0:
            print(f"looked at {k + 1}/{len(picks)} windows", flush=True)
    if len(rows) < 3:
        raise RuntimeError("fewer than 3 usable windows; raise --search or lower --min-cells")

    diff = np.array([o - b for _, b, o in rows])
    usable = [j for j, (_, b, o) in enumerate(rows) if min(b, o) >= 0.3] or list(range(len(rows)))
    cases = {
        "object_wins": int(np.argmax(diff)),
        "about_equal": min(usable, key=lambda j: abs(diff[j])),
        "bev_wins": int(np.argmin(diff)),
    }

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    summary = [f"{len(rows)} test windows compared at 3 s (IoU, higher is better)\n"]
    for kind, j in cases.items():
        idx, iou_b, iou_o = rows[j]
        win = windows[idx]
        pred_b = bev_p.predict_window(win)[1]
        pred_o = obj_p.predict_window(win)[1]
        images = draw_panels(
            win,
            pred_b,
            pred_o,
            args.cutoff_bev,
            args.cutoff_object,
            BEV_SPEC,
            args.crop_m,
            args.zoom,
        )
        folder = out / kind
        folder.mkdir(exist_ok=True)
        for name, im in zip(PANELS, images):
            im.save(folder / f"{name}.png")
        strip(images).save(folder / "strip.png")
        summary.append(
            f"{kind}: {win.scene_name}, window {idx}, sample {win.sample_token}: "
            f"BEV {iou_b:.3f}, object-centric {iou_o:.3f}"
        )
    (out / "summary.txt").write_text("\n".join(summary) + "\n")
    print("\n".join(summary))
    print("pictures in", out)


if __name__ == "__main__":
    main()
