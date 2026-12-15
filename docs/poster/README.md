# docs/poster/

`poster.pdf` is the final poster: one A2 page (420 × 594 mm), portrait. It is written for a reader who knows
nothing about the topic: plain words, results as percentages, terms explained where they first appear.

Rebuild it from the repository root (needs only Pillow):

```bash
python docs/poster/build_poster.py
```

- `build_poster.py` draws the page at 290 dpi and saves it as a PDF. All numbers come from the README and `results/`.
- `logos/` holds the official UCU and Applied Sciences Faculty logos with their sources (see `logos/README.md`).
- `qr_repo.png` is the QR code for the repository, made by `make_qr.swift` (macOS, `swift docs/poster/make_qr.swift <url> qr_repo.png`).
- `examples/` holds the prediction pictures drawn by `scripts/render_examples.py` from the trained checkpoints (see below). The poster uses the "object wins" and "BEV wins" scenes; `about_equal` is kept for the slides.

## Prediction pictures (for the empty box)

`scripts/render_examples.py` draws the pictures from the trained checkpoints. It needs the
nuScenes trainval data and both checkpoints, so it runs on Kaggle, where they are.

1. In the Kaggle notebook, from the repository root:

   ```bash
   python scripts/render_examples.py --root /kaggle/input/<nuscenes-folder> \
       --version v1.0-trainval --bev bev_world_model.pt \
       --object-checkpoint object_world_model.pt --out-dir examples
   ```

   Use the same road-map setting as in training (the checkpoints decide it) and the cut-offs from
   the dev tuning (`--cutoff-bev`, `--cutoff-object`; the defaults are 0.3 and 0.1, check them
   against the `cut-offs from dev` line of `compare_representations.py`).
2. It looks at 300 evenly spaced test windows and picks three without cherry-picking: where the
   object model wins most, where the two are equal, where BEV wins most. Each folder has
   `1_past`, `2_truth`, `3_bev`, `4_list` and `strip.png`; `summary.txt` has the scenes and IoU.
3. Download the `examples` folder and put it in `docs/poster/examples/` (done; `summary.txt` has the scenes and IoU).

## Font

The poster is set in Fira Sans (the font of the UCU brandbook), in `fonts/` with its SIL Open Font License. The build script loads it from there, so the poster looks the same on any machine.
