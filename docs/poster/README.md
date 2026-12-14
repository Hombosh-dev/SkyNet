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
- One dashed box on the poster is still empty: a prediction example (what was, what happened, map, list) taken from a trained model.
