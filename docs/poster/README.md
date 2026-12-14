# docs/poster/

`poster.pdf` is the final poster: one A2 page (420 × 594 mm), portrait.

Rebuild it from the repository root (needs only Pillow):

```bash
python docs/poster/build_poster.py
```

- `build_poster.py` draws the page at 290 dpi and saves it as a PDF. All numbers come from the README and `results/`.
- `qr_repo.png` is the QR code for the repository, made by `make_qr.swift` (macOS, `swift docs/poster/make_qr.swift <url> qr_repo.png`).
- Dashed boxes on the poster are still empty: the official UCU and faculty logos (from the faculty brandbook), the mentor, and one prediction example (past, truth, BEV, object-centric on one scene). Fill them in, then rebuild or place the pictures in the PDF.
