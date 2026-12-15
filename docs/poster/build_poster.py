"""Build the final poster: docs/poster/poster.pdf (A2, portrait, 420 x 594 mm).

Run from the repository root:

    python docs/poster/build_poster.py                  # writes poster.pdf
    python docs/poster/build_poster.py --png poster.png # also keeps a PNG of the page

Needs ``Pillow`` only. The poster is drawn at 290 dpi with the system fonts Arial and Georgia and saved
as a PDF page of exactly 420 x 594 mm. Every number comes from ``README.md`` and
``results/bev_trainval_findings.md`` (trainval run on Kaggle, seed study with seeds 42, 43, 44).
Dashed boxes labelled "Вставити" are what the team still has to add (official logos, a prediction
example, the mentor). ``qr_repo.png`` is made by ``make_qr.swift``.

Layout is on a 1200 x 1697 unit canvas, one unit is about one printed point (0.35 mm).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "slides"))
from build_final_deck import (  # noqa: E402
    AMBER,
    AMBER_SOFT,
    AMBER_TEXT,
    BG,
    CARD,
    GREY,
    HAIR,
    MUTED,
    RAISED,
    SANS,
    SCENE,
    SERIF,
    SLATE,
    TEXT,
    TEXT2,
    Slide,
    scene,
)

FIGURES = HERE.parent / "slides" / "figures"
OUT = HERE / "poster.pdf"

W, H = 1200, 1697
SCALE = 4
DPI = W * SCALE * 25.4 / 420  # 420 mm wide

MAROON = "7A1F24"  # UCU brand red (CMYK 0 100 100 50), approximated for screen
MAROON_DEEP = "5F171B"
CREAM = "F7F1E6"
CREAM_DIM = "D9CDBA"
LINE = 1.15

M, R = 56, 1144  # page margins (about 5% of the width, as the poster-design checklist asks)
GAP = 24
CW = 346  # column width
C1, C2, C3 = M, M + CW + GAP, M + 2 * (CW + GAP)  # three columns


# ----------------------------------------------------------------------------- text measuring

_fonts = {}
FIRA_FIT = 0.96  # Fira Sans is wider than Arial; this keeps the same layout
_FIRA = HERE / "fonts"  # Fira Sans, the font of the UCU brandbook (SIL OFL, see fonts/OFL.txt)
FONT_FILES = {
    (SANS, False): str(_FIRA / "FiraSans-Regular.ttf"),
    (SANS, True): str(_FIRA / "FiraSans-SemiBold.ttf"),
    (SERIF, False): str(_FIRA / "FiraSans-SemiBold.ttf"),  # headings
    (SERIF, True): str(_FIRA / "FiraSans-Bold.ttf"),
}


def _font(name, bold, size):
    key = (name, bold, size)
    if key not in _fonts:
        _fonts[key] = ImageFont.truetype(FONT_FILES[(name, bold)], round(size * FIRA_FIT * SCALE))
    return _fonts[key]


def _wrap(par, width):
    words = []
    for text, style in par["runs"]:
        f = _font(style.get("font", par["font"]), style.get("bold", par["bold"]), par["size"])
        col = style.get("color", par["color"])
        for part in text.split(" "):
            words.append((part, f, col))
    lines, cur, cur_w = [], [], 0
    for word, f, col in words:
        ww = f.getlength(word)
        sp = f.getlength(" ")
        if cur and cur_w + sp + ww > width * SCALE:
            lines.append((cur, cur_w))
            cur, cur_w = [], 0
        cur_w += (sp if cur else 0) + ww
        cur.append((word, f, col))
    lines.append((cur, cur_w))
    return lines


def block_height(op):
    total = 0
    for i, p in enumerate(op["paras"]):
        total += len(_wrap(p, op["w"])) * p["size"] * LINE
        if i < len(op["paras"]) - 1:
            total += p["gap"]
    return total


def put(s, x, y, w, paras, **kw):
    """Add a text block whose height is measured, and return the y just below it."""
    s.text(x, y, w, 10, paras, **kw)
    op = s.ops[-1]
    op["h"] = block_height(op)
    return y + op["h"]


def heading(s, x, y, label, color=TEXT):
    s.rect(x, y + 4, 7, 34, fill=AMBER)
    return put(s, x + 20, y, CW - 20, label, size=34, font=SERIF, color=color) + 10


# ----------------------------------------------------------------------------- the poster


def ph(s, x, y, w, h, label, hint="", size=20):
    """Dashed box for something the team still has to insert."""
    s.rect(x, y, w, h, fill=None, line=AMBER_TEXT, lw=2, radius=8, dash=True)
    paras = [{"text": label, "bold": True, "color": AMBER_TEXT, "size": size}]
    if hint:
        paras.append({"text": hint, "color": MUTED, "size": 18})
    s.text(x + 12, y + 6, w - 24, h - 12, paras, align="c", anchor="m")


def build():
    s = Slide()

    # --- top strip: official logos on a plain background (brandbook: UCU left, faculty right)
    s.image(HERE / "logos" / "ucu-logo.png", M, 8, 178, 70)
    s.image(HERE / "logos" / "faculty-logo.png", R - 82, 8, 82, 70)
    put(s, 300, 30, 600, "Курс «Штучний інтелект» · семестровий проєкт · 2026", size=20, color=MUTED, align="c")

    # --- title band (the rectangle is inserted afterwards, once its height is known)
    top = 86
    n0 = len(s.ops)
    for i in range(3):
        s.rect(M + i * 36, top + 24, 26, 5, fill=AMBER)
    y = put(s, M, top + 40, R - M, "Що буде на дорозі за 3 секунди?", size=72, font=SERIF, color=CREAM)
    y = put(
        s, M, y + 8, R - M,
        "Як навчити комп'ютер передбачати, куди поїдуть машини й підуть люди",
        size=28, color=CREAM,
    )
    y = put(s, M, y + 8, R - M, "SkyNet: Which Scene Representation Is Best for a Driving World Model?", size=20,
            color=CREAM_DIM)
    band_bottom = y + 20
    s.ops.insert(n0, dict(k="rect", x=0, y=top, w=W, h=band_bottom - top, fill=MAROON, line=None, lw=1, r=0,
                          dash=False))

    # --- authors
    y = put(s, M, band_bottom + 12, R - M, "Владислав Васильченко · Олег Гомбош · Юрій Бобас", size=32, bold=True)
    y = put(
        s, M, y + 4, R - M,
        "Український католицький університет · Факультет прикладних наук · Ментор: Марта Сумик",
        size=20, color=MUTED,
    )

    # --- hero: the same street, two ways
    hy = y + 18
    put(s, M, hy, 334, "Карта зверху", size=30, font=SERIF)
    put(s, R - 288, hy, 288, "Список учасників", size=30, font=SERIF)
    scene(s, M, hy + 44, "grid", cell=10, gap=2)
    scene(s, R - 288, hy + 44, "agents", cell=10, gap=2)
    cy = hy + 44 + 166 + 4
    put(s, M, cy, 334, "Клітинка зайнята або вільна", size=20, color=TEXT2)
    put(s, R - 288, cy, 288, "Кожен має свій запис", size=20, color=TEXT2)
    s.rect(W // 2 - 50, hy + 4, 100, 36, fill=TEXT, radius=18)
    s.text(W // 2 - 50, hy + 4, 100, 36, "проти", size=22, bold=True, color=CREAM, align="c", anchor="m")
    put(s, 390, hy + 42, 420, "Наскільки прогноз збігся з реальністю", size=20, color=MUTED, align="c")
    put(
        s, 390, hy + 68, 420,
        [{"runs": [("69,1 %", {"color": MAROON}), (" проти ", {"color": MUTED, "size": 24}),
                   ("68,1 %", {"color": SLATE})]}],
        size=40, font=SERIF, align="c",
    )
    put(s, 390, hy + 124, 420, "список учасників проти карти зверху", size=20, color=TEXT2, align="c")
    put(s, 390, hy + 152, 420, "Різниця мала, але стабільна", size=22, bold=True, align="c")
    body = cy + 26 + 10

    # ============================================================== column 1: abstract, data
    y = heading(s, C1, body, "Анотація")
    y = put(
        s, C1, y, CW,
        [
            {"runs": [("Задача. ", {"bold": True}),
                      ("Авто має знати, де за 3 секунди будуть інші машини й люди, щоб гальмувати вчасно. "
                       "Нейромережа (програма, що вчиться на прикладах) дивиться на 3 останні знімки й малює, що буде далі.", {})]},
            {"runs": [("Питання. ", {"bold": True}),
                      ("Як показати дорогу комп'ютеру: картою зверху чи списком учасників? Порівняли на однакових даних.", {})]},
            {"runs": [("Результат. ", {"bold": True}),
                      ("Список трохи точніший: 69,1 % проти 68,1 %.", {})]},
        ],
        size=22, gap=8,
    )
    y = heading(s, C1, y + 12, "Дані")
    y = put(
        s, C1, y, CW,
        "850 записаних поїздок авто в Бостоні й Сінгапурі. 700 для навчання, 150 нових для іспиту.",
        size=22,
    )
    y = heading(s, C1, y + 12, "Наш внесок")
    y = put(
        s, C1, y, CW,
        [
            {"runs": [("Наше: ", {"bold": True}),
                      ("нейромережі й порівняння.", {})]},
            {"runs": [("Готове: ", {"bold": True}),
                      ("дані [1], ідеї [2] і [3].", {})]},
        ],
        size=22, gap=8,
    )
    y = put(
        s, C1, y + 6, CW,
        [{"runs": [("Чому так: ", {"bold": True}),
                   ("карту зверху часто беруть в автономному водінні [5].", {})]}],
        size=20,
    )
    left_bottom = y

    # ============================================================== column 2: method
    y = heading(s, C2, body, "Метод")

    def box(x, y, w, h, label, fill=CARD, line=HAIR, color=TEXT, bold=False, size=20):
        s.rect(x, y, w, h, fill=fill, line=line, radius=10)
        s.text(x + 8, y, w - 16, h, label, size=size, color=color, bold=bold, align="c", anchor="m")

    def arrow(x, ya, yb, color=TEXT):
        s.line(x, ya, x, yb, color=color, lw=3)
        s.line(x - 7, yb - 9, x, yb, color=color, lw=3)
        s.line(x + 7, yb - 9, x, yb, color=color, lw=3)

    lw_ = (CW - 14) // 2
    xl, xr = C2, C2 + CW - lw_
    box(C2, y, CW, 56, "3 останні знімки + підказка за простим правилом «їде як їхав»")
    arrow(xl + lw_ // 2, y + 56, y + 76)
    arrow(xr + lw_ // 2, y + 56, y + 76)
    y += 78
    s.rect(xl, y, lw_, 34, fill=SLATE, radius=8)
    s.text(xl, y, lw_, 34, "Карта зверху", size=20, bold=True, color=CREAM, align="c", anchor="m")
    s.rect(xr, y, lw_, 34, fill=AMBER, radius=8)
    s.text(xr, y, lw_, 34, "Список", size=20, bold=True, color=TEXT, align="c", anchor="m")
    box(xl, y + 42, lw_, 70, "Сітка 200 × 200 клітинок по півметра")
    box(xr, y + 42, lw_, 70, "Запис про кожного, 16 сусідів, дорога")
    arrow(xl + lw_ // 2, y + 112, y + 130, SLATE)
    arrow(xr + lw_ // 2, y + 112, y + 130, AMBER_TEXT)
    box(xl, y + 132, lw_, 70, "Нейромережа виправляє підказку")
    box(xr, y + 132, lw_, 70, "Нейромережа виправляє положення")
    arrow(xl + lw_ // 2, y + 202, y + 222, SLATE)
    arrow(xr + lw_ // 2, y + 202, y + 222, AMBER_TEXT)
    y += 224
    box(C2, y, CW, 56, "Прогноз на 3 секунди порівнюємо з тим, що було насправді", fill=RAISED)
    y += 56 + 10
    y = heading(s, C2, y + 12, "Приклади")
    cw_, ch_, g_ = 82, 100, 6
    for j, lab in enumerate(["було", "сталося", "карта", "список"]):
        s.text(C2 + j * (cw_ + g_), y, cw_, 20, lab, size=17, bold=True, color=TEXT2, align="c")
    y += 22
    rows = [
        ("object_wins", "Список виграв: 31 % проти 6 %"),
        ("bev_wins", "Карта виграла: 27 % проти 6 %"),
    ]
    for folder, cap in rows:
        s.text(C2, y, CW, 20, cap, size=17, color=MUTED)
        y += 21
        for j, nm in enumerate(["1_past", "2_truth", "3_bev", "4_list"]):
            s.image(HERE / "examples" / folder / f"{nm}.png", C2 + j * (cw_ + g_), y, cw_, ch_)
            s.ops[-1]["fy"] = 0.4
        y += ch_ + 6
    y = put(
        s, C2, y, CW,
        "Темний: влучили. Світлий: зайве. Сірий: пропустили. З 281 сцени взято найкращу й найгіршу для списку.",
        size=17, color=MUTED,
    )
    ph_h = 0
    center_bottom = y + ph_h

    # ============================================================== column 3: results
    y = heading(s, C3, body, "Результати")
    y = put(s, C3, y, CW,
            "Збіг прогнозу з реальністю, %. Більше краще, 100 % це ідеал. Перевірка на 150 нових сценах.",
            size=18, color=MUTED)
    y += 6
    cols = [("Спосіб", 0, "l"), ("1 с", 170, "r"), ("2 с", 222, "r"), ("3 с", 274, "r"), ("разом", CW, "r")]
    for name, xe, al in cols:
        if al == "l":
            s.text(C3, y, 150, 26, name, size=18, color=MUTED)
        else:
            s.text(C3 + xe - 54, y, 54, 26, name, size=18, color=MUTED, align="r")
    y += 28
    s.line(C3, y, C3 + CW, y, color=TEXT, lw=1.5)
    rows = [
        ("Стоїть", "59,5", "51,2", "46,0", "52,2", False),
        ("Їде як їхав", "80,6", "64,4", "52,9", "66,0", False),
        ("Їде по дузі", "81,5", "66,2", "54,9", "67,5", False),
        ("Карта зверху", "81,2", "66,9", "56,3", "68,1", False),
        ("Список", "82,3", "68,2", "56,9", "69,1", True),
    ]
    for name, a, b, c, d, hot in rows:
        if hot:
            s.rect(C3 - 6, y + 2, CW + 12, 34, fill=AMBER_SOFT, radius=8)
        s.text(C3, y + 2, 140, 34, name, size=19, bold=hot, anchor="m")
        for (_, xe, _), v in zip(cols[1:], (a, b, c, d)):
            s.text(C3 + xe - 54, y + 2, 54, 34, v, size=19, bold=hot, align="r", anchor="m")
        y += 38
        s.line(C3, y, C3 + CW, y, color=HAIR)
    y = put(s, C3, y + 6, CW,
            "Перші три рядки це прості правила без навчання. Нейромережі мають їх перевершити.",
            size=18, color=MUTED)
    y = heading(s, C3, y + 12, "Висновок")
    y = put(
        s, C3, y, CW,
        [
            "Список трохи точніший за карту, приблизно на 1 пункт. Різниця стабільна: так вийшло на 150 "
            "сценах і в трьох повторах навчання списку.",
            "Сусіди важливі: без них перевага вдвічі менша.",
            {"runs": [("Межі: ", {"bold": True}),
                      ("дані ідеальні (хто де, розмітила людина), два міста, перевірка на записах, "
                       "а не на дорозі. Це не доказ безпеки.", {})]},
        ],
        size=22, gap=8,
    )
    right_bottom = y

    # ============================================================== footer
    print(f"column bottoms: left {left_bottom:.0f}, centre {center_bottom:.0f}, right {right_bottom:.0f}")
    fy = max(left_bottom, center_bottom, right_bottom) + 10
    s.line(M, fy, R, fy, color=HAIR, lw=2)
    y = put(s, M, fy + 12, 940, "Джерела", size=22, bold=True)
    y = put(
        s, M, y + 2, 940,
        [
            "[1] Caesar H. et al. nuScenes: A multimodal dataset for autonomous driving. CVPR 2020.",
            "[2] Ronneberger O., Fischer P., Brox T. U-Net: Convolutional networks for biomedical image "
            "segmentation. MICCAI 2015.",
            "[3] Gilmer J. et al. Neural message passing for quantum chemistry. ICML 2017.",
            "[4] Ha D., Schmidhuber J. World Models. arXiv:1803.10122, 2018.",
            "[5] Liu Z. et al. BEVFusion: Multi-task multi-sensor fusion. ICRA 2023.",
        ],
        size=18, color=TEXT2, gap=2,
    )
    y = put(
        s, M, y + 6, 940,
        "Код: github.com/Hombosh-dev/SkyNet. Подяки: GPU Kaggle.",
        size=18, color=MUTED,
    )
    qr = 112
    s.rect(R - qr - 16, fy + 12, qr + 16, qr + 16, fill="FFFFFF", line=HAIR, radius=8)
    s.image(HERE / "qr_repo.png", R - qr - 8, fy + 20, qr, qr)
    footer_bottom = max(y, fy + qr + 28)
    return s, footer_bottom


# ----------------------------------------------------------------------------- renderer


def _dash_line(d, x1, y1, x2, y2, col, w, step=16, on=10):
    length = max(((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5, 1)
    n = int(length // step) + 1
    for i in range(n):
        a = i * step / length
        b = min((i * step + on) / length, 1)
        d.line([x1 + (x2 - x1) * a, y1 + (y2 - y1) * a, x1 + (x2 - x1) * b, y1 + (y2 - y1) * b], fill=col, width=w)


def render(s):
    S = SCALE
    img = Image.new("RGB", (W * S, H * S), "#" + BG)
    d = ImageDraw.Draw(img)
    warnings = []
    for op in s.ops:
        k = op["k"]
        if k == "rect":
            x0, y0 = op["x"] * S, op["y"] * S
            x1, y1 = (op["x"] + op["w"]) * S - 1, (op["y"] + op["h"]) * S - 1
            fill = "#" + op["fill"] if op["fill"] else None
            outline = "#" + op["line"] if op["line"] else None
            width = max(1, round(op["lw"] * S))
            if op["dash"] and outline:
                for a, b in (((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)), ((x1, y1), (x0, y1)), ((x0, y1), (x0, y0))):
                    _dash_line(d, a[0], a[1], b[0], b[1], outline, width, step=16 * S // 2, on=10 * S // 2)
            elif op["r"]:
                d.rounded_rectangle([x0, y0, x1, y1], radius=op["r"] * S, fill=fill, outline=outline, width=width)
            else:
                d.rectangle([x0, y0, x1, y1], fill=fill, outline=outline, width=width)
        elif k == "line":
            col = "#" + op["color"]
            w = max(1, round(op["lw"] * S))
            pts = [op["x1"] * S, op["y1"] * S, op["x2"] * S, op["y2"] * S]
            if op["dash"]:
                _dash_line(d, *pts, col, w, step=16 * S // 2, on=10 * S // 2)
            else:
                d.line(pts, fill=col, width=w)
        elif k == "img":
            im = Image.open(op["path"]).convert("RGBA")
            flat = Image.new("RGBA", im.size, "#" + BG)
            im = Image.alpha_composite(flat, im).convert("RGB")
            iw, ih = im.size
            bw, bh = round(op["w"] * S), round(op["h"] * S)
            sc = max(bw / iw, bh / ih)
            im = im.resize((round(iw * sc), round(ih * sc)), Image.LANCZOS)
            left, top = (im.width - bw) // 2, round((im.height - bh) * op.get("fy", 0.5))
            img.paste(im.crop((left, top, left + bw, top + bh)), (round(op["x"] * S), round(op["y"] * S)))
        elif k == "text":
            y = op["y"] * S
            laid, total = [], 0
            for i, p in enumerate(op["paras"]):
                lines = _wrap(p, op["w"])
                laid.append((p, lines))
                total += len(lines) * p["size"] * LINE * S + (p["gap"] * S if i < len(op["paras"]) - 1 else 0)
            if total > op["h"] * S + 2:
                first = op["paras"][0]["runs"][0][0][:36]
                warnings.append(f"text overflows its box by {(total - op['h'] * S) / S:.0f} units ({first!r})")
            if op["anchor"] == "m":
                y += (op["h"] * S - total) / 2
            for i, (p, lines) in enumerate(laid):
                for words, width in lines:
                    x = op["x"] * S
                    if op["align"] == "c":
                        x += (op["w"] * S - width) / 2
                    elif op["align"] == "r":
                        x += op["w"] * S - width
                    for word, f, col in words:
                        d.text((x, y), word, font=f, fill="#" + col)
                        x += f.getlength(word) + f.getlength(" ")
                    y += p["size"] * LINE * S
                if i < len(laid) - 1:
                    y += p["gap"] * S
    return img, warnings


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--png", type=Path, default=None, help="also save the page as a PNG")
    args = ap.parse_args()
    s, bottom = build()
    print(f"content ends at y={bottom:.0f} of {H}")
    if bottom > H - 24:
        print(f"WARNING: content runs past the page by {bottom - (H - 24):.0f} units")
    img, warnings = render(s)
    for w in warnings:
        print("WARNING", w)
    img.save(args.out, "PDF", resolution=DPI, quality=95)
    if args.png:
        img.save(args.png)
    print(f"wrote {args.out} ({img.width} x {img.height} px, {DPI:.0f} dpi)")


if __name__ == "__main__":
    main()
