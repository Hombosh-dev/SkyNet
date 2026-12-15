"""Build the final poster: docs/poster/poster.pdf (A2, portrait, 420 x 594 mm).

Run from the repository root:

    python docs/poster/build_poster.py                  # writes poster.pdf
    python docs/poster/build_poster.py --png poster.png # also keeps a PNG of the page

Needs ``Pillow`` only. The poster is drawn at 290 dpi in Fira Sans (fonts/) and saved
as a PDF page of exactly 420 x 594 mm. Every number comes from ``README.md`` and
``results/bev_trainval_findings.md`` (trainval run on Kaggle, seed study with seeds 42, 43, 44).
``qr_repo.png`` is made by ``make_qr.swift``.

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


def heading(s, x, y, label, color=TEXT, w=CW):
    s.rect(x, y + 4, 7, 34, fill=AMBER)
    return put(s, x + 20, y, w - 20, label, size=34, font=SERIF, color=color) + 10


# ----------------------------------------------------------------------------- the poster


def build():
    s = Slide()
    cx = W // 2

    def box(x, y, w, h, label, fill=CARD, line=HAIR, color=TEXT, bold=False, size=19):
        s.rect(x, y, w, h, fill=fill, line=line, radius=10)
        s.text(x + 8, y + 4, w - 16, h - 8, label, size=size, color=color, bold=bold, align="c", anchor="m")

    def arrow(x1, x2, y, color=TEXT2):
        s.line(x1, y, x2, y, color=color, lw=2.2)
        s.line(x2 - 8, y - 6, x2, y, color=color, lw=2.2)
        s.line(x2 - 8, y + 6, x2, y, color=color, lw=2.2)

    # --- top strip: official logos on a plain background (brandbook: UCU left, faculty right)
    s.image(HERE / "logos" / "ucu-logo.png", M, 8, 178, 70)
    s.image(HERE / "logos" / "faculty-logo.png", R - 82, 8, 82, 70)
    put(s, 300, 30, 600, "Курс «Штучний інтелект» · семестровий проєкт · 2026", size=20, color=MUTED, align="c")

    # --- title band
    top = 86
    n0 = len(s.ops)
    for i in range(3):
        s.rect(M + i * 36, top + 22, 26, 5, fill=AMBER)
    y = put(s, M, top + 36, R - M, "Що буде на дорозі за 3 секунди?", size=70, font=SERIF, color=CREAM)
    y = put(s, M, y + 4, R - M, "Як навчити комп'ютер передбачати, куди поїдуть машини й підуть люди",
            size=26, color=CREAM)
    band_bottom = y + 18
    s.ops.insert(n0, dict(k="rect", x=0, y=top, w=W, h=band_bottom - top, fill=MAROON, line=None, lw=1, r=0,
                          dash=False))

    # --- authors
    y = put(s, M, band_bottom + 12, R - M, "Владислав Васильченко · Олег Гомбош · Юрій Бобас", size=30, bold=True)
    y = put(s, M, y + 2, R - M,
            "Український католицький університет · Факультет прикладних наук · Ментор: Марта Сумик",
            size=19, color=MUTED)

    y = put(s, M, y + 6, R - M,
            [{"runs": [("Анотація. ", {"bold": True}),
                       ("Авто має знати, де за 3 секунди будуть інші машини й люди, щоб гальмувати вчасно. "
                        "Ми навчили дві нейромережі: вони дивляться на 3 останні знімки дороги й малюють, що буде далі. "
                        "Порівняли на однакових даних два способи показати дорогу: картою зверху чи списком учасників.", {})]}],
            size=19, color=TEXT2)

    # --- the one thing to remember
    ty = y + 18
    s.rect(M, ty, R - M, 106, fill=RAISED, radius=16)
    put(s, M + 24, ty + 10, 560, "Наскільки прогноз збігся з реальністю (більше краще)", size=18, color=MUTED)
    put(s, M + 24, ty + 28, 250,
        [{"runs": [("69,1 %", {"color": MAROON})]}], size=56, font=SERIF)
    put(s, M + 258, ty + 48, 80, "проти", size=24, color=MUTED, align="c")
    put(s, M + 345, ty + 28, 250,
        [{"runs": [("68,1 %", {"color": SLATE})]}], size=56, font=SERIF)
    put(s, M + 24, ty + 84, 250, "список учасників", size=17, color=TEXT2)
    put(s, M + 345, ty + 84, 250, "карта зверху", size=17, color=TEXT2)
    put(s, 700, ty + 16, R - 700 - 24,
        [{"runs": [("Список трохи точніший. ", {"bold": True}),
                   ("Різниця мала, але стабільна: так вийшло на 150 нових сценах і в трьох повторах.", {})]}],
        size=22, anchor="m")
    s.ops[-1]["h"] = 80

    # --- examples: the biggest picture on the poster
    y = heading(s, M, ty + 106 + 12, "Так це виглядає")
    put(s, 330, y - 34, R - 330, "Вид згори, вперед угору. Прямокутник це машина чи людина, бежеве це дорога.",
        size=17, color=TEXT2, align="r")
    y -= 14
    pw, gp, ph_ = 262, 13, 104
    y += 6
    labels = ["було", "сталося через 3 с", "прогноз: карта зверху", "прогноз: список"]
    for j, lab in enumerate(labels):
        put(s, M + j * (pw + gp), y, pw, lab, size=19, bold=True, color=TEXT2, align="c")
    y += 28
    rows = [("object_wins", "Тут список виграв: 31 % проти 6 %"), ("bev_wins", "Тут карта виграла: 27 % проти 6 %")]
    for folder, cap in rows:
        fyv = 0.4 if folder == "object_wins" else 0.23
        put(s, M, y, R - M, cap, size=20, bold=True)
        y += 26
        for j, nm in enumerate(["1_past", "2_truth", "3_bev", "4_list"]):
            s.image(HERE / "examples" / folder / f"{nm}.png", M + j * (pw + gp), y, pw, ph_)
            s.ops[-1]["fy"] = fyv
            s.ops[-1]["zoom"] = 1.15
            s.ops[-1]["sharp"] = True
        y += ph_ + 8
    lx = M
    for col, lab in (("B06A00", "прогноз влучив"), ("F0B646", "зайве"), ("9A948B", "пропущено"),
                     ("1D1A16", "що сталося")):
        s.rect(lx, y + 4, 16, 16, fill=col, radius=3)
        put(s, lx + 24, y, 200, lab, size=18, color=TEXT2)
        lx += 24 + int(len(lab) * 10.5) + 34
    put(s, 690, y, R - 690, "Найкращий і найгірший з 281 для списку", size=18, color=MUTED, align="r")
    y += 34

    # --- method: one picture from input to output, with what sets the two ways apart
    y = heading(s, M, y + 8, "Чим карта відрізняється від списку", w=900)
    my = y + 4
    lane_h, lane_gap = 92, 8
    total_h = 2 * lane_h + lane_gap
    lx0, lw = M + 176, 740
    box(M, my, 150, total_h, "3 останні знімки дороги + проста підказка «їде як їхав»", size=17)
    arrow(M + 154, M + 174, my + total_h // 2)
    lanes = (
        ("grid", "Карта зверху", SLATE,
         "Дорога як картинка з 200 × 200 клітинок: кожна зайнята чи вільна.",
         "один формат для всього на дорозі; для картинок є готові методи [2].",
         "нейромережа сама вгадує, які клітинки належать одній машині."),
        ("agents", "Список учасників", AMBER_TEXT,
         "Кожен учасник окремо: де він, куди їде, і його сусіди (інші учасники поруч, до 16).",
         "бачить, що роблять сусіди, тому краще вгадує рух кожного.",
         "потрібен готовий список; у справжньому авто його дав би детектор."),
    )
    for k, (mode, name, colr, what, pro, con) in enumerate(lanes):
        ly = my + k * (lane_h + lane_gap)
        s.rect(lx0, ly, lw, lane_h, fill=CARD, line=HAIR, radius=10)
        scene(s, lx0 + 12, ly + 4, mode, cell=5, gap=1, labels=False)
        ty_ = put(s, lx0 + 172, ly + 8, lw - 184,
                  [{"runs": [(name + ". ", {"bold": True, "color": colr}), (what, {})]}],
                  size=16, color=TEXT2)
        put(s, lx0 + 172, ty_ + 3, lw - 184,
            [{"runs": [("+ ", {"bold": True, "color": "2F7D32"}), (pro, {})]},
             {"runs": [("− ", {"bold": True, "color": "B3261E"}), (con, {})]}],
            size=16, color=TEXT, gap=2)
    arrow(lx0 + lw + 4, lx0 + lw + 20, my + total_h // 2)
    box(lx0 + lw + 24, my, R - (lx0 + lw + 24), total_h,
        "нейромережа виправляє підказку, прогноз на 3 с порівнюємо з тим, що було", fill=RAISED, size=15)
    y = put(
        s, M, my + total_h + 10, R - M,
        [{"runs": [("Дані: ", {"bold": True}),
                   ("850 записаних поїздок авто (Бостон, Сінгапур): 700 для навчання, 150 нових для іспиту, ще 50 для налаштувань. ", {}),
                   ("Наше: ", {"bold": True}), ("обидві нейромережі й порівняння. ", {}),
                   ("Готове: ", {"bold": True}), ("дані [1], ідеї [2], [3], [5]. ", {}),
                   ("Чому так: ", {"bold": True}),
                   ("нейромережа лише виправляє просту підказку, а не вгадує з нуля; карту зверху часто беруть в автономному водінні [5].", {})]}],
        size=18,
    ) + 10

    # --- results: a table whose rows carry their own bars
    y = heading(s, M, y, "Результати")
    tw = 700
    y = put(s, M, y - 4, tw, "Збіг прогнозу з реальністю, %, більше краще. 150 нових сцен. Смужка від 50 %.", size=17, color=MUTED)
    y += 4
    nx, bx, bw_ = M, M + 168, 250
    cols = [("1 с", M + tw - 168), ("2 с", M + tw - 112), ("3 с", M + tw - 56)]
    s.text(nx, y, 160, 24, "Спосіб", size=17, color=MUTED)
    s.text(bx, y, bw_ + 60, 24, "Середнє", size=17, color=MUTED)
    for lab, xe in cols:
        s.text(xe - 54, y, 54, 24, lab, size=17, color=MUTED, align="r")
    y += 26
    s.line(M, y, M + tw, y, color=TEXT, lw=1.5)
    data = [
        ("Стоїть", 52.2, ("59,5", "51,2", "46,0"), GREY, "52,2"),
        ("Їде як їхав", 66.0, ("80,6", "64,4", "52,9"), GREY, "66,0"),
        ("Їде по дузі", 67.5, ("81,5", "66,2", "54,9"), GREY, "67,5"),
        ("Карта зверху", 68.1, ("81,2", "66,9", "56,3"), SLATE, "68,1"),
        ("Список", 69.1, ("82,3", "68,2", "56,9"), AMBER, "69,1"),
    ]
    rh = 27
    for name, avg, vals, colr, lab in data:
        hot = name == "Список"
        if hot:
            s.rect(M - 8, y + 2, tw + 16, rh - 2, fill=AMBER_SOFT, radius=8)
        s.text(nx, y + 2, 160, rh - 2, name, size=19, bold=hot, anchor="m")
        wbar = max(4, (avg - 50) / 20 * bw_)
        s.rect(bx, y + 9, wbar, rh - 18, fill=colr, radius=3)
        s.text(bx + wbar + 8, y + 2, 70, rh - 2, lab, size=19, bold=True, anchor="m")
        for v, (_, xe) in zip(vals, cols):
            s.text(xe - 54, y + 2, 54, rh - 2, v, size=19, bold=hot, align="r", anchor="m")
        y += rh
        s.line(M, y, M + tw, y, color=HAIR)
    put(s, M, y + 6, tw, "Перші три рядки це прості правила без навчання. Нейромережі мають їх перевершити.",
        size=17, color=MUTED)
    table_bottom = y + 6 + 40
    # conclusions next to the table
    rx = M + tw + 36
    ry = put(s, rx, table_bottom - 40 - 26 * rh // 36 * 0 - 218, R - rx, "Висновок", size=26, font=SERIF)
    ry = put(
        s, rx, ry + 2, R - rx,
        [
            "Список на 1 пункт точніший за карту. Сусіди (інші учасники поруч) важливі: без них перевага вдвічі менша.",
            {"runs": [("Межі: ", {"bold": True}),
                      ("дані ідеальні (хто де, розмітила людина), два міста, перевірка на записах, "
                       "а не на дорозі. Це не доказ безпеки.", {})]},
        ],
        size=19, gap=8,
    )
    fy = max(table_bottom, ry) + 8

    # --- footer
    print(f"content above the footer ends at {fy:.0f}")
    s.line(M, fy, R, fy, color=HAIR, lw=2)
    y = put(s, M, fy + 10, 300, "Джерела", size=20, bold=True)
    put(s, 420, fy + 14, R - 420 - 130, "Код: github.com/Hombosh-dev/SkyNet. Подяки: GPU Kaggle.", size=16, color=MUTED, align="r")
    y = put(
        s, M, y + 2, 930,
        [
            "[1] Caesar H. et al. nuScenes: A multimodal dataset for autonomous driving. CVPR 2020.",
            "[2] Ronneberger O., Fischer P., Brox T. U-Net: Convolutional networks for biomedical image segmentation. MICCAI 2015.",
            "[3] Gilmer J. et al. Neural message passing for quantum chemistry. ICML 2017.",
            "[4] Ha D., Schmidhuber J. World Models. arXiv:1803.10122, 2018.",
            "[5] Liu Z. et al. BEVFusion: Multi-task multi-sensor fusion. ICRA 2023.",
        ],
        size=15, color=TEXT2, gap=1,
    )
    qr = 104
    s.rect(R - qr - 14, fy + 10, qr + 14, qr + 14, fill="FFFFFF", line=HAIR, radius=8)
    s.image(HERE / "qr_repo.png", R - qr - 7, fy + 17, qr, qr)
    footer_bottom = max(y, fy + qr + 26)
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
            sc = max(bw / iw, bh / ih) * op.get("zoom", 1)
            im = im.resize((round(iw * sc), round(ih * sc)), Image.NEAREST if op.get("sharp") else Image.LANCZOS)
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
