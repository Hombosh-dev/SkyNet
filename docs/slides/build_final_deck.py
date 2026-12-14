"""Build the final-defense deck: Final_Presentation_Vasylchenko_Hombosh_Bobas.pptx.

Run from the repository root:

    python docs/slides/build_final_deck.py                 # writes the .pptx
    python docs/slides/build_final_deck.py --preview DIR   # also writes one PNG per slide

Needs ``python-pptx`` and ``Pillow``. The PNG preview is drawn by this script itself (Arial and
Georgia from the system fonts), so slides can be checked without PowerPoint. It is a close
approximation, not a pixel match of PowerPoint.

Every number comes from ``results/bev_trainval_findings.md`` and the README (trainval run on
Kaggle, seed study with seeds 42, 43, 44). Dashed boxes labelled "Вставити:" are places the team
still has to fill in. The talk track is in the speaker notes of each slide.

Layout is on a 1280 x 720 px canvas (13.333 x 7.5 in), spacing in steps of 4 px.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.dml import MSO_LINE
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Pt

HERE = Path(__file__).resolve().parent
FIGURES = HERE / "figures"
OUT = HERE / "Final_Presentation_Vasylchenko_Hombosh_Bobas.pptx"

W, H = 1280, 720
PX = 9525  # EMU per px

# Warm neutral ramp, one accent (road-marking amber), one cool ink for the BEV side.
BG = "F7F4EE"
CARD = "FDFBF7"
RAISED = "EFE9DF"
HAIR = "E2DACB"
TEXT = "1F1B16"
TEXT2 = "5E554A"
MUTED = "6F665A"
AMBER = "E39B1A"
AMBER_SOFT = "F6E2B8"
AMBER_TEXT = "8A5200"
SLATE = "3E4A5C"
SLATE_SOFT = "C9CFD8"
GREY = "C9C0B0"

SANS = "Arial"
SERIF = "Georgia"
MONO = "Courier New"

FONT_FILES = {
    (SANS, False): "/System/Library/Fonts/Supplemental/Arial.ttf",
    (SANS, True): "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    (SERIF, False): "/System/Library/Fonts/Supplemental/Georgia.ttf",
    (SERIF, True): "/System/Library/Fonts/Supplemental/Georgia Bold.ttf",
    (MONO, False): "/System/Library/Fonts/Supplemental/Courier New.ttf",
    (MONO, True): "/System/Library/Fonts/Supplemental/Courier New Bold.ttf",
}
LINE = 1.15  # line height, in font sizes, used by the preview


# ----------------------------------------------------------------------------- slide model


class Slide:
    def __init__(self, notes=""):
        self.ops = []
        self.notes = notes

    def rect(self, x, y, w, h, fill=None, line=None, lw=1, radius=0, dash=False):
        self.ops.append(dict(k="rect", x=x, y=y, w=w, h=h, fill=fill, line=line, lw=lw, r=radius, dash=dash))

    def line(self, x1, y1, x2, y2, color=HAIR, lw=1, dash=False):
        self.ops.append(dict(k="line", x1=x1, y1=y1, x2=x2, y2=y2, color=color, lw=lw, dash=dash))

    def image(self, path, x, y, w, h):
        self.ops.append(dict(k="img", path=str(path), x=x, y=y, w=w, h=h))

    def text(self, x, y, w, h, paras, size=22, color=TEXT, font=SANS, bold=False, align="l", anchor="t", gap=0):
        """paras: str, or list of str / dict(text|runs, size, color, bold, font, gap)."""
        if isinstance(paras, str):
            paras = [paras]
        out = []
        for p in paras:
            if isinstance(p, str):
                p = {"text": p}
            runs = p.get("runs") or [(p["text"], {})]
            out.append(
                dict(
                    runs=runs,
                    size=p.get("size", size),
                    color=p.get("color", color),
                    font=p.get("font", font),
                    bold=p.get("bold", bold),
                    gap=p.get("gap", gap),
                )
            )
        self.ops.append(dict(k="text", x=x, y=y, w=w, h=h, paras=out, align=align, anchor=anchor))

    def placeholder(self, x, y, w, h, label, hint=""):
        self.rect(x, y, w, h, fill=None, line=AMBER_TEXT, lw=2, radius=8, dash=True)
        paras = [{"text": label, "bold": True, "color": AMBER_TEXT, "size": 20}]
        if hint:
            paras.append({"text": hint, "color": MUTED, "size": 16, "gap": 0})
        self.text(x + 16, y + 8, w - 32, h - 16, paras, align="c", anchor="m")


# ----------------------------------------------------------------------------- shared pieces

SCENE = [
    "..........===...........",
    "..........===...........",
    "..........=C=...........",
    "..........=C=...........",
    ".......P..=C=...........",
    "..........===...........",
    "===============CCC======",
    "===EEE==================",
    "===================CCC==",
    "..........===...........",
    "..........===..P........",
    "..........===...........",
    "..........===...........",
    "..........===...........",
]
# agents of SCENE as (id, first col, last col, first row, last row)
AGENTS = [
    (1, 3, 5, 7, 7),
    (2, 11, 11, 2, 4),
    (3, 7, 7, 4, 4),
    (4, 15, 17, 6, 6),
    (5, 19, 21, 8, 8),
    (6, 15, 15, 10, 10),
]
NEIGHBOURS = [(1, 2), (1, 3), (1, 4), (4, 5), (4, 6)]


def scene(s, x, y, mode, cell=20, gap=2):
    """The same street twice: as a raster of cells (mode 'grid') or as agents (mode 'agents')."""
    step = cell + gap
    for r, row in enumerate(SCENE):
        for c, ch in enumerate(row):
            fill = "F3EEE4" if ch == "." else "DDD3C0"
            if mode == "grid" and ch in "CPE":
                fill = TEXT if ch == "E" else SLATE
            s.rect(x + c * step, y + r * step, cell, cell, fill=fill, radius=3)
    if mode == "agents":
        centre = {}
        for i, c0, c1, r0, r1 in AGENTS:
            centre[i] = (x + (c0 + c1 + 1) * step / 2 - gap / 2, y + (r0 + r1 + 1) * step / 2 - gap / 2)
        for a, b in NEIGHBOURS:
            s.line(*centre[a], *centre[b], color=AMBER_TEXT, lw=2, dash=True)
        for i, c0, c1, r0, r1 in AGENTS:
            bx, by = x + c0 * step, y + r0 * step
            bw, bh = (c1 - c0) * step + cell, (r1 - r0) * step + cell
            s.rect(bx, by, bw, bh, fill=AMBER, line=TEXT, lw=1, radius=3)
            s.text(bx, by, bw, bh, str(i), size=14, bold=True, align="c", anchor="m")
    return (SCENE and len(SCENE[0]) * step - gap, len(SCENE) * step - gap)


def frame(s, title, n, total, notes=None):
    for i in range(3):
        s.rect(64 + i * 32, 44, 24, 4, fill=AMBER)
    s.text(64, 64, 1152, 100, title, size=38, font=SERIF)
    s.text(64, 676, 700, 20, "SkyNet · world model для автономного водіння", size=14, color=MUTED)
    s.text(1052, 676, 164, 20, f"{n} / {total}", size=14, color=MUTED, align="r")


# ----------------------------------------------------------------------------- slides


def build():
    slides = []
    TOTAL = 16

    # 1 ---------------------------------------------------------------- title
    s = Slide(
        "Хто доповідає: [вписати]. Одне речення про задачу, без подробиць: порівнюємо два способи, "
        "якими модель може «бачити» дорогу, коли передбачає рух на 3 секунди вперед. Далі пояснюємо, "
        "що це за способи, і показуємо, який точніший."
    )
    for i in range(3):
        s.rect(64 + i * 32, 80, 24, 4, fill=AMBER)
    s.text(
        64, 112, 620, 260,
        "Яке подання сцени краще для world model: карта зверху чи список учасників?",
        size=44, font=SERIF,
    )
    s.text(
        64, 316, 600, 100,
        "Порівняння двох моделей, які передбачають рух на дорозі на 3 секунди вперед. Дані nuScenes.",
        size=22, color=TEXT2,
    )
    s.text(
        64, 548, 600, 80,
        [
            {"text": "Васильченко, Гомбош, Бобас", "color": TEXT},
            {"text": "Курс «Штучний інтелект», УКУ · 16 грудня 2026", "color": MUTED, "size": 18},
        ],
        size=20, gap=4,
    )
    scene(s, 728, 156, "grid", cell=20, gap=2)
    s.text(728, 480, 480, 40, "Сцена як сітка клітинок. Темні клітинки зайняті іншими автомобілями й людьми.",
           size=16, color=MUTED)
    slides.append(s)

    # 2 ---------------------------------------------------------------- hook
    s = Slide(
        "Покажіть кадр і дайте пів хвилини подивитися. Запитайте залу: куди піде чоловік? Це і є "
        "прогнозування. Людина робить його не замислюючись. Автономному авто потрібна модель, яка "
        "вміє те саме, і така модель називається world model."
    )
    frame(s, "Ви дивитесь на кадр і вже знаєте, що буде за три секунди", 2, TOTAL)
    s.image(FIGURES / "cam_front_sample.jpg", 64, 196, 640, 360)
    s.text(64, 568, 640, 44, "Кадр передньої камери з nuScenes (CC BY-NC-SA 4.0)", size=16, color=MUTED)
    s.text(
        752, 196, 464, 400,
        [
            "Чоловік іде через парковку, праворуч стоять авто. Ви майже напевно знаєте, куди він дійде.",
            "Водій робить такі прогнози постійно й не помічає цього.",
            "Автономному автомобілю потрібна модель, яка вміє те саме. Її називають world model.",
        ],
        size=24, gap=20,
    )
    slides.append(s)

    # 3 ---------------------------------------------------------------- what is a world model
    s = Slide(
        "Покажіть схему зліва направо. Підкресліть: ми не керуємо авто й не будуємо маршрут, лише "
        "передбачаємо, де будуть інші. Горизонти 1, 2 і 3 секунди нам потрібні далі, у метриках."
    )
    frame(s, "World model передбачає, як зміниться сцена", 3, TOTAL)
    for i, (head, body, fill, tc) in enumerate(
        [
            ("Минуле", "3 кадри сцени: де хто стояв і куди рухався", CARD, TEXT),
            ("Модель", "Вчиться на записаних поїздках", AMBER_SOFT, TEXT),
            ("Майбутнє", "6 кадрів: через 0,5 с, 1 с, 1,5 с ... до 3 с", CARD, TEXT),
        ]
    ):
        x = 64 + i * 400
        s.rect(x, 200, 352, 168, fill=fill, line=HAIR, radius=16)
        s.text(x + 24, 220, 304, 36, head, size=28, font=SERIF, color=tc)
        s.text(x + 24, 272, 304, 80, body, size=20, color=TEXT2)
        if i < 2:
            s.line(x + 360, 284, x + 392, 284, color=TEXT, lw=3)
            s.line(x + 380, 274, x + 392, 284, color=TEXT, lw=3)
            s.line(x + 380, 294, x + 392, 284, color=TEXT, lw=3)
    s.text(
        64, 412, 1100, 200,
        [
            "Ми не керуємо автомобілем і не будуємо маршрут.",
            "Модель передбачає, де через 1, 2 і 3 секунди будуть інші машини, велосипедисти й пішоходи.",
            "Перевіряємо на записаних даних: порівнюємо прогноз з тим, що сталося насправді.",
        ],
        size=24, gap=16,
    )
    slides.append(s)

    # 4 ---------------------------------------------------------------- BEV
    s = Slide(
        "Перше подання. Поясніть картинку: це та сама вулиця, але з висоти, на сітці. У реальній моделі "
        "сітка 200 на 200 клітинок по півметра, тобто 100 на 100 метрів навколо авто. Модель отримує "
        "три минулі картинки й малює шість майбутніх. Підкресліть: вона не починає з нуля, а виправляє "
        "прогноз простої фізики (про фізику на наступних слайдах)."
    )
    frame(s, "BEV: сцена як картинка зверху", 4, TOTAL)
    scene(s, 64, 196, "grid")
    s.text(64, 520, 520, 48, "Та сама вулиця на сітці (спрощено: у моделі 200 × 200 клітинок)", size=16, color=MUTED)
    s.text(
        640, 196, 576, 440,
        [
            "Беремо квадрат 100 × 100 м навколо авто й ділимо на клітинки по 0,5 м. Клітинка або зайнята, або вільна.",
            "На вході 3 минулі картинки, прогноз за простою фізикою і карта проїжджої частини. "
            "На виході 6 картинок майбутнього.",
            "Модель U-Net дописує поправку до фізичного прогнозу й вчиться збігатися з правдою за площею.",
        ],
        size=22, gap=18,
    )
    slides.append(s)

    # 5 ---------------------------------------------------------------- object-centric
    s = Slide(
        "Друге подання, та сама вулиця. Тепер кожен учасник це окремий запис. Пунктир показує, хто кого "
        "«бачить»: кожен дивиться на 16 найближчих сусідів. Далі модель дає поправку до положення кожного, "
        "а прямокутники малюємо на тій самій сітці, що й у BEV, щоб метрики були однакові."
    )
    frame(s, "Об'єктне подання: сцена як список учасників", 5, TOTAL)
    scene(s, 64, 196, "agents")
    s.text(64, 520, 520, 48, "Жовті прямокутники це записи в списку, пунктир це зв'язок із сусідом", size=16, color=MUTED)
    s.text(
        640, 196, 576, 440,
        [
            "Кожен автомобіль, пішохід чи велосипедист це окремий запис: позиція, швидкість, поворот, "
            "розмір і історія за 3 кадри.",
            "Запис дивиться на 16 найближчих сусідів, тож модель бачить, що машина попереду гальмує. "
            "Дорогу перед собою вона бачить як сітку з 8 × 7 точок.",
            "На виході поправка до положення кожного учасника. Прямокутники малюємо на тій самій сітці, що й у BEV, "
            "тому метрики однакові.",
        ],
        size=22, gap=18,
    )
    slides.append(s)

    # 6 ---------------------------------------------------------------- physics baselines
    s = Slide(
        "Це важливий слайд для розуміння результатів. Обидві моделі не вгадують майбутнє з нуля, вони "
        "виправляють прогноз простої фізики. До навчання вони дорівнюють фізиці. Тому фізика це "
        "нижня планка, і перемога над нею теж має бути статистично підтверджена."
    )
    frame(s, "Обидві моделі починають із простої фізики", 6, TOTAL)
    rows = [
        ("Стоїть на місці", "persistence", "0,522"),
        ("Їде з тією ж швидкістю", "constant velocity", "0,660"),
        ("Їде по дузі, нерухомі стоять", "constant turn", "0,675"),
    ]
    for i, (name, tag, val) in enumerate(rows):
        y = 200 + i * 112
        s.rect(64, y, 700, 96, fill=CARD, line=HAIR, radius=12)
        s.text(88, y + 20, 440, 32, name, size=24)
        s.text(88, y + 56, 440, 24, tag, size=16, color=MUTED, font=MONO)
        s.text(560, y, 180, 96, val, size=32, font=SERIF, align="r", anchor="m")
    s.text(64, 528, 700, 24, "IoU, середнє за 1, 2 і 3 с, сцени перевірки", size=16, color=MUTED)
    s.text(
        812, 200, 404, 400,
        [
            "Це нижня планка. Модель має сенс, лише якщо вона краща за фізику.",
            "Обидві наші моделі видають поправку до прогнозу «їде по дузі». До навчання вони йому рівні.",
        ],
        size=22, gap=18,
    )
    slides.append(s)

    # 7 ---------------------------------------------------------------- data and IoU
    s = Slide(
        "Поясніть IoU на малюнку: що спільне поділити на все, що зайнято хоча б одним. Це просто. "
        "Дані: 850 сцен nuScenes, 700 вчимо, 150 перевіряємо, модель їх не бачила. Різницю між моделями "
        "перевіряємо bootstrap-ом за сценами, а не за кадрами, бо кадри однієї сцени схожі між собою."
    )
    frame(s, "Як міряємо: дані та метрика IoU", 7, TOTAL)
    s.text(
        64, 196, 560, 400,
        [
            "nuScenes: 850 сцен із Бостона й Сінгапуру. 700 для навчання, 150 для перевірки (4 819 вікон). "
            "Моделі цих 150 сцен не бачили.",
            "Метрика IoU: скільки клітинок прогноз і правда займають разом, поділене на всі, що зайняті бодай одним. "
            "Ми рахуємо її через 1, 2 і 3 секунди.",
            "Різницю між моделями перевіряємо парним bootstrap за сценами: 2 000 разів перемальовуємо 150 сцен.",
        ],
        size=22, gap=18,
    )
    s.rect(700, 204, 220, 160, fill=None, line=SLATE, lw=3)  # truth
    s.rect(800, 264, 220, 160, fill=AMBER_SOFT, line=AMBER_TEXT, lw=3)  # prediction
    s.rect(800, 264, 120, 100, fill=AMBER, line=None)
    s.text(700, 372, 100, 24, "правда", size=16, color=SLATE)
    s.text(1032, 332, 150, 24, "прогноз", size=16, color=AMBER_TEXT)
    s.text(700, 456, 516, 40, "IoU = жовта спільна частина / вся площа обох фігур", size=20, color=TEXT)
    s.text(700, 496, 516, 56, "1 означає ідеальний збіг, 0 означає, що спільного немає", size=18, color=MUTED)
    slides.append(s)

    # 8 ---------------------------------------------------------------- main result
    s = Slide(
        "Головний результат. Читайте вісь: від 0,50 до 0,70, вона не з нуля, тому різниця здається "
        "більшою. Об'єктна модель найвища. Різниця з BEV 0,010 IoU, інтервал від 0,007 до 0,013, "
        "тобто це не шум. Одразу чесно скажіть: фізика вже дає 0,675, тому простір невеликий."
    )
    frame(s, "Об'єктна модель точніша за BEV на 0,010 IoU", 8, TOTAL)
    methods = [
        ("Стоїть на місці", 0.522, GREY),
        ("Постійна швидкість", 0.660, GREY),
        ("Їде по дузі", 0.675, GREY),
        ("BEV-модель", 0.681, SLATE),
        ("Об'єктна модель", 0.691, AMBER),
    ]
    px0, px1, lo, hi = 360, 800, 0.50, 0.70

    def xv(v):
        return px0 + (v - lo) / (hi - lo) * (px1 - px0)

    for v in (0.50, 0.55, 0.60, 0.65, 0.70):
        s.line(xv(v), 196, xv(v), 520, color=HAIR, lw=1)
        s.text(xv(v) - 30, 528, 60, 20, f"{v:.2f}".replace(".", ","), size=14, color=MUTED, align="c")
    for i, (name, val, col) in enumerate(methods):
        cy = 224 + i * 64
        bold = col == AMBER
        s.text(64, cy - 16, 280, 32, name, size=22, bold=bold, anchor="m")
        s.rect(xv(val) - 12, cy - 12, 24, 24, fill=col, radius=12)
        s.text(xv(val) + 20, cy - 14, 80, 28, f"{val:.3f}".replace(".", ","), size=20, bold=bold, anchor="m")
    s.text(360, 556, 440, 24, "IoU, середнє за 1, 2 і 3 с, 150 сцен перевірки", size=16, color=MUTED)
    s.rect(868, 196, 348, 292, fill=CARD, line=HAIR, radius=16)
    s.text(892, 216, 300, 100, "+0,010", size=64, font=SERIF)
    s.text(
        892, 316, 300, 220,
        [
            "IoU, об'єктна модель проти BEV",
            {"text": "95% інтервал: від +0,007 до +0,013", "color": TEXT2, "size": 18},
            {"text": "Фізика вже дає 0,675, тож місця для виграшу мало", "color": TEXT2, "size": 18},
        ],
        size=20, gap=12,
    )
    slides.append(s)

    # 9 ---------------------------------------------------------------- by horizon
    s = Slide(
        "Покажіть таблицю: у кожному рядку об'єктна модель найкраща. Окремо: помилка позиції агента "
        "на 3 секундах зменшилась із 0,37 до 0,29 метра відносно фізики, це 22%. ADE це середня "
        "відстань між прогнозованою й справжньою позицією, FDE це та сама відстань в останній момент."
    )
    frame(s, "Об'єктна модель краща за BEV на кожному горизонті", 9, TOTAL)
    cols = [("Горизонт", 160), ("Їде по дузі", 170), ("BEV", 170), ("Об'єктна", 170)]
    data = [
        ("1 с", "0,815", "0,812", "0,823"),
        ("2 с", "0,662", "0,669", "0,682"),
        ("3 с", "0,549", "0,563", "0,569"),
    ]
    cx = 64
    xs = []
    for name, w in cols:
        xs.append((cx, w))
        s.text(cx, 200, w, 28, name, size=18, color=MUTED, align="l" if cx == 64 else "r")
        cx += w
    s.line(64, 236, 64 + sum(w for _, w in cols), 236, color=TEXT, lw=1)
    for r, row in enumerate(data):
        y = 252 + r * 84
        s.rect(64 + 160 + 170 + 170, y - 4, 170, 64, fill=AMBER_SOFT, radius=8)
        for (x, w), val in zip(xs, row):
            last = val == row[-1]
            s.text(x, y, w - (12 if x != 64 else 0), 56, val, size=30, font=SERIF, align="l" if x == 64 else "r",
                   anchor="m", bold=last)
        s.line(64, y + 68, 64 + sum(w for _, w in cols), y + 68, color=HAIR)
    s.text(64, 520, 670, 24, "IoU на 150 сценах перевірки, вище краще", size=16, color=MUTED)
    s.rect(868, 200, 348, 300, fill=CARD, line=HAIR, radius=16)
    s.text(
        892, 220, 300, 300,
        [
            {"text": "Помилка позиції на 3 с", "size": 18, "color": MUTED},
            {"text": "з 0,37 до 0,29 м", "size": 34, "font": SERIF},
            {"text": "ADE: «їде по дузі» проти об'єктної моделі, на 22% менше", "size": 18, "color": TEXT2, "gap": 16},
            {"text": "У кінцевій точці (FDE): з 0,75 до 0,57 м", "size": 18, "color": TEXT2},
        ],
        size=20, gap=6,
    )
    slides.append(s)

    # 10 --------------------------------------------------------------- qualitative placeholder
    s = Slide(
        "ПОТРІБНО ЗРОБИТИ: 3-4 сцени, одна на слайд або по одній в ряд. Для кожної: останній кадр "
        "минулого, справжнє майбутнє, прогноз BEV, прогноз об'єктної моделі. Вибрати сцени чесно: "
        "одну, де об'єктна краща, одну, де однакові, і одну, де гірша. Скрипту візуалізації в репозиторії "
        "ще немає, його треба написати."
    )
    frame(s, "Як це виглядає на сценах перевірки", 10, TOTAL)
    for i, label in enumerate(["Минуле", "Правда через 3 с", "BEV", "Об'єктна модель"]):
        x = 64 + i * 292
        s.text(x, 188, 272, 28, label, size=20, bold=True)
        s.placeholder(x, 224, 272, 320, "Вставити: картинка", "ключовий кадр сцени")
    s.text(64, 568, 1152, 56, "Вставити: підпис (назва сцени, де модель помиляється найбільше, і чому)", size=18,
           color=AMBER_TEXT)
    slides.append(s)

    # 11 --------------------------------------------------------------- ablations
    s = Slide(
        "Це відповідь на питання «чому об'єктна краща». Ми прибирали частини моделі по одній і "
        "дивилися на виграш відносно BEV. Три зерна, розкид між ними 0,0007 або менше. Висновок: "
        "сусіди дають частину виграшу, карта дороги об'єктній моделі не допомагає. Чесно: власний "
        "розкид BEV між зернами ми не вимірювали, він навчений один раз."
    )
    frame(s, "Сусіди допомагають, карта дороги ні", 11, TOTAL)
    ab = [
        ("Без сусідів", 0.0056, GREY),
        ("Лише історія самого агента", 0.0080, GREY),
        ("Повна модель", 0.0099, AMBER),
        ("Без карти дороги", 0.0111, GREY),
    ]
    bx0, scale = 440, 28000  # px per IoU unit
    for i, (name, val, col) in enumerate(ab):
        y = 196 + i * 64
        bold = col == AMBER
        s.text(64, y, 360, 44, name, size=22, bold=bold, anchor="m")
        s.rect(bx0, y + 6, val * scale, 32, fill=col, radius=4)
        s.text(bx0 + val * scale + 14, y, 140, 44, f"+{val:.4f}".replace(".", ","), size=20, bold=bold, anchor="m")
    s.line(bx0, 190, bx0, 448, color=TEXT, lw=1)
    s.text(440, 456, 700, 24, "Виграш IoU над BEV, середнє за 3 зерна (42, 43, 44)", size=16, color=MUTED)
    s.text(
        64, 508, 560, 150,
        [
            "Навіть модель, яка бачить лише історію одного агента, краща за BEV.",
            "Без сусідів виграш майже вдвічі менший.",
        ],
        size=22, gap=12,
    )
    s.text(
        660, 508, 556, 150,
        [
            "Без карти дороги результат навіть трохи вищий (+0,0012).",
            "Розкид між зернами не більший за 0,0007 IoU.",
        ],
        size=22, gap=12,
    )
    slides.append(s)

    # 12 --------------------------------------------------------------- refuted
    s = Slide(
        "Покажіть, що ми перевіряли власні пояснення. Спершу думали: BEV розмазує прямокутники. "
        "Виміряли площу прогнозу до площі правди, вийшло 1,00, тобто пояснення хибне, ми його прибрали. "
        "Другий факт: якщо намалювати агентів у справжніх позиціях, IoU 0,827. Отже, більшість "
        "залишкової похибки в тому, куди агенти поїдуть, а не в тому, як їх намальовано."
    )
    frame(s, "Одне пояснення ми перевірили й відкинули", 12, TOTAL)
    s.rect(64, 196, 560, 300, fill=CARD, line=HAIR, radius=16)
    s.text(
        92, 220, 504, 340,
        [
            {"text": "Припущення", "size": 18, "color": MUTED},
            {"text": "BEV розмазує прямокутники й тому втрачає в IoU", "size": 22, "gap": 20},
            {"text": "Перевірка", "size": 18, "color": MUTED},
            {"text": "Площа прогнозу до площі правди ≈ 1,00", "size": 22, "gap": 20},
            {"text": "Площа правильна. Помилка в тому, у яких клітинках: recall на 3 с 0,752 проти 0,775.",
             "size": 22, "color": TEXT2},
        ],
        size=22, gap=6,
    )
    s.rect(656, 196, 560, 300, fill=CARD, line=HAIR, radius=16)
    s.text(
        684, 220, 504, 340,
        [
            {"text": "Стеля малювання", "size": 18, "color": MUTED},
            {"text": "0,827", "size": 64, "font": SERIF},
            {"text": "IoU, якщо агентів намалювати у справжніх позиціях. Наша модель дає 0,691.",
             "size": 22, "gap": 14},
            {"text": "Основна втрата в тому, куди агенти поїдуть, а не в малюванні.", "size": 22,
             "color": TEXT2, "gap": 14},
        ],
        size=22, gap=6,
    )
    slides.append(s)

    # 13 --------------------------------------------------------------- limits
    s = Slide(
        "Пройдіться по пунктах спокійно. Негативні й обмежені результати допустимі, якщо чесно про них "
        "сказати. Особливо наголосіть: це відкрита петля на ідеальних анотаціях, не доказ безпеки."
    )
    frame(s, "Що ці результати не доводять", 13, TOTAL)
    items = [
        ("Ідеальні анотації", "Шуму детектора немає, тому про камери й LiDAR висновків немає"),
        ("Дві моделі, дві функції втрат", "Різняться і подання, і спосіб навчання. Висновок про ці дві системи, не про подання загалом"),
        ("BEV навчено один раз", "Його власний розкид між зернами не виміряно"),
        ("Вузькі умови", "Два міста, відкрита петля, малюємо тільки тих, кого бачили в початковий момент"),
        ("Не про безпеку", "Це не доказ того, що модель безпечна на дорозі"),
    ]
    for i, (head, body) in enumerate(items):
        y = 192 + i * 88
        s.rect(64, y, 4, 64, fill=AMBER)
        s.text(88, y, 1100, 32, head, size=24, bold=True)
        s.text(88, y + 34, 1100, 32, body, size=20, color=TEXT2)
    slides.append(s)

    # 14 --------------------------------------------------------------- summary
    s = Slide(
        "Підсумок трьома думками: що порівняли, що вийшло, що не вийшло й чому. Окремо назвіть, що ми "
        "свідомо не робили (latent BEV), і чому: двох подань достатньо для чесного порівняння."
    )
    frame(s, "Підсумок: список учасників трохи точніший за карту зверху", 14, TOTAL)
    s.text(
        64, 212, 700, 360,
        [
            "Об'єктна модель вища за BEV на 0,010 IoU, і це не шум. Над простою фізикою виграш 0,016.",
            "Виграш дають сусіди. Карта дороги об'єктній моделі не допомогла.",
            "Latent BEV ми не робили: двох подань вистачає для порівняння.",
        ],
        size=26, gap=24,
    )
    s.placeholder(876, 212, 340, 340, "Вставити: QR-код", "посилання на репозиторій github.com/Hombosh-dev/SkyNet")
    slides.append(s)

    # 15 --------------------------------------------------------------- backup: reproduce
    s = Slide("Запасний слайд на питання про відтворюваність. Дані й чекпойнт не лежать у репозиторії, "
              "посилання на чекпойнт додамо, коли завантажимо його як GitHub Release.")
    frame(s, "Запасний слайд: як відтворити результати", 15, TOTAL)
    s.rect(64, 196, 1152, 132, fill=RAISED, radius=12)
    s.text(
        92, 212, 1100, 110,
        [
            "pip install -r requirements.txt && pip install -e .",
            "python scripts/compare_representations.py --root <NUSCENES_ROOT> \\",
            "    --version v1.0-trainval --bev bev_world_model.pt",
        ],
        size=18, font=MONO, gap=6,
    )
    s.text(
        64, 360, 1152, 240,
        [
            "Потрібні метадані nuScenes v1.0-trainval (JSON і карти) та чекпойнт BEV-моделі. Близько години на одному GPU, ми запускали на Kaggle.",
            "Абляції й кілька зерен: scripts/ablate_representations.py і scripts/object_seeds.py. Зерно за замовчуванням 42.",
            {"text": "Вставити: посилання на чекпойнти (GitHub Release)", "color": AMBER_TEXT, "bold": True},
        ],
        size=20, color=TEXT2, gap=12,
    )
    slides.append(s)

    # 16 --------------------------------------------------------------- backup: roles and AI
    s = Slide("Запасний слайд. Розподіл ролей і опис використання AI мають збігатися з розділами "
              "Contribution statement та AI usage в README. Заповнити, коли команда їх узгодить.")
    frame(s, "Запасний слайд: хто що робив і як ми використовували AI", 16, TOTAL)
    s.placeholder(64, 196, 560, 380, "Вставити: внесок кожного", "Васильченко, Гомбош, Бобас, за розділом Contribution statement")
    s.placeholder(656, 196, 560, 380, "Вставити: використання AI",
                  "які інструменти, для чого, як перевіряли результат (розділ AI usage)")
    slides.append(s)

    assert len(slides) == TOTAL, len(slides)
    return slides


# ----------------------------------------------------------------------------- pptx backend


def _rgb(h):
    return RGBColor.from_string(h)


def write_pptx(slides, path):
    prs = Presentation()
    prs.slide_width = Emu(W * PX)
    prs.slide_height = Emu(H * PX)
    blank = prs.slide_layouts[6]
    for sl in slides:
        slide = prs.slides.add_slide(blank)
        slide.background.fill.solid()
        slide.background.fill.fore_color.rgb = _rgb(BG)
        for op in sl.ops:
            k = op["k"]
            if k == "rect":
                shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if op["r"] else MSO_SHAPE.RECTANGLE
                sh = slide.shapes.add_shape(shape_type, Emu(int(op["x"] * PX)), Emu(int(op["y"] * PX)),
                                            Emu(int(op["w"] * PX)), Emu(int(op["h"] * PX)))
                if op["r"]:
                    sh.adjustments[0] = min(0.5, op["r"] / min(op["w"], op["h"]))
                sh.shadow.inherit = False
                if op["fill"]:
                    sh.fill.solid()
                    sh.fill.fore_color.rgb = _rgb(op["fill"])
                else:
                    sh.fill.background()
                if op["line"]:
                    sh.line.color.rgb = _rgb(op["line"])
                    sh.line.width = Emu(int(op["lw"] * PX))
                    if op["dash"]:
                        sh.line.dash_style = MSO_LINE.DASH
                else:
                    sh.line.fill.background()
            elif k == "line":
                ln = slide.shapes.add_connector(
                    MSO_CONNECTOR.STRAIGHT, Emu(int(op["x1"] * PX)), Emu(int(op["y1"] * PX)),
                    Emu(int(op["x2"] * PX)), Emu(int(op["y2"] * PX)))
                ln.line.color.rgb = _rgb(op["color"])
                ln.line.width = Emu(int(op["lw"] * PX))
                if op["dash"]:
                    ln.line.dash_style = MSO_LINE.DASH
            elif k == "img":
                im = Image.open(op["path"])
                iw, ih = im.size
                pic = slide.shapes.add_picture(op["path"], Emu(int(op["x"] * PX)), Emu(int(op["y"] * PX)),
                                               Emu(int(op["w"] * PX)), Emu(int(op["h"] * PX)))
                box, src = op["w"] / op["h"], iw / ih
                if src > box:
                    c = (1 - box / src) / 2
                    pic.crop_left = pic.crop_right = c
                else:
                    c = (1 - src / box) / 2
                    pic.crop_top = pic.crop_bottom = c
            elif k == "text":
                tb = slide.shapes.add_textbox(Emu(int(op["x"] * PX)), Emu(int(op["y"] * PX)),
                                              Emu(int(op["w"] * PX)), Emu(int(op["h"] * PX)))
                tf = tb.text_frame
                tf.word_wrap = True
                tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
                tf.vertical_anchor = {"t": MSO_ANCHOR.TOP, "m": MSO_ANCHOR.MIDDLE}[op["anchor"]]
                for i, p in enumerate(op["paras"]):
                    para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
                    para.alignment = {"l": PP_ALIGN.LEFT, "c": PP_ALIGN.CENTER, "r": PP_ALIGN.RIGHT}[op["align"]]
                    para.line_spacing = 1.0
                    if i < len(op["paras"]) - 1:
                        para.space_after = Pt(p["gap"] * 0.75)
                    for text, style in p["runs"]:
                        run = para.add_run()
                        run.text = text
                        run.font.name = style.get("font", p["font"])
                        run.font.size = Pt(p["size"] * 0.75)
                        run.font.bold = style.get("bold", p["bold"])
                        run.font.color.rgb = _rgb(style.get("color", p["color"]))
        slide.notes_slide.notes_text_frame.text = sl.notes
    prs.save(path)


# ----------------------------------------------------------------------------- preview backend

_font_cache = {}


def _font(name, bold, size):
    key = (name, bold, round(size * 2))
    if key not in _font_cache:
        _font_cache[key] = ImageFont.truetype(FONT_FILES[(name, bold)], round(size * 2))
    return _font_cache[key]


def _wrap(par, width):
    """Greedy word wrap at 2x scale; returns lines of (word, font, color) tuples."""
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
        if cur and cur_w + sp + ww > width * 2:
            lines.append((cur, cur_w))
            cur, cur_w = [], 0
        cur_w += (sp if cur else 0) + ww
        cur.append((word, f, col))
    lines.append((cur, cur_w))
    return lines


def render_png(sl, path, index):
    img = Image.new("RGB", (W * 2, H * 2), "#" + BG)
    d = ImageDraw.Draw(img)
    warnings = []
    for op in sl.ops:
        k = op["k"]
        if k == "rect":
            box = [op["x"] * 2, op["y"] * 2, (op["x"] + op["w"]) * 2 - 1, (op["y"] + op["h"]) * 2 - 1]
            fill = "#" + op["fill"] if op["fill"] else None
            outline = "#" + op["line"] if op["line"] else None
            width = round(op["lw"] * 2)
            if op["dash"] and outline:
                _dashed_rect(d, box, outline, width, op["r"] * 2)
            elif op["r"]:
                d.rounded_rectangle(box, radius=op["r"] * 2, fill=fill, outline=outline, width=width)
            else:
                d.rectangle(box, fill=fill, outline=outline, width=width)
        elif k == "line":
            _line(d, op)
        elif k == "img":
            im = Image.open(op["path"]).convert("RGB")
            iw, ih = im.size
            box_w, box_h = op["w"] * 2, op["h"] * 2
            scale = max(box_w / iw, box_h / ih)
            im = im.resize((round(iw * scale), round(ih * scale)))
            left, top = (im.width - box_w) // 2, (im.height - box_h) // 2
            img.paste(im.crop((left, top, left + box_w, top + box_h)), (round(op["x"] * 2), round(op["y"] * 2)))
        elif k == "text":
            y = op["y"] * 2
            laid = []
            total = 0
            for i, p in enumerate(op["paras"]):
                lines = _wrap(p, op["w"])
                h = len(lines) * p["size"] * LINE * 2
                laid.append((p, lines))
                total += h + (p["gap"] * 2 if i < len(op["paras"]) - 1 else 0)
            if total > op["h"] * 2 + 1:
                first = op["paras"][0]["runs"][0][0][:40]
                warnings.append(f"slide {index}: text overflows its box by {(total - op['h'] * 2) / 2:.0f}px ({first!r})")
            if op["anchor"] == "m":
                y += (op["h"] * 2 - total) / 2
            for i, (p, lines) in enumerate(laid):
                for words, width in lines:
                    x = op["x"] * 2
                    if op["align"] == "c":
                        x += (op["w"] * 2 - width) / 2
                    elif op["align"] == "r":
                        x += op["w"] * 2 - width
                    for j, (word, f, col) in enumerate(words):
                        d.text((x, y), word, font=f, fill="#" + col)
                        x += f.getlength(word) + f.getlength(" ")
                    y += p["size"] * LINE * 2
                if i < len(laid) - 1:
                    y += p["gap"] * 2
    img.resize((W, H), Image.LANCZOS).save(path)
    return warnings


def _line(d, op):
    x1, y1, x2, y2 = (op[a] * 2 for a in ("x1", "y1", "x2", "y2"))
    col = "#" + op["color"]
    w = round(op["lw"] * 2)
    if not op["dash"]:
        d.line([x1, y1, x2, y2], fill=col, width=w)
        return
    length = max(((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5, 1)
    step, on = 16, 10
    n = int(length // step) + 1
    for i in range(n):
        a = i * step / length
        b = min((i * step + on) / length, 1)
        d.line([x1 + (x2 - x1) * a, y1 + (y2 - y1) * a, x1 + (x2 - x1) * b, y1 + (y2 - y1) * b], fill=col, width=w)


def _dashed_rect(d, box, col, width, radius):
    x0, y0, x1, y1 = box
    for a, b in (((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)), ((x1, y1), (x0, y1)), ((x0, y1), (x0, y0))):
        _line(d, dict(x1=a[0] / 2, y1=a[1] / 2, x2=b[0] / 2, y2=b[1] / 2, color=col[1:], lw=width / 2, dash=True))


# ----------------------------------------------------------------------------- main


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--preview", type=Path, default=None, help="folder for one PNG per slide")
    args = ap.parse_args()
    slides = build()
    write_pptx(slides, args.out)
    print(f"wrote {args.out} ({len(slides)} slides)")
    if args.preview:
        args.preview.mkdir(parents=True, exist_ok=True)
        for i, sl in enumerate(slides, 1):
            for w in render_png(sl, args.preview / f"slide_{i:02d}.png", i):
                print("WARNING", w)
        print(f"previews in {args.preview}")


if __name__ == "__main__":
    main()
