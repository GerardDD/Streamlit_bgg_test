"""Decoració de la imatge del menú: plats, coberts, meeples i daus dibuixats amb Pillow.

Tot es dibuixa amb formes (sense fitxers d'imatge) a 4x i es redueix per suavitzar les vores.
"""
from __future__ import annotations

import random

from PIL import Image, ImageColor, ImageDraw

ESCALA = 4  # es dibuixa a 4x i es redueix (antialiasing)


def _rgba(color: str, alpha: int) -> tuple[int, int, int, int]:
    r, g, b = ImageColor.getrgb(color)[:3]
    return (r, g, b, alpha)


def _llenc(amplada: int, alcada: int):
    img = Image.new("RGBA", (amplada * ESCALA, alcada * ESCALA), (0, 0, 0, 0))
    return img, ImageDraw.Draw(img)


def _redueix(img: Image.Image) -> Image.Image:
    return img.resize((img.width // ESCALA, img.height // ESCALA), Image.LANCZOS)


# ------------------------------------------------------------------ icones (mida = alçada en px)

def meeple(mida: int, color) -> Image.Image:
    img, d = _llenc(mida, mida)
    s = mida * ESCALA / 100
    d.ellipse([35 * s, 2 * s, 65 * s, 32 * s], fill=color)  # cap
    d.polygon([(p[0] * s, p[1] * s) for p in [
        (38, 28), (62, 28), (66, 36), (96, 44), (98, 56), (70, 60),  # braç dret
        (70, 66), (88, 96), (58, 98), (50, 80), (42, 98), (12, 96),  # cames
        (30, 66), (30, 60), (2, 56), (4, 44), (34, 36),               # braç esquerre
    ]], fill=color)
    return _redueix(img)


def forquilla(mida: int, color) -> Image.Image:
    img, d = _llenc(mida // 4 + 2, mida)
    s = mida * ESCALA / 100
    w = (mida // 4 + 2) * ESCALA
    cx = w / 2
    for i in range(4):  # pues
        x = cx + (i - 1.5) * 5.2 * s
        d.rounded_rectangle([x - 1.4 * s, 0, x + 1.4 * s, 26 * s], radius=1.4 * s, fill=color)
    d.rounded_rectangle([cx - 10 * s, 22 * s, cx + 10 * s, 36 * s], radius=6 * s, fill=color)
    d.polygon([(cx - 5 * s, 34 * s), (cx + 5 * s, 34 * s), (cx + 3 * s, 48 * s), (cx - 3 * s, 48 * s)], fill=color)
    d.rounded_rectangle([cx - 4.5 * s, 46 * s, cx + 4.5 * s, 100 * s], radius=4.5 * s, fill=color)
    return _redueix(img)


def ganivet(mida: int, color) -> Image.Image:
    img, d = _llenc(mida // 4 + 2, mida)
    s = mida * ESCALA / 100
    w = (mida // 4 + 2) * ESCALA
    cx = w / 2
    d.chord([cx - 18 * s, 0, cx + 7 * s, 104 * s], 270, 90, fill=color)  # fulla corbada
    d.rectangle([cx - 5.5 * s, 0, cx + 0.5 * s, 52 * s], fill=color)
    d.rounded_rectangle([cx - 5 * s, 50 * s, cx + 5 * s, 100 * s], radius=5 * s, fill=color)
    return _redueix(img)


def cullera(mida: int, color) -> Image.Image:
    img, d = _llenc(mida // 4 + 2, mida)
    s = mida * ESCALA / 100
    w = (mida // 4 + 2) * ESCALA
    cx = w / 2
    d.ellipse([cx - 10 * s, 0, cx + 10 * s, 34 * s], fill=color)
    d.polygon([(cx - 3 * s, 30 * s), (cx + 3 * s, 30 * s), (cx + 4 * s, 50 * s), (cx - 4 * s, 50 * s)], fill=color)
    d.rounded_rectangle([cx - 4.5 * s, 46 * s, cx + 4.5 * s, 100 * s], radius=4.5 * s, fill=color)
    return _redueix(img)


def plat(mida: int, color) -> Image.Image:
    img, d = _llenc(mida, mida)
    s = mida * ESCALA / 100
    d.ellipse([2 * s, 2 * s, 98 * s, 98 * s], outline=color, width=int(4 * s))
    d.ellipse([18 * s, 18 * s, 82 * s, 82 * s], outline=color, width=int(2.5 * s))
    return _redueix(img)


def dau(mida: int, color, punts: int = 5) -> Image.Image:
    img, d = _llenc(mida, mida)
    s = mida * ESCALA / 100
    d.rounded_rectangle([4 * s, 4 * s, 96 * s, 96 * s], radius=18 * s, outline=color, width=int(6 * s))
    pos = {1: [(50, 50)], 2: [(30, 30), (70, 70)], 3: [(28, 28), (50, 50), (72, 72)],
           4: [(30, 30), (70, 30), (30, 70), (70, 70)],
           5: [(28, 28), (72, 28), (50, 50), (28, 72), (72, 72)],
           6: [(30, 26), (70, 26), (30, 50), (70, 50), (30, 74), (70, 74)]}[punts]
    for x, y in pos:
        d.ellipse([(x - 8) * s, (y - 8) * s, (x + 8) * s, (y + 8) * s], fill=color)
    return _redueix(img)


# ------------------------------------------------------------------ composicions

def fons_decorat(amplada: int, alcada: int, color: str, alpha: int = 34, llavor: int = 7) -> Image.Image:
    """Capa transparent amb icones disperses als marges laterals (paper pintat suau)."""
    capa = Image.new("RGBA", (amplada, alcada), (0, 0, 0, 0))
    rng = random.Random(llavor)
    c = _rgba(color, alpha)
    icones = [
        lambda m: meeple(m, c), lambda m: forquilla(m, c), lambda m: ganivet(m, c),
        lambda m: cullera(m, c), lambda m: plat(m, c), lambda m: dau(m, c, rng.randint(1, 6)),
    ]
    marge, banda = 58, 125  # zona dins el marc i amplada de les bandes laterals
    # Es comença per sota del títol, que és ample i quedaria tapat
    y, i = 290, rng.randrange(len(icones))
    while y < alcada - marge - 80:
        for costat in (0, 1):
            n = i % len(icones)
            mida = rng.randint(58, 84) if n not in (1, 2, 3) else rng.randint(90, 115)  # coberts més llargs
            ic = icones[n](mida).rotate(rng.uniform(-35, 35), expand=True, resample=Image.BICUBIC)
            i += rng.randint(1, 3)
            x0 = marge if costat == 0 else amplada - marge - banda
            x = x0 + rng.randint(0, max(0, banda - ic.width))
            yy = min(int(y + rng.randint(-10, 20)), alcada - marge - ic.height)
            capa.alpha_composite(ic, (int(x), max(marge, yy)))
        y += rng.randint(120, 160)
    return capa


ALCADA_PARAMENT = 190


def parament(amplada: int, color: str, accent: str) -> Image.Image:
    """Parament de taula: forquilla, plat amb un meeple a dins, ganivet i cullera, i dos daus."""
    capa = Image.new("RGBA", (amplada, ALCADA_PARAMENT), (0, 0, 0, 0))
    cx, cy = amplada // 2, ALCADA_PARAMENT // 2
    tinta, acc = _rgba(color, 150), _rgba(accent, 230)
    p = plat(170, tinta)
    capa.alpha_composite(p, (cx - p.width // 2, cy - p.height // 2))
    m = meeple(78, acc)
    capa.alpha_composite(m, (cx - m.width // 2, cy - m.height // 2))
    f = forquilla(150, tinta)
    capa.alpha_composite(f, (cx - 85 - 30 - f.width, cy - f.height // 2))
    g = ganivet(150, tinta)
    capa.alpha_composite(g, (cx + 85 + 26, cy - g.height // 2))
    cu = cullera(150, tinta)
    capa.alpha_composite(cu, (cx + 85 + 26 + g.width + 6, cy - cu.height // 2))
    for dx, punts, ang in ((-250, 3, -14), (232, 5, 12)):
        dd = dau(52, acc, punts).rotate(ang, expand=True, resample=Image.BICUBIC)
        x = cx + dx if dx > 0 else cx + dx - dd.width // 2
        capa.alpha_composite(dd, (x, cy + 18))
    return capa
