"""Exportar el menú de la sessió: imatge PNG estil carta de restaurant i text per WhatsApp."""
from __future__ import annotations

import io
import re
from dataclasses import dataclass

from PIL import Image, ImageDraw, ImageFont

from menu_decoracio import ALCADA_PARAMENT, fons_decorat, parament
from session_menu import (
    APERITIU, CIM, CURTA, ESCALFAMENT, LLARG_A_CURT, LLARGA, MITJANA, PERSONALITZAT, horari, POSTRES, PRINCIPAL, PUJADA, Menu,
)
from utils import ACCENT

AMPLADA = 1080
MARGE = 90


@dataclass(frozen=True)
class Tema:
    fons: str
    tinta: str      # títols i noms de jocs
    suau: str       # subtítols i detalls
    accent: str     # seccions i ornaments
    marc: str       # marc exterior
    lletra: str = "serif"  # "serif" o "sans"


TEMES = {
    "Carta clàssica": Tema("#FBF5EA", "#2B2118", "#7A6A58", ACCENT, "#2B2118"),
    "Clar": Tema("#FFFFFF", "#1F2328", "#6B7280", ACCENT, "#E5E7EB", "sans"),
    "Fosc": Tema("#17171C", "#F4F1EA", "#A8A29E", "#F0954F", "#3A3A44", "sans"),
    "Pissarra": Tema("#2E4A3B", "#F5F3E7", "#C9D6C3", "#F2D16B", "#8B6B47"),
    "Taverna": Tema("#3B2417", "#F6E7C8", "#CDB592", "#D9A441", "#D9A441"),
}
TEMA_PER_DEFECTE = "Carta clàssica"

# Noms de secció sense emojis (les fonts de la imatge no en tenen)
SECCIONS = {
    APERITIU: "APERITIU", PRINCIPAL: "PLAT PRINCIPAL", POSTRES: "POSTRES",
    ESCALFAMENT: "ESCALFAMENT", PUJADA: "PUJADA", CIM: "EL CIM",
    LLARGA: "PARTIDA LLARGA", MITJANA: "PARTIDA MITJANA", CURTA: "PER TANCAR",
}

_FONTS = {
    "serif": ["DejaVuSerif.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
              "/Library/Fonts/Georgia.ttf", "C:/Windows/Fonts/georgia.ttf"],
    "serif-bold": ["DejaVuSerif-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf",
                   "/Library/Fonts/Georgia Bold.ttf", "C:/Windows/Fonts/georgiab.ttf"],
    "sans-bold": ["DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
                  "/Library/Fonts/Arial Bold.ttf", "C:/Windows/Fonts/arialbd.ttf"],
    "sans": ["DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
             "/Library/Fonts/Arial.ttf", "C:/Windows/Fonts/arial.ttf"],
}


def _font(kind: str, size: int):
    for cand in _FONTS[kind]:
        try:
            return ImageFont.truetype(cand, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)  # font inclosa a Pillow


def _sense_emojis(text: str) -> str:
    """Les fonts de la imatge no tenen emojis: es treuen."""
    return re.sub(r"[^\w\s·'’:,.!?()\-–→]", "", text).strip()


def _fmt_pes(pes) -> str:
    return f"{pes:.1f}".replace(".", ",") if pes == pes else "—"


def _detalls(plat, hores: tuple[str, str] | None = None) -> str:
    parts = [f"{hores[0]}–{hores[1]}"] if hores else []
    parts += [f"{int(plat['minuts'])} min", f"pes {_fmt_pes(plat['pes'])}"]
    if plat.get("mecanica") and plat["mecanica"] != "No informat":
        parts.append(str(plat["mecanica"]))
    if plat.get("partides") == 0:
        parts.append("per estrenar!")
    return "  ·  ".join(parts)


def _wrap(draw, text: str, font, amplada: int) -> list[str]:
    linies, actual = [], ""
    for paraula in text.split():
        prova = f"{actual} {paraula}".strip()
        if draw.textlength(prova, font=font) <= amplada or not actual:
            actual = prova
        else:
            linies.append(actual)
            actual = paraula
    return linies + [actual] if actual else linies


def _seccions(menu: Menu):
    """[(títol de secció, [plats])] agrupant els plats consecutius de la mateixa secció."""
    out = []
    for _, plat in menu.plats.iterrows():
        titol = SECCIONS.get(plat["plat"]) or _sense_emojis(str(plat["plat"])).upper()
        if out and out[-1][0] == titol:
            out[-1][1].append(plat)
        else:
            out.append((titol, [plat]))
    return out


def subtitol(jugadors: int, minuts: int, complexitat: str) -> str:
    h, m = divmod(int(minuts), 60)
    temps = f"{h} h {m:02d} min" if h and m else (f"{h} h" if h else f"{m} min")
    modalitat = {LLARG_A_CURT: "de llarg a curt", PERSONALITZAT: "menú a mida"}.get(
        complexitat, f"complexitat {complexitat.lower()}")
    return f"{jugadors} jugadors  ·  {temps}  ·  {modalitat}"


def _peu(menu: Menu) -> str:
    lliure = (f"lliure {menu.minuts_lliures} min" if menu.minuts_lliures >= 0
              else f"us passeu {-menu.minuts_lliures} min")
    return f"Temps previst {menu.minuts_totals} min (amb explicacions)  ·  {lliure}"


def _hores(menu: Menu, inici):
    return horari(menu, inici) if inici is not None else [None] * len(menu.plats)


def render_png(menu: Menu, jugadors: int, complexitat: str, titol: str = "Menú de la sessió",
               tema: str | Tema = TEMA_PER_DEFECTE, inici=None, decoracio: bool = True) -> bytes:
    """Imatge PNG (1080 px d'amplada) del menú, llesta per compartir.

    Amb `decoracio`, el fons porta plats, coberts, meeples i daus, i al peu hi ha un parament de taula.
    """
    t = TEMES[tema] if isinstance(tema, str) else tema
    FONS, TINTA, SUAU, ACCENT = t.fons, t.tinta, t.suau, t.accent
    lletra, negreta = t.lletra, f"{t.lletra}-bold"
    f_titol = _font(negreta, 76)
    f_sub = _font(lletra, 30)
    f_seccio = _font("sans", 26)
    f_joc = _font(negreta, 50)
    f_det = _font(lletra, 28)
    f_peu = _font(lletra, 26)
    util = AMPLADA - 2 * MARGE - 40

    # Primer es calcula l'alçada amb un llenç provisional
    mesura = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    blocs = []  # (tipus, text, font, color, espai_després)
    blocs.append(("text", titol, f_titol, TINTA, 18))
    blocs.append(("text", subtitol(jugadors, menu.minuts_disponibles, complexitat), f_sub, SUAU, 40))
    blocs.append(("linia", None, None, ACCENT, 50))
    hores = iter(_hores(menu, inici))
    for nom_seccio, plats in _seccions(menu):
        blocs.append(("text", "  ".join(nom_seccio), f_seccio, ACCENT, 22))
        for plat in plats:
            h = next(hores)
            for linia in _wrap(mesura, str(plat["nom"]), f_joc, util):
                blocs.append(("text", linia, f_joc, TINTA, 10))
            for linia in _wrap(mesura, _detalls(plat, h), f_det, util):
                blocs.append(("text", linia, f_det, SUAU, 6))
            blocs.append(("espai", None, None, None, 28))
        blocs.append(("espai", None, None, None, 26))
    blocs.append(("linia", None, None, ACCENT, 34))
    peu = _peu(menu)
    for linia in _wrap(mesura, peu, f_peu, util):
        blocs.append(("text", linia, f_peu, SUAU, 8))
    blocs.append(("text", "Bon profit i bones partides!", _font(negreta, 30), TINTA, 0))
    if decoracio:
        blocs.append(("parament", None, None, None, 0))

    def alcada(b):
        tipus, text, font, _, espai = b
        if tipus == "text":
            l, t, r, bot = mesura.textbbox((0, 0), text, font=font)
            return bot + espai
        if tipus == "linia":
            return 4 + espai
        if tipus == "parament":
            return ALCADA_PARAMENT + 10
        return espai

    alt = 2 * MARGE + 40 + sum(alcada(b) for b in blocs)
    img = Image.new("RGBA", (AMPLADA, int(alt)), FONS)
    if decoracio:
        img.alpha_composite(fons_decorat(AMPLADA, int(alt), TINTA))
    d = ImageDraw.Draw(img)

    # Marc doble
    d.rectangle([30, 30, AMPLADA - 31, alt - 31], outline=t.marc, width=4)
    d.rectangle([44, 44, AMPLADA - 45, alt - 45], outline=ACCENT, width=2)

    y = MARGE + 20
    for b in blocs:
        tipus, text, font, color, espai = b
        if tipus == "text":
            w = d.textlength(text, font=font)
            d.text(((AMPLADA - w) / 2, y), text, font=font, fill=color)
        elif tipus == "linia":
            cx = AMPLADA / 2
            d.line([cx - 180, y + 2, cx - 20, y + 2], fill=color, width=3)
            d.ellipse([cx - 8, y - 6, cx + 8, y + 10], fill=color)
            d.line([cx + 20, y + 2, cx + 180, y + 2], fill=color, width=3)
        elif tipus == "parament":
            img.alpha_composite(parament(AMPLADA, TINTA, ACCENT), (0, int(y) + 10))
        y += alcada(b)

    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def to_text(menu: Menu, jugadors: int, complexitat: str, titol: str = "Menú de la sessió", inici=None) -> str:
    """Text amb format de WhatsApp (*negreta*, _cursiva_) per enganxar al xat."""
    linies = [f"🍽️ *{titol}*", f"_{subtitol(jugadors, menu.minuts_disponibles, complexitat).replace('  ·  ', ' · ')}_", ""]
    seccio_anterior = None
    for (_, plat), h in zip(menu.plats.iterrows(), _hores(menu, inici)):
        if plat["plat"] != seccio_anterior:
            if seccio_anterior is not None:
                linies.append("")
            linies.append(f"*{plat['plat']}*")
            seccio_anterior = plat["plat"]
        linies.append(f"• {plat['nom']} ({_detalls(plat, h).replace('  ·  ', ' · ')})")
        if isinstance(plat.get("correjocs"), str):
            linies.append(f"  📖 {plat['correjocs']}")
    linies += ["", "⏱️ " + _peu(menu).replace("  ·  ", " · ")]
    return "\n".join(linies)

