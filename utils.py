"""Funcions compartides entre les pàgines de l'app."""
import io
import re

import pandas as pd
import streamlit as st

# Color principal (el mateix que primaryColor a .streamlit/config.toml)
ACCENT = "#E8703A"

COLLECTION_CSV = "pages/collection.csv"
PLAYS_CSV = "pages/playsMrbrussels.csv"

# Correccions de la mecànica principal (columna "comment" de BGG).
# L'ordre importa: "Pseudo-wargames" passa primer per "Pseudo-Wargames".
MECHANIC_FIXES = [
    ("Selecció accions", "Selecció d'accions"),
    ("Car-driven", "Card-driven"),
    ("Col·locació daus", "Col·locació de daus"),
    ("Construcció motor", "Construcció de motor"),
    ("Draft pùblic", "Draft públic"),
    ("Gestió de la mà", "Gestió de mà"),
    ("Pseudo-abstracte", "Pseudo-Abstracte"),
    ("Pseudo-wargame", "Pseudo-Wargame"),
    ("Pseudo-Wargames", "Pseudo-Wargame"),
]


def clean_mechanics(series: pd.Series) -> pd.Series:
    """Normalitza la mecànica principal: buits → 'No informat' i correccions ortogràfiques."""
    s = series.fillna("").astype(str)
    s = s.where(s.str.strip() != "", "No informat")
    for old, new in MECHANIC_FIXES:
        s = s.str.replace(old, new, regex=False)
    return s


def _clean_columns(df: pd.DataFrame) -> pd.DataFrame:
    df.columns = (
        df.columns
        .str.replace("﻿", "", regex=False)
        .str.replace("\r", "", regex=False)
        .str.replace("\n", "", regex=False)
        .str.strip()
    )
    return df


@st.cache_data(show_spinner=False)
def load_csv(path: str) -> pd.DataFrame:
    """Llegeix un CSV del repositori (amb memòria cau)."""
    return _clean_columns(pd.read_csv(path, sep=",", engine="python"))


@st.cache_data(show_spinner=False)
def load_csv_bytes(data: bytes) -> pd.DataFrame:
    """Llegeix un CSV pujat per l'usuari (amb memòria cau pel contingut)."""
    return _clean_columns(pd.read_csv(io.BytesIO(data), sep=",", engine="python"))


def split_players(value) -> list:
    """'gerard, guillaum' → ['gerard', 'guillaum'] (sense buits ni 'nan')."""
    if pd.isna(value):
        return []
    return [p.strip() for p in str(value).split(",") if p.strip() and p.strip() != "nan"]


# ============================================================
# CSV pujat per l'usuari, compartit entre pàgines
# ============================================================
# Els widgets (file_uploader) perden el valor en canviar de pàgina, per això
# el contingut es guarda en claus pròpies de st.session_state.

UPLOADED_COLLECTION_KEY = "uploaded_collection"
UPLOADED_PLAYS_KEY = "uploaded_plays"


def remember_upload(key: str, fitxer) -> None:
    """Guarda un fitxer pujat (UploadedFile) a la sessió."""
    st.session_state[key] = {"name": fitxer.name, "data": fitxer.getvalue()}


def forget_upload(key: str) -> None:
    st.session_state.pop(key, None)


def uploaded_name(key: str):
    up = st.session_state.get(key)
    return up["name"] if up else None


def load_shared_csv(key: str, default_path: str) -> pd.DataFrame:
    """CSV pujat a la sessió si n'hi ha; si no, el del repositori."""
    up = st.session_state.get(key)
    if up:
        return load_csv_bytes(up["data"])
    return load_csv(default_path)


def bgg_url(objectid) -> str:
    if pd.isna(objectid):
        return None
    return f"https://boardgamegeek.com/boardgame/{int(objectid)}"


# Jocs amb fitxa a correjocs.cat (catàleg de jocs d'autoria catalana o en català).
# slug de la fitxa → (ids de BGG coneguts, noms amb què poden sortir a la col·lecció)
CORREJOCS = {
    "1714-el-cas-dels-catalans": ({146228}, ["1714: El Cas dels Catalans", "1714: The Case of the Catalans"]),
    "alakazum": (set(), ["Alakazum! Bruixes i tradicions", "Alakazum!", "Alakazum! Witches and Traditions"]),
    "baralletres": (set(), ["Baralletres"]),
    "barcelona": (set(), ["Barcelona"]),
    "broad-lines": (set(), ["Broad Lines"]),
    "calcotada-wars": (set(), ["Calçotada Wars"]),
    "castellers-2017": (set(), ["Castellers!", "Castellers"]),
    "castle-party": (set(), ["Castle Party"]),
    "el-niu-del-cucut": (set(), ["El niu del cucut"]),
    "la-fallera-calavera": ({151446}, ["La Fallera Calavera"]),
    "nan-cucut": (set(), ["Nan Cucut"]),
    "paella-park": (set(), ["Paella Park"]),
    "pam-tomaquet": (set(), ["PAM! Tomàquet", "PAM Tomàquet"]),
    "panda-spin": ({417323}, ["Panda Spin"]),
    "panots": (set(), ["Panots"]),
    "peix-al-cove": (set(), ["Peix al Cove"]),
    "ratzzia": (set(), ["Ratzzia"]),
    "shikoku": ({250781}, ["Shikoku"]),
    "take-a-seat": ({352485}, ["Take a Seat"]),
    "the-red-cathedral": (set(), ["The Red Cathedral", "La Catedral Roja", "La Catedral Vermella"]),
    "the-white-castle": ({371942}, ["The White Castle", "El Castell Blanc"]),
    "victus-el-joc-de-cartes": (set(), ["Victus: El joc de cartes", "Victus: The Card Game"]),
    "zoom-in-barcelona": (set(), ["Zoom in Barcelona"]),
}


def _nom_normalitzat(nom) -> str:
    """Minúscules, sense accents ni puntuació: «PAM! Tomàquet» → «pam tomaquet»."""
    import unicodedata
    s = unicodedata.normalize("NFKD", str(nom)).encode("ascii", "ignore").decode().lower()
    return " ".join(re.sub(r"[^a-z0-9]+", " ", s).split())


_CORREJOCS_PER_ID = {i: slug for slug, (ids, _) in CORREJOCS.items() for i in ids}
_CORREJOCS_PER_NOM = {_nom_normalitzat(n): slug for slug, (_, noms) in CORREJOCS.items() for n in noms}


def correjocs_url(objectid=None, nom=None) -> str | None:
    """Fitxa del joc a correjocs.cat, si n'hi ha: primer per id de BGG i, si no, pel nom."""
    slug = None
    if objectid is not None and not pd.isna(objectid):
        slug = _CORREJOCS_PER_ID.get(int(objectid))
    if slug is None and nom is not None and not pd.isna(nom):
        slug = _CORREJOCS_PER_NOM.get(_nom_normalitzat(nom))
    return f"https://correjocs.cat/jocs/{slug}/" if slug else None


def style_plotly(fig):
    """Fons transparent perquè els gràfics agafin el color del tema (clar o fosc)."""
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig
