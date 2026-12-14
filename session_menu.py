"""Lògica del menú de jocs per a una sessió (sense Streamlit, per poder-la provar).

A partir del temps disponible, el nombre de jugadors i la complexitat desitjada,
tria jocs de la col·lecció en propietat i els ordena com un menú:

- 🥗 Aperitiu: un joc lleuger i curt per escalfar.
- 🍖 Plat principal: el joc més llarg, dins la complexitat demanada.
- 🍰 Postres: jocs lleugers per acabar, si sobra temps.

Entre joc i joc es reserva un temps d'explicació i preparació.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, time, timedelta

import numpy as np
import pandas as pd

from utils import bgg_url, clean_mechanics, correjocs_url

# Nivells de complexitat (pes de BGG, d'1 a 5)
COMPLEXITATS = {
    "Lleuger": (1.0, 2.0),
    "Mitjà": (2.0, 3.0),
    "Pesat": (3.0, 5.0),
    "Qualsevol": (1.0, 5.0),
    # Creixent: de més lleuger a més pesat; el rang és el del joc final (el cim)
    "Creixent": (2.5, 5.0),
    # Llarg → curt: primer el joc llarg (de qualsevol pes) i després jocs cada cop més curts
    "Llarg → curt": (1.0, 5.0),
}
CREIXENT = "Creixent"
LLARG_A_CURT = "Llarg → curt"
PERSONALITZAT = "Personalitzat"

APERITIU = "🥗 Aperitiu"
PRINCIPAL = "🍖 Plat principal"
POSTRES = "🍰 Postres"
ESCALFAMENT = "🌱 Escalfament"
PUJADA = "🧗 Pujada"
CIM = "🏔️ Cim"
# En complexitat creixent, dos jocs amb pesos més propers que això es consideren del mateix nivell
SALT_PES_CREIXENT = 0.4
LLARGA = "⏳ Partida llarga"
MITJANA = "⏱️ Partida mitjana"
CURTA = "⚡ Per tancar"
# En llarg → curt, dos jocs amb durades més properes que això es consideren de la mateixa durada
SALT_MINUTS_DECREIXENT = 10

# Els jocs d'aperitiu i postres no passen d'aquest pes (ni del pes del plat principal)
PES_MAX_ACOMPANYAMENT = 2.2
# El plat principal hauria d'ocupar com a mínim aquesta part de la sessió, si es pot
FRACCIO_PRINCIPAL = 0.4
# En complexitat creixent el cim pot ser més curt, per deixar lloc a la pujada
FRACCIO_CIM = 0.25


@dataclass
class Menu:
    plats: pd.DataFrame          # una fila per joc, en ordre de joc
    minuts_disponibles: int
    minuts_preparacio: int
    candidats: int               # jocs que encaixen amb jugadors i temps
    avisos: list[str] = field(default_factory=list)

    @property
    def minuts_jocs(self) -> int:
        return int(self.plats["minuts"].sum()) if len(self.plats) else 0

    @property
    def minuts_totals(self) -> int:
        """Temps de joc + preparació de cada joc."""
        return self.minuts_jocs + self.minuts_preparacio * len(self.plats)

    @property
    def minuts_lliures(self) -> int:
        return self.minuts_disponibles - self.minuts_totals


def _num(df: pd.DataFrame, col: str, default=np.nan) -> pd.Series:
    if col not in df.columns:
        return pd.Series(default, index=df.index, dtype=float)
    return pd.to_numeric(df[col], errors="coerce")


def prepare_games(raw: pd.DataFrame) -> pd.DataFrame:
    """Normalitza la col·lecció (CSV de BGG) en les columnes que fa servir el menú.

    Només jocs en propietat (si hi ha la columna `own`) i sense expansions.
    Un mateix joc pot sortir diversos cops a la col·lecció de BGG (edicions en
    llengües diferents, amb un altre nom): se'n deixa un per `objectid`, el més jugat.
    """
    df = raw.copy()
    if "own" in df.columns:
        df = df[_num(df, "own") == 1]
    if "itemtype" in df.columns:
        df = df[df["itemtype"].fillna("standalone").astype(str) != "expansion"]

    pes = _num(df, "avgweight")
    nota_personal = _num(df, "rating")
    nota_bgg = _num(df, "average")
    minuts = _num(df, "playingtime")
    minuts = minuts.where(minuts > 0, _num(df, "maxplaytime"))
    minuts = minuts.where(minuts > 0, _num(df, "minplaytime"))

    out = pd.DataFrame({
        "nom": df["objectname"].astype(str) if "objectname" in df.columns else "",
        "objectid": _num(df, "objectid"),
        "min_jugadors": _num(df, "minplayers").fillna(1),
        "max_jugadors": _num(df, "maxplayers").fillna(99),
        "minuts": minuts,
        "pes": pes.where(pes > 0),
        "nota": nota_personal.where(nota_personal > 0, nota_bgg),
        "partides": _num(df, "numplays").fillna(0).astype(int),
        "mecanica": clean_mechanics(df["comment"]) if "comment" in df.columns else "No informat",
    }, index=df.index)
    out["max_jugadors"] = out["max_jugadors"].where(out["max_jugadors"] > 0, 99)
    out["nota"] = out["nota"].fillna(out["nota"].median() if out["nota"].notna().any() else 6.0)
    out = out[out["minuts"].notna() & (out["minuts"] > 0)]
    return _dedup(out)


def _dedup(out: pd.DataFrame) -> pd.DataFrame:
    """Un joc per `objectid` (el més jugat) i, si no n'hi ha, per nom; manté l'ordre original."""
    ordre = out.sort_values("partides", ascending=False, kind="stable")
    amb_id = ordre["objectid"].notna()
    repetit = amb_id & ordre["objectid"].duplicated()
    ordre = ordre[~repetit]
    ordre = ordre[~ordre["nom"].duplicated()]
    return out.loc[out.index.isin(ordre.index)].reset_index(drop=True)


# Penalització per jocs jugats fa poc: (fins a quants dies, punts que es resten)
PENALITZACIO_RECENTS = [(14, 2.0), (30, 1.0)]

# Punts que es resten per cada jugador que sobra respecte al màxim del joc (marge de jugadors),
# perquè els jocs que admeten tothom surtin abans
PENALITZACIO_MARGE = 1.0


def add_last_played(games: pd.DataFrame, plays: pd.DataFrame | None, avui=None) -> pd.DataFrame:
    """Afegeix `dies_sense_jugar` (dies des de l'última partida registrada; NaN si mai)."""
    out = games.copy()
    out["dies_sense_jugar"] = np.nan
    if plays is None or not {"Game ID", "Date"} <= set(plays.columns):
        return out
    dates = pd.to_datetime(plays["Date"], errors="coerce")
    ids = pd.to_numeric(plays["Game ID"], errors="coerce")
    ultima = dates.groupby(ids).max().dropna()
    avui = pd.Timestamp(avui or pd.Timestamp.today()).normalize()
    dies = (avui - ultima).dt.days
    out["dies_sense_jugar"] = out["objectid"].map(dies)
    return out


def _puntuacio(df: pd.DataFrame, prioritzar_nous: bool, evitar_recents: bool, jugadors: int | None = None) -> pd.Series:
    """Nota del joc (personal o de BGG) + bonus per jocs poc jugats − penalització si s'ha jugat fa poc
    − penalització per cada jugador que sobra respecte al màxim del joc (marge de jugadors)."""
    s = df["nota"].astype(float).copy()
    if jugadors is not None:
        s -= PENALITZACIO_MARGE * (jugadors - df["max_jugadors"]).clip(lower=0)
    if prioritzar_nous:
        s += np.where(df["partides"] == 0, 1.5, np.where(df["partides"] <= 2, 0.5, 0.0))
    if evitar_recents and "dies_sense_jugar" in df.columns:
        dies = df["dies_sense_jugar"]
        pen = pd.Series(0.0, index=df.index)
        for limit, punts in reversed(PENALITZACIO_RECENTS):
            pen = pen.where(~(dies <= limit), punts)
        s -= pen
    return s


def _tria(opcions: pd.DataFrame, puntuacio: pd.Series, rng, temperatura: float):
    """Tria un joc. Sense atzar (temperatura 0) el de més puntuació; si no, a l'atzar
    afavorint els millors: cada punt de més multiplica les opcions per e^(1/temperatura)."""
    if temperatura <= 0:
        return opcions.loc[puntuacio.idxmax()]
    pesos = np.exp((puntuacio - puntuacio.max()) / temperatura).to_numpy()
    return opcions.iloc[rng.choice(len(opcions), p=pesos / pesos.sum())]


def build_menu(
    games: pd.DataFrame,
    minuts: int,
    jugadors: int,
    complexitat: tuple[float, float] | str = "Qualsevol",
    minuts_preparacio: int = 10,
    max_jocs: int = 4,
    prioritzar_nous: bool = False,
    excloure: list[str] | None = None,
    incloure: list[str] | None = None,
    llavor: int | None = None,
    varietat: float = 1.0,
    evitar_recents: bool = False,
    marge_jugadors: int = 0,
) -> Menu:
    """Construeix el menú de la sessió.

    - `games`: sortida de `prepare_games`.
    - `complexitat`: nom de COMPLEXITATS o rang (pes mínim, pes màxim) per al plat principal.
    - `llavor`: None → sempre la millor proposta; un enter → proposta a l'atzar reproduïble,
      que afavoreix els jocs més ben valorats (`varietat` = temperatura: com més alta, més barreja).
    - `evitar_recents`: resta punts als jocs jugats fa poc (cal la columna de `add_last_played`).
    - `marge_jugadors`: també accepta jocs amb un màxim fins a aquests jugadors per sota de
      `jugadors` (p. ex. 12 jugadors i marge 2 → jocs de fins a 10). Surten menys afavorits i amb un avís.
    - `incloure`: jocs que han de sortir sí o sí al menú (encara que no encaixin amb els jugadors
      o el temps, amb un avís); la resta del menú s'omple amb el temps que quedi.
    """
    lo, hi = COMPLEXITATS[complexitat] if isinstance(complexitat, str) else complexitat
    creixent = complexitat == CREIXENT
    decreixent = complexitat == LLARG_A_CURT
    rng = np.random.default_rng(llavor)
    temperatura = varietat if llavor is not None else 0.0
    avisos: list[str] = []

    incloure = [n for n in dict.fromkeys(incloure or []) if n in set(games["nom"])]
    forcat = games["nom"].isin(incloure)
    pool = games[
        (
            (games["min_jugadors"] <= jugadors)
            & (games["max_jugadors"] >= jugadors - max(0, marge_jugadors))
            & (games["minuts"] + minuts_preparacio <= minuts)
        )
        | forcat
    ]
    if excloure:
        pool = pool[~pool["nom"].isin(excloure) | pool["nom"].isin(incloure)]
    pool = pool.assign(puntuacio=_puntuacio(pool, prioritzar_nous, evitar_recents, jugadors))
    candidats = len(pool)

    forcats = pool[pool["nom"].isin(incloure)].drop_duplicates("nom")
    for _, g in forcats.iterrows():
        if not (g["min_jugadors"] <= jugadors <= g["max_jugadors"]):
            avisos.append(f"{g['nom']} és per a {int(g['min_jugadors'])}–{int(g['max_jugadors'])} "
                          f"jugadors i sou {jugadors}, però l'has inclòs igualment.")
    temps_forcats = float((forcats["minuts"] + minuts_preparacio).sum())
    if temps_forcats > minuts:
        avisos.append(f"Els jocs que vols incloure ja sumen {int(temps_forcats)} min "
                      f"(amb la preparació) i només en teniu {minuts}.")

    def buit():
        return Menu(pool.iloc[0:0].assign(plat=pd.Series(dtype=str)), minuts, minuts_preparacio, candidats, avisos)

    if pool.empty:
        marge = f" (ni amb un marge de {marge_jugadors})" if marge_jugadors > 0 else ""
        avisos.append(f"Cap joc de la col·lecció admet {jugadors} jugadors{marge} en {minuts} minuts.")
        return buit()

    # 1) Plat principal: dins la complexitat, preferint els que omplen bona part de la sessió.
    #    Si hi ha jocs inclosos dins la complexitat, el principal és un d'ells; si no, es busca
    #    entre la resta un que hi càpiga deixant lloc als inclosos.
    fraccio = FRACCIO_CIM if creixent else FRACCIO_PRINCIPAL

    def tria_principal(opcions, avisar=True):
        principals = opcions[opcions["pes"].between(lo, hi)]
        if principals.empty:
            if avisar:
                avisos.append("Cap joc encaixa amb la complexitat demanada; s'ha triat el més proper.")
            dist = (opcions["pes"].clip(lower=lo, upper=hi) - opcions["pes"]).abs().fillna(5)
            principals = opcions[dist == dist.min()]
        llargs = principals[principals["minuts"] >= fraccio * (minuts - minuts_preparacio)]
        if not llargs.empty:
            principals = llargs
        principals = principals.sort_values(["puntuacio", "minuts"], ascending=False)
        return _tria(principals, principals["puntuacio"], rng, temperatura)

    lliures = pool[~pool.index.isin(forcats.index)]
    if forcats.empty:
        principal = tria_principal(pool)
    elif forcats["pes"].between(lo, hi).any() or len(forcats) >= max_jocs:
        principal = tria_principal(forcats, avisar=False)
    else:
        caben = lliures[lliures["minuts"] + minuts_preparacio <= minuts - temps_forcats]
        principal = tria_principal(caben if not caben.empty else forcats, avisar=not caben.empty)

    escollits = [principal.name] + [i for i in forcats.index if i != principal.name]
    restant = minuts - float((pool.loc[escollits, "minuts"] + minuts_preparacio).sum())
    mecaniques = set(pool.loc[escollits, "mecanica"])

    # 2) Acompanyaments: lleugers i amb mecàniques diferents, mentre hi hagi temps.
    #    En complexitat creixent poden arribar fins al pes del cim, i es busquen pesos variats.
    #    En llarg → curt poden tenir qualsevol pes, però han de ser més curts que el primer.
    sostre = 5.0 if (creixent or decreixent) else PES_MAX_ACOMPANYAMENT
    pes_max = min(sostre, principal["pes"]) if pd.notna(principal["pes"]) and not decreixent else sostre
    durada_max = principal["minuts"] - 1 if decreixent else np.inf
    durades = list(pool.loc[escollits, "minuts"])
    pesos = list(pool.loc[escollits, "pes"])
    while len(escollits) < max_jocs:
        opcions = pool[
            ~pool.index.isin(escollits)
            & (pool["minuts"] + minuts_preparacio <= restant)
            & (pool["pes"].fillna(pes_max) <= pes_max)
            & (pool["minuts"] <= durada_max)
        ]
        if opcions.empty:
            break
        p = opcions["puntuacio"] - np.where(opcions["mecanica"].isin(mecaniques), 1.0, 0.0)
        if creixent:
            dist = np.array([np.nanmin(np.abs(np.array(pesos, dtype=float) - x)) if x == x else 0.0
                             for x in opcions["pes"]])
            p = p - np.where(dist < SALT_PES_CREIXENT, 1.5, 0.0)
        if decreixent:
            dist = np.array([min(abs(d - x) for d in durades) for x in opcions["minuts"]])
            p = p - np.where(dist < SALT_MINUTS_DECREIXENT, 1.5, 0.0)
        tria = _tria(opcions, p, rng, temperatura)
        escollits.append(tria.name)
        pesos.append(tria["pes"])
        durades.append(tria["minuts"])
        mecaniques.add(tria["mecanica"])
        restant -= tria["minuts"] + minuts_preparacio

    for i in escollits:
        g = pool.loc[i]
        if g["max_jugadors"] < jugadors and g["nom"] not in incloure:
            avisos.append(f"{g['nom']} és fins a {int(g['max_jugadors'])} jugadors i sou {jugadors}: "
                          "caldrà fer equips o que algú vagi rotant.")

    if decreixent:
        return _menu_llarg_a_curt(pool, principal, escollits[1:], minuts, minuts_preparacio, candidats, avisos)
    if creixent:
        return _menu_creixent(pool, principal, escollits[1:], minuts, minuts_preparacio, candidats, avisos)

    # 3) Ordre: el primer acompanyament (el més lleuger) d'aperitiu, la resta de postres
    acomp = pool.loc[escollits[1:]].sort_values(["pes", "minuts"], na_position="first")
    files = []
    if len(acomp):
        files.append(acomp.iloc[[0]].assign(plat=APERITIU))
    files.append(pool.loc[[principal.name]].assign(plat=PRINCIPAL))
    if len(acomp) > 1:
        files.append(acomp.iloc[1:].assign(plat=POSTRES))
    plats = pd.concat(files).reset_index(drop=True)
    _enllacos(plats)
    return Menu(plats, minuts, minuts_preparacio, candidats, avisos)


def _menu_creixent(pool, principal, altres, minuts, minuts_preparacio, candidats, avisos) -> Menu:
    """Ordena de menys a més pes i acaba amb el cim (el joc principal)."""
    # Els jocs inclosos a mà poden pesar més que el principal: s'ordena tot per pes
    plats = (pool.loc[altres + [principal.name]]
             .assign(_cim=lambda d: d.index == principal.name)
             .sort_values(["pes", "_cim", "minuts"], na_position="first")
             .drop(columns="_cim").reset_index(drop=True))
    etiquetes = [PUJADA] * len(plats)
    etiquetes[-1] = CIM
    if len(plats) > 1:
        etiquetes[0] = ESCALFAMENT
    plats["plat"] = etiquetes
    _enllacos(plats)
    return Menu(plats, minuts, minuts_preparacio, candidats, avisos)


def _menu_llarg_a_curt(pool, principal, altres, minuts, minuts_preparacio, candidats, avisos) -> Menu:
    """Comença pel joc llarg (el principal) i continua de més a menys durada."""
    # Els jocs inclosos a mà poden durar més que el principal: s'ordena tot per durada
    plats = (pool.loc[[principal.name] + altres]
             .assign(_primer=lambda d: d.index == principal.name)
             .sort_values(["minuts", "_primer", "pes"], ascending=False, na_position="last", kind="stable")
             .drop(columns="_primer").reset_index(drop=True))
    etiquetes = [MITJANA] * len(plats)
    etiquetes[0] = LLARGA
    if len(plats) > 1:
        etiquetes[-1] = CURTA
    plats["plat"] = etiquetes
    _enllacos(plats)
    return Menu(plats, minuts, minuts_preparacio, candidats, avisos)


def _enllacos(plats: pd.DataFrame) -> None:
    """Afegeix l'enllaç a BGG i, si el joc hi té fitxa, a correjocs.cat."""
    if not len(plats):
        plats["bgg"] = pd.Series(dtype=object)
        plats["correjocs"] = pd.Series(dtype=object)
        return
    plats["bgg"] = plats["objectid"].apply(bgg_url)
    plats["correjocs"] = [correjocs_url(i, n) for i, n in zip(plats["objectid"], plats["nom"])]


def custom_menu(
    games: pd.DataFrame,
    noms: list[str],
    minuts: int,
    jugadors: int,
    minuts_preparacio: int = 10,
    durades: dict[str, float] | None = None,
) -> Menu:
    """Menú triat a mà: els jocs `noms` en aquest ordre, amb durades opcionals pròpies.

    No filtra res: avisa si algun joc no admet els jugadors o si el menú no hi cap.
    """
    avisos: list[str] = []
    per_nom = games.drop_duplicates("nom").set_index("nom")
    noms = [n for n in dict.fromkeys(noms) if n in per_nom.index]
    plats = per_nom.loc[noms].reset_index() if noms else games.iloc[0:0].copy()
    if durades:
        plats["minuts"] = [float(durades.get(n, m)) for n, m in zip(plats["nom"], plats["minuts"])]
    plats["plat"] = [f"Joc {i}" for i in range(1, len(plats) + 1)]
    _enllacos(plats)
    for _, p in plats.iterrows():
        if not (p["min_jugadors"] <= jugadors <= p["max_jugadors"]):
            avisos.append(
                f"{p['nom']} és per a {int(p['min_jugadors'])}–{int(p['max_jugadors'])} jugadors i sou {jugadors}."
            )
    menu = Menu(plats.reset_index(drop=True), minuts, minuts_preparacio, len(plats), avisos)
    if menu.minuts_lliures < 0:
        avisos.append(f"El menú us fa passar {-menu.minuts_lliures} min del temps disponible.")
    return menu


def horari(menu: Menu, inici: time) -> list[tuple[str, str]]:
    """(hora d'inici, hora de final) de cada joc, comptant l'explicació abans de cadascun."""
    t = datetime.combine(datetime(2000, 1, 1), inici)
    out = []
    for m in menu.plats["minuts"]:
        t += timedelta(minutes=menu.minuts_preparacio)
        fi = t + timedelta(minutes=float(m))
        out.append((t.strftime("%H:%M"), fi.strftime("%H:%M")))
        t = fi
    return out
