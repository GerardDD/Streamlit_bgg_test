"""Proves del menú de jocs per sessió (lògica i pàgina)."""
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from session_menu import APERITIU, POSTRES, PRINCIPAL, build_menu, prepare_games
from utils import UPLOADED_COLLECTION_KEY

PAGE = "../pages/Menu_sessio.py"

COLS = "objectname,objectid,own,itemtype,minplayers,maxplayers,playingtime,avgweight,rating,average,numplays,comment"
ROWS = [
    "Pesat Llarg,1,1,standalone,2,4,180,3.8,9,8,2,Construcció de motor",
    "Mitjà Gran,2,1,standalone,2,5,90,2.6,8,7.5,5,Draft",
    "Mitjà Curt,3,1,standalone,2,4,45,2.4,7,7,1,Losetas",
    "Lleuger A,4,1,standalone,2,8,20,1.3,7,7,10,Party",
    "Lleuger B,5,1,standalone,3,6,30,1.8,8,7,0,Gestió de mà",
    "Lleuger C,6,1,standalone,2,4,15,1.5,0,6.5,3,Party",
    "Expansió,7,1,expansion,2,4,30,1.0,10,9,0,Party",
    "No meu,8,0,standalone,2,4,30,1.5,10,9,0,Party",
    "Sense durada,9,1,standalone,2,4,0,1.5,10,9,0,Party",
    "Solitari,10,1,standalone,1,1,30,2.0,10,9,0,Puzle",
]


def raw():
    from io import StringIO
    return pd.read_csv(StringIO(COLS + "\n" + "\n".join(ROWS) + "\n"))


@pytest.fixture
def games():
    return prepare_games(raw())


def test_prepare_filters_owned_standalone_with_duration(games):
    noms = set(games["nom"])
    assert {"Expansió", "No meu", "Sense durada"}.isdisjoint(noms)
    assert len(games) == 7
    # Sense nota personal (0) es fa servir la de BGG
    assert games.set_index("nom").loc["Lleuger C", "nota"] == 6.5


def test_menu_fits_time_players_and_complexity(games):
    menu = build_menu(games, minuts=180, jugadors=4, complexitat="Mitjà", minuts_preparacio=10)
    assert menu.minuts_totals <= 180
    principal = menu.plats[menu.plats["plat"] == PRINCIPAL].iloc[0]
    assert principal["nom"] == "Mitjà Gran"
    assert 2 <= principal["pes"] <= 3
    assert (menu.plats["min_jugadors"] <= 4).all() and (menu.plats["max_jugadors"] >= 4).all()
    # Acompanyaments lleugers
    assert (menu.plats.loc[menu.plats["plat"] != PRINCIPAL, "pes"] <= 2.2).all()
    # Ordre: aperitiu, principal, postres
    plats = list(menu.plats["plat"])
    assert plats[0] == APERITIU and plats[1] == PRINCIPAL and set(plats[2:]) <= {POSTRES}


def test_menu_heavy_long_session(games):
    menu = build_menu(games, minuts=240, jugadors=3, complexitat="Pesat")
    principal = menu.plats[menu.plats["plat"] == PRINCIPAL].iloc[0]
    assert principal["nom"] == "Pesat Llarg"
    assert menu.minuts_lliures >= 0


def test_menu_short_session_only_main(games):
    menu = build_menu(games, minuts=30, jugadors=2, complexitat="Lleuger", minuts_preparacio=10)
    assert len(menu.plats) == 1
    assert menu.plats.iloc[0]["minuts"] <= 20


def test_menu_respects_max_games_and_exclusions(games):
    menu = build_menu(games, minuts=480, jugadors=4, max_jocs=2, excloure=["Mitjà Gran"])
    assert len(menu.plats) == 2
    assert "Mitjà Gran" not in set(menu.plats["nom"])


def test_menu_no_games_for_players(games):
    menu = build_menu(games, minuts=180, jugadors=12)
    assert menu.plats.empty
    assert menu.avisos and "12 jugadors" in menu.avisos[0]


def test_menu_falls_back_when_no_complexity_match(games):
    menu = build_menu(games, minuts=60, jugadors=2, complexitat="Pesat")
    assert not menu.plats.empty
    assert any("complexitat" in a for a in menu.avisos)


def test_prioritize_new_games(games):
    menu = build_menu(games, minuts=60, jugadors=4, complexitat="Lleuger", max_jocs=1,
                      prioritzar_nous=True, minuts_preparacio=0)
    assert menu.plats.iloc[0]["nom"] == "Lleuger B"


def test_seed_is_reproducible(games):
    a = build_menu(games, minuts=240, jugadors=4, llavor=7, varietat=3)
    b = build_menu(games, minuts=240, jugadors=4, llavor=7, varietat=3)
    assert list(a.plats["nom"]) == list(b.plats["nom"])


def test_real_collection_menu():
    from utils import COLLECTION_CSV
    games = prepare_games(pd.read_csv(COLLECTION_CSV))
    for jugadors, minuts, comp in [(2, 120, "Lleuger"), (4, 180, "Mitjà"), (3, 300, "Pesat"), (6, 150, "Qualsevol")]:
        menu = build_menu(games, minuts=minuts, jugadors=jugadors, complexitat=comp)
        assert not menu.plats.empty, (jugadors, minuts, comp)
        assert menu.minuts_totals <= minuts


# ------------------------------------------------------------------ pàgina

def run(session=None):
    at = AppTest.from_file(PAGE, default_timeout=120)
    for k, v in (session or {}).items():
        at.session_state[k] = v
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def test_page_default_collection():
    at = run()
    assert not at.error
    assert int(at.metric[0].value) >= 1
    assert any(PRINCIPAL in m.value for m in at.markdown)


def test_page_interactions():
    at = run()
    at.number_input[0].set_value(2).run()
    at.slider[0].set_value(1.5).run()
    at.radio[0].set_value("Lleuger").run()
    assert not at.exception
    assert int(at.metric[1].value.split()[0]) <= 90
    at.button[0].click().run()
    assert not at.exception


def test_page_uploaded_collection_no_match():
    csv = COLS + "\n" + ROWS[0] + "\n"
    at = run({UPLOADED_COLLECTION_KEY: {"name": "meu.csv", "data": csv.encode()}})
    at.number_input[0].set_value(8).run()
    assert at.warning and "8 jugadors" in at.warning[0].value


def test_prepare_dedups_same_game_with_other_name():
    from io import StringIO
    extra = [
        "Forest Shuffle,391163,1,standalone,2,5,60,2.2,8,8,1,Cartes",
        "Embosca't,391163,1,standalone,2,5,60,2.2,8,8,4,Cartes",
        "Carcassonne,822,1,standalone,2,5,45,1.9,7,7,0,Losetas",
        "Carcassonne,822,1,standalone,2,5,45,1.9,7,7,0,Losetas",
    ]
    df = pd.read_csv(StringIO(COLS + "\n" + "\n".join(ROWS + extra) + "\n"))
    games = prepare_games(df)
    assert games["objectid"].is_unique
    assert "Embosca't" in set(games["nom"]) and "Forest Shuffle" not in set(games["nom"])
    assert (games["nom"] == "Carcassonne").sum() == 1
    # L'ordre de la col·lecció es manté
    assert list(games["nom"][:7]) == list(prepare_games(raw())["nom"])


# ------------------------------------------------------------------ exportar

def test_export_png_and_text(games):
    import io
    from PIL import Image
    from menu_export import render_png, to_text

    menu = build_menu(games, minuts=180, jugadors=4, complexitat="Mitjà")
    img = Image.open(io.BytesIO(render_png(menu, 4, "Mitjà")))
    assert img.format == "PNG" and img.width == 1080 and img.height > 600

    text = to_text(menu, 4, "Mitjà")
    assert "4 jugadors · 3 h · complexitat mitjà" in text
    for nom in menu.plats["nom"]:
        assert nom in text
    assert PRINCIPAL in text


def test_export_png_long_names_wrap(games):
    import io
    from PIL import Image
    from menu_export import render_png

    llarg = games.assign(nom=games["nom"] + " amb un subtítol molt i molt llarg que no hi cap")
    menu = build_menu(llarg, minuts=120, jugadors=2)
    curt = build_menu(games, minuts=120, jugadors=2)
    h_llarg = Image.open(io.BytesIO(render_png(menu, 2, "Qualsevol"))).height
    h_curt = Image.open(io.BytesIO(render_png(curt, 2, "Qualsevol"))).height
    assert h_llarg > h_curt


def test_page_export_buttons():
    at = run()
    assert at.code and "Plat principal" in at.code[0].value


def test_export_themes_change_colors(games):
    import io
    from PIL import Image
    from menu_export import TEMES, render_png

    menu = build_menu(games, minuts=120, jugadors=2)
    fons = set()
    for nom, tema in TEMES.items():
        img = Image.open(io.BytesIO(render_png(menu, 2, "Qualsevol", tema=nom))).convert("RGB")
        fons.add(img.getpixel((10, 10)))
        assert img.getpixel((10, 10)) == Image.new("RGB", (1, 1), tema.fons).getpixel((0, 0))
    assert len(fons) == len(TEMES)


def test_page_theme_selector():
    at = run()
    radio = next(r for r in at.radio if "Estil" in r.label)
    for tema in radio.options:
        radio.set_value(tema).run()
        assert not at.exception, tema


# ------------------------------------------------------------------ complexitat creixent

def test_menu_increasing_complexity(games):
    from session_menu import CIM, ESCALFAMENT

    menu = build_menu(games, minuts=360, jugadors=4, complexitat="Creixent", minuts_preparacio=10)
    pesos = list(menu.plats["pes"])
    assert len(pesos) >= 3
    assert pesos == sorted(pesos)
    assert menu.plats.iloc[0]["plat"] == ESCALFAMENT and menu.plats.iloc[-1]["plat"] == CIM
    assert menu.plats.iloc[-1]["pes"] >= 2.5
    assert menu.minuts_totals <= 360
    # Hi ha algun joc entre lleuger i el cim (no només lleugers com a l'aperitiu/postres)
    assert any(2.2 < p < menu.plats.iloc[-1]["pes"] for p in pesos)


def test_menu_increasing_real_collection():
    from utils import COLLECTION_CSV
    games = prepare_games(pd.read_csv(COLLECTION_CSV))
    for jugadors, minuts in [(2, 180), (4, 240), (3, 360)]:
        menu = build_menu(games, minuts=minuts, jugadors=jugadors, complexitat="Creixent")
        pesos = list(menu.plats["pes"])
        assert len(pesos) >= 2, (jugadors, minuts)
        assert pesos == sorted(pesos), (jugadors, minuts, pesos)
        assert menu.minuts_totals <= minuts


def test_page_increasing_and_export():
    at = run()
    at.radio[0].set_value("Creixent").run()
    assert not at.exception
    assert any("Cim" in m.value for m in at.markdown)
    assert at.code and "Escalfament" in at.code[0].value


# ------------------------------------------------------------------ llarg → curt

def test_menu_long_to_short(games):
    from session_menu import CURTA, LLARG_A_CURT, LLARGA

    menu = build_menu(games, minuts=360, jugadors=4, complexitat=LLARG_A_CURT, minuts_preparacio=10)
    durades = list(menu.plats["minuts"])
    assert len(durades) >= 3
    assert durades == sorted(durades, reverse=True)
    assert durades[0] > durades[1]  # el primer és estrictament el més llarg
    assert menu.plats.iloc[0]["plat"] == LLARGA and menu.plats.iloc[-1]["plat"] == CURTA
    assert menu.minuts_totals <= 360


def test_menu_long_to_short_real_collection():
    from session_menu import LLARG_A_CURT
    from utils import COLLECTION_CSV
    games = prepare_games(pd.read_csv(COLLECTION_CSV))
    for jugadors, minuts in [(2, 180), (4, 240), (3, 360), (5, 120)]:
        menu = build_menu(games, minuts=minuts, jugadors=jugadors, complexitat=LLARG_A_CURT)
        durades = list(menu.plats["minuts"])
        assert len(durades) >= 2, (jugadors, minuts)
        assert durades == sorted(durades, reverse=True), (jugadors, minuts, durades)
        assert menu.minuts_totals <= minuts


def test_page_long_to_short_and_export():
    at = run()
    at.radio[0].set_value("Llarg → curt").run()
    assert not at.exception
    assert any("Partida llarga" in m.value for m in at.markdown)
    assert at.code and "de llarg a curt" in at.code[0].value
