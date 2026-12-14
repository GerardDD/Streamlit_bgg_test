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


def test_menu_includes_forced_games(games):
    menu = build_menu(games, minuts=180, jugadors=4, complexitat="Mitjà", incloure=["Lleuger C"])
    assert "Lleuger C" in set(menu.plats["nom"])
    assert menu.minuts_totals <= 180
    # El principal continua sent un joc de pes mitjà
    assert menu.plats.loc[menu.plats["plat"] == PRINCIPAL, "pes"].between(2, 3).all()


def test_menu_forced_game_in_range_becomes_main(games):
    menu = build_menu(games, minuts=180, jugadors=4, complexitat="Mitjà", incloure=["Mitjà Curt"])
    assert menu.plats.loc[menu.plats["plat"] == PRINCIPAL, "nom"].iloc[0] == "Mitjà Curt"


def test_menu_forced_game_wins_over_exclusion_and_warns(games):
    menu = build_menu(games, minuts=120, jugadors=4, incloure=["Solitari"], excloure=["Solitari"])
    assert "Solitari" in set(menu.plats["nom"])
    assert any("Solitari" in a and "sou 4" in a for a in menu.avisos)


def test_menu_forced_games_leave_room(games):
    # Amb Pesat Llarg (180) + preparació, en 240 min només hi cap un acompanyament curt
    menu = build_menu(games, minuts=240, jugadors=4, complexitat="Lleuger", incloure=["Pesat Llarg"])
    assert "Pesat Llarg" in set(menu.plats["nom"])
    assert menu.minuts_totals <= 240


def test_menu_forced_games_keep_order_modes(games):
    from session_menu import LLARG_A_CURT
    menu = build_menu(games, minuts=360, jugadors=4, complexitat="Creixent", incloure=["Pesat Llarg"])
    assert list(menu.plats["pes"]) == sorted(menu.plats["pes"])
    menu = build_menu(games, minuts=300, jugadors=4, complexitat=LLARG_A_CURT, incloure=["Pesat Llarg"])
    durades = list(menu.plats["minuts"])
    assert durades == sorted(durades, reverse=True) and durades[0] == 180


def test_menu_forced_games_over_time_warns(games):
    menu = build_menu(games, minuts=60, jugadors=4, incloure=["Pesat Llarg"])
    assert list(menu.plats["nom"]) == ["Pesat Llarg"]
    assert any("190 min" in a for a in menu.avisos)


def test_menu_no_games_for_players(games):
    menu = build_menu(games, minuts=180, jugadors=12)
    assert menu.plats.empty
    assert menu.avisos and "12 jugadors" in menu.avisos[0]


def test_player_margin_accepts_games_slightly_too_small(games):
    # Lleuger A és fins a 8: amb 10 jugadors només hi entra amb un marge de 2 o més
    assert build_menu(games, minuts=180, jugadors=10).plats.empty
    assert build_menu(games, minuts=180, jugadors=10, marge_jugadors=1).plats.empty
    menu = build_menu(games, minuts=180, jugadors=10, marge_jugadors=2)
    assert list(menu.plats["nom"]) == ["Lleuger A"]
    assert any("Lleuger A" in a and "fins a 8" in a for a in menu.avisos)
    # El marge només afecta el màxim: no afegeix jocs amb un mínim massa alt
    assert "Lleuger B" not in set(build_menu(games, minuts=180, jugadors=2, marge_jugadors=4).plats["nom"])


def test_player_margin_prefers_games_that_fit_everyone(games):
    # Amb 5 jugadors i marge 1, Pesat Llarg (fins a 4, nota 9) entra però perd davant Mitjà Gran (fins a 5)
    menu = build_menu(games, minuts=120, jugadors=5, complexitat="Qualsevol", marge_jugadors=1, max_jocs=1)
    assert menu.plats["nom"].iloc[0] != "Pesat Llarg"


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


def radio(at, text):
    return next(r for r in at.radio if text in r.label)


def slider(at, text):
    return next(s for s in at.slider if text in s.label)


def test_page_default_collection():
    at = run()
    assert not at.error
    assert int(at.metric[0].value) >= 1
    assert any(PRINCIPAL in m.value for m in at.markdown)


def test_page_interactions():
    at = run()
    at.number_input[0].set_value(2).run()
    slider(at, "Temps disponible").set_value(1.5).run()
    radio(at, "Complexitat").set_value("Lleuger").run()
    assert not at.exception
    assert int(at.metric[1].value.split()[0]) <= 90
    at.button[0].click().run()
    assert not at.exception


def test_page_uploaded_collection_no_match():
    csv = COLS + "\n" + ROWS[0] + "\n"
    at = run({UPLOADED_COLLECTION_KEY: {"name": "meu.csv", "data": csv.encode()}})
    at.number_input[0].set_value(8).run()
    assert at.warning and "8 jugadors" in at.warning[0].value
    # Pesat Llarg és fins a 4: amb 8 jugadors no hi entra ni amb el marge màxim
    slider(at, "Marge de jugadors").set_value(4).run()
    assert at.warning and "marge de 4" in at.warning[0].value
    # amb 6 jugadors, sí (i temps perquè hi càpiga)
    at.number_input[0].set_value(6).run()
    slider(at, "Temps disponible").set_value(4.0).run()
    assert not at.exception
    assert any("fins a 4 jugadors" in w.value for w in at.warning)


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
    radio(at, "Complexitat").set_value("Creixent").run()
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
    radio(at, "Complexitat").set_value("Llarg → curt").run()
    assert not at.exception
    assert any("Partida llarga" in m.value for m in at.markdown)
    assert at.code and "de llarg a curt" in at.code[0].value



# ------------------------------------------------------------------ menú a mida

def test_custom_menu_order_durations_and_warnings(games):
    from session_menu import custom_menu

    menu = custom_menu(games, ["Lleuger A", "Pesat Llarg", "Solitari"], minuts=180, jugadors=4,
                       minuts_preparacio=10, durades={"Pesat Llarg": 150})
    assert list(menu.plats["nom"]) == ["Lleuger A", "Pesat Llarg", "Solitari"]
    assert list(menu.plats["plat"]) == ["Joc 1", "Joc 2", "Joc 3"]
    assert menu.plats.iloc[1]["minuts"] == 150
    assert menu.minuts_totals == 20 + 150 + 30 + 30
    assert any("Solitari" in a and "1–1" in a for a in menu.avisos)
    assert any("passar 50 min" in a for a in menu.avisos)


def test_custom_menu_ignores_unknown_and_duplicates(games):
    from session_menu import custom_menu

    menu = custom_menu(games, ["Lleuger A", "No existeix", "Lleuger A"], minuts=60, jugadors=4)
    assert list(menu.plats["nom"]) == ["Lleuger A"]
    assert not menu.avisos


def test_schedule(games):
    from datetime import time
    from session_menu import custom_menu, horari

    menu = custom_menu(games, ["Lleuger A", "Mitjà Curt"], minuts=120, jugadors=4, minuts_preparacio=10)
    assert horari(menu, time(17, 0)) == [("17:10", "17:30"), ("17:40", "18:25")]


def test_export_custom_with_schedule_and_overtime(games):
    import io
    from datetime import time
    from PIL import Image
    from menu_export import render_png, to_text
    from session_menu import PERSONALITZAT, custom_menu

    menu = custom_menu(games, ["Pesat Llarg", "Mitjà Gran"], minuts=180, jugadors=4)
    text = to_text(menu, 4, PERSONALITZAT, inici=time(17, 0))
    assert "menú a mida" in text and "*Joc 1*" in text
    assert "17:10–20:10" in text
    assert "us passeu 110 min" in text
    img = Image.open(io.BytesIO(render_png(menu, 4, PERSONALITZAT, inici=time(17, 0))))
    assert img.width == 1080


def test_page_custom_menu():
    at = run()
    radio(at, "Com vols").set_value("✍️ Fes-te'l a mida").run()
    assert not at.exception
    assert any("Tria uns quants jocs" in i.value for i in at.info)

    next(b for b in at.button if "Partir" in b.label).click().run()
    assert not at.exception
    escollits = at.multiselect[-1].value
    assert len(escollits) >= 1
    assert any("Joc 1" in m.value for m in at.markdown)
    assert at.code and "menú a mida" in at.code[0].value

    at.multiselect[-1].set_value(escollits[:1]).run()
    assert not at.exception
    assert int(at.metric[0].value) == 1


# ------------------------------------------------------------------ varietat

def test_random_proposals_are_varied():
    from utils import COLLECTION_CSV
    games = prepare_games(pd.read_csv(COLLECTION_CSV))
    principals = set()
    tots = set()
    for llavor in range(20):
        menu = build_menu(games, minuts=180, jugadors=4, complexitat="Mitjà", llavor=llavor)
        principals.add(menu.plats.loc[menu.plats["plat"] == PRINCIPAL, "nom"].iloc[0])
        tots |= set(menu.plats["nom"])
        assert menu.minuts_totals <= 180
    assert len(principals) >= 5
    assert len(tots) >= 20


def test_random_still_prefers_better_rated(games):
    import collections
    c = collections.Counter()
    for llavor in range(200):
        menu = build_menu(games, minuts=60, jugadors=4, complexitat="Lleuger", max_jocs=1,
                          llavor=llavor, minuts_preparacio=0)
        c[menu.plats.iloc[0]["nom"]] += 1
    # Lleuger B (nota 8) surt més que Lleuger C (nota 6.5)
    assert c["Lleuger B"] > c["Lleuger C"]


def test_last_played_and_avoid_recent(games):
    plays = pd.DataFrame({
        "Game ID": [5, 5, 4],
        "Date": ["2026-12-01", "2026-10-01", "2026-06-01"],
    })
    g = add_last_played_fixture(games, plays)
    per_nom = g.set_index("nom")["dies_sense_jugar"]
    assert per_nom["Lleuger B"] == 7
    assert per_nom["Lleuger A"] == 190
    assert pd.isna(per_nom["Lleuger C"])

    sense = build_menu(g, minuts=40, jugadors=4, complexitat="Lleuger", max_jocs=1, minuts_preparacio=0)
    amb = build_menu(g, minuts=40, jugadors=4, complexitat="Lleuger", max_jocs=1, minuts_preparacio=0,
                     evitar_recents=True)
    assert sense.plats.iloc[0]["nom"] == "Lleuger B"
    assert amb.plats.iloc[0]["nom"] != "Lleuger B"


def add_last_played_fixture(games, plays):
    from session_menu import add_last_played
    return add_last_played(games, plays, avui="2026-12-08")


def test_last_played_without_plays(games):
    from session_menu import add_last_played
    assert add_last_played(games, None)["dies_sense_jugar"].isna().all()
    assert add_last_played(games, pd.DataFrame({"x": [1]}))["dies_sense_jugar"].isna().all()


# ------------------------------------------------------------------ decoració

def test_decoration_icons_are_drawn():
    from menu_decoracio import ALCADA_PARAMENT, dau, fons_decorat, forquilla, ganivet, meeple, parament, plat

    for icona in (meeple(80, "#000"), forquilla(100, "#000"), ganivet(100, "#000"), plat(80, "#000"), dau(60, "#000")):
        assert icona.mode == "RGBA" and icona.getbbox() is not None  # hi ha alguna cosa dibuixada
    fons = fons_decorat(1080, 1500, "#000")
    assert fons.size == (1080, 1500) and fons.getbbox() is not None
    # El fons és subtil: cap píxel gaire opac
    assert fons.getchannel("A").getextrema()[1] <= 70
    assert parament(1080, "#000", "#f00").size == (1080, ALCADA_PARAMENT)


def test_export_with_and_without_decoration(games):
    import io
    from PIL import Image
    from menu_export import TEMES, render_png

    menu = build_menu(games, minuts=180, jugadors=4)
    for tema in TEMES:
        amb = Image.open(io.BytesIO(render_png(menu, 4, "Qualsevol", tema=tema)))
        sense = Image.open(io.BytesIO(render_png(menu, 4, "Qualsevol", tema=tema, decoracio=False)))
        assert amb.mode == "RGB" and amb.height > sense.height
        # La decoració afegeix colors al fons
        assert len(amb.getcolors(1 << 20)) > len(sense.getcolors(1 << 20))


def test_page_include_and_exclude():
    at = run()
    inc = next(m for m in at.multiselect if m.label == "Incloure al menú")
    nom = inc.options[0]
    inc.set_value([nom]).run()
    assert not at.exception
    assert any(nom in m.value for m in at.markdown)
    exc = next(m for m in at.multiselect if m.label == "Treure del menú")
    assert nom not in exc.options


# ------------------------------------------------------------------ correjocs.cat

def test_correjocs_url_per_id_i_per_nom():
    from utils import correjocs_url

    # Per id de BGG, encara que el nom de la col·lecció sigui en anglès
    assert correjocs_url(146228, "1714: The Case of the Catalans") == \
        "https://correjocs.cat/jocs/1714-el-cas-dels-catalans/"
    # Pel nom, sense importar majúscules, accents ni puntuació
    assert correjocs_url(None, "pam tomaquet") == "https://correjocs.cat/jocs/pam-tomaquet/"
    assert correjocs_url(float("nan"), "Calçotada Wars") == "https://correjocs.cat/jocs/calcotada-wars/"
    # Jocs sense fitxa, i seqüeles que no són el mateix joc
    assert correjocs_url(13, "Catan") is None
    assert correjocs_url(190220, "La Fallera Calavera 2: els ingredients de la discòrdia") is None


def test_menu_enllaca_correjocs():
    from menu_export import to_text
    from session_menu import custom_menu

    files = ROWS + ["Shikoku,250781,1,standalone,2,4,45,2.0,8,7,1,Cartes"]
    from io import StringIO
    games = prepare_games(pd.read_csv(StringIO(COLS + "\n" + "\n".join(files) + "\n")))
    menu = custom_menu(games, ["Shikoku", "Lleuger A"], minuts=120, jugadors=4)
    enllacos = dict(zip(menu.plats["nom"], menu.plats["correjocs"]))
    assert enllacos["Shikoku"] == "https://correjocs.cat/jocs/shikoku/"
    assert pd.isna(enllacos["Lleuger A"])
    text = to_text(menu, 4, "Personalitzat")
    assert "📖 https://correjocs.cat/jocs/shikoku/" in text
    assert text.count("correjocs.cat") == 1


def test_menu_automatic_te_columna_correjocs(games):
    menu = build_menu(games, minuts=180, jugadors=4, complexitat="Mitjà")
    assert "correjocs" in menu.plats.columns
    assert menu.plats["correjocs"].isna().all()
