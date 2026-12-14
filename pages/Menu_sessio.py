import streamlit as st

from menu_export import TEMA_PER_DEFECTE, TEMES, render_png, to_text
from datetime import time

import os
import random

from session_menu import COMPLEXITATS, PERSONALITZAT, add_last_played, build_menu, custom_menu, horari, prepare_games
from utils import (
    COLLECTION_CSV,
    PLAYS_CSV,
    UPLOADED_PLAYS_KEY,
    UPLOADED_COLLECTION_KEY,
    load_shared_csv,
    uploaded_name,
)

st.set_page_config(page_title="Menú de la sessió", page_icon="🍽️", layout="centered")

st.title("🍽️ Menú de jocs per a la sessió")
st.caption(
    "Digues quant de temps teniu, quants sou i quina complexitat us ve de gust, "
    "i et proposo un menú de jocs de la ludoteca per omplir la sessió."
)

raw = load_shared_csv(UPLOADED_COLLECTION_KEY, COLLECTION_CSV)
nom_pujat = uploaded_name(UPLOADED_COLLECTION_KEY)
if nom_pujat:
    st.sidebar.info(f"Col·lecció: **{nom_pujat}** (pujada a la pàgina principal)")

falten = [c for c in ["objectname", "minplayers", "maxplayers", "playingtime"] if c not in raw.columns]
if falten:
    st.error("⚠️ Al CSV de la col·lecció li falten columnes: " + ", ".join(falten))
    st.stop()

try:
    plays = (load_shared_csv(UPLOADED_PLAYS_KEY, PLAYS_CSV)
             if st.session_state.get(UPLOADED_PLAYS_KEY) or os.path.exists(PLAYS_CSV) else None)
except Exception:  # un CSV de partides dolent no ha d'impedir fer el menú
    plays = None
games = add_last_played(prepare_games(raw), plays)

# ------------------------------------------------------------------ preferències

AUTOMATIC = "🤖 Proposta automàtica"
A_MIDA = "✍️ Fes-te'l a mida"
mode = st.radio("Com vols fer el menú?", [AUTOMATIC, A_MIDA], horizontal=True)

col1, col2 = st.columns(2)
with col1:
    jugadors = st.number_input("👥 Jugadors", min_value=1, max_value=20, value=4, step=1)
    marge_jugadors = st.slider(
        "↕️ Marge de jugadors", 0, 4, 0,
        help="Accepta també jocs amb un màxim de fins a aquests jugadors menys. "
             "Per exemple, amb 12 jugadors i marge 2 també surten jocs de fins a 10 "
             "(fent equips o rotant). Els que admeten tothom tenen preferència.",
    )
    hores = st.slider("⏱️ Temps disponible (hores)", min_value=0.5, max_value=8.0, value=3.0, step=0.25)
    inici = st.time_input("🕐 Hora d'inici", value=time(17, 0), step=900)
with col2:
    complexitat = st.radio(
        "🧠 Complexitat i ordre",
        list(COMPLEXITATS),
        index=1,
        help="Pes de BGG: lleuger 1–2, mitjà 2–3, pesat 3–5. Aperitiu i postres sempre són lleugers. "
             "Creixent: els jocs van de més lleuger a més pesat i s'acaba amb un joc de pes 2,5 o més. "
             "Llarg → curt: primer el joc llarg i després jocs cada cop més curts.",
    )
    preparacio = st.slider("🧩 Explicació i preparació per joc (min)", 0, 30, 10, step=5)

with st.expander("Més opcions"):
    max_jocs = st.slider("Màxim de jocs al menú", 1, 6, 4)
    prioritzar_nous = st.checkbox("Prioritzar jocs per estrenar o poc jugats")
    evitar_recents = st.checkbox(
        "Evitar jocs jugats fa poc", value=True,
        help="Resta punts als jocs jugats les últimes 2 setmanes (i menys als de l'últim mes), "
             "segons el registre de partides.",
    )
    # Un joc no pot ser alhora a «incloure» i a «treure»: cada llista amaga el que ja és a l'altra
    incloure = st.multiselect(
        "Incloure al menú",
        sorted(set(games["nom"]) - set(st.session_state.get("menu_excloure", []))),
        key="menu_incloure",
        help="Aquests jocs sortiran segur al menú; la resta s'omple amb el temps que quedi.",
    )
    excloure = st.multiselect(
        "Treure del menú",
        sorted(set(games["nom"]) - set(incloure)),
        key="menu_excloure",
    )

# Cada visita comença amb una proposta diferent; 🎲 en demana una altra
if st.session_state.get("menu_llavor") is None:
    st.session_state["menu_llavor"] = random.randrange(1_000_000)
if mode == AUTOMATIC and st.button("🎲 Una altra proposta"):
    st.session_state["menu_llavor"] += 1

minuts = int(round(hores * 60))
proposta = build_menu(
    games,
    minuts=minuts,
    jugadors=int(jugadors),
    complexitat=complexitat,
    minuts_preparacio=preparacio,
    max_jocs=max_jocs,
    prioritzar_nous=prioritzar_nous,
    excloure=excloure,
    incloure=incloure,
    llavor=st.session_state["menu_llavor"],
    evitar_recents=evitar_recents,
    marge_jugadors=int(marge_jugadors),
)

# ------------------------------------------------------------------ menú a mida

if mode == AUTOMATIC:
    menu, modalitat = proposta, complexitat
else:
    modalitat = PERSONALITZAT
    st.subheader("✍️ El teu menú")
    if st.button("↪️ Partir de la proposta automàtica"):
        st.session_state["menu_a_mida"] = list(proposta.plats["nom"])

    info = games.drop_duplicates("nom").set_index("nom")

    def etiqueta(nom):
        g = info.loc[nom]
        avis = "" if g["min_jugadors"] <= jugadors <= g["max_jugadors"] else " ⚠️"
        return f"{nom} · {int(g['minuts'])} min · {int(g['min_jugadors'])}–{int(g['max_jugadors'])} j{avis}"

    escollits = st.multiselect(
        "Tria els jocs (en l'ordre que els voleu jugar)",
        sorted(info.index),
        key="menu_a_mida",
        format_func=etiqueta,
        placeholder="Escriu per cercar un joc...",
    )
    if not escollits:
        st.info("Tria uns quants jocs, o parteix de la proposta automàtica i canvia el que vulguis.")
        st.stop()

    taula = info.loc[escollits, ["minuts", "pes", "min_jugadors", "max_jugadors"]].reset_index()
    taula.insert(0, "ordre", range(1, len(taula) + 1))
    editada = st.data_editor(
        taula,
        key=f"editor_{hash(tuple(escollits))}",
        hide_index=True,
        width="stretch",
        disabled=["nom", "pes", "min_jugadors", "max_jugadors"],
        column_config={
            "ordre": st.column_config.NumberColumn("Ordre", min_value=1, step=1,
                                                   help="Canvia els números per reordenar"),
            "nom": "Joc",
            "minuts": st.column_config.NumberColumn("Minuts", min_value=1, step=5,
                                                    help="Ajusta la durada si la de BGG no us quadra"),
            "pes": st.column_config.NumberColumn("Pes", format="%.1f"),
            "min_jugadors": "Mín. j.",
            "max_jugadors": "Màx. j.",
        },
    )
    editada = editada.sort_values("ordre", kind="stable")
    menu = custom_menu(
        games,
        list(editada["nom"]),
        minuts=minuts,
        jugadors=int(jugadors),
        minuts_preparacio=preparacio,
        durades=dict(zip(editada["nom"], editada["minuts"])),
    )

# ------------------------------------------------------------------ menú

for avis in menu.avisos:
    st.warning(avis)

if menu.plats.empty:
    st.stop()

hores_jocs = horari(menu, inici)
final = hores_jocs[-1][1]
m1, m2, m3, m4 = st.columns(4)
m1.metric("Jocs", len(menu.plats))
m2.metric("Temps previst", f"{menu.minuts_totals} min")
m3.metric("Temps lliure", f"{menu.minuts_lliures} min")
m4.metric("Acabeu a les", final)

for (_, plat), (de, a) in zip(menu.plats.iterrows(), hores_jocs):
    with st.container(border=True):
        titol = (f"**{plat['plat']}** · [{plat['nom']}]({plat['bgg']})" if plat["bgg"] else
                 f"**{plat['plat']}** · {plat['nom']}")
        if isinstance(plat.get("correjocs"), str):
            titol += f" · [📖 Fitxa a correjocs.cat]({plat['correjocs']})"
        st.markdown(titol)
        pes = f"{plat['pes']:.1f}" if plat["pes"] == plat["pes"] else "—"
        estrena = " · 🆕 per estrenar" if plat["partides"] == 0 else f" · {plat['partides']} partides"
        st.caption(
            f"🕐 {de}–{a} · ⏱️ {int(plat['minuts'])} min · 🧠 pes {pes} · ⭐ {plat['nota']:.1f} · "
            f"👥 {int(plat['min_jugadors'])}–{int(plat['max_jugadors'])} · {plat['mecanica']}{estrena}"
        )

if mode == AUTOMATIC:
    st.caption(
        f"{menu.candidats} jocs de la col·lecció encaixen amb {int(jugadors)} jugadors"
        f"{f' (marge de {int(marge_jugadors)})' if marge_jugadors else ''} i el temps disponible. "
        "Es trien a l'atzar afavorint els que teniu més ben valorats. "
        "La durada de cada joc és la de BGG; el temps previst hi suma l'explicació i preparació."
    )
else:
    st.caption("L'horari compta l'explicació i preparació abans de cada joc.")

# ------------------------------------------------------------------ exportar

st.subheader("📤 Compartir el menú")
tema = st.radio("🎨 Estil de la imatge", list(TEMES), index=list(TEMES).index(TEMA_PER_DEFECTE), horizontal=True)
ca, cb = st.columns(2)
amb_hores = ca.checkbox("Incloure l'horari", value=True)
decoracio = cb.checkbox("Decoració (plats, coberts i meeples)", value=True)
hora = inici if amb_hores else None
imatge = render_png(menu, int(jugadors), modalitat, tema=tema, inici=hora, decoracio=decoracio)
with st.expander("👀 Previsualitzar la imatge"):
    st.image(imatge, width="stretch")
c1, c2 = st.columns(2)
c1.download_button(
    "🖼️ Descarregar imatge (PNG)",
    data=imatge,
    file_name="menu_sessio.png",
    mime="image/png",
    width="stretch",
)
text_menu = to_text(menu, int(jugadors), modalitat, inici=hora)
c2.download_button(
    "📝 Descarregar text",
    data=text_menu,
    file_name="menu_sessio.txt",
    mime="text/plain",
    width="stretch",
)
st.caption("Text per enganxar a WhatsApp (botó de copiar a la cantonada):")
st.code(text_menu, language=None)
