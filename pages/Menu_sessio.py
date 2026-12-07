import streamlit as st

from menu_export import TEMA_PER_DEFECTE, TEMES, render_png, to_text
from session_menu import COMPLEXITATS, build_menu, prepare_games
from utils import (
    COLLECTION_CSV,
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

games = prepare_games(raw)

# ------------------------------------------------------------------ preferències

col1, col2 = st.columns(2)
with col1:
    jugadors = st.number_input("👥 Jugadors", min_value=1, max_value=20, value=4, step=1)
    hores = st.slider("⏱️ Temps disponible (hores)", min_value=0.5, max_value=8.0, value=3.0, step=0.25)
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
    excloure = st.multiselect("Treure del menú", sorted(games["nom"]))

if "menu_llavor" not in st.session_state:
    st.session_state["menu_llavor"] = None
if st.button("🎲 Una altra proposta"):
    st.session_state["menu_llavor"] = (st.session_state["menu_llavor"] or 0) + 1

menu = build_menu(
    games,
    minuts=int(round(hores * 60)),
    jugadors=int(jugadors),
    complexitat=complexitat,
    minuts_preparacio=preparacio,
    max_jocs=max_jocs,
    prioritzar_nous=prioritzar_nous,
    excloure=excloure,
    llavor=st.session_state["menu_llavor"],
)

# ------------------------------------------------------------------ menú

for avis in menu.avisos:
    st.warning(avis)

if menu.plats.empty:
    st.stop()

m1, m2, m3 = st.columns(3)
m1.metric("Jocs", len(menu.plats))
m2.metric("Temps previst", f"{menu.minuts_totals} min")
m3.metric("Temps lliure", f"{menu.minuts_lliures} min")

for _, plat in menu.plats.iterrows():
    with st.container(border=True):
        st.markdown(f"**{plat['plat']}** · [{plat['nom']}]({plat['bgg']})" if plat["bgg"] else
                    f"**{plat['plat']}** · {plat['nom']}")
        pes = f"{plat['pes']:.1f}" if plat["pes"] == plat["pes"] else "—"
        estrena = " · 🆕 per estrenar" if plat["partides"] == 0 else f" · {plat['partides']} partides"
        st.caption(
            f"⏱️ {int(plat['minuts'])} min · 🧠 pes {pes} · ⭐ {plat['nota']:.1f} · "
            f"👥 {int(plat['min_jugadors'])}–{int(plat['max_jugadors'])} · {plat['mecanica']}{estrena}"
        )

st.caption(
    f"{menu.candidats} jocs de la col·lecció encaixen amb {int(jugadors)} jugadors i el temps disponible. "
    "La durada de cada joc és la de BGG; el temps previst hi suma l'explicació i preparació."
)

# ------------------------------------------------------------------ exportar

st.subheader("📤 Compartir el menú")
tema = st.radio("🎨 Estil de la imatge", list(TEMES), index=list(TEMES).index(TEMA_PER_DEFECTE), horizontal=True)
imatge = render_png(menu, int(jugadors), complexitat, tema=tema)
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
text_menu = to_text(menu, int(jugadors), complexitat)
c2.download_button(
    "📝 Descarregar text",
    data=text_menu,
    file_name="menu_sessio.txt",
    mime="text/plain",
    width="stretch",
)
st.caption("Text per enganxar a WhatsApp (botó de copiar a la cantonada):")
st.code(text_menu, language=None)
