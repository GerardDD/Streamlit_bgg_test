# Streamlit_bgg_test

App de Streamlit per explorar una ludoteca de BoardGameGeek: col·lecció, estadístiques de partides i un recomanador personalitzat.

## Executar en local

```bash
pip install -r requirements.txt
streamlit run streamlit_bgg.py
```

IMPORTANT: totes les llibreries de Python que es facin servir als `.py` han d'estar a `requirements.txt`, amb la versió fixada (`paquet==x.y.z`).

## Menú de jocs per a la sessió

La pàgina **Menu sessio** (`pages/Menu_sessio.py`) proposa quins jocs de la col·lecció en propietat jugar segons el temps disponible, el nombre de jugadors i la complexitat (pes de BGG) del plat principal:

- 🥗 **Aperitiu**: un joc lleuger per començar.
- 🍖 **Plat principal**: el joc gran de la sessió, dins la complexitat triada.
- 🍰 **Postres**: jocs lleugers per acabar, si sobra temps.

Amb la complexitat **Creixent** el menú va de més lleuger a més pesat: 🌱 escalfament, 🧗 pujada i 🏔️ el cim (un joc de pes 2,5 o més). Amb **Llarg → curt** es comença pel joc llarg (⏳) i es continua amb jocs cada cop més curts fins al ⚡ per tancar.

La proposta es tria a l'atzar entre els jocs que encaixen, afavorint els que teniu més ben valorats (cada visita i cada 🎲 en dona una de diferent), i per defecte resta punts als jocs jugats les últimes setmanes segons el registre de partides. Es reserva un temps d'explicació per joc, es poden prioritzar els jocs per estrenar, treure'n alguns i demanar una altra proposta amb 🎲. La lògica és a `session_menu.py` i fa servir el mateix `pages/collection.csv` que descarrega `scripts/download_bgg_data.py` (o el CSV pujat a la pàgina principal).

Amb **✍️ Fes-te'l a mida** tries tu els jocs (o parteixes de la proposta automàtica), canvies l'ordre i les durades en una taula i veus el temps previst, el temps lliure, l'horari de cada joc a partir de l'hora d'inici i avisos si algun joc no admet tants jugadors o si el menú no hi cap.

El menú es pot compartir: es descarrega com a imatge PNG (`menu_export.py`) amb cinc estils a triar (carta clàssica, clar, fosc, pissarra i taverna) i, si es vol, una decoració de fons amb plats, coberts, meeples i daus (`menu_decoracio.py`) o com a text amb format de WhatsApp per copiar i enganxar. La imatge fa servir la font DejaVu Serif, que `packages.txt` instal·la a Streamlit Community Cloud.

## Fonts de dades

- **Pàgina principal i recomanador**: CSV exportat manualment de BGG (*Collection → Export*), filtrant per *All* o *Owned* (els dos funcionen). Per defecte es fa servir `pages/collection.csv`; també es pot pujar un CSV des de la barra lateral de la pàgina principal i el recomanador el farà servir mentre duri la sessió.
- **Estadístiques de partides**: CSV exportat manualment de l'apartat *Plays*. Per defecte `pages/playsMrbrussels.csv`; es pot pujar un altre CSV des de la barra lateral de la pàgina.

### Descàrrega automàtica (`pages/collection.csv` i `pages/playsMrbrussels.csv`)

Ja no cal exportar-los a mà: la GitHub Action **Descarregar col·lecció i partides de BGG** (`.github/workflows/update-bgg-data.yml`) els baixa de l'API XML oficial de BGG cada dia (o manualment des de la pestanya *Actions*), actualitza les mecàniques dels jocs nous i fa commit només si alguna cosa ha canviat.

- L'usuari de BGG és `Mrbrussels` per defecte; es pot canviar amb la variable del repositori `BGG_USERNAME` (*Settings → Secrets and variables → Actions → Variables*).
- Fa servir el mateix secret `BGG_API_TOKEN` que l'actualització de mecàniques.
- La col·lecció inclou només els jocs en propietat, amb les mateixes columnes que l'exportació manual. Els camps privats (preu pagat, comentari privat...) i els recomanats per nombre de jugadors queden buits perquè l'API pública no els dona; l'app no els fa servir.

En local:

```bash
python scripts/download_bgg_data.py                    # col·lecció i partides
python scripts/download_bgg_data.py --only plays       # només partides
python scripts/download_bgg_data.py --username Altre   # un altre usuari
```

## Mecàniques de la col·lecció (`pages/bgg_mechanics_cache.csv`)

S'actualitzen automàticament amb la GitHub Action **Actualitzar mecàniques de BGG** (`.github/workflows/update-mechanics.yml`):

- cada dilluns,
- cada vegada que es puja un `pages/collection.csv` nou a `main`,
- o manualment des de la pestanya *Actions* (opció per tornar-ho a descarregar tot).

L'Action executa `scripts/update_mechanics_cache.py`, que consulta l'API XML oficial de BGG només per als jocs nous (o que no tenien mecàniques) i fa commit del CSV si ha canviat.

BGG demana registrar les aplicacions que fan servir la seva API. Si l'Action falla amb un error 401/403, cal crear un token d'aplicació a BGG i guardar-lo com a secret del repositori amb el nom `BGG_API_TOKEN` (*Settings → Secrets and variables → Actions*).

També es pot executar en local:

```bash
python scripts/update_mechanics_cache.py --dry-run   # quants jocs falten
python scripts/update_mechanics_cache.py             # actualitza la caché
```

Si les dades són en una altra carpeta, es poden indicar amb les variables d'entorn `BGG_COLLECTION_CSV` i `BGG_CACHE_CSV`. El notebook `Tests_Scrapping_bgg.ipynb` queda com a alternativa antiga.

## Proves

```bash
pip install -r requirements.txt -r requirements-dev.txt
python -m pytest -q
```

Les proves (`tests/`) obren cada pàgina amb `streamlit.testing` i comproven que carrega sense errors i que els filtres principals funcionen. S'executen automàticament a GitHub a cada push (`.github/workflows/tests.yml`).

## Tema

Els colors són a `.streamlit/config.toml` (versió clara i fosca). L'app segueix el mode del sistema i es pot canviar des del menú ⋮ → *Settings*.
