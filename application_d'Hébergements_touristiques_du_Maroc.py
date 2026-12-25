"""Morocco Tourism Accommodation Dashboard - v5 (regions, opportunities, corrected PCA).

Reads data/morocco_tourism_accommodation_final.csv (made by the notebook).
Counts = LISTED ESTABLISHMENTS of an official directory. They are NOT arrivals,
occupancy, capacity, prices, revenue or tourism performance.
Run:  python -m streamlit run app.py
"""
import re
import unicodedata
from collections import Counter
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

DATA_FILE = Path(__file__).parent / "data" / "morocco_tourism_accommodation_final.csv"
EXTRACTION_DATE = "2026-12-13"
NAVY = "#0B1F3A"
MUTED = "#5B6B7F"
ORANGE = "#F28C28"

# name: (categorical colours, sequential scheme)
PALETTES = {
    "Sarcelle": (["#0F8B8D", "#2563A8", "#C99A2E", "#7FD6D8", "#8E6BBF", "#E07A5F", "#9AA7B8"], "tealblues"),
    "Marine & or": (["#0A1F44", "#C89B3C", "#3A6EA5", "#8FB8DE", "#B5446E", "#5FA8A0", "#9AA7B8"], "blues"),
    "Océan": (["#1D4ED8", "#0EA5E9", "#14B8A6", "#F59E0B", "#8B5CF6", "#EF4444", "#94A3B8"], "blues"),
    "Coucher de soleil": (["#E4572E", "#F3A712", "#29335C", "#A8C686", "#669BBC", "#B5446E", "#9AA7B8"], "orangered"),
    "Forêt": (["#2D6A4F", "#74C69D", "#D4A373", "#40916C", "#BC6C25", "#6D597A", "#9AA7B8"], "greens"),
}

# Approximate centre of each province / prefecture / tourist area (lat, lon).
# Keys are lower-case, accent-free, words separated by spaces. Matching is by whole words.
COORDS = {
    "marrakech": (31.63, -8.00), "essaouira": (31.51, -9.77), "fes": (34.03, -5.00),
    "al haouz": (31.35, -7.95), "agadir ida outanane": (30.42, -9.60), "agadir": (30.42, -9.60),
    "ouarzazate": (30.92, -6.89), "casablanca": (33.57, -7.59), "errachidia": (31.93, -4.43),
    "azilal": (31.96, -6.57), "meknes": (33.89, -5.55), "inezgane ait melloul": (30.36, -9.55),
    "berkane": (34.92, -2.32), "berkan": (34.92, -2.32), "nador": (35.17, -2.93), "midelt": (32.68, -4.74),
    "oued ed dahab": (23.70, -15.93), "oued eddahab": (23.70, -15.93), "dakhla": (23.70, -15.93),
    "rabat": (34.02, -6.84), "sale": (34.05, -6.80), "skhirat temara": (33.85, -7.03),
    "tanger assilah": (35.76, -5.80), "tanger": (35.76, -5.80), "tetouan": (35.57, -5.37),
    "chefchaouen": (35.17, -5.27), "al hoceima": (35.25, -3.94), "larache": (35.19, -6.15),
    "ouezzane": (34.80, -5.58), "fahs anjra": (35.70, -5.50), "mdiq fnideq": (35.68, -5.32),
    "oujda angad": (34.68, -1.91), "oujda": (34.68, -1.91), "taourirt": (34.41, -2.90),
    "jerada": (34.31, -2.16), "figuig": (32.11, -1.23), "guercif": (34.23, -3.35), "taza": (34.21, -4.01),
    "taounate": (34.54, -4.64), "sefrou": (33.83, -4.83), "moulay yacoub": (34.08, -5.18),
    "ifrane": (33.53, -5.11), "boulemane": (33.36, -4.73), "khenifra": (32.94, -5.67),
    "khouribga": (32.88, -6.91), "beni mellal": (32.34, -6.36), "fquih ben salah": (32.50, -6.69),
    "kelaa des sraghna": (32.05, -7.41), "rehamna": (32.24, -7.95), "youssoufia": (32.25, -8.53),
    "safi": (32.30, -9.24), "chichaoua": (31.54, -8.76), "el jadida": (33.23, -8.50),
    "sidi bennour": (32.65, -8.43), "settat": (33.00, -7.62), "benslimane": (33.62, -7.12),
    "ben slimane": (33.62, -7.12), "berrechid": (33.27, -7.59), "nouaceur": (33.37, -7.58),
    "mediouna": (33.45, -7.51), "mohammedia": (33.69, -7.38), "kenitra": (34.26, -6.58),
    "sidi kacem": (34.22, -5.70), "sidi slimane": (34.26, -5.93), "khemisset": (33.82, -6.07),
    "taroudant": (30.47, -8.88), "tiznit": (29.70, -9.73), "sidi ifni": (29.38, -10.17),
    "guelmim": (28.99, -10.06), "tan tan": (28.44, -11.10), "assa zag": (28.61, -9.43),
    "tata": (29.74, -7.97), "zagora": (30.33, -5.84), "tinghir": (31.51, -5.53),
    "chtouka ait baha": (30.07, -9.17), "laayoune": (27.15, -13.20), "boujdour": (26.13, -14.48),
    "es semara": (26.74, -11.67), "aousserd": (22.55, -14.33), "driouch": (34.98, -3.38),
    "taghazout": (30.54, -9.71), "mazagan": (33.25, -8.55), "lixus": (35.20, -6.12),
    "saidia": (35.09, -2.23), "sidi bernoussi": (33.60, -7.50), "ain chock": (33.55, -7.60),
    "ain sebaa hay mohammadi": (33.60, -7.53), "anfa": (33.59, -7.65), "fahs": (35.70, -5.50),
    "tafraoute": (29.72, -8.98), "tarfaya": (27.94, -12.93), "smara": (26.74, -11.67),
}

# One province -> one region (12 official regions of Morocco). Each province appears once.
PROVINCE_TO_REGION = {
    # Tanger-Tétouan-Al Hoceïma
    "tanger assilah": "Tanger-Tétouan-Al Hoceïma", "tanger": "Tanger-Tétouan-Al Hoceïma",
    "tetouan": "Tanger-Tétouan-Al Hoceïma", "chefchaouen": "Tanger-Tétouan-Al Hoceïma",
    "al hoceima": "Tanger-Tétouan-Al Hoceïma", "larache": "Tanger-Tétouan-Al Hoceïma",
    "ouezzane": "Tanger-Tétouan-Al Hoceïma", "fahs anjra": "Tanger-Tétouan-Al Hoceïma",
    "fahs": "Tanger-Tétouan-Al Hoceïma", "mdiq fnideq": "Tanger-Tétouan-Al Hoceïma",
    "driouch": "Tanger-Tétouan-Al Hoceïma", "lixus": "Tanger-Tétouan-Al Hoceïma",
    # L'Oriental
    "oujda angad": "L'Oriental", "oujda": "L'Oriental", "taourirt": "L'Oriental",
    "jerada": "L'Oriental", "figuig": "L'Oriental", "guercif": "L'Oriental",
    "nador": "L'Oriental", "berkane": "L'Oriental", "berkan": "L'Oriental", "saidia": "L'Oriental",
    # Fès-Meknès
    "fes": "Fès-Meknès", "meknes": "Fès-Meknès", "sefrou": "Fès-Meknès",
    "moulay yacoub": "Fès-Meknès", "ifrane": "Fès-Meknès", "boulemane": "Fès-Meknès",
    "taza": "Fès-Meknès", "taounate": "Fès-Meknès",
    # Rabat-Salé-Kénitra
    "rabat": "Rabat-Salé-Kénitra", "sale": "Rabat-Salé-Kénitra", "salé": "Rabat-Salé-Kénitra",
    "skhirat temara": "Rabat-Salé-Kénitra", "kenitra": "Rabat-Salé-Kénitra",
    "sidi kacem": "Rabat-Salé-Kénitra", "sidi slimane": "Rabat-Salé-Kénitra",
    "khemisset": "Rabat-Salé-Kénitra",
    # Béni Mellal-Khénifra
    "beni mellal": "Béni Mellal-Khénifra", "fquih ben salah": "Béni Mellal-Khénifra",
    "khouribga": "Béni Mellal-Khénifra", "khenifra": "Béni Mellal-Khénifra",
    "azilal": "Béni Mellal-Khénifra",
    # Casablanca-Settat
    "casablanca": "Casablanca-Settat", "mohammedia": "Casablanca-Settat",
    "settat": "Casablanca-Settat", "berrechid": "Casablanca-Settat",
    "benslimane": "Casablanca-Settat", "ben slimane": "Casablanca-Settat",
    "nouaceur": "Casablanca-Settat", "mediouna": "Casablanca-Settat",
    "el jadida": "Casablanca-Settat", "sidi bennour": "Casablanca-Settat",
    "sidi bernoussi": "Casablanca-Settat", "ain chock": "Casablanca-Settat",
    "ain sebaa hay mohammadi": "Casablanca-Settat", "anfa": "Casablanca-Settat",
    "mazagan": "Casablanca-Settat",
    # Marrakech-Safi
    "marrakech": "Marrakech-Safi", "essaouira": "Marrakech-Safi", "al haouz": "Marrakech-Safi",
    "chichaoua": "Marrakech-Safi", "kelaa des sraghna": "Marrakech-Safi",
    "rehamna": "Marrakech-Safi", "youssoufia": "Marrakech-Safi", "safi": "Marrakech-Safi",
    # Drâa-Tafilalet
    "ouarzazate": "Drâa-Tafilalet", "errachidia": "Drâa-Tafilalet", "midelt": "Drâa-Tafilalet",
    "tinghir": "Drâa-Tafilalet", "zagora": "Drâa-Tafilalet",
    # Souss-Massa
    "agadir ida outanane": "Souss-Massa", "agadir": "Souss-Massa",
    "inezgane ait melloul": "Souss-Massa", "taroudant": "Souss-Massa",
    "tiznit": "Souss-Massa", "chtouka ait baha": "Souss-Massa",
    "tata": "Souss-Massa", "tafraoute": "Souss-Massa", "taghazout": "Souss-Massa",
    # Guelmim-Oued Noun
    "guelmim": "Guelmim-Oued Noun", "tan tan": "Guelmim-Oued Noun",
    "assa zag": "Guelmim-Oued Noun", "sidi ifni": "Guelmim-Oued Noun",
    # Laâyoune-Sakia El Hamra
    "laayoune": "Laâyoune-Sakia El Hamra", "boujdour": "Laâyoune-Sakia El Hamra",
    "tarfaya": "Laâyoune-Sakia El Hamra", "es semara": "Laâyoune-Sakia El Hamra",
    "smara": "Laâyoune-Sakia El Hamra",
    # Dakhla-Oued Ed-Dahab
    "oued ed dahab": "Dakhla-Oued Ed-Dahab", "oued eddahab": "Dakhla-Oued Ed-Dahab",
    "dakhla": "Dakhla-Oued Ed-Dahab", "aousserd": "Dakhla-Oued Ed-Dahab",
}

# Provinces that are really tourist zones, not admin provinces
TOURIST_ZONES = {"taghazout", "mazagan", "lixus", "saidia", "anfa",
                 "sidi bernoussi", "ain chock", "ain sebaa hay mohammadi"}

# Product segments (used by the "Opportunités" page). Order matters: first match wins.
SEGMENT_RULES = [
    ("Résidences touristiques", ("résidence", "residence", "appart")),
    ("Hôtels", ("hotel", "hôtel")),
    ("Maisons d'hôtes & riads", ("riad", "maison")),
    ("Rural & écotourisme", ("auberge", "gite", "gîte", "ferme", "relais", "ecolodge")),
    ("Camping & bivouac", ("camp", "bivouac")),
    ("Clubs & villages de vacances", ("club", "village")),
]

st.set_page_config(page_title="Tableau de bord — Tourisme Maroc", page_icon="🏨", layout="wide")


# ------------------------------------------------------------------ derive helpers
def parse_type(raw):
    """'Hôtel 4 étoiles' -> type_kind='hôtel', level_value=4, level_kind='star'."""
    s = str(raw).strip()
    m_star = re.search(r"(\d)\s*[\*★]", s)
    m_cat = re.search(r"(\d)\s*(?:ème|ere|ère|e)\s*cat", s, re.I)
    if m_star:
        level_value, level_kind, cut = int(m_star.group(1)), "star", m_star.start()
    elif m_cat:
        level_value, level_kind, cut = int(m_cat.group(1)), "category", m_cat.start()
    else:
        level_value, level_kind, cut = np.nan, None, len(s)
    kind = s[:cut].strip(" -–—,.").lower()
    return pd.Series({"type_kind": kind or "unknown",
                      "level_value": level_value, "level_kind": level_kind})


def norm_name(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", " ", s).strip()


def to_segment(fam):
    f = str(fam).lower()
    for seg, kws in SEGMENT_RULES:
        if any(k in f for k in kws):
            return seg
    return "Autres"


def gini(x):
    x = np.sort(np.asarray(x, dtype=float))
    n = x.size
    if n == 0 or x.sum() == 0:
        return 0.0
    return float((2 * np.sum(np.arange(1, n + 1) * x) - (n + 1) * x.sum())
                 / (n * x.sum()))


def concentration(counts_series):
    p = (counts_series / counts_series.sum())
    p = p[p > 0]
    if p.empty:
        return {"Gini": 0.0, "HHI": 0.0, "Effective N": 0.0, "Top1": 0.0, "Top5": 0.0}
    return {
        "Gini": gini(counts_series.values),
        "HHI": float((p ** 2).sum() * 10000),
        "Effective N": float(1 / (p ** 2).sum()),
        "Top1": float(p.iloc[0]),
        "Top5": float(p.head(5).sum()),
    }


# ------------------------------------------------------------------ data
@st.cache_data
def load_data(path, stamp):
    return pd.read_csv(path)


if not DATA_FILE.exists():
    st.error(f"Fichier de données introuvable : {DATA_FILE}")
    st.stop()

try:
    stamp = (DATA_FILE.stat().st_mtime_ns, DATA_FILE.stat().st_size)
    df = load_data(DATA_FILE, stamp)
except Exception as e:
    st.error(f"Impossible de lire le CSV ({DATA_FILE.name}) : {e}")
    st.stop()

REQUIRED_COLS = {"province", "establishment_name", "accommodation_type",
                 "accommodation_family", "category", "address",
                 "name_length", "name_word_count", "address_length",
                 "has_address", "star_level", "category_level", "name_kind"}
missing_cols = REQUIRED_COLS - set(df.columns)
if missing_cols:
    st.error(f"Colonnes requises manquantes : {sorted(missing_cols)}. "
             "Relancez le notebook de préparation ou restaurez le CSV attendu.")
    st.stop()

# --- derived columns ---
df["province_clean"] = df["province"].fillna("").str.lower().str.strip()
# Régions : comparaison sans accents ni ponctuation, plus les écritures propres à l'annuaire
def _key(p):
    p = unicodedata.normalize("NFKD", str(p)).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", " ", p).strip()


REGION_ALIASES = {
    "agadir idaoutanane": "agadir", "m diq fnideq": "mdiq fnideq", "mohammadia": "mohammedia",
    "rhamna": "rehamna", "skhirate temara": "skhirat temara", "ouazzane": "ouezzane", "fkih ben salah": "fquih ben salah",
    "el kelaa des sraghna": "kelaa des sraghna", "assilah": "tanger", "el hajeb": "meknes",
    "inezgane ait melloul": "inezgane ait melloul", "biladi agadir": "agadir",
    "biladi ifrane": "ifrane", "biladi kenitra": "kenitra",
}
df["region"] = (df["province"].map(_key).replace(REGION_ALIASES)
                .map(PROVINCE_TO_REGION).fillna("Inconnue"))
df["geo_kind"] = np.where(df["province_clean"].isin(TOURIST_ZONES),
                          "Tourist zone", "Province / préfecture")
df["segment"] = df["accommodation_family"].map(to_segment)
df[["type_kind", "level_value", "level_kind"]] = df["accommodation_type"].apply(parse_type)
df["star"] = np.where(df["level_kind"] == "star", df["level_value"], np.nan)
df["name_key"] = df["establishment_name"].map(norm_name)
df["has_address"] = df["address"].notna()
df["addr_len"] = df["address"].fillna("").str.len()
df["addr_has_street_kw"] = df["address"].fillna("").str.contains(
    r"\b(rue|avenue|av\.?|bd|boulevard|route|quartier|hay|lot|r[ée]sidence)\b",
    case=False, regex=True)
df["addr_has_postal"] = df["address"].fillna("").str.contains(r"\b\d{5}\b")
df["addr_usable"] = df["addr_has_street_kw"] | df["addr_has_postal"]

ALL_REG = sorted(df["region"].dropna().unique())
ALL_PROV = sorted(df["province"].dropna().unique())
ALL_FAM = sorted(df["accommodation_family"].dropna().unique())
ALL_CAT = sorted(df["category"].dropna().unique())


# ------------------------------------------------------------------ sidebar
def reset_filters():
    for k in ("f_reg", "f_prov", "f_fam", "f_cat"):
        st.session_state[k] = []
    st.session_state["f_addr"] = False
    st.session_state["q"] = ""
    st.session_state["top_n"] = 10
    st.session_state["share"] = False


with st.sidebar:
    st.markdown("### 🏨 Tourisme Maroc")
    st.caption("Annuaire d'hébergement · explorer, filtrer, comparer")

    st.markdown("**🎨 Apparence**")
    style = st.selectbox("Style de graphique", ["Barres", "Sucettes", "Colonnes", "Donut"], key="style")
    pal_name = st.selectbox("Thème de couleurs", list(PALETTES), key="pal")
    fill = st.radio("Couleur des barres", ["Uni", "Dégradé"], horizontal=True, key="fill")
    top_n = st.slider("Top N", 5, 20, 10, step=5, key="top_n")
    share = st.toggle("Show % of total", key="share",
                      help="Bascule les graphiques entre effectifs et pourcentages de la vue courante.")

    st.divider()
    st.markdown("**🔎 Filtres**")
    st.multiselect("Région", ALL_REG, key="f_reg", placeholder="Toutes les régions")
    st.multiselect("Province / zone", ALL_PROV, key="f_prov", placeholder="Toutes les provinces")
    st.multiselect("Famille d'hébergement", ALL_FAM, key="f_fam", placeholder="Toutes les familles")
    st.multiselect("Niveau / étoiles", ALL_CAT, key="f_cat", placeholder="Tous les niveaux")
    st.checkbox("Seulement les établissements avec adresse", key="f_addr")
    st.button("↺ Réinitialiser les filtres", on_click=reset_filters)

PAL, SCHEME = PALETTES[pal_name]
P0 = PAL[0]


def mix(hex_color, t):
    """Blend a hex colour with white; t = share of white."""
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    f = lambda c: int(c + (255 - c) * t)
    return "#%02X%02X%02X" % (f(r), f(g), f(b))


st.markdown(
    f"""<style>
    .block-container{{padding-top:3.6rem;max-width:1450px}}
    section[data-testid="stSidebar"]{{background:#F4F7FA}}
    .hero{{background:linear-gradient(120deg,{NAVY} 0%,{P0} 140%);color:#fff;border-radius:18px;
          padding:26px 30px;margin-bottom:14px}}
    .hero .eyebrow{{font-size:.72rem;letter-spacing:.12em;opacity:.75;font-weight:600}}
    .hero h1{{color:#fff!important;margin:.2rem 0 .3rem 0;padding:0;font-size:2.1rem;font-weight:800}}
    .hero p{{margin:0;opacity:.85;font-size:.95rem}}
    div[data-testid="stProgress"] div[role="progressbar"] > div,
    .stProgress > div > div > div > div{{background-color:{P0}!important}}
    </style>""",
    unsafe_allow_html=True,
)

# ------------------------------------------------------------------ filtering
view = df
if st.session_state.get("f_reg"):
    view = view[view["region"].isin(st.session_state["f_reg"])]
if st.session_state.get("f_prov"):
    view = view[view["province"].isin(st.session_state["f_prov"])]
if st.session_state.get("f_fam"):
    view = view[view["accommodation_family"].isin(st.session_state["f_fam"])]
if st.session_state.get("f_cat"):
    view = view[view["category"].isin(st.session_state["f_cat"])]
if st.session_state.get("f_addr"):
    view = view[view["address"].notna()]

st.markdown(
    f"""<div class="hero"><div class="eyebrow">ANNUAIRE DU MINISTÈRE DU TOURISME · EXTRAIT LE {EXTRACTION_DATE}</div>
    <h1>Hébergement touristique au Maroc</h1>
    <p>{len(view):,} of {len(df):,} établissements recensés dans la vue · inscriptions seulement, pas les arrivées ni l'occupation</p></div>""",
    unsafe_allow_html=True,
)
with st.sidebar:
    st.caption(f"**{len(view):,}** sur {len(df):,} établissements dans la vue")

if view.empty:
    st.warning("Aucun établissement ne correspond aux filtres actuels. Utilisez « Réinitialiser les filtres » dans la barre latérale.")
    st.stop()


# ------------------------------------------------------------------ helpers
def chart(c):
    c = (c.configure_view(stroke=None)
          .configure_axis(gridColor="#E6ECF2", labelColor=NAVY, titleColor=MUTED, domainColor="#CBD5E1")
          .configure_legend(labelColor=NAVY, titleColor=MUTED))
    try:
        st.altair_chart(c, width="stretch")
    except TypeError:
        st.altair_chart(c, use_container_width=True)


def table(d, **kw):
    try:
        st.dataframe(d, width="stretch", hide_index=True, **kw)
    except TypeError:
        st.dataframe(d, use_container_width=True, hide_index=True, **kw)


def to_rank(vc, n=None):
    """value_counts Series -> dataframe name/count/share/label (share of current view)."""
    d = vc.rename("count").rename_axis("name").reset_index()
    if n:
        d = d.head(n)
    d["share"] = d["count"] / len(view) * 100
    d["label"] = [f"{s:.1f}%" if share else f"{v:,}" for v, s in zip(d["count"], d["share"])]
    return d


def counts(series, n=None):
    return to_rank(series.value_counts(), n)


def color_enc(val):
    if fill == "Dégradé":
        return alt.Color(f"{val}:Q", legend=None, scale=alt.Scale(range=[mix(P0, 0.65), P0]))
    return alt.value(P0)


def rank_chart(d, label):
    """One ranking drawn in the style chosen in the sidebar."""
    val = "share" if share else "count"
    ttl = "% des établissements dans la vue" if share else "Établissements"
    order = list(d["name"])
    tip = [alt.Tooltip("name:N", title=label),
           alt.Tooltip("count:Q", title="Établissements", format=","),
           alt.Tooltip("share:Q", title="% of view", format=".1f")]
    vmax = float(d[val].max()) * 1.2 if len(d) else 1
    n = len(d)

    if style == "Donut":
        dd = d.copy()
        rest = 100 - dd["share"].sum() if len(dd) else 0
        if rest > 0.05 and d["name"].nunique() < 40:
            other_n = int(round(len(view) - dd["count"].sum()))
            if other_n > 0:
                dd = pd.concat([dd, pd.DataFrame([{"name": "Autre", "count": other_n,
                                                   "share": rest, "label": ""}])], ignore_index=True)
        order = list(dd["name"])
        arc = alt.Chart(dd).mark_arc(innerRadius=62, outerRadius=118, stroke="white", strokeWidth=2).encode(
            theta=alt.Theta("count:Q", stack=True),
            color=alt.Color("name:N", sort=order, scale=alt.Scale(domain=order, scheme=SCHEME),
                            legend=alt.Legend(title=None, labelLimit=200, symbolType="circle")),
            order=alt.Order("count:Q", sort="descending"),
            tooltip=tip)
        center = (alt.Chart(pd.DataFrame({"t": [f"{int(dd['count'].sum()):,}"]}))
                  .mark_text(fontSize=22, fontWeight=700, color=NAVY).encode(text="t:N"))
        return alt.layer(arc, center).properties(height=270)

    if style == "Colonnes":
        base = alt.Chart(d).encode(
            x=alt.X("name:N", sort=order, title=None, axis=alt.Axis(labelAngle=-40, labelLimit=160)),
            y=alt.Y(f"{val}:Q", title=ttl, scale=alt.Scale(domainMax=vmax)), tooltip=tip)
        bars = base.mark_bar(color=P0, cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(color=color_enc(val))
        txt = base.mark_text(dy=-7, color=NAVY, fontSize=11).encode(text="label:N")
        return (bars + txt).properties(height=300)

    base = alt.Chart(d).encode(
        y=alt.Y("name:N", sort=order, title=None, axis=alt.Axis(labelLimit=240, labelOverlap=False)),
        x=alt.X(f"{val}:Q", title=ttl, scale=alt.Scale(domainMax=vmax)), tooltip=tip)
    h = max(150, 29 * n + 40)
    if style == "Sucettes":
        stem = base.mark_rule(strokeWidth=2.5, color=mix(P0, 0.35)).encode(x2=alt.value(0))
        dot = base.mark_circle(size=170).encode(color=color_enc(val))
        txt = base.mark_text(align="left", dx=11, color=NAVY, fontSize=11).encode(text="label:N")
        return (stem + dot + txt).properties(height=h)
    bars = base.mark_bar(cornerRadiusEnd=4, height={"band": 0.72}).encode(color=color_enc(val))
    txt = base.mark_text(align="left", dx=5, color=NAVY, fontSize=11).encode(text="label:N")
    return (bars + txt).properties(height=h)


def card(title, subtitle=None, help_text=None):
    box = st.container(border=True)
    with box:
        st.markdown(f"**{title}**", help=help_text)
        if subtitle:
            st.caption(subtitle)
    return box


def kpi(col, label, value, ratio, note, help_text=None):
    with col:
        with st.container(border=True):
            st.metric(label, value, help=help_text)
            st.progress(float(min(max(ratio, 0.0), 1.0)))
            st.caption(note)


def pct_bar(d, label, xtitle):
    base = alt.Chart(d).encode(
        y=alt.Y("name:N", sort=list(d["name"]), title=None, axis=alt.Axis(labelLimit=240, labelOverlap=False)),
        x=alt.X("pct:Q", title=xtitle, scale=alt.Scale(domain=[0, 100])),
        tooltip=[alt.Tooltip("name:N", title=label), alt.Tooltip("pct:Q", title=xtitle, format=".1f"),
                 alt.Tooltip("n:Q", title="Établissements", format=",")])
    bars = base.mark_bar(cornerRadiusEnd=4, color=P0, height={"band": 0.72})
    txt = base.mark_text(align="left", dx=5, color=NAVY, fontSize=11).encode(text=alt.Text("pct:Q", format=".1f"))
    return (bars + txt).properties(height=max(150, 29 * len(d) + 40))


# ------------------------------------------------------------------ numbers
total = len(view)
prov_counts = view["province"].value_counts()
reg_counts = view["region"].value_counts()
fam_counts = counts(view["accommodation_family"])
top_fam = fam_counts.iloc[0]
with_addr = view["address"].notna().mean()
usable_addr = view["addr_usable"].mean()
stars = view[view["star"].notna()].copy()
stars["star"] = stars["star"].astype(int)
top5_share = prov_counts.head(5).sum() / total
hi_star = int((stars["star"] >= 4).sum()) if len(stars) else 0
dup_mask = view.duplicated(subset=["name_key", "province"], keep=False)
dup_count = int(dup_mask.sum())
conc = concentration(prov_counts)

PAGES = ["Données", "Vue d'ensemble", "Régions", "Provinces", "Carte", "Types & niveaux",
         "Noms & adresses", "Établissements", "Opportunités", "Préparation", "ACP",
         "Simulation", "À propos des données"]
# Navigation persistante (remplace st.tabs, qui revient au 1er onglet à chaque rerun)
page = st.radio("Section", PAGES, horizontal=True, key="page", label_visibility="collapsed")

# ================= Dataset (6.1)
if page == 'Données':
    with card("Charger un jeu de données", "Utiliser le fichier collecté ou téléverser votre propre CSV"):
        up = st.file_uploader("Téléverser un CSV (optionnel)", type=["csv"], key="csv_up")
        if up is not None:
            try:
                custom = pd.read_csv(up)
                st.success(f"Chargé {len(custom):,} lignes × {custom.shape[1]} colonnes depuis {up.name}")
                c1, c2 = st.columns(2)
                c1.metric("Lignes (téléversé)", f"{len(custom):,}")
                c2.metric("Colonnes (téléversé)", f"{custom.shape[1]}")
                st.dataframe(custom.head(10), hide_index=True)
                miss_up = pd.DataFrame({
                    "Colonne": custom.columns,
                    "Manquant": [int(custom[c].isna().sum()) for c in custom.columns],
                    "% manquant": (custom.isna().mean() * 100).round(2).values,
                })
                st.markdown("**Valeurs manquantes — fichier téléversé**")
                st.dataframe(miss_up, hide_index=True)
            except Exception as e:
                st.error(f"Impossible de lire le CSV : {e}")

    with card("Dimensions et premières lignes", "Le jeu de données collecté"):
        c1, c2, c3 = st.columns(3)
        c1.metric("Lignes", f"{len(view):,}")
        c2.metric("Colonnes", f"{view.shape[1]}")
        c3.metric("Colonnes numériques", f"{view.select_dtypes('number').shape[1]}")
        st.markdown("**10 premières lignes**")
        st.dataframe(view.head(10), hide_index=True)

    with card("Valeurs manquantes par colonne", "Nombre et pourcentage de valeurs manquantes dans la vue courante"):
        miss = pd.DataFrame({
            "Colonne": view.columns,
            "Type": [str(view[c].dtype) for c in view.columns],
            "Manquant": [int(view[c].isna().sum()) for c in view.columns],
            "% manquant": (view.isna().sum() / max(len(view), 1) * 100).round(2).values,
        })
        table(miss, height=420,
              column_config={"% manquant": st.column_config.ProgressColumn(
                  "% manquant", format="%.2f%%", min_value=0, max_value=100)})

# --- name-kind classifier (heuristic, derived from establishment_name) ---
NAME_PATTERNS = [
    ("Riad",        r"\briad\b"),
    ("Dar",         r"\bdar\b"),
    ("Kasbah / Ksar", r"\b(kasbah|ksar|kasba)\b"),
    ("Hotel / Resort", r"\b(hotel|hôtel|resort|palace|suites?)\b"),
    ("Auberge / Gîte", r"\b(auberge|g[iî]te|maison|refuge)\b"),
    ("Camp / Bivouac", r"\b(camp|camping|bivouac|glamping)\b"),
    ("Brand chain", r"\b(ibis|novotel|mercure|sofitel|marriott|hilton|radisson|hyatt|sheraton|four seasons|m[öo]venpick|accor)\b"),
    ("Beach / Marina", r"\b(plage|beach|marina|port)\b"),
]


def classify_name(s):
    t = str(s).lower()
    for label, pat in NAME_PATTERNS:
        if re.search(pat, t):
            return label
    return "Autre"


# ================= Overview
if page == "Vue d'ensemble":
    view_name_kind = view["establishment_name"].map(classify_name)

    with card("Matrice de corrélation — variables numériques",
              "Corrélation de Pearson · révèle les colonnes redondantes à exclure de l'ACP",
              "Valeurs proches de +1/−1 = redondance. address_available et has_address sont attendus parfaitement corrélés."):
        num_cols_corr = [c for c in ["name_length", "name_word_count", "address_length",
                                     "address_available", "has_address",
                                     "star_level", "category_level"]
                         if c in view.columns]
        if len(num_cols_corr) >= 2:
            corr = view[num_cols_corr].astype(float).corr().round(3)
            corr_long = corr.reset_index().melt(id_vars="index", var_name="var2", value_name="r")
            corr_long = corr_long.rename(columns={"index": "var1"})
            base_c = alt.Chart(corr_long).encode(
                x=alt.X("var2:N", title=None, axis=alt.Axis(labelAngle=-40, labelLimit=160)),
                y=alt.Y("var1:N", title=None, axis=alt.Axis(labelLimit=160)),
            )
            rect = base_c.mark_rect().encode(
                color=alt.Color("r:Q", scale=alt.Scale(scheme="redblue", domain=[-1, 1],
                                                       reverse=True),
                                legend=alt.Legend(title="Pearson r")),
                tooltip=["var1:N", "var2:N", "r:Q"])
            txt_c = base_c.mark_text(fontSize=11).encode(
                text="r:Q",
                color=alt.condition(alt.datum.r > 0.5, alt.value("white"), alt.value(NAVY)))
            chart((rect + txt_c).properties(height=400))
            st.caption("Redundant pairs (|r| > 0.95) should be reduced to one variable before PCA.")
        else:
            st.info("Need at least 2 numeric columns to build a correlation matrix.")

    # ---------- KPI row 1: scale
    k = st.columns(4)
    kpi(k[0], "Établissements", f"{total:,}", total / len(df), f"{total / len(df):.1%} of the directory",
        "Établissements recensés dans la vue courante.")
    kpi(k[1], "Régions / provinces", f"{reg_counts.size} / {prov_counts.size}",
        prov_counts.size / df["province"].nunique(),
        f"sur {df['region'].nunique()} régions · {df['province'].nunique()} provinces",
        "Valeurs distinctes des champs Région et Province/Préfecture (inclut quelques zones touristiques).")
    kpi(k[2], "Famille dominante", str(top_fam["name"]).capitalize(), top_fam["share"] / 100,
        f"{top_fam['count']:,} establishments · {top_fam['share']:.1f}%")
    kpi(k[3], "Avec adresse", f"{with_addr:.1%}", with_addr,
        f"{int(view['address'].isna().sum()):,} manquantes · {usable_addr:.1%} utilisables",
        "Complétude des données, pas un indicateur touristique.")

    # ---------- KPI row 2: concentration
    k = st.columns(4)
    kpi(k[0], "Province dominante", str(prov_counts.index[0]), prov_counts.iloc[0] / total,
        f"{prov_counts.iloc[0]:,} establishments · {prov_counts.iloc[0] / total:.1%}")
    kpi(k[1], "Part du top 5 des provinces", f"{top5_share:.1%}", top5_share, "Concentration des inscriptions",
        "Part de la vue courante détenue par les 5 plus grandes provinces / zones.")
    kpi(k[2], "Gini (provinces)", f"{conc['Gini']:.2f}", conc["Gini"],
        "0 = uniforme · 1 = tout dans une", "Inégalité des inscriptions entre provinces.")
    kpi(k[3], "Provinces effectives", f"{conc['Effective N']:.1f}",
        conc["Effective N"] / max(prov_counts.size, 1), f"sur {prov_counts.size} réelles",
        "Nombre équivalent de provinces de taille égale.")

    # ---------- KPI row 3: quality
    k = st.columns(4)
    kpi(k[0], "Classés étoile (★)", f"{len(stars):,}", len(stars) / total,
        f"{hi_star:,} sont 4★ ou 5★" if len(stars) else "aucun dans cette vue",
        "Établissements dont le niveau est écrit en étoiles.")
    kpi(k[1], "Médiane par province", f"{int(prov_counts.median())}",
        min(prov_counts.median() / max(prov_counts.max(), 1), 1),
        f"taille typique · max = {prov_counts.max():,}",
        "La moitié des provinces / zones ont moins d'inscriptions.")
    kpi(k[2], "Doublons potentiels", f"{dup_count:,}", dup_count / total,
        f"{view['name_key'].nunique():,} noms uniques",
        "Lignes partageant nom normalisé + province.")
    kpi(k[3], "Adresse utilisable", f"{usable_addr:.1%}", usable_addr,
        "mot-clé de rue ou code postal",
        "Plus strict que « avec adresse » : requiert un mot de rue ou un code postal à 5 chiffres.")

    # ---------- 2-up: rankings
    a, b = st.columns(2)
    with a:
        with card(f"Top {top_n} provinces / zones", "Nombre d'établissements recensés"):
            chart(rank_chart(counts(view["province"], top_n), "Province / area"))
    with b:
        with card("Familles d'hébergement", "Toutes les familles dans la vue courante"):
            chart(rank_chart(fam_counts, "Family"))

    # ---------- 2-up: concentration + long tail
    a, b = st.columns(2)
    with a:
        with card("Courbe de concentration", "Part cumulée · provinces classées par taille décroissante",
                  "Courbe de Lorenz de l'annuaire. Plus elle s'affaisse sous la diagonale, plus la concentration est forte."):
            cum = (prov_counts.cumsum() / total * 100).reset_index()
            cum.columns = ["province", "cum"]
            cum["rank"] = range(1, len(cum) + 1)
            line = alt.Chart(cum).encode(
                x=alt.X("rank:Q", title="Provinces classées"),
                y=alt.Y("cum:Q", title="% cumulé des établissements",
                        scale=alt.Scale(domain=[0, 100])),
                tooltip=[alt.Tooltip("rank:Q", title="Rank"),
                         alt.Tooltip("province:N", title="Province / zone"),
                         alt.Tooltip("cum:Q", title="Cumulative %", format=".1f")])
            area = line.mark_area(color=mix(P0, 0.6), opacity=0.7)
            ln = line.mark_line(color=P0, strokeWidth=3)
            diag = (alt.Chart(pd.DataFrame({"x": [0, len(cum)], "y": [0, 100]}))
                    .mark_line(strokeDash=[4, 4], color="#94A3B8").encode(x="x:Q", y="y:Q"))
            rules = (alt.Chart(pd.DataFrame({"y": [50, 80]}))
                     .mark_rule(strokeDash=[5, 4], color="#94A3B8").encode(y="y:Q"))
            ann = (alt.Chart(pd.DataFrame({
                        "x": [5], "y": [top5_share * 100],
                        "t": [f"Top 5 = {top5_share:.1%}"]}))
                   .mark_text(align="left", dx=6, dy=-6, color="#C89B3C", fontSize=12)
                   .encode(x="x:Q", y="y:Q", text="t:N"))
            chart(area + ln + diag + rules + ann)
    with b:
        with card("Longue traîne", "Combien de provinces ont N établissements",
                  "Axe x en log. Si les barres décroissent vite, quelques provinces dominent."):
            tail = prov_counts.rename("n").reset_index()
            hist = alt.Chart(tail).mark_bar(color=P0, cornerRadiusEnd=4).encode(
                x=alt.X("n:Q", bin=alt.Bin(maxbins=18), title="Établissements par province"),
                y=alt.Y("count():Q", title="Provinces"),
                tooltip=[alt.Tooltip("n:Q", bin=True, title="Établissements"),
                         alt.Tooltip("count():Q", title="Provinces")])
            chart(hist.properties(height=270))

    # ---------- Family mix in top provinces
    with card("Mix des familles dans les principales provinces", "Top 6 familles, autres regroupées"):
        top_p = list(prov_counts.head(top_n).index)
        fam_top = list(view["accommodation_family"].value_counts().head(6).index)
        sub = view[view["province"].isin(top_p)].copy()
        sub["family"] = sub["accommodation_family"].where(
            sub["accommodation_family"].isin(fam_top), "autre")
        g = sub.groupby(["province", "family"]).size().rename("count").reset_index()
        order = fam_top + ["autre"]
        chart(alt.Chart(g).mark_bar().encode(
            y=alt.Y("province:N", sort=top_p, title=None,
                    axis=alt.Axis(labelLimit=240, labelOverlap=False)),
            x=alt.X("count:Q", stack="normalize" if share else "zero",
                    title="% of establishments" if share else "Établissements",
                    axis=alt.Axis(format="%") if share else alt.Axis()),
            color=alt.Color("family:N", sort=order,
                            scale=alt.Scale(domain=order, range=PAL[:len(order)]),
                            legend=alt.Legend(orient="bottom", title=None)),
            order=alt.Order("family:N", sort="ascending"),
            tooltip=[alt.Tooltip("province:N", title="Province / zone"),
                     alt.Tooltip("family:N", title="Famille"),
                     alt.Tooltip("count:Q", title="Établissements", format=",")],
        ).properties(height=max(170, 30 * len(top_p) + 50)))

    # ---------- 2-up: family × level + name kind
    a, b = st.columns(2)
    with a:
        with card("Heatmap famille × niveau", "Comment chaque famille est classée (effectifs, couleur sqrt)",
                  "Cellules vides = aucun établissement de cette famille à ce niveau. Montre quelles familles sont réellement classées."):
            fl = view.copy()
            fl["level_lbl"] = fl["category"].fillna("sans niveau")
            top_fam_h = list(fl["accommodation_family"].value_counts().head(10).index)
            hm_f = (fl[fl["accommodation_family"].isin(top_fam_h)]
                    .groupby(["accommodation_family", "level_lbl"])
                    .size().rename("count").reset_index())
            if hm_f.empty:
                st.info("Not enough data for a heatmap.")
            else:
                level_order = [l for l in fl["level_lbl"].value_counts().index]
                base_h = alt.Chart(hm_f).encode(
                    x=alt.X("level_lbl:N", sort=level_order, title=None,
                            axis=alt.Axis(labelAngle=-40)),
                    y=alt.Y("accommodation_family:N", sort=top_fam_h, title=None,
                            axis=alt.Axis(labelLimit=220)))
                rect_h = base_h.mark_rect().encode(
                    color=alt.Color("count:Q",
                                    scale=alt.Scale(scheme=SCHEME, type="sqrt"),
                                    legend=alt.Legend(title="Établissements")),
                    tooltip=[alt.Tooltip("accommodation_family:N", title="Famille"),
                             alt.Tooltip("level_lbl:N", title="Niveau"),
                             alt.Tooltip("count:Q", title="Établissements", format=",")])
                txt_h = base_h.mark_text(fontSize=10).encode(
                    text="count:Q",
                    color=alt.condition(
                        alt.datum.count > float(hm_f["count"].max()) * 0.35,
                        alt.value("white"), alt.value(NAVY)))
                chart((rect_h + txt_h).properties(height=max(220, 28 * len(top_fam_h) + 60)))
    with b:
        with card("Types de noms", "Étiquette heuristique issue du nom de l'établissement",
                  "Règles : riad, dar, kasbah/ksar, hôtel/resort, auberge, camping, chaîne hôtelière, plage/marina, autre. "
                  "Heuristique — pas une classification officielle."):
            nk = view_name_kind.value_counts()
            chart(rank_chart(to_rank(nk, top_n), "Name kind"))

    # ---------- 2-up: address quality by region + data health
    a, b = st.columns(2)
    with a:
        with card("Adresse utilisable par région", "% d'établissements avec mot-clé de rue ou code postal"):
            ra = (view.groupby("region")
                      .agg(n=("address", "size"),
                           pct=("addr_usable", lambda s: s.mean() * 100))
                      .reset_index().rename(columns={"region": "name"})
                      .sort_values("pct", ascending=True))
            chart(pct_bar(ra, "Region", "% utilisable"))
    with b:
        with card("Santé des données", "Valeurs manquantes par colonne dans la vue courante"):
            health_cols = ["province", "establishment_name", "accommodation_type",
                           "accommodation_family", "category", "address"]
            health = pd.DataFrame({
                "Colonne": health_cols,
                "Manquant": [int(view[c].isna().sum()) for c in health_cols],
            })
            health["% manquant"] = (health["Manquant"] / max(len(view), 1) * 100).round(1)
            table(health, height=240,
                  column_config={
                      "% manquant": st.column_config.ProgressColumn(
                          "% manquant", format="%.1f%%", min_value=0, max_value=100)
                  })

    # ---------- Type text vs derived family agreement
    with card("Type texte vs famille dérivée",
              "Vert = la famille correspond au type brut · rouge = la colonne dérivée diverge (candidats à valider)"):
        tv = view.copy()
        tv["agree"] = [str(t) in str(f).lower()
                       for f, t in zip(tv["accommodation_family"], tv["type_kind"].fillna(""))]
        cross = (tv.groupby(["accommodation_family", "agree"]).size()
                   .rename("count").reset_index())
        top_fam10 = list(view["accommodation_family"].value_counts().head(10).index)
        cross = cross[cross["accommodation_family"].isin(top_fam10)]
        if cross.empty:
            st.info("Pas assez de données pour comparer.")
        else:
            chart(alt.Chart(cross).mark_bar().encode(
                y=alt.Y("accommodation_family:N", title=None, sort=top_fam10,
                        axis=alt.Axis(labelLimit=220)),
                x=alt.X("count:Q", stack="normalize", title="% de la famille",
                        axis=alt.Axis(format="%")),
                color=alt.Color("agree:N",
                                scale=alt.Scale(domain=[True, False],
                                                range=[P0, "#E07A5F"]),
                                legend=alt.Legend(title="Type = famille ?")),
                tooltip=["accommodation_family", "agree", "count"],
            ).properties(height=320))

# ================= Regions
if page == 'Régions':
    a, b = st.columns(2)
    with a:
        with card("Établissements par région", f"{reg_counts.size} régions dans la vue"):
            chart(rank_chart(counts(view["region"]), "Region"))
    with b:
        with card("Mix région × famille", "Top 8 familles, 100 % empilé"):
            top_r = list(reg_counts.index)
            fam_top8 = list(view["accommodation_family"].value_counts().head(8).index)
            sub_r = view.copy()
            sub_r["family"] = sub_r["accommodation_family"].where(
                sub_r["accommodation_family"].isin(fam_top8), "autre")
            g_r = sub_r.groupby(["region", "family"]).size().rename("count").reset_index()
            order_r = fam_top8 + ["autre"]
            chart(alt.Chart(g_r).mark_bar().encode(
                y=alt.Y("region:N", sort=top_r, title=None, axis=alt.Axis(labelLimit=220, labelOverlap=False)),
                x=alt.X("count:Q", stack="normalize", title="% de la région", axis=alt.Axis(format="%")),
                color=alt.Color("family:N", sort=order_r,
                                scale=alt.Scale(domain=order_r, range=(PAL * 2)[:len(order_r)]),
                                legend=alt.Legend(orient="bottom", title=None, columns=3)),
                tooltip=[alt.Tooltip("region:N", title="Région"),
                         alt.Tooltip("family:N", title="Famille"),
                         alt.Tooltip("count:Q", title="Établissements", format=",")],
            ).properties(height=max(220, 34 * len(top_r) + 60)))

    with card("Résumé par région", "Toutes les régions dans la vue courante"):
        rs = view.groupby("region").agg(
            establishments=("establishment_name", "size"),
            top_family=("accommodation_family", lambda s: s.value_counts().idxmax()),
            families=("accommodation_family", "nunique"),
            with_address=("address", lambda s: s.notna().mean() * 100),
        ).reset_index().sort_values("establishments", ascending=False)
        rs["share_pct"] = rs["establishments"] / total * 100
        table(rs.rename(columns={"region": "Région",
                                 "establishments": "Établissements",
                                 "top_family": "Famille dominante",
                                 "families": "Familles distinctes",
                                 "with_address": "% avec adresse"}),
              height=380,
              column_config={
                  "share_pct": st.column_config.ProgressColumn(
                      "Part de la vue", format="%.1f%%", min_value=0, max_value=100),
                  "% avec adresse": st.column_config.NumberColumn(format="%.1f%%"),
              })

# ================= Provinces
if page == 'Provinces':
    a, b = st.columns(2)
    with a:
        with card("Courbe de concentration", "Part cumulée des inscriptions, provinces classées par taille décroissante",
                  "Combien de l'annuaire les N premières provinces détiennent."):
            cum = (prov_counts.cumsum() / total * 100).reset_index()
            cum.columns = ["province", "cum"]
            cum["rank"] = range(1, len(cum) + 1)
            line = alt.Chart(cum).encode(
                x=alt.X("rank:Q", title="Provinces classées par nombre d'établissements"),
                y=alt.Y("cum:Q", title="% cumulé des établissements", scale=alt.Scale(domain=[0, 100])),
                tooltip=[alt.Tooltip("rank:Q", title="Rank"), alt.Tooltip("province:N", title="Province / zone"),
                         alt.Tooltip("cum:Q", title="Cumulative %", format=".1f")])
            area = line.mark_area(color=mix(P0, 0.6), opacity=0.7)
            ln = line.mark_line(color=P0, strokeWidth=3)
            rules = alt.Chart(pd.DataFrame({"y": [50, 80]})).mark_rule(strokeDash=[5, 4], color="#94A3B8").encode(y="y:Q")
            diag = (alt.Chart(pd.DataFrame({"x": [0, len(cum)], "y": [0, 100]}))
                    .mark_line(strokeDash=[4, 4], color="#94A3B8").encode(x="x:Q", y="y:Q"))
            ann = (alt.Chart(pd.DataFrame({
                        "x": [5], "y": [top5_share * 100],
                        "t": [f"Top 5 = {top5_share:.1%}"]}))
                   .mark_text(align="left", dx=6, dy=-6, color="#C89B3C", fontSize=12)
                   .encode(x="x:Q", y="y:Q", text="t:N"))
            chart(area + ln + rules + diag + ann)
    with b:
        with card("Taille vs variété", "Chaque point est une province / zone (échelle log en x)",
                  "x : nombre d'établissements · y : nombre de familles différentes · couleur : % avec adresse"):
            pv = view.groupby("province").agg(n=("establishment_name", "size"),
                                              fam=("accommodation_family", "nunique"),
                                              addr=("address", lambda s: s.notna().mean() * 100)).reset_index()
            sc = alt.Chart(pv).encode(
                x=alt.X("n:Q", scale=alt.Scale(type="log"), title="Établissements (log)"),
                y=alt.Y("fam:Q", title="Familles différentes", axis=alt.Axis(tickMinStep=1)),
                tooltip=[alt.Tooltip("province:N", title="Province / zone"), alt.Tooltip("n:Q", title="Établissements", format=","),
                         alt.Tooltip("fam:Q", title="Families"), alt.Tooltip("addr:Q", title="% avec adresse", format=".1f")])
            dots = sc.mark_circle(size=130, opacity=0.9).encode(
                color=alt.Color("addr:Q", title="% adresse", scale=alt.Scale(scheme=SCHEME)))
            lab = sc.transform_window(r="rank(n)", sort=[alt.SortField("n", order="descending")]).transform_filter(
                "datum.r <= 4").mark_text(align="left", dx=9, fontSize=11, color=NAVY).encode(text="province:N")
            chart(dots + lab)

    with card("Heatmap province × famille", "Top 20 provinces · échelle de couleur racine carrée pour garder les petites cellules visibles"):
        top20 = list(prov_counts.head(20).index)
        hm = view[view["province"].isin(top20)].groupby(["province", "accommodation_family"]).size().rename("count").reset_index()
        if hm.empty:
            st.info("Not enough data for a heatmap.")
        else:
            base = alt.Chart(hm).encode(x=alt.X("accommodation_family:N", title=None, axis=alt.Axis(labelAngle=-40)),
                                        y=alt.Y("province:N", sort=top20, title=None, axis=alt.Axis(labelOverlap=False)))
            rect = base.mark_rect().encode(
                color=alt.Color("count:Q", scale=alt.Scale(scheme=SCHEME, type="sqrt"), legend=alt.Legend(title="Établissements")),
                tooltip=[alt.Tooltip("province:N", title="Province / zone"), alt.Tooltip("accommodation_family:N", title="Famille"),
                         alt.Tooltip("count:Q", title="Établissements", format=",")])
            txt = base.mark_text(fontSize=10).encode(text="count:Q", color=alt.condition(
                alt.datum.count > float(hm["count"].max()) * 0.35, alt.value("white"), alt.value(NAVY)))
            chart((rect + txt).properties(height=max(220, 24 * len(top20) + 40)))

    with card("Résumé par province", "Toutes les provinces / zones dans la vue courante"):
        ps = view.groupby("province").agg(establishments=("establishment_name", "size"),
                                          top_family=("accommodation_family", lambda s: s.value_counts().idxmax()),
                                          with_address=("address", lambda s: s.notna().mean() * 100)).reset_index()
        ps = ps.sort_values("establishments", ascending=False)
        ps["share_pct"] = ps["establishments"] / total * 100
        table(ps.rename(columns={"province": "Province / area", "establishments": "Établissements",
                                 "top_family": "Famille dominante", "with_address": "% avec adresse"}),
              height=380,
              column_config={"share_pct": st.column_config.ProgressColumn("Part de la vue", format="%.1f%%", min_value=0, max_value=100),
                             "% avec adresse": st.column_config.NumberColumn(format="%.1f%%")})

# ================= Map (dynamic zoom + provinces sans offre)
if page == 'Carte':
    def norm(t):
        t = unicodedata.normalize("NFKD", str(t)).encode("ascii", "ignore").decode().lower()
        return re.sub(r"[^a-z0-9]+", " ", t).strip()

    keys = sorted(COORDS, key=len, reverse=True)

    def locate(prov):
        p = norm(prov)
        if p in COORDS:
            return COORDS[p]
        for k in keys:
            if f" {k} " in f" {p} ":
                return COORDS[k]
        return None

    # ----- Coordonnées pour TOUTES les provinces (annuaire complet)
    pm_all = df.groupby("province").agg(
        n_full=("establishment_name", "size")
    ).reset_index()
    pm_all[["lat", "lon"]] = pm_all["province"].apply(
        lambda x: pd.Series(locate(x) or (None, None))
    )

    # ----- Agrégation sur la VUE FILTRÉE
    pm = view.groupby("province").agg(
        n=("establishment_name", "size"),
        fam=("accommodation_family", lambda s: s.value_counts().idxmax())
    ).reset_index()
    pm[["lat", "lon"]] = pm["province"].apply(
        lambda x: pd.Series(locate(x) or (None, None))
    )

    placed = pm.dropna(subset=["lat"]).copy()
    missing_coords = pm[pm["lat"].isna()]

    # ----- Provinces SANS OFFRE (dans l'annuaire complet mais absentes de la vue filtrée)
    provinces_in_view = set(pm["province"])
    zero_provinces = pm_all[~pm_all["province"].isin(provinces_in_view)].copy()
    zero_provinces = zero_provinces.dropna(subset=["lat"])

    # ----- Styles des bulles actives
    placed["share"] = placed["n"] / total * 100
    placed["radius"] = (placed["n"] ** 0.5) * 2600 + 6000
    placed["value"] = (placed["share"].round(1).astype(str) + " %") if share else placed["n"].map("{:,}".format)
    rgb = [int(P0.lstrip("#")[i:i + 2], 16) for i in (0, 2, 4)]
    placed["color"] = [rgb + [170]] * len(placed)

    # ----- Styles des bulles "sans offre"
    if not zero_provinces.empty:
        zero_provinces["n"] = 0
        zero_provinces["value"] = "0"
        zero_provinces["fam"] = "—"
        zero_provinces["radius"] = 5000
        zero_provinces["color"] = [[148, 163, 184, 120]] * len(zero_provinces)

    # ----- Zoom dynamique : on cadre UNIQUEMENT les provinces avec offre (placed).
    MAP_W, MAP_H = 700, 500   # taille approximative de la carte en pixels

    def fit_view(pts, pad=1.35):
        if pts.empty:
            return 4.3, 30.6, -8.0
        lat_min, lat_max = pts["lat"].min(), pts["lat"].max()
        lon_min, lon_max = pts["lon"].min(), pts["lon"].max()
        clat, clon = (lat_min + lat_max) / 2, (lon_min + lon_max) / 2
        lat_span = max((lat_max - lat_min) * pad, 0.4)
        lon_span = max((lon_max - lon_min) * pad, 0.4)
        z_lon = np.log2(MAP_W * 360 / (256 * lon_span))
        z_lat = np.log2(MAP_H * 360 / (256 * lat_span / np.cos(np.radians(clat))))
        return float(np.clip(min(z_lon, z_lat), 4.0, 9.5)), float(clat), float(clon)

    zoom, center_lat, center_lon = fit_view(placed[["lat", "lon"]])

    with card(
        "Où sont recensés les établissements",
        f"{len(placed)} provinces / zones avec offre · {len(zero_provinces)} provinces sans offre pour les filtres actifs · "
        f"zoom automatique sur la zone filtrée",
        "Bleu = établissements présents dans la vue · Gris clair = provinces de l'annuaire complet sans offre "
        "pour les filtres actifs. Positions = centres approximatifs, pas les adresses exactes.",
    ):
        try:
            import pydeck as pdk

            layers = [
                pdk.Layer(
                    "ScatterplotLayer", data=placed,
                    get_position="[lon, lat]", get_radius="radius",
                    get_fill_color="color", pickable=True,
                    stroked=True, get_line_color=[255, 255, 255],
                    line_width_min_pixels=1,
                )
            ]
            if not zero_provinces.empty:
                layers.append(pdk.Layer(
                    "ScatterplotLayer", data=zero_provinces,
                    get_position="[lon, lat]", get_radius="radius",
                    get_fill_color="color", pickable=True,
                    stroked=True, get_line_color=[148, 163, 184, 220],
                    line_width_min_pixels=1.5,
                ))

            deck = pdk.Deck(
                layers=layers,
                initial_view_state=pdk.ViewState(
                    latitude=center_lat, longitude=center_lon, zoom=zoom,
                    pitch=0, bearing=0, transition_duration=800,
                ),
                map_style="https://basemaps.cartocdn.com/gl/positron-gl-style/style.json",
                tooltip={"html": "<b>{province}</b><br/>{value} établissements<br/>Famille dominante : {fam}"},
            )
            map_key = f"map_{center_lat:.3f}_{center_lon:.3f}_{zoom:.2f}_{len(placed)}"
            try:
                st.pydeck_chart(deck, key=map_key, height=MAP_H)
            except TypeError:   # Streamlit ancien : pas de paramètre key/height
                st.pydeck_chart(deck)
            st.caption(f"Centre : {center_lat:.2f}°, {center_lon:.2f}° · zoom {zoom:.1f} "
                       f"· {len(placed) + len(zero_provinces)} points affichés")
        except Exception as e:
            st.caption(f"pydeck indisponible ({e}) — repli sur st.map")
            st.map(placed[["lat", "lon"]])

    a, b, c = st.columns(3)
    with a:
        with card("Principaux lieux sur la carte", "Mêmes chiffres que l'onglet Provinces"):
            table(
                placed.sort_values("n", ascending=False)[["province", "n", "fam"]].rename(
                    columns={"province": "Province / zone", "n": "Établissements", "fam": "Famille dominante"}
                ),
                height=300,
            )
    with b:
        with card(
            "Provinces sans offre (0 établissement)",
            "Provinces de l'annuaire complet absentes de votre vue filtrée",
        ):
            if zero_provinces.empty:
                st.success("Toutes les provinces de l'annuaire ont au moins un établissement dans la vue.")
            else:
                st.caption(f"{len(zero_provinces)} provinces sans établissement avec les filtres actifs.")
                table(
                    zero_provinces[["province", "n_full"]].sort_values("n_full", ascending=False).rename(
                        columns={"province": "Province / zone", "n_full": "Total annuaire complet"}
                    ),
                    height=300,
                )
    with c:
        with card("Non placés sur la carte", "Provinces sans coordonnées connues"):
            if missing_coords.empty:
                st.success("Toutes les provinces / zones de cette vue sont localisées.")
            else:
                st.caption(f"{int(missing_coords['n'].sum()):,} établissements dans {len(missing_coords)} provinces non localisées.")
                table(
                    missing_coords[["province", "n"]].rename(
                        columns={"province": "Province / zone", "n": "Établissements"}
                    ),
                    height=240,
                )

    with card("Familles présentes / absentes dans la vue",
              "Familles de l'annuaire complet absentes de votre vue filtrée"):
        fam_all = set(df["accommodation_family"].dropna().unique())
        fam_view = set(view["accommodation_family"].dropna().unique())
        fam_absent = sorted(fam_all - fam_view)
        if not fam_absent:
            st.success("Toutes les familles sont présentes dans la vue.")
        else:
            st.write("**Familles absentes :**", ", ".join(fam_absent))

# ================= Types & levels
if page == 'Types & niveaux':
    a, b = st.columns(2)
    with a:
        with card("Classement en étoiles", "Établissements dont le niveau est écrit en étoiles (★)"):
            if stars.empty:
                st.info("Aucun établissement classé étoile dans cette vue.")
            else:
                sv = stars["star"].value_counts().sort_index().rename_axis("star").reset_index(name="count")
                sv["name"] = sv["star"].astype(str) + "★"
                sv["share"] = sv["count"] / len(stars) * 100
                sv["label"] = [f"{s:.1f}%" if share else f"{v:,}" for v, s in zip(sv["count"], sv["share"])]
                val = "share" if share else "count"
                base = alt.Chart(sv).encode(
                    x=alt.X("name:N", sort=list(sv["name"]), title=None, axis=alt.Axis(labelAngle=0)),
                    y=alt.Y(f"{val}:Q", title="% des classés étoile" if share else "Établissements",
                            scale=alt.Scale(domainMax=float(sv[val].max()) * 1.2)),
                    tooltip=[alt.Tooltip("name:N", title="Étoiles"), alt.Tooltip("count:Q", title="Établissements", format=","),
                             alt.Tooltip("share:Q", title="% des classés étoile", format=".1f")])
                bars = base.mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5).encode(
                    color=alt.Color("star:O", legend=None, scale=alt.Scale(range=[mix(P0, 0.7), P0])))
                chart((bars + base.mark_text(dy=-8, color=NAVY, fontSize=12).encode(text="label:N")).properties(height=300))
    with b:
        with card("Mix des niveaux par famille", "Part de chaque niveau dans chaque famille (barres 100 %)"):
            lv = view.copy()
            lv["level"] = lv["category"].fillna("sans niveau")
            top_f = list(view["accommodation_family"].value_counts().head(8).index)
            g = lv[lv["accommodation_family"].isin(top_f)].groupby(["accommodation_family", "level"]).size().rename("count").reset_index()
            lorder = list(lv["level"].value_counts().index)
            chart(alt.Chart(g).mark_bar().encode(
                y=alt.Y("accommodation_family:N", sort=top_f, title=None, axis=alt.Axis(labelLimit=220, labelOverlap=False)),
                x=alt.X("count:Q", stack="normalize", title="% de la famille", axis=alt.Axis(format="%")),
                color=alt.Color("level:N", sort=lorder, scale=alt.Scale(domain=lorder, range=(PAL * 3)[:len(lorder)]),
                                legend=alt.Legend(orient="bottom", title=None, columns=4)),
                tooltip=[alt.Tooltip("accommodation_family:N", title="Famille"), alt.Tooltip("level:N", title="Niveau"),
                         alt.Tooltip("count:Q", title="Établissements", format=",")]).properties(height=max(200, 30 * len(top_f) + 70)))
    with card(f"Top {top_n} catégories d'hébergement", "Type et niveau exactement tels qu'écrits dans l'annuaire"):
        chart(rank_chart(counts(view["accommodation_type"], top_n), "Category"))

    with card("Type texte vs famille dérivée",
              "Où la famille dérivée correspond au type brut (validation)"):
        tv = view.copy()
        tv["agree"] = [str(t) in str(f).lower()
                       for f, t in zip(tv["accommodation_family"], tv["type_kind"].fillna(""))]
        cross = (tv.groupby(["accommodation_family", "agree"]).size()
                   .rename("count").reset_index())
        top_fam10 = list(view["accommodation_family"].value_counts().head(10).index)
        cross = cross[cross["accommodation_family"].isin(top_fam10)]
        if cross.empty:
            st.info("Pas assez de données pour comparer.")
        else:
            chart(alt.Chart(cross).mark_bar().encode(
                y=alt.Y("accommodation_family:N", title=None, sort=top_fam10,
                        axis=alt.Axis(labelLimit=220)),
                x=alt.X("count:Q", stack="normalize", title="% de la famille",
                        axis=alt.Axis(format="%")),
                color=alt.Color("agree:N",
                                scale=alt.Scale(domain=[True, False],
                                                range=[P0, "#E07A5F"]),
                                legend=alt.Legend(title="Type = famille ?")),
                tooltip=["accommodation_family", "agree", "count"],
            ).properties(height=320))

# ================= Names & addresses
if page == 'Noms & adresses':
    STOP = set("de du des la le les et el al en au aux sur of the and a à d l un une pour par dans ex ait ben".split())
    tok = Counter()
    for nm in view["establishment_name"].dropna():
        words = {w for w in re.findall(r"[a-zà-ÿ']+", nm.lower()) if len(w) >= 3 and w not in STOP and "test" not in w}
        tok.update(words)
    low = view["establishment_name"].fillna("").str.lower()
    k = st.columns(4)
    for col, word in zip(k, ["riad", "dar", "kasbah", "ksar"]):
        n_w = int(low.str.contains(rf"\b{word}\b", regex=True).sum())
        kpi(col, f"Noms avec « {word} »", f"{n_w:,}", n_w / total, f"{n_w / total:.1%} de la vue")

    a, b = st.columns(2)
    with a:
        with card("Mots les plus fréquents dans les noms", "Nombre d'établissements dont le nom contient le mot"):
            if not tok:
                st.info("Aucun mot à afficher.")
            else:
                wc = pd.Series(dict(tok.most_common(top_n)))
                chart(rank_chart(to_rank(wc), "Word"))
    with b:
        with card("Complétude d'adresse par famille", "% d'établissements qui ont une adresse"):
            fam_addr = view.groupby("accommodation_family").agg(n=("address", "size"), pct=("address", lambda s: s.notna().mean() * 100))
            fam_addr = fam_addr.sort_values("n", ascending=False).head(10).reset_index().rename(columns={"accommodation_family": "name"})
            chart(pct_bar(fam_addr, "Family", "% avec adresse"))
    with card("Complétude d'adresse dans les plus grandes provinces", "Ordre croissant parmi les 15 plus grandes provinces / zones"):
        big = prov_counts.head(15).index
        pa = view[view["province"].isin(big)].groupby("province").agg(n=("address", "size"), pct=("address", lambda s: s.notna().mean() * 100))
        pa = pa.sort_values("pct").reset_index().rename(columns={"province": "name"})
        chart(pct_bar(pa, "Province / area", "% avec adresse"))

    with card("Qualité d'adresse vs taille",
              "Chaque point est une province · x = établissements · y = % adresse utilisable (rue ou code postal)"):
        pa2 = view.groupby("province").agg(
            n=("address", "size"),
            pct=("addr_usable", lambda s: s.mean() * 100),
        ).reset_index()
        if pa2.empty:
            st.info("Aucune donnée.")
        else:
            chart(alt.Chart(pa2).mark_circle(size=90, color=P0).encode(
                x=alt.X("n:Q", scale=alt.Scale(type="log"), title="Établissements (log)"),
                y=alt.Y("pct:Q", title="% with usable address",
                        scale=alt.Scale(domain=[0, 100])),
                tooltip=[alt.Tooltip("province:N", title="Province / zone"),
                         alt.Tooltip("n:Q", title="Établissements"),
                         alt.Tooltip("pct:Q", title="% utilisable", format=".1f")],
            ).properties(height=300))

# ================= Establishments
if page == 'Établissements':
    with card("Détails des établissements", "Rechercher et parcourir les enregistrements derrière les graphiques"):
        q = st.text_input("Rechercher un nom ou une adresse", key="q", placeholder="ex. riad, kasbah, atlas")
        tbl = view
        if q:
            m = (view["establishment_name"].str.contains(q, case=False, na=False, regex=False)
                 | view["address"].fillna("").str.contains(q, case=False, na=False, regex=False))
            tbl = view[m]
        st.caption(f"{len(tbl):,} établissements")
        table(tbl, height=480)
        st.download_button("⬇ Télécharger CSV filtré", tbl.to_csv(index=False).encode("utf-8-sig"),
                           "etablissements_touristiques_filtres.csv", "text/csv")

    if dup_count:
        with st.expander(f"⚠ {dup_count} doublons potentiels — cliquez pour vérifier"):
            dups = view[dup_mask].sort_values(["name_key", "province"])
            table(dups[["province", "establishment_name", "accommodation_type", "address"]],
                  height=320)

# ================= Opportunités
if page == "Opportunités":
    # Location filters only (product filters of the sidebar are ignored here)
    loc = df.copy()
    if st.session_state.get("f_reg"):
        loc = loc[loc["region"].isin(st.session_state["f_reg"])]
    if st.session_state.get("f_prov"):
        loc = loc[loc["province"].isin(st.session_state["f_prov"])]

    st.info("Décrivez votre projet : le tableau de bord classe les provinces selon leur adéquation. "
            "Le classement utilise vos filtres de localisation (région, province). "
            "Les filtres « Produit » de la barre latérale sont ignorés ici : vous choisissez le produit ci-dessous.")

    with card("Votre projet"):
        c1, c2, c3, c4 = st.columns(4)
        seg = c1.selectbox("Segment visé", sorted(df["segment"].unique()), key="opp_seg")
        seg_df = df[df["segment"] == seg]
        typ = c2.selectbox("Type d'hébergement",
                           ["Tout type de ce segment"] + sorted(seg_df["accommodation_type"].dropna().unique()),
                           key="opp_type")
        cat = c3.selectbox("Catégorie visée",
                           ["Toute catégorie"] + sorted(seg_df["category"].dropna().unique()),
                           key="opp_cat")
        min_n = c4.number_input("Min. d'établissements", 0, 200, 3, key="opp_min")

        st.markdown("**Importance de chaque critère** (0 = ignorer, 5 = essentiel)")
        w1, w2, w3 = st.columns(3)
        wa = w1.slider("Activité touristique établie", 0, 5, 3, key="opp_w1")
        wc = w2.slider("Faible concurrence directe", 0, 5, 2, key="opp_w2")
        we = w3.slider("Écosystème touristique diversifié", 0, 5, 3, key="opp_w3")

    if wa + wc + we == 0:
        st.warning("Mettez au moins un critère au-dessus de 0.")
        st.stop()

    # Warn when a listing has exactly 10 rows (probably truncated at extraction)
    by_type = seg_df["accommodation_type"].value_counts()
    capped = list(by_type[by_type == 10].index)
    if capped:
        st.warning("**La concurrence est probablement sous-estimée pour ce segment.** "
                   f"{len(capped)} de ses {len(by_type)} classements s'arrêtent à exactement 10 établissements "
                   f"dans cette extraction ({', '.join(capped)}) : "
                   "certaines provinces peuvent afficher zéro concurrent alors qu'il en existe.")

    # My product = rows matching the project
    is_prod = loc["segment"] == seg
    if typ != "Tout type de ce segment":
        is_prod &= loc["accommodation_type"] == typ
    if cat != "Toute catégorie":
        is_prod &= loc["category"] == cat
    loc["is_prod"] = is_prod

    g = loc.groupby("province").agg(
        total=("establishment_name", "size"),
        product=("is_prod", "sum"),
        types=("accommodation_family", "nunique"),
    ).reset_index()
    g = g[g["total"] >= min_n]
    if g.empty:
        st.warning("Aucune province ne dépasse ce seuil.")
        st.stop()

    def mm(s):  # min-max scaling 0..1
        r = s.max() - s.min()
        return (s - s.min()) / r if r > 0 else s * 0 + 0.5

    g["s_act"] = mm(np.log1p(g["total"]))   # established activity
    g["s_comp"] = 1 - mm(g["product"])      # low direct competition
    g["s_eco"] = mm(g["types"])             # diversified ecosystem
    g["score"] = ((wa * g["s_act"] + wc * g["s_comp"] + we * g["s_eco"])
                  / (wa + wc + we) * 100).round(0)
    g = g.sort_values("score", ascending=False).reset_index(drop=True)
    g["rank"] = g.index + 1
    reg_of = df.drop_duplicates("province").set_index("province")["region"]
    g["region"] = g["province"].map(reg_of)
    g["share"] = (g["product"] / g["total"] * 100).round(0)

    # --- top 3 cards
    cols = st.columns(3)
    for col, (_, r) in zip(cols, g.head(3).iterrows()):
        with col, st.container(border=True):
            st.caption(f"N°{int(r['rank'])} · MEILLEURE ADÉQUATION")
            st.markdown(f"### {r['province']}")
            st.caption(r["region"])
            st.metric("Score d'adéquation", f"{int(r['score'])} / 100")
            st.caption(f"{int(r['total'])} établissements · {int(r['product'])} de votre produit "
                       f"({r['share']:.0f} %) · {int(r['types'])} types d'hébergement")

    # --- scatter quadrant + top 15 bars
    a, b = st.columns(2)
    with a:
        with card("Carte d'opportunité", "x = activité de la province (log) · y = concurrence directe"):
            top5 = g.head(5)
            enc = dict(x=alt.X("total:Q", scale=alt.Scale(type="log"),
                               title="Établissements référencés dans la province (échelle log)"),
                       y=alt.Y("product:Q", title="Établissements de votre produit"))
            tip = [alt.Tooltip("province:N", title="Province"), "total:Q", "product:Q", "score:Q"]
            dots = alt.Chart(g).mark_circle(size=60, color=P0).encode(**enc, tooltip=tip)
            big = alt.Chart(top5).mark_circle(size=260, color=ORANGE).encode(**enc, tooltip=tip)
            nums = alt.Chart(top5).mark_text(color="white", fontWeight="bold").encode(**enc, text="rank:N")
            vl = alt.Chart(pd.DataFrame({"x": [float(g["total"].median())]})).mark_rule(color="#94A3B8").encode(x="x:Q")
            hl = alt.Chart(pd.DataFrame({"y": [float(g["product"].median())]})).mark_rule(color="#94A3B8").encode(y="y:Q")
            chart((vl + hl + dots + big + nums).properties(height=380))
            st.caption("Top 5 : " + " · ".join(f"{int(r['rank'])}. {r['province']}" for _, r in top5.iterrows()))
            st.caption("En bas à droite = province active avec peu de concurrents directs.")
    with b:
        with card("Top 15 des provinces", "Score d'adéquation (orange = top 5)"):
            t15 = g.head(15).copy()
            t15["label"] = t15["rank"].astype(str) + ". " + t15["province"]
            base_t = alt.Chart(t15).encode(
                y=alt.Y("label:N", sort=list(t15["label"]), title=None, axis=alt.Axis(labelLimit=240)),
                x=alt.X("score:Q", title="Score", scale=alt.Scale(domain=[0, 100])))
            bars_t = base_t.mark_bar(cornerRadiusEnd=4).encode(
                color=alt.condition(alt.datum.rank <= 5, alt.value(ORANGE), alt.value(P0)),
                tooltip=["province:N", "score:Q"])
            txt_t = base_t.mark_text(align="left", dx=4, color=NAVY, fontSize=11).encode(text="score:Q")
            chart((bars_t + txt_t).properties(height=420))

    # --- full ranking with missing segments
    present = loc.groupby("province")["segment"].agg(set)
    all_segs = set(df["segment"].unique())
    top_seg = loc.groupby("province")["segment"].agg(lambda s: s.value_counts().idxmax())
    g["Segment principal"] = g["province"].map(top_seg)
    g["Segments absents"] = g["province"].map(lambda p: ", ".join(sorted(all_segs - present[p])) or "—")
    with card("Classement complet", "Segments absents = catégories de produit sans aucun établissement dans la province."):
        table(g[["rank", "province", "region", "score", "total", "product", "share",
                 "types", "Segment principal", "Segments absents"]].rename(columns={
                    "rank": "N°", "province": "Province / ville", "region": "Région", "score": "Score",
                    "total": "Total établ.", "product": "Votre produit", "share": "% votre produit",
                    "types": "Types présents"}),
              height=420,
              column_config={"Score": st.column_config.ProgressColumn("Score", min_value=0, max_value=100, format="%d")})

# ================= Preparation (6.3)
if page == 'Préparation':
    with card("Préparation — valeurs manquantes, aberrantes, mise à l'échelle",
              "Appliquer un traitement à une variable numérique et voir l'effet avant / après"):
        num_vars = [c for c in ["name_length", "name_word_count", "address_length",
                                "has_address", "star_level", "category_level"]
                    if c in view.columns]
        target = st.selectbox("Variable numérique", num_vars, key="prep_var")

        col1, col2, col3 = st.columns(3)
        with col1:
            miss_strat = st.radio("Manquant", ["Conserver", "Supprimer lignes", "Médiane", "Moyenne"], key="prep_miss")
        with col2:
            out_strat = st.radio("Aberrantes", ["Conserver", "Winsoriser IQR"], key="prep_out")
        with col3:
            scale_strat = st.radio("Mise à l'échelle", ["Aucune", "Min-Max", "Standard"], key="prep_scale")

        before = view[target].astype(float).copy()
        if target == "address_length":   # longueur 0 = adresse absente, donc valeur manquante
            before = before.mask(view["address"].isna())
        work = before.copy()

        # missing
        if miss_strat == "Supprimer lignes":
            work = work.dropna()
        elif miss_strat == "Médiane":
            work = work.fillna(work.median())
        elif miss_strat == "Moyenne":
            work = work.fillna(work.mean())

        # outliers
        outliers_count = 0
        if out_strat == "Winsoriser IQR" and not work.empty:
            q1, q3 = work.quantile([0.25, 0.75])
            iqr = q3 - q1
            lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
            outliers_count = int(((work < lo) | (work > hi)).sum())
            work = work.clip(lo, hi)

        # scaling
        if scale_strat == "Min-Max" and not work.empty:
            lo, hi = work.min(), work.max()
            scaled = (work - lo) / (hi - lo + 1e-9)
        elif scale_strat == "Standard" and not work.empty:
            scaled = (work - work.mean()) / (work.std() + 1e-9)
        else:
            scaled = work

        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown("**Avant**")
            st.dataframe(pd.DataFrame({
                "count": [len(before)], "missing": [int(before.isna().sum())],
                "mean": [round(before.mean(), 2)], "std": [round(before.std(), 2)],
                "min": [before.min()], "max": [before.max()],
            }), hide_index=True)
        with c2:
            st.markdown("**Après traitement**")
            st.dataframe(pd.DataFrame({
                "count": [len(work)], "missing": [int(work.isna().sum())],
                "mean": [round(work.mean(), 2)], "std": [round(work.std(), 2)],
                "min": [work.min()], "max": [work.max()],
            }), hide_index=True)
        with c3:
            st.markdown("**Après mise à l'échelle**")
            st.dataframe(pd.DataFrame({
                "min": [round(scaled.min(), 3)], "max": [round(scaled.max(), 3)],
                "mean": [round(scaled.mean(), 3)], "std": [round(scaled.std(), 3)],
            }), hide_index=True)

        st.caption(f"Aberrants détectés par règle IQR : **{outliers_count}** "
                   f"({outliers_count / max(len(work), 1) * 100:.1f} % des lignes)")

        prepared_out = pd.DataFrame({
            "before": pd.Series(before).reset_index(drop=True),
            "after": pd.Series(work).reset_index(drop=True),
            "scaled": pd.Series(scaled).reset_index(drop=True),
        })
        st.download_button("⬇ Exporter les données préparées (CSV)",
                           prepared_out.to_csv(index=False).encode("utf-8-sig"),
                           "donnees_preparees.csv", "text/csv")

# ================= PCA / ACP (6.4)
# ================= PCA / ACP (6.4) — version enrichie
# Remplacez TOUT l'ancien bloc  `if page == 'ACP':`  (jusqu'à  `if page == 'Simulation':`)  par ce code.
if page == 'ACP':
    num_cols = [c for c in ["name_length", "name_word_count", "address_length",
                            "has_address", "star_level", "category_level"]
                if c in view.columns]
    X = view[num_cols].fillna(0).astype(float).values

    if X.shape[0] < 3 or len(num_cols) < 2:
        st.warning("Pas assez de lignes ou de variables pour l'ACP.")
        st.stop()

    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA

    # --- 1) standardiser  2) ajuster l'ACP  3) tout ce dont on a besoin
    Xs = StandardScaler().fit_transform(X)
    pca = PCA().fit(Xs)
    eig = pca.explained_variance_                  # valeurs propres
    evr = pca.explained_variance_ratio_            # part de variance par axe
    cum = evr.cumsum()
    k = len(evr)
    pcs = [f"PC{i + 1}" for i in range(k)]
    scores_all = pca.transform(Xs)                 # coordonnées des individus
    corr_all = pca.components_.T * np.sqrt(eig)    # corrélation variable-axe (p × k)
    cos2_all = corr_all ** 2                       # qualité de représentation
    contrib_all = pca.components_.T ** 2 * 100     # contributions en % (chaque axe = 100 %)

    n_kaiser = int((eig > 1).sum())
    n_80 = int(np.argmax(cum >= 0.80)) + 1

    # --- Résumé en 4 chiffres
    m = st.columns(4)
    m[0].metric("Variables", f"{len(num_cols)}")
    m[1].metric("PC1 + PC2", f"{cum[1] * 100:.1f} %", help="Part de l'information conservée sur le plan 2D.")
    m[2].metric("Axes (règle de Kaiser)", f"{n_kaiser}", help="Nombre d'axes dont la valeur propre est > 1.")
    m[3].metric("Axes pour 80 %", f"{n_80}", help="Nombre d'axes pour garder au moins 80 % de la variance.")

    # --- Choix des axes (pour les graphiques 3 à 6)
    s1, s2 = st.columns(2)
    ax_x = s1.selectbox("Axe horizontal", pcs, index=0, key="acp_ax")
    ax_y = s2.selectbox("Axe vertical", pcs, index=1, key="acp_ay")
    ix, iy = pcs.index(ax_x), pcs.index(ax_y)
    lbl_x = f"{ax_x} ({evr[ix] * 100:.1f} %)"
    lbl_y = f"{ax_y} ({evr[iy] * 100:.1f} %)"

    # ============ 1) Éboulis + variance cumulée
    a, b = st.columns(2)
    with a:
        with card("1. Éboulis des valeurs propres",
                  "Barres = valeur propre de chaque axe · ligne rouge = seuil de Kaiser (1)",
                  "Une valeur propre > 1 signifie que l'axe porte plus d'information qu'une variable d'origine."):
            d_sc = pd.DataFrame({"PC": pcs, "eig": eig, "pct": evr * 100})
            base_s = alt.Chart(d_sc).encode(x=alt.X("PC:N", sort=pcs, title=None, axis=alt.Axis(labelAngle=0)))
            bars_s = base_s.mark_bar(color=P0, cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
                y=alt.Y("eig:Q", title="Valeur propre"),
                tooltip=["PC:N", alt.Tooltip("eig:Q", format=".2f"), alt.Tooltip("pct:Q", title="% variance", format=".1f")])
            line_s = base_s.mark_line(color=NAVY, point=True).encode(y="eig:Q")
            txt_s = base_s.mark_text(dy=-9, color=NAVY, fontSize=11).encode(
                y="eig:Q", text=alt.Text("pct:Q", format=".1f"))
            kaiser = alt.Chart(pd.DataFrame({"y": [1]})).mark_rule(color="#E4572E", strokeDash=[5, 4]).encode(y="y:Q")
            chart((bars_s + line_s + txt_s + kaiser).properties(height=300))
            st.caption("Les nombres au-dessus des barres sont les % de variance de chaque axe.")
    with b:
        with card("2. Variance cumulée",
                  "Ligne verte = seuil de 80 % de l'information",
                  "On garde assez d'axes pour dépasser 80 % sans trop compliquer la lecture."):
            d_cum = pd.DataFrame({"PC": pcs, "cum": cum * 100})
            base_c2 = alt.Chart(d_cum).encode(x=alt.X("PC:N", sort=pcs, title=None, axis=alt.Axis(labelAngle=0)))
            area_c = base_c2.mark_area(color=mix(P0, 0.65), opacity=0.7).encode(
                y=alt.Y("cum:Q", title="% cumulé", scale=alt.Scale(domain=[0, 100])))
            line_c = base_c2.mark_line(color=P0, strokeWidth=3, point=True).encode(y="cum:Q")
            txt_c2 = base_c2.mark_text(dy=-10, color=NAVY, fontSize=11).encode(
                y="cum:Q", text=alt.Text("cum:Q", format=".0f"))
            r80 = alt.Chart(pd.DataFrame({"y": [80]})).mark_rule(color="#2D6A4F", strokeDash=[5, 4]).encode(y="y:Q")
            chart((area_c + line_c + txt_c2 + r80).properties(height=300))
            st.caption(f"Avec **{n_80}** axe(s) on garde au moins 80 % de l'information.")

    # ============ 3) Individus (nuage) avec centres de groupes
    with card("3. Individus sur le plan factoriel",
              "Chaque point = un établissement · losanges = centre moyen de chaque groupe",
              "Deux points proches se ressemblent selon les 6 variables. Changez la couleur pour tester une hypothèse."):
        o1, o2 = st.columns(2)
        color_by = o1.selectbox("Colorier par", ["Famille", "Région", "Segment", "Province"], key="acp_color")
        n_pts = o2.slider("Nombre de points affichés", 200, 3000, 800, step=200, key="acp_npts")
        col_map = {"Famille": "accommodation_family", "Région": "region",
                   "Segment": "segment", "Province": "province"}
        grp_raw = view[col_map[color_by]].fillna("inconnu")
        top_g = list(grp_raw.value_counts().head(7).index)
        grp = grp_raw.where(grp_raw.isin(top_g), "autre").values

        d_ind = pd.DataFrame({"X": scores_all[:, ix], "Y": scores_all[:, iy], "groupe": grp,
                              "province": view["province"].values,
                              "nom": view["establishment_name"].values})
        cent = d_ind.groupby("groupe")[["X", "Y"]].mean().reset_index()
        order_g = top_g + (["autre"] if "autre" in set(grp) else [])
        col_scale = alt.Scale(domain=order_g, range=(PAL * 2)[:len(order_g)])
        pts = alt.Chart(d_ind.sample(min(n_pts, len(d_ind)), random_state=42)).mark_circle(size=34, opacity=0.5).encode(
            x=alt.X("X:Q", title=lbl_x), y=alt.Y("Y:Q", title=lbl_y),
            color=alt.Color("groupe:N", sort=order_g, scale=col_scale,
                            legend=alt.Legend(title=color_by, orient="bottom", columns=4)),
            tooltip=["nom:N", "province:N", "groupe:N",
                     alt.Tooltip("X:Q", format=".2f"), alt.Tooltip("Y:Q", format=".2f")])
        cen = alt.Chart(cent).mark_point(shape="diamond", size=260, filled=True, stroke="white", strokeWidth=1.5).encode(
            x="X:Q", y="Y:Q", color=alt.Color("groupe:N", sort=order_g, scale=col_scale, legend=None),
            tooltip=["groupe:N", alt.Tooltip("X:Q", format=".2f"), alt.Tooltip("Y:Q", format=".2f")])
        z0 = alt.Chart(pd.DataFrame({"v": [0]}))
        zero_x = z0.mark_rule(color="#CBD5E1").encode(x="v:Q")
        zero_y = z0.mark_rule(color="#CBD5E1").encode(y="v:Q")
        chart((zero_x + zero_y + pts + cen).properties(height=440).interactive())
        st.caption("Molette = zoom · glisser = déplacer. Si les losanges sont éloignés, le groupe se distingue sur ces axes.")

    # ============ 4) Cercle des corrélations + 5) Contributions
    a, b = st.columns(2)
    with a:
        with card("4. Cercle des corrélations",
                  f"Variables sur {ax_x} et {ax_y} · rayon 1",
                  "Flèche longue, proche du cercle = variable bien représentée. Même sens = corrélées. Opposées = corrélées négativement. Perpendiculaires = indépendantes."):
            df_load = pd.DataFrame({"var": num_cols, "cx": corr_all[:, ix], "cy": corr_all[:, iy],
                                    "x0": 0.0, "y0": 0.0})
            LIM = 1.1
            sx, sy = alt.Scale(domain=[-LIM, LIM]), alt.Scale(domain=[-LIM, LIM])
            t = np.linspace(0, 2 * np.pi, 200)
            circle = (alt.Chart(pd.DataFrame({"x": np.cos(t), "y": np.sin(t)}))
                      .mark_line(color="#94A3B8", strokeDash=[4, 4])
                      .encode(x=alt.X("x:Q", scale=sx, title=lbl_x), y=alt.Y("y:Q", scale=sy, title=lbl_y)))
            axh = (alt.Chart(pd.DataFrame({"x": [-1.05, 1.05], "y": [0, 0]}))
                   .mark_line(color="#CBD5E1").encode(x=alt.X("x:Q", scale=sx), y=alt.Y("y:Q", scale=sy)))
            axv = (alt.Chart(pd.DataFrame({"x": [0, 0], "y": [-1.05, 1.05]}))
                   .mark_line(color="#CBD5E1").encode(x=alt.X("x:Q", scale=sx), y=alt.Y("y:Q", scale=sy)))
            arrows = (alt.Chart(df_load).mark_rule(color=P0, strokeWidth=2)
                      .encode(x=alt.X("x0:Q", scale=sx), y=alt.Y("y0:Q", scale=sy), x2="cx:Q", y2="cy:Q"))
            dots = (alt.Chart(df_load).mark_circle(size=70, color=P0)
                    .encode(x=alt.X("cx:Q", scale=sx), y=alt.Y("cy:Q", scale=sy),
                            tooltip=["var:N", alt.Tooltip("cx:Q", format=".2f"), alt.Tooltip("cy:Q", format=".2f")]))
            labs = (alt.Chart(df_load).mark_text(align="left", dx=6, dy=-6, fontSize=11, color=NAVY)
                    .encode(x=alt.X("cx:Q", scale=sx), y=alt.Y("cy:Q", scale=sy), text="var:N"))
            chart(alt.layer(circle, axh, axv, arrows, dots, labs).properties(height=440, width=440))
    with b:
        with card("5. Contributions des variables aux axes",
                  "Quelle variable « construit » chaque axe · ligne = contribution moyenne",
                  "La contribution d'une variable à un axe est son poids au carré (en %). Les contributions d'un axe somment à 100 %."):
            avg = 100 / len(num_cols)
            for ax_name, ia in ((ax_x, ix), (ax_y, iy)):
                dc = pd.DataFrame({"var": num_cols, "contrib": contrib_all[:, ia]}).sort_values("contrib", ascending=False)
                base_k = alt.Chart(dc).encode(
                    y=alt.Y("var:N", sort=list(dc["var"]), title=None, axis=alt.Axis(labelLimit=200)),
                    x=alt.X("contrib:Q", title=f"Contribution à {ax_name} (%)", scale=alt.Scale(domain=[0, 100])))
                bars_k = base_k.mark_bar(color=P0 if ia == ix else ORANGE, cornerRadiusEnd=4)
                txt_k = base_k.mark_text(align="left", dx=4, color=NAVY, fontSize=11).encode(
                    text=alt.Text("contrib:Q", format=".1f"))
                rk = alt.Chart(pd.DataFrame({"x": [avg]})).mark_rule(color="#94A3B8", strokeDash=[4, 4]).encode(x="x:Q")
                chart((bars_k + txt_k + rk).properties(height=max(150, 28 * len(dc) + 40)))
                if ix == iy:
                    break

    # ============ 6) cos² (heatmap) + 7) Biplot
    a, b = st.columns(2)
    with a:
        with card("6. Qualité de représentation (cos²)",
                  "Variables × axes · chaque ligne somme à 1",
                  "cos² élevé (foncé) = la variable est bien expliquée par cet axe. Sert à savoir quelles variables on peut interpréter."):
            d_cos = pd.DataFrame(cos2_all, columns=pcs)
            d_cos["var"] = num_cols
            d_cos = d_cos.melt(id_vars="var", var_name="axe", value_name="cos2")
            base_h = alt.Chart(d_cos).encode(
                x=alt.X("axe:N", sort=pcs, title=None, axis=alt.Axis(labelAngle=0)),
                y=alt.Y("var:N", sort=num_cols, title=None, axis=alt.Axis(labelLimit=200)))
            rect_h = base_h.mark_rect().encode(
                color=alt.Color("cos2:Q", scale=alt.Scale(scheme=SCHEME, domain=[0, 1]),
                                legend=alt.Legend(title="cos²")),
                tooltip=["var:N", "axe:N", alt.Tooltip("cos2:Q", format=".3f")])
            txt_h = base_h.mark_text(fontSize=11).encode(
                text=alt.Text("cos2:Q", format=".2f"),
                color=alt.condition(alt.datum.cos2 > 0.5, alt.value("white"), alt.value(NAVY)))
            chart((rect_h + txt_h).properties(height=max(200, 36 * len(num_cols) + 40)))
            two = cos2_all[:, [ix, iy]].sum(axis=1) if ix != iy else cos2_all[:, ix]
            df_q = pd.DataFrame({"variable": num_cols, f"cos² ({ax_x}+{ax_y})": two.round(3)})
            df_q["lecture"] = df_q.iloc[:, 1].apply(lambda v: "bon" if v > 0.6 else ("moyen" if v > 0.3 else "faible"))
            st.dataframe(df_q, hide_index=True)
    with b:
        with card("7. Biplot : individus + variables",
                  "Les flèches sont mises à l'échelle du nuage",
                  "Montre dans quelle direction chaque variable « tire » les établissements."):
            f_sc = 0.9 * min(np.abs(scores_all[:, ix]).max(), np.abs(scores_all[:, iy]).max())
            d_bi = pd.DataFrame({"var": num_cols, "x": corr_all[:, ix] * f_sc, "y": corr_all[:, iy] * f_sc,
                                 "x0": 0.0, "y0": 0.0})
            samp = d_ind.sample(min(600, len(d_ind)), random_state=1)
            bg = alt.Chart(samp).mark_circle(size=18, opacity=0.25, color="#94A3B8").encode(
                x=alt.X("X:Q", title=lbl_x), y=alt.Y("Y:Q", title=lbl_y))
            arr = alt.Chart(d_bi).mark_rule(color=ORANGE, strokeWidth=2.5).encode(
                x="x0:Q", y="y0:Q", x2="x:Q", y2="y:Q")
            tip_pt = alt.Chart(d_bi).mark_circle(size=70, color=ORANGE).encode(x="x:Q", y="y:Q", tooltip=["var:N"])
            lab_b = alt.Chart(d_bi).mark_text(align="left", dx=6, dy=-6, fontSize=11, color=NAVY).encode(
                x="x:Q", y="y:Q", text="var:N")
            chart((bg + arr + tip_pt + lab_b).properties(height=440))

    # ============ 8) Lecture automatique + tableau des corrélations
    with card("8. Lecture automatique des axes",
              "Variables les plus liées à chaque axe choisi (|corrélation| la plus forte)"):
        for ax_name, ia in dict.fromkeys([(ax_x, ix), (ax_y, iy)]):
            order_v = np.argsort(-np.abs(corr_all[:, ia]))[:2]
            parts = [f"**{num_cols[i]}** ({'+' if corr_all[i, ia] > 0 else '−'}{abs(corr_all[i, ia]):.2f})" for i in order_v]
            st.markdown(f"- **{ax_name}** ({evr[ia] * 100:.1f} % de la variance) est surtout défini par : " + " et ".join(parts))
        st.caption("Un signe + ou − indique le sens : une variable + augmente vers la droite (ou le haut) de l'axe.")
        df_corr = pd.DataFrame(corr_all.round(3), columns=pcs)
        df_corr.insert(0, "variable", num_cols)
        st.markdown("**Corrélations variables × axes**")
        st.dataframe(df_corr, hide_index=True)

# ================= Simulation (6.5)
if page == 'Simulation':
    with card("Simulation — score pondéré par province",
              "Modifiez les poids et le classement change. La réponse s'actualise en langage clair."):
        w_share = st.slider("Poids · part des inscriptions",   0, 100, 50, key="sim_w1")
        w_star = st.slider("Poids · % classés étoile",         0, 100, 30, key="sim_w2")
        w_addr = st.slider("Poids · % adresse utilisable",     0, 100, 20, key="sim_w3")

        min_n = st.slider("Seuil — minimum d'établissements par province",
                          0, 100, 0, step=5, key="sim_min")

        sim = view.groupby("province").agg(
            count=("establishment_name", "size"),
            star_share=("star_level", lambda s: (s > 0).mean() if len(s) else 0),
            addr_share=("has_address", "mean"),
        ).reset_index()
        if min_n > 0:
            sim = sim[sim["count"] >= min_n]
            if sim.empty:
                st.warning("Aucune province ne dépasse ce seuil.")
                st.stop()
        sim["share_norm"] = sim["count"] / sim["count"].max()
        sim["score"] = (w_share * sim["share_norm"]
                        + w_star * sim["star_share"]
                        + w_addr * sim["addr_share"])
        sim = sim.sort_values("score", ascending=False).reset_index(drop=True)
        top = sim.head(10).copy()
        top["rank"] = range(1, len(top) + 1)
        top["score_pct"] = (top["score"] / top["score"].max() * 100).round(1)

        a, b = st.columns(2)
        with a:
            chart(alt.Chart(top).mark_bar(color=P0, cornerRadiusEnd=4).encode(
                y=alt.Y("province:N", sort=list(top["province"]), title=None,
                        axis=alt.Axis(labelLimit=200)),
                x=alt.X("score:Q", title="Score pondéré"),
                tooltip=["province:N", "count:Q", "star_share:Q", "addr_share:Q", "score:Q"],
            ).properties(height=340))
        with b:
            table(top[["rank", "province", "count", "star_share", "addr_share", "score"]].rename(columns={
                "count": "Établissements", "star_share": "% classés étoile",
                "addr_share": "% adresse", "score": "Score"
            }), height=340)

        winner = top.iloc[0]
        st.success(
            f"**Réponse · avec ces poids, « {winner['province']} » arrive en tête.** "
            f"Il compte {int(winner['count']):,} établissements recensés "
            f"({winner['star_share']*100:.1f} % classés étoile, "
            f"{winner['addr_share']*100:.1f} % avec adresse). "
            f"Limites : ceci est un **annuaire d'établissements recensés** — il ne mesure ni les arrivées, "
            f"ni l'occupation ni les recettes."
        )

# ================= About
if page == 'À propos des données':
    a, b = st.columns(2)
    with a:
        with card("Source et méthode", "Comment les données ont été produites"):
            st.markdown(
                f"- **Source :** Ministère du Tourisme, de l'Artisanat, de l'Économie Sociale et de la Solidarité (MTAESS) — *Annuaire des établissements d'hébergement touristique* — https://mtaess.gov.ma/fr/annuaires/annuaire-des-etablissements-dhebergements-touristique/\n"
                f"- **Extraction:** {EXTRACTION_DATE}; Python (Requests + BeautifulSoup) via l'endpoint AJAX du site, 30 tables.\n"
                "- **Nettoyage :** Pandas — texte normalisé, adresses manquantes conservées, famille et niveau dérivés du texte du type, orthographe des provinces standardisée.\n"
                "- **Aucun enregistrement supprimé.** Les doublons potentiels sont signalés dans la documentation du projet.")
    with b:
        with card("Limites de ces données", "À lire avant toute conclusion"):
            st.markdown(
                "- Ceci est un **annuaire d'établissements recensés**.\n"
                "- Il **ne mesure pas** les arrivées touristiques, l'occupation, la capacité en lits, les prix, les recettes ni la performance touristique.\n"
                "- `accommodation_family` est dérivée du texte du type et nécessite une validation manuelle.\n"
                "- Le champ province contient aussi quelques zones touristiques (ex. Taghazout, Mazagan).\n"
                "- Le segment produit (page Opportunités) est une regroupement par mots-clés des familles.\n"
                "- Les mots des noms et les niveaux en étoiles décrivent comment les inscriptions sont rédigées, rien de plus.")
    with card("Colonnes", "Dictionnaire de données du CSV final"):
        table(pd.DataFrame({
            "Colonne": ["province", "establishment_name", "accommodation_type", "accommodation_family", "category", "address"],
            "Signification": ["Province / préfecture / tourist area as listed", "Nom de l'établissement",
                        "Type et niveau tels qu'écrits dans la source", "Type sans son niveau, en minuscules (dérivé)",
                        "Niveau : étoiles ou 'Nème catégorie' (dérivé ; vide pour Relais, Bivouac)",
                        "Adresse telle que listée (peut manquer)"]}))