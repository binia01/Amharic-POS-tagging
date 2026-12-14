"""
Streamlit dashboard for the Amharic HMM POS tagger.

    streamlit run dashboard/app.py

It only reads what the pipeline saved (outputs/): the model is loaded from
disk and never retrained here.
"""

import sys
from pathlib import Path
from urllib.parse import quote

import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config as C  # noqa: E402
from dashboard import ui  # noqa: E402
from dashboard.components import errors, evaluation, gpac, overview, parameters, tagger, viterbi  # noqa: E402
from hmm.model import HMMTagger  # noqa: E402

PAGES = {
    "Overview": overview,
    "Live tagger": tagger,
    "Viterbi walkthrough": viterbi,
    "Model parameters": parameters,
    "Evaluation": evaluation,
    "GPAC": gpac,
    "Error analysis": errors,
}
NEEDS_MODEL = {"Live tagger", "Viterbi walkthrough", "Model parameters", "GPAC"}

NAV_ICONS = {
    "Overview": "space_dashboard",
    "Live tagger": "sell",
    "Viterbi walkthrough": "account_tree",
    "Model parameters": "tune",
    "Evaluation": "bar_chart",
    "GPAC": "library_books",
    "Error analysis": "troubleshoot",
}

LATTICE = """
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 180 92">
  <g fill="none" stroke="#c7dedb" stroke-width="1.5">
    <path d="M10 46L63 12L117 46L170 12M10 46H170M10 46L63 80L117 12L170 80
             M63 12L117 80L170 46M63 80L117 46L170 80M63 12H170M63 80H170"/>
    <path d="M10 46L63 12L117 46L170 46" stroke="#007460" stroke-width="3"/>
  </g>
  <g fill="white" stroke="#a2c4bf" stroke-width="2">
    <circle cx="63" cy="46" r="5"/><circle cx="63" cy="80" r="5"/>
    <circle cx="117" cy="12" r="5"/><circle cx="117" cy="80" r="5"/>
    <circle cx="170" cy="12" r="5"/><circle cx="170" cy="80" r="5"/>
  </g>
  <g fill="#007460">
    <circle cx="10" cy="46" r="7"/><circle cx="63" cy="12" r="7"/>
    <circle cx="117" cy="46" r="7"/><circle cx="170" cy="46" r="7" fill="#d49a30"/>
  </g>
</svg>
"""

DASHBOARD_STYLE = """
<style>
:root {
    --ink: #152b34;
    --muted: #536773;
    --line: #dce5e7;
    --accent: #007460;
}
body, .stApp, .stAppHeader, [data-testid="stMain"], section[data-testid="stSidebar"] {
    color-scheme: light;
    background: white;
    color: var(--ink);
}
.stApp :is(h1, h2, h3, [data-testid="stWidgetLabel"], [data-testid="stMarkdownContainer"]) {
    color: var(--ink);
}
.stApp [data-testid="stCaptionContainer"], .stAppHeader button,
.stApp [data-testid="stIconMaterial"] { color: var(--muted); opacity: 1; }
.stApp :is(.stAppHeader, [data-testid="stSidebarHeader"]) button:hover { background: #eef5f4; }
.stApp p code { color: #21584f; background: #f1f6f5; }
.stApp :is(h1, h2, h3) { letter-spacing: -.025em; }
.stApp h1 { font-size: clamp(1.8rem, 3vw, 2.3rem); padding: 0; }
.stApp h3 { font-size: 1.35rem; }
.block-container {
    padding: 3.5rem clamp(1.25rem, 4vw, 3.5rem) 4rem;
    container-type: inline-size;
}

/* Sidebar */
section[data-testid="stSidebar"] { border-right: 1px solid var(--line); }
.brand { display: flex; align-items: center; gap: .75rem; margin-bottom: .75rem; }
.brand b { font-size: 1.18rem; letter-spacing: -.02em; }
.brand small { display: block; color: var(--muted); font-size: .8rem; }
.brand-mark {
    display: grid;
    place-items: center;
    width: 2.7rem;
    height: 2.7rem;
    border-radius: .8rem;
    color: white;
    background: var(--accent);
    font-size: 1.65rem;
}
[data-testid="stSidebar"] :is(.stElementContainer, .stRadio, .stButton, [role="radiogroup"] > div) {
    width: 100%;
}
[data-testid="stSidebar"] [role="radiogroup"] { gap: .25rem; align-items: stretch; }
[data-testid="stSidebar"] label [role="img"] { font-size: 1.15rem; }
[data-testid="stSidebar"] label:has(input[type="radio"]) {
    margin: 0;
    width: 100%;
    padding: .55rem .85rem;
    border-radius: .65rem;
}
[data-testid="stRadioOption"] > div > div:first-child,
[data-baseweb="radio"] > div:first-child { position: absolute; opacity: 0; }
[data-testid="stSidebar"] label p {
    display: flex;
    align-items: center;
    gap: .75rem;
    color: var(--muted);
    font-weight: 500;
}
[data-testid="stSidebar"] label:has(input):hover { background: #f4f8f8; }
[data-testid="stSidebar"] label:has(input:checked) { background: #e6f5ef; }
[data-testid="stSidebar"] label:has(input:checked) p { color: #006854; font-weight: 650; }
[data-testid="stSidebar"] label:has(input:focus-visible) { outline: 2px solid var(--accent); }
[data-testid="stSidebar"] hr { margin: .5rem 0; border-color: var(--line); }
[data-testid="stSidebar"] .stButton button { width: 100%; }

/* Page heading and metrics */
.hero { background: white; margin: 0 0 .4rem; padding: 0; }
.hero p { max-width: 76ch; color: var(--muted); line-height: 1.6; opacity: 1; }
@container (min-width: 46rem) {
    .hero { position: relative; padding-right: 13rem; }
    .hero::after {
        content: "";
        position: absolute;
        inset: 0 0 0 auto;
        width: 11rem;
        background: center / contain no-repeat url("data:image/svg+xml,LATTICE_SVG");
    }
}
.cards {
    grid-template-columns: repeat(auto-fit, minmax(min(9rem, 100%), 1fr));
    gap: .75rem;
    margin: .25rem 0 .5rem;
}
@container (30rem <= width < 57.75rem) {
    .cards:has(> :nth-child(6)) { grid-template-columns: repeat(3, 1fr); }
}
@container (width < 30rem) {
    .cards { grid-template-columns: repeat(auto-fit, minmax(min(8rem, 100%), 1fr)); }
    .cards .card { padding: .75rem; }
    .card .value { font-size: 1.45rem; }
}
.cards .card {
    border: 1px solid var(--line);
    border-radius: .85rem;
    padding: .95rem 1rem;
    box-shadow: 0 2px 5px #153f3008;
    overflow-wrap: anywhere;
}
.card .label { font-size: .85rem; font-weight: 600; color: var(--muted); text-transform: none; letter-spacing: 0; }
.card .value { color: var(--ink); font-variant-numeric: tabular-nums; font-size: 1.75rem; letter-spacing: -.03em; }
.card:first-child .value { color: var(--accent); }
.card .sub { color: var(--muted); }
.note { background: white; border-color: var(--accent); }

/* Keep controls readable when the browser prefers dark mode. */
.stApp :is(.stButton, .stDownloadButton, .stSelectbox, .stNumberInput) button,
.stApp :is([data-baseweb="select"] > div, [data-baseweb="base-input"], textarea, input,
    [data-testid="stTextInputRootElement"], [data-testid="stTextAreaRootElement"],
    [data-testid="stNumberInputContainer"], div:has(> input[role="combobox"])) {
    color: var(--ink);
    background: white;
    border-color: var(--line);
}
.stApp :is(.stTextInput, .stTextArea, .stSelectbox, .stNumberInput) div:has(> :is(input, textarea)):focus-within {
    border-color: var(--accent);
}
.stApp .stTextArea textarea { font-size: 1.1rem; line-height: 1.7; }
.stApp .stNumberInput button:disabled { opacity: .45; }
.stApp .stNumberInput svg { color: var(--ink); }
.stApp :is(.stButton, .stDownloadButton) button:hover { border-color: var(--accent); }
.stApp [role="tab"] p { color: var(--muted); }
.stApp [role="tab"][aria-selected="true"] p { color: var(--accent); font-weight: 600; }
.stApp [role="tablist"]::after { background: var(--line); }
.stApp [role="tab"] .react-aria-SelectionIndicator, .stApp [data-baseweb="tab-highlight"] {
    background: var(--accent);
}
.stSlider [role="group"] > div > div:has(input[type="range"]) { background: var(--accent); }
.stSlider [role="group"] > div > div:has(+ div input[type="range"]) { filter: hue-rotate(175deg); }
.stApp .stVegaLiteChart svg.marks { background: white !important; }
.stVegaLiteChart :is(.role-axis, .role-legend) text { fill: var(--muted); }
.stVegaLiteChart .role-axis line { stroke: var(--line); }
/* Glide paints text and backgrounds together on a canvas in dark mode. */
@container style(--gdg-bg-cell: #171614) or style(--gdg-bg-cell: #0E1117) {
    canvas { filter: invert(1) hue-rotate(180deg) brightness(1.11); }
}
.stApp [data-testid="stAlertContainer"] {
    background: white;
    border: 1px solid var(--line);
    padding: .8rem;
    border-radius: .75rem;
}
.stApp [data-testid="stAlertContentWarning"] p { color: #8c510b; }
.stApp [data-testid="stAlertContentSuccess"] [data-testid="stAlertDynamicIcon"] { font-size: 0; }
.stApp [data-testid="stAlertContentSuccess"] [data-testid="stAlertDynamicIcon"]::before {
    content: "✓";
    color: var(--accent);
    font-size: 1rem;
    font-weight: 700;
}
</style>
""".replace("LATTICE_SVG", quote(LATTICE))


@st.cache_resource(show_spinner="Loading the saved model…")
def load_model():
    try:
        return HMMTagger.load(C.MODEL_DIR)
    except FileNotFoundError:
        return None


def main() -> None:
    st.set_page_config(page_title="Amharic POS Tagger", page_icon="🇪🇹", layout="wide")
    ui.inject_css()
    st.markdown(DASHBOARD_STYLE, unsafe_allow_html=True)

    with st.sidebar:
        st.markdown(
            '<div class="brand"><span class="brand-mark" aria-hidden="true">አ</span>'
            '<div><b>አማርኛ POS Tagger</b><small>First-order HMM · Viterbi</small>'
            '<small>WIC → GPAC</small></div></div>',
            unsafe_allow_html=True,
        )
        page = st.radio(
            "Navigate", list(PAGES), label_visibility="collapsed",
            format_func=lambda name: f":material/{NAV_ICONS[name]}: {name}",
        )
        st.divider()
        if st.button("Reload results"):
            st.cache_data.clear()
            st.cache_resource.clear()
            st.rerun()
        try:
            model = load_model()
        except ValueError as exc:
            st.warning(str(exc))
            return
        if model is not None:
            st.caption(f"Model: |T| = {len(model.tags)}, |V| = {len(model.vocab):,}, "
                       f"α = {model.alpha}, k = {model.unk_threshold}")
            st.caption(f"Word classes · {model.unk_mode} · {len(model.unk_tokens)} columns")
        else:
            st.caption("No saved model yet.")

    if page in NEEDS_MODEL and model is None:
        st.title(page)
        ui.missing("train")
        return
    PAGES[page].render(model)


main()
