import re

import streamlit as st

import config as C
from dashboard import ui
from data.tsv import read_tsv


@st.cache_data(show_spinner=False, ttl=60)
def _tagged():
    path = C.GPAC_DIR / "gpac_auto_tagged.tsv"
    if not path.exists():
        return None
    sents = {}
    for r in read_tsv(path):
        sents.setdefault(int(r["sentence_id"]), []).append((r["word"], r["predicted_tag"]))
    return sents


def render(model) -> None:
    st.title("GPAC: out-of-domain application")
    sents = _tagged()
    if sents is None:
        ui.missing("gpac")
        return
    n_tok = sum(len(s) for s in sents.values())
    n_unk = sum(1 for s in sents.values() for w, _ in s if not model.is_known(w))
    report = ui.read_text(C.RESULTS_DIR / "task6_gpac_application.md") or ""
    m = re.search(r"WIC test set, all tokens \| ([0-9.]+)", report)
    wic_unk = float(m.group(1)) if m else None
    ui.cards([("Sentences tagged", len(sents), "automatic, no gold tags"), ("Tokens", f"{n_tok:,}"),
              ("Unknown tokens", ui.pct(n_unk / max(n_tok, 1)),
               f"WIC test: {ui.pct(wic_unk)}" if wic_unk is not None else "")])

    tab_browse, tab_unk, tab_eval = st.tabs(["Browse tagged sentences", "Unknown words", "Manual evaluation"])
    with tab_browse:
        sid = st.number_input("Sentence id", min_value=min(sents), max_value=max(sents), value=min(sents))
        words = [w for w, _ in sents[sid]]
        tags = [t for _, t in sents[sid]]
        ui.token_chips(words, tags, [not model.is_known(w) for w in words])
        ui.note("These are automatic predictions. Dashed borders mark words outside the model's vocabulary.")
    with tab_unk:
        unk = ui.load_csv("gpac_unknown_words.csv", folder="gpac")
        if unk is not None:
            st.dataframe(unk.head(200), hide_index=True, height=480)
    with tab_eval:
        md = ui.read_text(C.RESULTS_DIR / "task6_gpac_manual_eval.md")
        if md:
            st.markdown(md)
        else:
            st.info("No manual evaluation yet. Fill outputs/gpac/manual/gpac_manual_annotator1.tsv "
                    "(instructions in outputs/gpac/manual/README.md), then run `python main.py gpac-eval`.")
