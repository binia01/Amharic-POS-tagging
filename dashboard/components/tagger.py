import pandas as pd
import streamlit as st

import config as C
from dashboard import ui
from data.tokenizer import tokenize_sentences
from data.wic import TAG_DESCRIPTIONS


def render(model) -> None:
    st.title("Live tagger")
    st.caption("Type Amharic text. It is tokenised with the same rules as the training data, "
               "tagged with the saved model, and words never seen in training are marked.")

    examples = []
    if C.DEMO_SENTENCES.exists():
        examples = [ln.strip() for ln in C.DEMO_SENTENCES.read_text(encoding="utf-8").splitlines() if ln.strip()]

    if "tagger_text" not in st.session_state:
        st.session_state.tagger_text = examples[0] if examples else ""

    def use_example() -> None:
        choice = st.session_state.tagger_example
        if choice != "—":
            st.session_state.tagger_text = choice

    if examples:
        st.selectbox("Example sentences (not in WIC)", ["—"] + examples, key="tagger_example",
                     on_change=use_example)

    text = st.text_area("Amharic text", key="tagger_text", height=110,
                        placeholder="ለምሳሌ፦ ተማሪዎቹ ፈተናውን በጥሩ ውጤት አለፉ ።")

    if not text.strip():
        return
    sentences = tokenize_sentences(text)
    all_rows = []
    for n, words in enumerate(sentences, 1):
        tags, unknown = model.predict_with_unknown(words)
        if len(sentences) > 1:
            st.markdown(f"**Sentence {n}**")
        ui.token_chips(words, tags, unknown)
        all_rows += [{"sentence": n, "word": w, "tag": t, "meaning": TAG_DESCRIPTIONS.get(t, ""),
                      "unknown (<UNK>)": u} for w, t, u in zip(words, tags, unknown)]

    df = pd.DataFrame(all_rows)
    n_unk = int(df["unknown (<UNK>)"].sum())
    ui.cards([("Sentences", len(sentences)), ("Tokens", len(df)),
              ("Unknown words", n_unk, ui.pct(n_unk / len(df)) + " of tokens")])
    st.dataframe(df, hide_index=True,
                 column_config={"unknown (<UNK>)": st.column_config.CheckboxColumn()})
    st.download_button("Download as TSV", df.to_csv(sep="\t", index=False).encode("utf-8"),
                       file_name="tagged.tsv", mime="text/tab-separated-values")
    with st.expander("Tag legend"):
        ui.tag_legend()
        st.caption("A dashed red border marks an unknown word (tagged through <UNK>).")
