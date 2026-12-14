import numpy as np
import pandas as pd
import streamlit as st

import config as C
from dashboard import ui
from data.wic import TAG_DESCRIPTIONS


def render(model) -> None:
    st.title("Model parameters")
    ui.cards([("Smoothing α", model.alpha, "chosen on validation"),
              ("Rare threshold k", model.unk_threshold, "freq ≤ k → unknown class"),
              ("Unknown words", model.unk_mode, f"{len(model.unk_tokens)} column(s)"),
              ("Tags |T|", len(model.tags)),
              ("Vocabulary |V|", f"{len(model.vocab):,}", f"+{len(model.unk_tokens)} unknown-word column(s)"),
              ("Training sentences", f"{model.meta.get('train_sentences', 0):,}"),
              ("Training tokens", f"{model.meta.get('train_tokens', 0):,}")])

    tab_pi, tab_a, tab_b, tab_tune = st.tabs(["π  initial", "A  transitions", "B  emissions", "Tuning"])

    with tab_pi:
        st.latex(r"\pi_\alpha(t) = \frac{C(t_1 = t) + \alpha}{C(\text{sentences}) + \alpha|T|}")
        pi = pd.DataFrame({"π(t)": model.pi, "sentence starts": model.counts.initial.astype(int)},
                          index=model.tags).sort_values("π(t)", ascending=False)
        st.bar_chart(pi["π(t)"], color="#2f6f5e", height=300)
        st.dataframe(pi.style.format({"π(t)": "{:.4f}"}))

    with tab_a:
        st.latex(r"A_\alpha(t' \to t) = \frac{C(t', t) + \alpha}{C(t', \cdot) + \alpha|T|}")
        fig = C.FIGURES_DIR / "transition_heatmap.png"
        left, right = st.columns([3, 2])
        with left:
            if fig.exists():
                st.image(str(fig))
            else:
                ui.missing("train")
        with right:
            prev = st.selectbox("Previous tag t′", model.tags, index=model.tags.index("N") if "N" in model.tags else 0,
                                format_func=lambda t: f"{t} — {TAG_DESCRIPTIONS.get(t, '')}")
            row = pd.Series(model.A[model.tag_index[prev]], index=model.tags).sort_values(ascending=False)
            st.markdown(f"**Most likely next tags after {prev}**")
            st.dataframe(row.head(10).rename("A(t′→t)").to_frame().style.format("{:.4f}")
                         .bar(color="#9fd3bf"))
        with st.expander("Full transition matrix"):
            A = pd.DataFrame(model.A, index=model.tags, columns=model.tags)
            st.dataframe(A.style.format("{:.3f}").background_gradient(cmap="Greens", axis=1))

    with tab_b:
        st.latex(r"B(t, w) = \frac{C(t, w) + \alpha}{C(t) + \alpha(|V| + U)}")
        st.caption(f"U = {len(model.unk_tokens)} unknown-word column(s) "
                   f"({'one <UNK>' if model.unk_mode == 'single' else 'surface-form classes'}).")
        st.caption("All occurrences of a word with training frequency ≤ k contribute to its unknown class.")
        tag = st.selectbox("Tag", model.tags, format_func=lambda t: f"{t} — {TAG_DESCRIPTIONS.get(t, '')}")
        ti = model.tag_index[tag]
        words = model.columns
        order = np.argsort(-model.B[ti])[:20]
        top = pd.DataFrame({"word": [words[i] for i in order],
                            "count C(t, w)": model.counts.emissions[ti, order],
                            "B(t, w)": model.B[ti, order]})
        st.dataframe(top, hide_index=True,
                     column_config={"B(t, w)": st.column_config.ProgressColumn(
                         format="%.4f", min_value=0.0, max_value=float(top["B(t, w)"].max()))})
        word = st.text_input("Look up a word's emission probabilities")
        if word.strip():
            w = word.strip()
            col = model.column(w)
            if not model.is_known(w):
                st.warning(f"“{w}” is not in the vocabulary, so the {model.columns[col]} column is used.")
            probs = pd.Series(model.B[:, col], index=model.tags).sort_values(ascending=False).head(10)
            st.bar_chart(probs, color="#c9a227", height=260)

    with tab_tune:
        tuning = ui.load_csv("task2_tuning.csv")
        if tuning is None:
            ui.missing("tune")
        else:
            if "unk_mode" in tuning.columns:
                tuning = tuning.assign(setting=lambda d: d["unk_mode"] + ", k = " + d["unk_threshold"].astype(str))
            else:
                tuning = tuning.assign(setting=lambda d: "k = " + d["unk_threshold"].astype(str))
            pivot = tuning.pivot(index="alpha", columns="setting", values="val_accuracy")
            st.line_chart(pivot, height=300)
            st.dataframe(tuning, hide_index=True)
            st.caption(model.meta.get("chosen_by", "Selected on WIC validation data."))
