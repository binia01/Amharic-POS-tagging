import numpy as np
import pandas as pd
import streamlit as st

import config as C
from dashboard import ui
from data.tokenizer import tokenize
from data.wic import load_split


@st.cache_data(show_spinner=False, ttl=60)
def _default_sentence() -> str:
    path = C.PROCESSED_DIR / "test.tsv"
    if path.exists():
        for _, words, _ in load_split(path):
            if 3 <= len(words) <= 4:
                return " ".join(words)
    return "ልጆቹ ወደ ትምህርት ቤት ይሄዳሉ ።"


def _highlight_path(df: pd.DataFrame, path_tags):
    styles = pd.DataFrame("", index=df.index, columns=df.columns)
    for col, tag in zip(df.columns, path_tags):
        styles.loc[tag, col] = "outline: 2px solid #b3261e; font-weight: 700;"
    return styles


def render(model) -> None:
    st.title("Viterbi walkthrough")
    st.caption("Step through the four stages of the algorithm for a short sentence. All values are "
               "natural logs. The same computation is written to "
               "outputs/results/task3_worked_example.md by `python main.py viterbi`.")

    text = st.text_input("Sentence (3–6 tokens works best)", value=_default_sentence())
    words = tokenize(text)
    if not words:
        return
    if len(words) > 12:
        st.warning("Long sentence: showing the first 12 tokens.")
        words = words[:12]

    trace, unknown = model.trace(words)
    tags = model.tags
    path_tags = [tags[i] for i in trace.path]
    obs, _ = model.encode(words)
    cols = [f"{i + 1}. {w}" for i, w in enumerate(words)]

    ui.token_chips(words, path_tags, unknown)
    ui.cards([("Tokens (n)", len(words)), ("Tags |T|", len(tags)),
              ("Candidate scores", f"{len(words) * len(tags) ** 2:,}", "n · |T|²"),
              ("log P(best path, words)", f"{trace.score:.2f}")])

    top_n = st.slider("Tags to show (most likely first; the best path is always shown)", 4, len(tags),
                      min(10, len(tags)))
    keep = set(path_tags)
    for i in range(len(words)):
        keep.update(tags[j] for j in np.argsort(-trace.delta[i])[:top_n])
    shown = sorted(keep, key=lambda t: -trace.delta[-1][model.tag_index[t]])
    rows = [model.tag_index[t] for t in shown]

    tab1, tab2, tab3, tab4 = st.tabs(["1 · Initialisation", "2 · Recursion", "3 · Termination",
                                      "4 · Backtracking"])

    with tab1:
        st.latex(r"\delta_1(t) = \log \pi(t) + \log B(t, w_1)")
        init = pd.DataFrame({"log π(t)": model.log_pi[rows],
                             f"log B(t, {words[0]})": model.log_B[rows, obs[0]],
                             "δ₁(t)": trace.delta[0, rows]}, index=shown)
        st.dataframe(init.style.format("{:.3f}").background_gradient(cmap="Greens", subset=["δ₁(t)"]))

    with tab2:
        st.latex(r"\delta_i(t) = \max_{t'}\,[\delta_{i-1}(t') + \log A(t' \to t)] + \log B(t, w_i)"
                 r"\qquad \psi_i(t) = \arg\max_{t'}")
        if len(words) == 1:
            st.info("One token: no recursion step.")
        else:
            pos = st.slider("Position i", 2, len(words), 2)
            i = pos - 1
            cand = trace.delta[i - 1][:, None] + model.log_A
            best = trace.psi[i]
            step = pd.DataFrame({
                "ψᵢ(t) best previous": [tags[best[r]] for r in rows],
                "δᵢ₋₁(t′)": [trace.delta[i - 1][best[r]] for r in rows],
                "log A(t′→t)": [model.log_A[best[r], r] for r in rows],
                f"log B(t, {words[i]})": model.log_B[rows, obs[i]],
                "δᵢ(t)": trace.delta[i, rows]}, index=shown)
            st.markdown(f"**Position {pos}: {words[i]}**" + ("  · unknown word → <UNK>" if unknown[i] else ""))
            st.dataframe(step.style.format({c: "{:.3f}" for c in step.columns if c != "ψᵢ(t) best previous"})
                         .background_gradient(cmap="Greens", subset=["δᵢ(t)"]))
            with st.expander("All candidate scores δᵢ₋₁(t′) + log A(t′→t) (rows t′, columns t)"):
                cdf = pd.DataFrame(cand[np.ix_(rows, rows)], index=shown, columns=shown)
                st.dataframe(cdf.style.format("{:.2f}").background_gradient(cmap="Blues", axis=0))

        st.markdown("**δ table (rows: tags, columns: positions) — best path outlined**")
        delta = pd.DataFrame(trace.delta[:, rows].T, index=shown, columns=cols)
        st.dataframe(delta.style.format("{:.2f}").background_gradient(cmap="Greens", axis=0)
                     .apply(_highlight_path, path_tags=path_tags, axis=None))
        if len(words) > 1:
            st.markdown("**Backpointers ψ**")
            psi = pd.DataFrame([[tags[trace.psi[i][r]] for i in range(1, len(words))] for r in rows],
                               index=shown, columns=cols[1:])
            st.dataframe(psi)

    with tab3:
        st.latex(r"t_n^* = \arg\max_t \delta_n(t)")
        last = pd.Series(trace.delta[-1, rows], index=shown).sort_values(ascending=False)
        ui.cards([("Best final tag", path_tags[-1]), ("Its score δₙ", f"{trace.score:.3f}"),
                  ("Runner-up", f"{last.index[1]} ({last.iloc[1]:.3f})" if len(last) > 1 else "—")])
        st.bar_chart(last.head(10), color="#2f6f5e", height=260)

    with tab4:
        st.latex(r"t_{i-1}^* = \psi_i(t_i^*)")
        lines = [f"position {len(words)}: **{path_tags[-1]}** (termination)"]
        for i in range(len(words) - 1, 0, -1):
            lines.append(f"position {i}: ψ{i + 1}({path_tags[i]}) = **{path_tags[i - 1]}**")
        st.markdown("\n".join(f"- {ln}" for ln in lines))
        ui.token_chips(words, path_tags, unknown)
        ui.note("The algorithm runs in O(n·|T|²) time and O(n·|T|) memory. Working with log probabilities "
                "avoids the underflow that a product of many small probabilities causes.")
