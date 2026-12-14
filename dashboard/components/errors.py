from collections import Counter

import pandas as pd
import streamlit as st

from dashboard import ui


def render(_model=None) -> None:
    st.title("Error analysis")
    errs = ui.load_csv("task7_all_errors.csv")
    if errs is None:
        ui.missing("errors")
        return
    counts = Counter(c for cs in errs["causes"].fillna("") for c in str(cs).split("; ") if c)
    ui.cards([("Errors", f"{len(errs):,}")] +
             [(c, f"{n:,}", ui.pct(n / len(errs)) + " of errors") for c, n in counts.most_common(4)])

    left, right = st.columns([2, 3])
    with left:
        st.markdown("**Likely causes**")
        st.bar_chart(pd.Series(dict(counts.most_common())), color="#2f6f5e", height=320)
    with right:
        st.markdown("**Most frequent confusions**")
        pairs = (errs.groupby(["gold", "predicted"]).size().rename("count").reset_index()
                 .sort_values("count", ascending=False).head(12))
        st.dataframe(pairs, hide_index=True)

    verbs = ui.load_csv("task7_verb_metrics.csv")
    if verbs is not None:
        st.subheader("Verb classification")
        st.dataframe(verbs, hide_index=True)
        vp = errs[(errs["source"] == "GPAC") & (errs["predicted"] == "VP")]
        if not vp.empty:
            with st.expander("GPAC false positives for VP"):
                st.dataframe(vp[["sentence_id", "position", "word", "gold", "training_tags", "sentence"]],
                             hide_index=True)

    st.subheader("Browse errors")
    c1, c2, c3 = st.columns(3)
    source = c1.selectbox("Source", ["all"] + sorted(errs["source"].unique()))
    cause = c2.selectbox("Cause", ["all"] + [c for c, _ in counts.most_common()])
    gold = c3.selectbox("Gold tag", ["all"] + sorted(errs["gold"].unique()))
    view = errs
    if source != "all":
        view = view[view["source"] == source]
    if cause != "all":
        view = view[view["causes"].str.contains(cause, regex=False, na=False)]
    if gold != "all":
        view = view[view["gold"] == gold]
    st.caption(f"{len(view):,} errors match. The word in [[double brackets]] is the error.")
    st.dataframe(view[["source", "sentence_id", "word", "gold", "predicted", "unknown", "training_tags",
                       "causes", "sentence"]], hide_index=True, height=460)
