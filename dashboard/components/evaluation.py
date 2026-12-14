import streamlit as st

import config as C
from dashboard import ui


def render(_model=None) -> None:
    st.title("Evaluation on the WIC test set")
    summary = ui.load_csv("task5_summary.csv")
    if summary is None:
        ui.missing("evaluate")
        return
    hmm, base = summary.iloc[0], summary.iloc[1]
    ui.cards([
        ("Accuracy", ui.pct(hmm["accuracy"]), f"baseline {ui.pct(base['accuracy'])}"),
        ("Known words", ui.pct(hmm["known_accuracy"]), f"baseline {ui.pct(base['known_accuracy'])}"),
        ("Unknown words", ui.pct(hmm["unknown_accuracy"]), f"baseline {ui.pct(base['unknown_accuracy'])}"),
        ("Macro F1", f"{hmm['macro_f1']:.3f}", f"baseline {base['macro_f1']:.3f}"),
        ("Weighted F1", f"{hmm['weighted_f1']:.3f}", f"baseline {base['weighted_f1']:.3f}"),
    ])
    gain = hmm["accuracy"] - base["accuracy"]
    ui.note(f"The transition model adds <b>{100 * gain:+.2f}</b> accuracy points over the "
            "most-frequent-tag baseline, which ignores context.")

    tab_tags, tab_cm, tab_cmp = st.tabs(["Per-tag scores", "Confusion matrix", "Baseline comparison"])
    with tab_tags:
        per_tag = ui.load_csv("task5_per_tag.csv")
        if per_tag is not None:
            show = per_tag[["tag", "description", "support", "predicted", "precision_hmm", "recall_hmm",
                            "f1_hmm", "f1_baseline"]].sort_values("support", ascending=False)
            pc = {c: st.column_config.ProgressColumn(c.replace("_hmm", "").replace("_", " "), format="%.3f",
                                                     min_value=0.0, max_value=1.0)
                  for c in ["precision_hmm", "recall_hmm", "f1_hmm", "f1_baseline"]}
            st.dataframe(show, hide_index=True, column_config=pc, height=520)
        fig = C.FIGURES_DIR / "per_tag_f1.png"
        if fig.exists():
            st.image(str(fig))
    with tab_cm:
        fig = C.FIGURES_DIR / "confusion_matrix.png"
        left, right = st.columns([3, 2])
        with left:
            if fig.exists():
                st.image(str(fig))
        with right:
            st.markdown("**Five most frequent confusions**")
            top = ui.load_csv("task5_top_confusions.csv")
            if top is not None:
                st.dataframe(top, hide_index=True,
                             column_config={"share_of_gold_tag": st.column_config.NumberColumn(format="%.3f")})
            ui.note("Rows are gold tags, columns predicted tags; each row is normalised to sum to 1.")
    with tab_cmp:
        cmp_df = ui.load_csv("task5_baseline_comparison.csv")
        if cmp_df is not None:
            st.dataframe(cmp_df, hide_index=True)
        st.dataframe(summary, hide_index=True)
