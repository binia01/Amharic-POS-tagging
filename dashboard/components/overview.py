import json

import streamlit as st

import config as C
from dashboard import ui


def render(model) -> None:
    ui.hero("Amharic POS Tagger",
            "Supervised first-order HMM trained on the WIC corpus, decoded with a from-scratch "
            "log-space Viterbi, and applied to the GPAC corpus.")

    summary = ui.load_csv("task5_summary.csv")
    corpus = ui.load_csv("task1_corpus_summary.csv")
    gpac_md = ui.read_text(C.RESULTS_DIR / "task6_gpac_application.md")

    items = []
    if summary is not None:
        hmm, base = summary.iloc[0], summary.iloc[1]
        items += [("Test accuracy", ui.pct(hmm["accuracy"]), f"baseline {ui.pct(base['accuracy'])}"),
                  ("Macro F1", f"{hmm['macro_f1']:.3f}", f"baseline {base['macro_f1']:.3f}"),
                  ("Known words", ui.pct(hmm["known_accuracy"]), "accuracy"),
                  ("Unknown words", ui.pct(hmm["unknown_accuracy"]), "accuracy")]
    if model is not None:
        items += [("Tags", len(model.tags), "original WIC tagset"),
                  ("Vocabulary", f"{len(model.vocab):,}", f"α = {model.alpha}, k = {model.unk_threshold}")]
        items += [("Unknown classes", len(model.unk_tokens), model.unk_mode)]
    if items:
        ui.cards(items)

    st.subheader("Pipeline status")
    checks = [
        ("Task 1 · Preprocessing", C.RESULTS_DIR / "task1_preprocessing.md", "preprocess"),
        ("Task 2 · HMM tuning", C.RESULTS_DIR / "task2_tuning.md", "tune"),
        ("Task 2 · Saved parameters", C.MODEL_DIR / "hmm_params.npz", "train"),
        ("Task 3 · Worked Viterbi example", C.RESULTS_DIR / "task3_worked_example.md", "viterbi"),
        ("Task 4 · Tagger demo", C.RESULTS_DIR / "task4_demo.md", "demo"),
        ("Task 5 · Test evaluation", C.RESULTS_DIR / "task5_evaluation.md", "evaluate"),
        ("Task 6 · GPAC application", C.RESULTS_DIR / "task6_gpac_application.md", "gpac"),
        ("Task 6 · GPAC manual evaluation", C.RESULTS_DIR / "task6_gpac_manual_eval.md", "gpac-eval"),
        ("Task 7 · Error analysis", C.RESULTS_DIR / "task7_error_analysis.md", "errors"),
    ]
    cols = st.columns(3)
    for i, (label, path, step) in enumerate(checks):
        with cols[i % 3]:
            if path.exists():
                st.success(label, icon="✅")
            else:
                st.warning(f"{label} — run `python main.py {step}`", icon="⏳")

    if corpus is not None:
        st.subheader("WIC corpus after preprocessing")
        st.dataframe(corpus, hide_index=True)
        split = C.PROCESSED_DIR / "split_articles.json"
        if split.exists():
            seed = json.loads(split.read_text(encoding="utf-8")).get("seed")
            ui.note(f"Split by <b>article</b> (80 / 10 / 10 of articles) with random seed <b>{seed}</b>, "
                    "so no article contributes to more than one subset.")

    inventory = ui.load_csv("task1_tag_inventory.csv")
    if inventory is not None:
        st.subheader("Tag distribution")
        chart = inventory[inventory["count"] > 0].set_index("tag")[["count"]]
        st.bar_chart(chart, color="#2f6f5e", height=320)
        with st.expander("Tag inventory table"):
            st.dataframe(inventory, hide_index=True,
                         column_config={"share": st.column_config.NumberColumn(format="%.4f")})

    log = ui.load_csv("task1_preprocessing_log.csv")
    if log is not None:
        with st.expander("Preprocessing decisions (with counts)"):
            st.dataframe(log, hide_index=True)

    if summary is None and corpus is None and gpac_md is None:
        ui.missing("all")
