import streamlit as st
import pandas as pd
import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

from core.semantic import detect_column_types, get_type_summary, get_columns_of_type
from core.questionnaire import get_questions, parse_answers, detect_domain
from core.rule_engine import recommend_analyses
from analyses.runners import ANALYSIS_RUNNERS

# ── Page config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Analysis Recommendation Engine",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
.pill-tier  { background:#eeedfe; color:#3c3489; padding:2px 8px; border-radius:10px; font-size:0.75rem; }
.pill-file  { background:#e1f5ee; color:#085041; padding:2px 8px; border-radius:10px; font-size:0.75rem; }
.card       { border:1px solid #e0dfd8; border-radius:10px; padding:14px 16px; margin-bottom:10px; background:#fff; }
.file-card  { border:1px solid #c0ddf4; border-radius:8px; padding:10px 14px; margin-bottom:8px; background:#f4f9fe; }
div[data-testid="stMetric"] { background:#f8f8f5; border-radius:8px; padding:10px; }
</style>
""", unsafe_allow_html=True)

# ── Session state ────────────────────────────────────────────────────────────
DEFAULTS = {
    "stage":             "upload",
    # multi-file state
    "files_data":        {},     # {filename: {"df": df, "detected": detected, "domain": domain}}
    "active_file":       None,   # which file is currently being analysed
    "combined_mode":     False,  # True = treating all files as one logical dataset
    "combined_files":    [],     # list of filenames included in combined view
    # pipeline state (per active dataset)
    "answers":           {},
    "recommendations":   None,
    "selected_analyses": [],
}
for k, v in DEFAULTS.items():
    if k not in st.session_state:
        st.session_state[k] = v


# ── Combined-dataset helpers ─────────────────────────────────────────────────

def _get_combined_df() -> pd.DataFrame:
    """
    Return a logical combined view of all files in combined_files.
    Each file keeps its own columns — no NaN padding, no physical concat.
    We simply concatenate the raw frames so every file's rows are present,
    each column stays populated only where the originating file had it.
    The key difference from the old approach: we do NOT register this as
    a new file entry, and we never fill / pad missing values artificially.
    """
    frames = []
    for fname in st.session_state.combined_files:
        df_i = st.session_state.files_data[fname]["df"].copy()
        df_i["_source_file"] = fname
        frames.append(df_i)
    return pd.concat(frames, ignore_index=True, sort=False)


def _get_combined_detected():
    """
    Merge detected column-type dicts from all combined files.
    A column's type is set by whichever file first defined it.
    """
    merged_detected = {}
    for fname in st.session_state.combined_files:
        for col, dtype in st.session_state.files_data[fname]["detected"].items():
            if col not in merged_detected:
                merged_detected[col] = dtype
    return merged_detected


def _set_combined_active():
    """Switch pipeline into combined-dataset mode."""
    st.session_state.combined_mode     = True
    st.session_state.active_file       = "__combined__"
    st.session_state.answers           = {}
    st.session_state.recommendations   = None
    st.session_state.selected_analyses = []
    st.session_state.stage             = "questionnaire"


def _get_active_df_and_detected():
    """
    Return (df, detected) for whatever is currently active —
    single file or the logical combined view.
    """
    if st.session_state.combined_mode and st.session_state.active_file == "__combined__":
        return _get_combined_df(), _get_combined_detected()
    active = st.session_state.active_file
    fdata  = st.session_state.files_data[active]
    return fdata["df"], fdata["detected"]

# ── Sidebar ──────────────────────────────────────────────────────────────────
STAGES = ["upload", "questionnaire", "recommendations", "analysis"]
STAGE_LABELS = {
    "upload":          "1  Upload datasets",
    "questionnaire":   "2  Answer questions",
    "recommendations": "3  View recommendations",
    "analysis":        "4  Run analysis",
}

with st.sidebar:
    st.markdown("### Pipeline progress")
    cur = STAGES.index(st.session_state.stage)
    for i, s in enumerate(STAGES):
        icon = "✅" if i < cur else ("🔵" if i == cur else "⚪")
        st.markdown(f"{icon} {STAGE_LABELS[s]}")

    if st.session_state.stage != "upload":
        st.divider()
        if st.button("🔄 Start over"):
            for k, v in DEFAULTS.items():
                st.session_state[k] = v
            st.rerun()

    # Loaded files list
    if st.session_state.files_data:
        st.divider()
        if st.session_state.combined_mode:
            st.markdown("### Loaded files *(combined mode)*")
        else:
            st.markdown("### Loaded files")
        for fname, fdata in st.session_state.files_data.items():
            shape = fdata["df"].shape
            in_combined = (st.session_state.combined_mode and
                           fname in st.session_state.combined_files)
            combined_badge = " 🔗" if in_combined else ""
            active_marker  = " 🔵" if (fname == st.session_state.active_file and
                                        not st.session_state.combined_mode) else ""
            st.markdown(
                f"**{fname}**{active_marker}{combined_badge}  \n"
                f"`{shape[0]:,} rows × {shape[1]} cols`"
            )

    # Column types for active dataset (single file or combined)
    active = st.session_state.active_file
    if active == "__combined__" and st.session_state.combined_mode:
        detected_sidebar = _get_combined_detected()
        st.divider()
        st.markdown("### Detected column types *(combined)*")
        for sem_type, cols in sorted(get_type_summary(detected_sidebar).items()):
            with st.expander(f"**{sem_type}** ({len(cols)})"):
                for c in cols:
                    st.markdown(f"- `{c}`")
    else:
        fdata = st.session_state.files_data.get(active, {})
        if fdata.get("detected"):
            st.divider()
            st.markdown("### Detected column types")
            for sem_type, cols in sorted(get_type_summary(fdata["detected"]).items()):
                with st.expander(f"**{sem_type}** ({len(cols)})"):
                    for c in cols:
                        st.markdown(f"- `{c}`")


# ── helpers ──────────────────────────────────────────────────────────────────

def _load_df(file) -> tuple:
    """Returns (df, encoding_note) where encoding_note is None or a warning string."""
    name = file.name.lower()
    if name.endswith(".csv"):
        encodings = ["utf-8", "utf-8-sig", "latin-1", "cp1252", "iso-8859-1"]
        for enc in encodings:
            try:
                file.seek(0)
                df = pd.read_csv(file, encoding=enc)
                note = None if enc in ("utf-8", "utf-8-sig") else f"Loaded with **{enc}** encoding (file is not UTF-8)"
                return df, note
            except (UnicodeDecodeError, Exception):
                continue
        raise ValueError(
            f"Could not decode {file.name} with any supported encoding "
            f"(tried: {', '.join(encodings)})"
        )
    elif name.endswith((".xlsx", ".xls")):
        return pd.read_excel(file), None
    raise ValueError(f"Unsupported file type: {file.name}")


def _make_demo(choice: str) -> pd.DataFrame:
    np.random.seed(42)
    n = 500
    if choice == "E-commerce orders":
        return pd.DataFrame({
            "order_id":       [f"ORD{i:05d}" for i in range(n)],
            "customer_id":    [f"C{np.random.randint(1,150):04d}" for _ in range(n)],
            "order_date":     pd.date_range("2023-01-01", periods=n, freq="12h"),
            "product_id":     [f"P{np.random.randint(1,50):03d}" for _ in range(n)],
            "category":       np.random.choice(["Electronics","Clothing","Books","Home","Sports"], n),
            "quantity":       np.random.randint(1, 6, n),
            "unit_price":     np.random.uniform(10, 500, n).round(2),
            "revenue":        np.random.uniform(20, 1500, n).round(2),
            "discount":       np.random.choice([0, 0, 0, 5, 10, 15, 20], n),
            "rating":         np.random.choice([1,2,3,4,5], n, p=[0.05,0.1,0.2,0.35,0.3]),
            "channel":        np.random.choice(["Online","In-store","Mobile"], n),
            "region":         np.random.choice(["North","South","East","West"], n),
            "loyalty_points": np.random.randint(0, 500, n),
        })
    elif choice == "Retail sales":
        return pd.DataFrame({
            "store_id":   np.random.randint(1, 20, n),
            "sale_date":  pd.date_range("2022-01-01", periods=n, freq="8h"),
            "product_id": [f"SKU{np.random.randint(1,200):04d}" for _ in range(n)],
            "subcategory":np.random.choice(["Audio","TV","Laptops","Phones","Accessories"], n),
            "quantity":   np.random.randint(1, 10, n),
            "unit_price": np.random.uniform(5, 2000, n).round(2),
            "revenue":    np.random.uniform(10, 5000, n).round(2),
            "discount":   np.random.choice([0, 0, 5, 10, 20], n),
            "country":    np.random.choice(["USA","Germany","France","UK","Australia"], n),
            "store_type": np.random.choice(["Flagship","Standard","Online"], n),
        })
    else:
        return pd.DataFrame({
            "date":    pd.date_range("2023-01-01", periods=n, freq="D"),
            "value_a": np.random.normal(100, 15, n),
            "value_b": np.random.normal(50, 8, n),
            "value_c": np.random.uniform(0, 200, n),
            "segment": np.random.choice(["A","B","C","D"], n),
            "region":  np.random.choice(["North","South","East","West"], n),
            "target":  np.random.uniform(0, 1000, n),
        })


def _register_file(name: str, df: pd.DataFrame):
    detected = detect_column_types(df)
    domain   = detect_domain(detected)
    st.session_state.files_data[name] = {
        "df": df, "detected": detected, "domain": domain
    }


def _set_active(name: str):
    st.session_state.active_file       = name
    st.session_state.answers           = {}
    st.session_state.recommendations   = None
    st.session_state.selected_analyses = []
    st.session_state.stage             = "questionnaire"


# ══════════════════════════════════════════════════════════════════════════════
#  STAGE 1 — UPLOAD
# ══════════════════════════════════════════════════════════════════════════════
if st.session_state.stage == "upload":
    st.title("🔍 Analysis Recommendation Engine")
    st.markdown("Upload one or more CSV files. Analyse them separately or merge compatible files into one.")
    st.divider()

    col_up, col_demo = st.columns([2, 1])

    with col_up:
        st.markdown("#### Upload datasets")
        uploaded = st.file_uploader(
            "Choose CSV files (multiple allowed)",
            type=["csv", "xlsx"],
            accept_multiple_files=True,
        )

    with col_demo:
        st.markdown("#### Or load a demo")
        demo_choice = st.selectbox("Demo dataset", [
            "None", "E-commerce orders", "Retail sales", "Generic numeric"
        ])
        if st.button("Load demo"):
            if demo_choice != "None":
                df_demo = _make_demo(demo_choice)
                _register_file(f"demo_{demo_choice.lower().replace(' ','_')}.csv", df_demo)
                st.success(f"Loaded demo: **{demo_choice}**")
                st.rerun()

    # ── Process newly uploaded files ────────────────────────────────────────
    if uploaded:
        for f in uploaded:
            if f.name not in st.session_state.files_data:
                try:
                    df, enc_note = _load_df(f)
                    _register_file(f.name, df)
                    st.success(f"✅ **{f.name}** — {df.shape[0]:,} rows × {df.shape[1]} cols")
                    if enc_note:
                        st.warning(f"⚠️ **{f.name}**: {enc_note}")
                except Exception as e:
                    st.error(f"❌ {f.name}: {e}")

    # ── Show loaded files ────────────────────────────────────────────────────
    if st.session_state.files_data:
        st.divider()
        st.markdown("### Loaded files")

        for fname, fdata in st.session_state.files_data.items():
            df = fdata["df"]
            with st.container():
                st.markdown(
                    f"<div class='file-card'>"
                    f"<b>{fname}</b> &nbsp;"
                    f"<span class='pill-file'>{df.shape[0]:,} rows · {df.shape[1]} cols</span>"
                    f"</div>",
                    unsafe_allow_html=True
                )
                c1, c2, c3, c4 = st.columns([3,1,1,1])
                c1.dataframe(df.head(3), use_container_width=True)
                c2.metric("Rows",    f"{df.shape[0]:,}")
                c3.metric("Cols",    df.shape[1])
                c4.metric("Missing", f"{df.isnull().sum().sum():,}")

                ba, bb, bc = st.columns([1,1,4])
                if ba.button("▶ Analyse", key=f"analyse_{fname}"):
                    _set_active(fname)
                    st.rerun()
                if bb.button("🗑 Remove", key=f"remove_{fname}"):
                    del st.session_state.files_data[fname]
                    st.rerun()

        # ── Analyse as combined dataset (2+ files) ──────────────────────────
        if len(st.session_state.files_data) >= 2:
            st.divider()
            st.markdown("### Analyse as combined dataset")
            st.caption(
                "Treat all loaded files as one logical dataset — each file keeps its own "
                "columns intact. Rows from every file are included together; columns unique "
                "to one file simply won't appear for rows from other files (no NaN padding, "
                "no artificial column creation)."
            )

            all_cols_list = [set(v["df"].columns) for v in st.session_state.files_data.values()]
            all_union     = set.union(*all_cols_list)
            total_rows    = sum(v["df"].shape[0] for v in st.session_state.files_data.values())

            # A column is "shared" if it appears in 2+ files (not necessarily all)
            from collections import Counter
            col_file_count = Counter(
                col
                for cols in all_cols_list
                for col in cols
            )
            shared_cols   = {col for col, cnt in col_file_count.items() if cnt >= 2}
            # Columns that appear in every single file
            common_all    = set.intersection(*all_cols_list)
            # Columns that appear in only one file
            unique_cols   = {col for col, cnt in col_file_count.items() if cnt == 1}

            c1, c2, c3 = st.columns(3)
            c1.metric("Shared columns (2+ files)", len(shared_cols))
            c2.metric("Total unique columns",       len(all_union))
            c3.metric("Total rows (combined)",      f"{total_rows:,}")

            if shared_cols:
                label = (
                    f"📋 {len(common_all)} columns shared across ALL files"
                    if common_all else
                    f"📋 {len(shared_cols)} columns shared across 2+ files (none in all)"
                )
                with st.expander(label):
                    # Group by how many files each shared col appears in
                    for col in sorted(shared_cols):
                        files_with_col = [
                            fname
                            for fname, fdata in st.session_state.files_data.items()
                            if col in fdata["df"].columns
                        ]
                        badge = "✅ all files" if len(files_with_col) == len(st.session_state.files_data) else f"{len(files_with_col)} files"
                        st.markdown(f"- `{col}` — *{badge}*: " + ", ".join(f"**{f}**" for f in files_with_col))

            if unique_cols:
                with st.expander(f"⚠️ {len(unique_cols)} columns unique to a single file"):
                    for fname, fdata in st.session_state.files_data.items():
                        only_here = sorted(set(fdata["df"].columns) & unique_cols)
                        if only_here:
                            st.markdown(f"**{fname}:** " + ", ".join(f"`{c}`" for c in only_here))

            if st.button("🔗 Analyse all files as one dataset", type="primary"):
                st.session_state.combined_files = list(st.session_state.files_data.keys())
                _set_combined_active()
                st.rerun()

    else:
        st.info("Upload at least one CSV file to get started.")


# ══════════════════════════════════════════════════════════════════════════════
#  STAGE 2 — QUESTIONNAIRE
# ══════════════════════════════════════════════════════════════════════════════
elif st.session_state.stage == "questionnaire":
    active       = st.session_state.active_file
    df, detected = _get_active_df_and_detected()

    # Determine display label and domain
    if st.session_state.combined_mode and active == "__combined__":
        active_label = f"Combined dataset ({len(st.session_state.combined_files)} files)"
        domain = detect_domain(detected)
    else:
        fdata  = st.session_state.files_data[active]
        active_label = active
        domain = fdata["domain"]

    st.title("📋 Dataset questionnaire")
    st.markdown(
        f"<span class='pill-file'>{active_label}</span> &nbsp; "
        f"<span class='pill-tier'>{domain}</span>",
        unsafe_allow_html=True
    )
    st.caption(f"{df.shape[0]:,} rows · {df.shape[1]} columns")
    st.divider()

    domain_labels = {"ecommerce": "E-commerce", "retail": "Retail", "generic": "Generic"}
    st.info(f"Detected domain: **{domain_labels.get(domain, 'Generic')}** — showing relevant questions only.")

    questions, _ = get_questions(detected)
    answers = {}

    with st.form("questionnaire_form"):
        for i, q in enumerate(questions):
            st.markdown(f"**Q{i+1}. {q['text']}**")
            if q.get("hint"):
                st.caption(q["hint"])
            answers[q["id"]] = st.radio(
                label=q["id"],
                options=q["options"],
                label_visibility="collapsed",
                key=f"q_{q['id']}",
            )
            st.markdown("---")

        submitted = st.form_submit_button("▶  Get recommendations", type="primary", use_container_width=True)

    if submitted:
        parsed = parse_answers(answers)
        parsed["min_rows"] = len(df)
        recs = recommend_analyses(detected, parsed)
        st.session_state.answers         = answers
        st.session_state.recommendations = recs
        st.session_state.stage           = "recommendations"
        st.rerun()

    st.divider()
    if st.button("← Back to upload"):
        st.session_state.stage = "upload"
        st.rerun()


# ══════════════════════════════════════════════════════════════════════════════
#  STAGE 3 — RECOMMENDATIONS
# ══════════════════════════════════════════════════════════════════════════════
elif st.session_state.stage == "recommendations":
    active = st.session_state.active_file
    if st.session_state.combined_mode and active == "__combined__":
        active_label = f"Combined dataset ({len(st.session_state.combined_files)} files)"
    else:
        active_label = active
    st.title("📊 Analysis recommendations")
    st.markdown(
        f"<span class='pill-file'>{active_label}</span>",
        unsafe_allow_html=True
    )
    st.divider()

    recs     = st.session_state.recommendations
    high     = recs["high"]
    possible = recs["possible"]
    not_app  = recs["not_applicable"]

    c1, c2, c3 = st.columns(3)
    c1.metric("Highly recommended",      len(high))
    c2.metric("Possible (limitations)",  len(possible))
    c3.metric("Not applicable",          len(not_app))
    st.divider()

    selected = []

    if high:
        st.markdown("### ✅ Highly recommended")
        for item in high:
            c1, c2 = st.columns([0.05, 0.95])
            with c1:
                chosen = st.checkbox("", key=f"sel_{item['key']}", value=True)
            with c2:
                st.markdown(
                    f"<div class='card'>"
                    f"<b>{item['label']}</b> &nbsp;"
                    f"<span class='pill-tier'>{item['tier']}</span><br>"
                    f"<small style='color:#555'>{item['why']}</small><br><br>"
                    f"<b>Methods:</b> {', '.join(item['methods'])}<br>"
                    f"<b>Questions it answers:</b> {' · '.join(item['questions'])}"
                    f"</div>",
                    unsafe_allow_html=True
                )
            if chosen:
                selected.append(item["key"])

    if possible:
        st.markdown("### ⚠️ Possible (with limitations)")
        for item in possible:
            with st.expander(f"{item['label']}"):
                st.markdown(f"**Limitations:** {' · '.join(item.get('limitations', []))}")
                st.markdown(f"**Methods:** {', '.join(item['methods'])}")
                if st.checkbox("Include anyway", key=f"add_{item['key']}"):
                    selected.append(item["key"])

    if not_app:
        with st.expander(f"❌ Not applicable ({len(not_app)})"):
            for item in not_app:
                st.markdown(f"- **{item['label']}** — {item['reason']}")

    st.divider()
    col_run, col_back = st.columns([3, 1])
    with col_run:
        if st.button("▶  Run selected analyses", type="primary", use_container_width=True):
            st.session_state.selected_analyses = selected
            st.session_state.stage = "analysis"
            st.rerun()
    with col_back:
        if st.button("← Back", use_container_width=True):
            st.session_state.stage = "questionnaire"
            st.rerun()


# ══════════════════════════════════════════════════════════════════════════════
#  STAGE 4 — ANALYSIS RESULTS
# ══════════════════════════════════════════════════════════════════════════════
elif st.session_state.stage == "analysis":
    active       = st.session_state.active_file
    df, detected = _get_active_df_and_detected()
    selected     = st.session_state.selected_analyses

    if st.session_state.combined_mode and active == "__combined__":
        active_label = f"Combined dataset ({len(st.session_state.combined_files)} files)"
    else:
        active_label = active

    st.title("📈 Analysis results")
    st.markdown(
        f"<span class='pill-file'>{active_label}</span> &nbsp; "
        f"`{df.shape[0]:,} rows · {df.shape[1]} cols`",
        unsafe_allow_html=True
    )

    # ── Switch dataset without losing results ───────────────────────────────
    # Only show switch buttons when NOT in combined mode
    if not st.session_state.combined_mode and len(st.session_state.files_data) > 1:
        other_files = [f for f in st.session_state.files_data if f != active]
        st.divider()
        st.markdown("**Switch to another loaded file:**")
        cols = st.columns(min(len(other_files), 4))
        for i, fname in enumerate(other_files):
            if cols[i % 4].button(f"▶ {fname}", key=f"switch_{fname}"):
                _set_active(fname)
                st.rerun()

    st.divider()

    if not selected:
        st.warning("No analyses selected.")
        if st.button("← Back to recommendations"):
            st.session_state.stage = "recommendations"
            st.rerun()
    else:
        all_recs  = recs = (
            st.session_state.recommendations["high"] +
            st.session_state.recommendations["possible"]
        )
        label_map = {r["key"]: r["label"] for r in all_recs}
        tabs      = st.tabs([label_map.get(k, k) for k in selected])

        for tab, key in zip(tabs, selected):
            with tab:
                runner = ANALYSIS_RUNNERS.get(key)
                if runner:
                    try:
                        runner(df, detected)
                    except Exception as e:
                        st.error(f"Error running {key}: {e}")
                        st.exception(e)
                else:
                    st.info(f"Runner for **{key}** is not yet implemented.")

        st.divider()
        col_back, col_upload = st.columns([1, 1])
        with col_back:
            if st.button("← Back to recommendations"):
                st.session_state.stage = "recommendations"
                st.rerun()
        with col_upload:
            if st.button("⬆ Upload more files"):
                st.session_state.stage = "upload"
                st.rerun()