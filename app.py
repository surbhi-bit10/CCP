"""Insight360 – Universal Customer Analytics & Retention Intelligence Platform."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from modules.churn_model import (
    plot_confusion_matrix,
    plot_feature_importance,
    plot_model_comparison,
    plot_roc_curves,
    score_customer_risk,
    serialize_best_model_bytes,
    train_and_evaluate_churn_models,
)
from modules.data_cleaning import (
    apply_column_selection_and_rename,
    apply_global_filters,
    clean_dataset,
)
from modules.data_detection import (
    detect_leakage_columns,
    profile_dataset,
    suggest_positive_class,
)
from modules.data_loader import (
    SAMPLE_DATASET_CATALOG,
    ensure_sample_datasets_exist,
    get_excel_sheet_names,
    get_max_upload_mb,
    get_sample_dataset_csv_bytes,
    load_sample_dataset,
    load_uploaded_file,
)
from modules.dashboard import (
    build_custom_chart,
    compute_dynamic_kpis,
    generate_automatic_charts,
)
from modules.eda import (
    compute_categorical_summary,
    compute_numeric_summary,
    create_seaborn_statistical_grid,
    plot_box_comparison,
    plot_categorical_bar,
    plot_correlation_heatmap,
    plot_numeric_distribution,
    plot_scatter_relationship,
)
from modules.insights import (
    answer_natural_language_question,
    generate_business_insights,
)
from modules.reporting import (
    build_excel_analysis_report,
    build_pdf_report,
    df_to_csv_bytes,
    fig_to_html_bytes,
)
from modules.retention import (
    compute_retention_metrics,
    plot_segment_distribution,
    segment_customers,
)

st.set_page_config(
    page_title="Insight360 – Universal Analytics & Retention Platform",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

ASSETS_CSS = Path(__file__).resolve().parent / "assets" / "style.css"
if ASSETS_CSS.exists():
    st.markdown(f"<style>{ASSETS_CSS.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)

ensure_sample_datasets_exist()

PAGES = [
    "Welcome & Live Demo",
    "Overview Dashboard",
    "Data Explorer",
    "Automated EDA",
    "Customer Analytics",
    "Churn Prediction",
    "Retention Strategies",
    "AI Data Assistant",
    "Reports & Downloads",
]


@st.cache_data(show_spinner=False, max_entries=16)
def _cached_profile(df: pd.DataFrame) -> dict[str, Any]:
    """Cache schema detection and quality profiling per DataFrame."""
    return profile_dataset(df)


def _init_session_state() -> None:
    auto_demo = os.getenv("INSIGHT360_AUTO_LOAD_DEMO", "false").strip().lower() == "true"
    default_sample = os.getenv("INSIGHT360_DEFAULT_SAMPLE", "customer_churn")
    if default_sample not in SAMPLE_DATASET_CATALOG:
        default_sample = "customer_churn"

    defaults: dict[str, Any] = {
        "raw_df": None,
        "working_df": None,
        "dataset_meta": {},
        "selected_columns": None,
        "rename_map": {},
        "cleaning_log": [],
        "model_bundle": None,
        "scored_df": None,
        "chat_history": [],
        "active_source_sig": None,
        "nav_page": "Overview Dashboard" if auto_demo else "Welcome & Live Demo",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

    if auto_demo and st.session_state["raw_df"] is None:
        df_s, meta_s = load_sample_dataset(default_sample)
        _set_new_dataset(df_s, meta_s, f"sample::{default_sample}")


def _set_new_dataset(df: pd.DataFrame, meta: dict[str, Any], source_sig: str) -> None:
    st.session_state["raw_df"] = df.copy()
    st.session_state["working_df"] = df.copy()
    st.session_state["dataset_meta"] = meta
    st.session_state["selected_columns"] = list(df.columns)
    st.session_state["rename_map"] = {c: c for c in df.columns}
    st.session_state["cleaning_log"] = []
    st.session_state["model_bundle"] = None
    st.session_state["scored_df"] = None
    st.session_state["chat_history"] = []
    st.session_state["active_source_sig"] = source_sig


_init_session_state()

if "_pending_nav_page" in st.session_state:
    st.session_state["nav_page"] = st.session_state.pop("_pending_nav_page")


def _render_kpi_row(kpis: list[dict[str, str]]) -> None:
    cols = st.columns(len(kpis))
    for col, kpi in zip(cols, kpis):
        tone = kpi.get("tone", "blue")
        col.markdown(
            f"""
            <div class="kpi-card {tone}">
                <div class="kpi-label">{kpi['label']}</div>
                <div class="kpi-value">{kpi['value']}</div>
                <div class="kpi-delta">{kpi.get('delta', '')}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def _render_insight_cards(items: list[dict[str, str]]) -> None:
    for item in items:
        tone = item.get("tone", "blue")
        st.markdown(
            f"""
            <div class="insight-box {tone}">
                <div class="insight-title">{item['title']}</div>
                <div class="insight-body">{item['body']}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def _render_landing_page() -> None:
    max_mb = get_max_upload_mb()
    st.markdown(
        """
        <div class="landing-hero">
            <h1>Insight360 — Universal Customer Analytics & Churn Prediction</h1>
            <p>
                An end-to-end SaaS analytics & machine learning platform that automatically understands <b>any</b> CSV or Excel dataset,
                generates domain-adaptive dashboards, runs Automated EDA, trains imbalance-aware churn prediction models,
                scores individual customer risk, and exports executive PDF & Excel reports.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="section-header">🚀 Try a Live Interactive Demo (1-Click Launch or Download Sample CSV)</div>', unsafe_allow_html=True)
    demo_cols = st.columns(4)
    for idx, (s_key, s_info) in enumerate(SAMPLE_DATASET_CATALOG.items()):
        with demo_cols[idx]:
            with st.container(border=True):
                st.markdown(f"**{s_info['label'].split('(')[0].strip()}**")
                st.caption(s_info["description"])
                if st.button("Launch Live Demo →", key=f"launch_{s_key}", type="primary", width="stretch"):
                    df_s, meta_s = load_sample_dataset(s_key)
                    _set_new_dataset(df_s, meta_s, f"sample::{s_key}")
                    st.session_state["_pending_nav_page"] = "Overview Dashboard"
                    st.rerun()
                fname, csv_bytes = get_sample_dataset_csv_bytes(s_key)
                st.download_button(
                    "Download Sample CSV",
                    data=csv_bytes,
                    file_name=fname,
                    mime="text/csv",
                    key=f"dl_sample_{s_key}",
                    width="stretch",
                )

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="section-header">✨ Platform Capabilities</div>', unsafe_allow_html=True)
    features = [
        ("📊 Universal Auto-Dashboard", "Detects whether your data is Customer Churn, Retail Sales, HR Attrition, or Marketing and adapts KPIs & Plotly charts automatically."),
        ("🩺 Automated Data Quality Audit", "Profiles column types, missingness, duplicates, IQR outliers, potential targets, and data leakage columns in seconds."),
        ("🤖 4-Model Churn ML Pipeline", "Trains Logistic Regression, Decision Tree, Random Forest & Gradient Boosting with stratified CV, imbalance handling, ROC-AUC, and risk scoring."),
        ("💎 Retention & CLV Intelligence", "Computes retention rate, conditional Customer Lifetime Value (CLV), and configurable segments (Loyal, High-Value, At-Risk, New, Lost)."),
        ("💬 Grounded AI Data Assistant", "Ask natural-language questions and receive answers backed strictly by real dataset calculations—never fabricated."),
        ("📑 One-Click Executive Reports", "Export cleaned/filtered CSVs, Customer Risk reports, multi-sheet Excel workbooks, styled PDF reports, and trained .joblib models."),
    ]
    for r in range(0, len(features), 3):
        fcols = st.columns(3)
        for c_idx, (ftitle, fdesc) in enumerate(features[r : r + 3]):
            fcols[c_idx].markdown(
                f"""
                <div class="feature-card">
                    <div class="feature-card-title">{ftitle}</div>
                    <div class="feature-card-desc">{fdesc}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        st.markdown("<br>", unsafe_allow_html=True)

    # Live Interactive Dashboard Preview using Customer Churn Demo
    st.markdown('<div class="section-header">📈 Live Interactive Dashboard Preview (Telco & SaaS Churn Sample)</div>', unsafe_allow_html=True)
    preview_df, _ = load_sample_dataset("customer_churn")
    preview_prof = _cached_profile(preview_df)
    _render_kpi_row(compute_dynamic_kpis(preview_df, preview_prof))
    st.markdown("<br>", unsafe_allow_html=True)
    preview_charts = generate_automatic_charts(preview_df, preview_prof)
    if len(preview_charts) >= 2:
        p1, p2 = st.columns(2)
        with p1:
            with st.container(border=True):
                st.plotly_chart(preview_charts[1]["fig"], width="stretch")
        with p2:
            with st.container(border=True):
                st.plotly_chart(preview_charts[3]["fig"] if len(preview_charts) > 3 else preview_charts[0]["fig"], width="stretch")

    c_up, c_priv = st.columns(2)
    with c_up:
        st.markdown(
            f"""
            <div class="saas-card">
                <div class="section-header">📤 Upload Instructions</div>
                <ol style="margin:0; padding-left:1.2rem; color:#334155; font-size:0.9rem; line-height:1.6;">
                    <li>Open the <b>Data Source</b> panel in the left sidebar.</li>
                    <li>Drag and drop any structured <b>.csv</b>, <b>.xls</b>, or <b>.xlsx</b> file (up to <b>{max_mb} MB</b>).</li>
                    <li>For multi-sheet Excel workbooks, pick your target sheet from the dropdown.</li>
                    <li>Explore the auto-generated dashboard, EDA, ML predictions, and downloadable reports.</li>
                </ol>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c_priv:
        st.markdown(
            """
            <div class="privacy-banner">
                <b>🔒 Data Privacy & Session Isolation</b><br><br>
                Uploaded datasets are processed <b>strictly in-memory within your isolated browser session</b>.
                Files, customer records, and trained models are never shared across users, never committed to GitHub,
                and never transmitted to third-party AI APIs.
            </div>
            """,
            unsafe_allow_html=True,
        )


def _render_sidebar() -> tuple[dict[str, Any], str]:
    max_mb = get_max_upload_mb()
    with st.sidebar:
        st.markdown("## 📊 Insight360")
        st.caption("Universal Analytics & Retention Intelligence")
        st.markdown("---")

        page = st.radio("Navigation", PAGES, key="nav_page")
        st.markdown("---")

        st.markdown("### 📁 Data Source")
        source_mode = st.radio(
            "Choose input mode",
            ["Upload File (CSV / Excel)", "Explore Sample Dataset"],
            label_visibility="collapsed",
        )

        if source_mode == "Upload File (CSV / Excel)":
            uploaded = st.file_uploader(
                f"Drag & drop CSV, XLS, or XLSX (max {max_mb} MB)",
                type=["csv", "xls", "xlsx"],
                help="Processed strictly in-memory inside your session. Never stored publicly.",
            )
            if uploaded is not None:
                raw_bytes = uploaded.getvalue()
                sheet_name: str | int = 0
                if uploaded.name.lower().endswith((".xls", ".xlsx")):
                    try:
                        sheets = get_excel_sheet_names(raw_bytes, uploaded.name)
                        if len(sheets) > 1:
                            sheet_name = st.selectbox("Excel Sheet", sheets)
                        elif sheets:
                            sheet_name = sheets[0]
                    except Exception as exc:
                        st.error(str(exc))

                sig = f"upload::{uploaded.name}::{len(raw_bytes)}::{sheet_name}"
                if st.session_state["active_source_sig"] != sig:
                    try:
                        df_loaded, meta = load_uploaded_file(raw_bytes, uploaded.name, sheet_name=sheet_name)
                        _set_new_dataset(df_loaded, meta, sig)
                        st.success(f"Loaded {uploaded.name} ({len(df_loaded):,} rows)")
                    except Exception as exc:
                        st.error(f"Upload Error: {exc}")
        else:
            sample_keys = list(SAMPLE_DATASET_CATALOG.keys())
            selected_sample = st.selectbox(
                "Sample Dataset",
                sample_keys,
                format_func=lambda k: SAMPLE_DATASET_CATALOG[k]["label"],
            )
            st.caption(SAMPLE_DATASET_CATALOG[selected_sample]["description"])
            sig = f"sample::{selected_sample}"
            if st.button("Load Sample Dataset", width="stretch", type="primary") or st.session_state["raw_df"] is None:
                if st.session_state["active_source_sig"] != sig or st.session_state["raw_df"] is None:
                    df_sample, meta = load_sample_dataset(selected_sample)
                    _set_new_dataset(df_sample, meta, sig)

        filter_spec: dict[str, Any] = {"date_filter": None, "categorical_filters": {}, "all_options": {}}

        if st.session_state["working_df"] is not None:
            st.markdown("---")
            st.markdown("### 🎛️ Global Filters")
            df_cur: pd.DataFrame = st.session_state["working_df"]
            profile = _cached_profile(df_cur)
            sem = profile["semantic_map"]

            # Date range filter if date column exists
            date_col = sem.get("date_col")
            if date_col and date_col in df_cur.columns and date_col in profile["parsed_dates"]:
                dt_s = profile["parsed_dates"][date_col].dropna()
                if not dt_s.empty:
                    min_d = dt_s.min().date()
                    max_d = dt_s.max().date()
                    if min_d < max_d:
                        picked_range = st.date_input(
                            f"Date Range ({date_col})",
                            value=(min_d, max_d),
                            min_value=min_d,
                            max_value=max_d,
                        )
                        if isinstance(picked_range, tuple) and len(picked_range) == 2:
                            is_narrowed = picked_range[0] > min_d or picked_range[1] < max_d
                            filter_spec["date_filter"] = {
                                "col": date_col,
                                "start": picked_range[0],
                                "end": picked_range[1],
                                "is_narrowed": is_narrowed,
                            }

            # Relevant categorical global filters based on detected semantic roles
            candidate_filter_cols = []
            for key_label, sem_key in [
                ("Segment", "segment_col"),
                ("Region", "region_col"),
                ("Gender", "gender_col"),
                ("Category", "category_col"),
                ("Subscription", "subscription_col"),
                ("Churn Status", "churn_col"),
            ]:
                cname = sem.get(sem_key)
                if cname and cname in df_cur.columns and cname not in [c for _, c in candidate_filter_cols]:
                    if 2 <= df_cur[cname].dropna().nunique() <= 20:
                        candidate_filter_cols.append((key_label, cname))

            if not candidate_filter_cols:
                for c in profile["type_groups"]["categorical"][:2]:
                    if 2 <= df_cur[c].dropna().nunique() <= 20:
                        candidate_filter_cols.append((c, c))

            for label, cname in candidate_filter_cols:
                opts = sorted(df_cur[cname].dropna().astype(str).unique().tolist())
                filter_spec["all_options"][cname] = opts
                sel = st.multiselect(f"{label} ({cname})", opts, default=opts, key=f"gf_{cname}")
                filter_spec["categorical_filters"][cname] = sel

        st.markdown("---")
        st.caption("🔒 Session-isolated in-memory processing. Zero data retained.")
        return filter_spec, page


filter_spec, active_page = _render_sidebar()

if active_page == "Welcome & Live Demo":
    _render_landing_page()
    st.stop()

# Ensure analytics pages always have an active dataset (auto-load default demo if none uploaded yet)
if st.session_state["working_df"] is None:
    default_sample = os.getenv("INSIGHT360_DEFAULT_SAMPLE", "customer_churn")
    if default_sample not in SAMPLE_DATASET_CATALOG:
        default_sample = "customer_churn"
    df_s, meta_s = load_sample_dataset(default_sample)
    _set_new_dataset(df_s, meta_s, f"sample::{default_sample}")
    st.info(f"Loaded demo dataset **{meta_s['filename']}** automatically. Upload your own CSV or Excel anytime from the sidebar.")

working_df: pd.DataFrame = st.session_state["working_df"]
profile = _cached_profile(working_df)
filtered_df = apply_global_filters(working_df, filter_spec, parsed_dates=profile["parsed_dates"])
filtered_profile = _cached_profile(filtered_df) if not filtered_df.empty else profile
dataset_name = st.session_state["dataset_meta"].get("filename", "Uploaded Dataset")

# Hero Banner
st.markdown(
    f"""
    <div class="hero-header">
        <div>
            <div class="hero-title">Insight360 — {active_page}</div>
            <div class="hero-subtitle">Dataset: <b>{dataset_name}</b> &nbsp;|&nbsp; Showing <b>{len(filtered_df):,}</b> of {len(working_df):,} rows &nbsp;|&nbsp; {working_df.shape[1]} columns</div>
        </div>
        <div class="hero-badge">Detected Domain: {profile['domain_info']['domain_label']}</div>
    </div>
    """,
    unsafe_allow_html=True,
)

if filtered_df.empty:
    st.warning("Your active global filters match 0 rows. Please widen your filter selections in the sidebar.")
    st.stop()


# ==============================================================================
# PAGE 1: OVERVIEW DASHBOARD
# ==============================================================================
if active_page == "Overview Dashboard":
    kpis = compute_dynamic_kpis(filtered_df, filtered_profile)
    _render_kpi_row(kpis)
    st.markdown("<br>", unsafe_allow_html=True)

    charts = generate_automatic_charts(filtered_df, filtered_profile)
    if charts:
        st.markdown('<div class="section-header">Automatically Generated Analytics Dashboard</div>', unsafe_allow_html=True)
        for i in range(0, len(charts), 2):
            cols = st.columns(2)
            for col_idx, chart_item in enumerate(charts[i : i + 2]):
                with cols[col_idx]:
                    with st.container(border=True):
                        st.plotly_chart(chart_item["fig"], width="stretch")
                        st.caption(chart_item["caption"])

    # Custom Chart Builder
    with st.expander("🛠️ Custom Chart Builder (Choose Chart Type, Axes & Aggregation)", expanded=False):
        c1, c2, c3, c4, c5 = st.columns(5)
        all_cols = list(filtered_df.columns)
        num_cols = filtered_profile["type_groups"]["numerical"]
        chart_type = c1.selectbox("Chart Type", ["Bar", "Line", "Area", "Scatter", "Histogram", "Box", "Pie / Donut"])
        x_col = c2.selectbox("X-Axis", all_cols, index=0)
        y_options = ["None"] + (num_cols if num_cols else all_cols)
        y_col = c3.selectbox("Y-Axis", y_options, index=1 if len(y_options) > 1 else 0)
        color_options = ["None"] + filtered_profile["type_groups"]["categorical"] + filtered_profile["type_groups"]["boolean"]
        color_col = c4.selectbox("Group / Color", color_options)
        agg_fn = c5.selectbox("Aggregation", ["sum", "mean", "median", "count", "min", "max"], index=1)

        custom_fig = build_custom_chart(
            filtered_df,
            chart_type=chart_type,
            x_col=x_col,
            y_col=None if y_col == "None" else y_col,
            color_col=None if color_col == "None" else color_col,
            aggregation=agg_fn,
        )
        st.plotly_chart(custom_fig, width="stretch")

    # Quick Executive Insights Preview
    insights_bundle = generate_business_insights(
        filtered_df, filtered_profile, scored_df=st.session_state["scored_df"]
    )
    st.markdown('<div class="section-header">Key Calculated Highlights</div>', unsafe_allow_html=True)
    _render_insight_cards(insights_bundle["insights"][:4])


# ==============================================================================
# PAGE 2: DATA EXPLORER
# ==============================================================================
elif active_page == "Data Explorer":
    col_a, col_b, col_c, col_d = st.columns(4)
    col_a.metric("Rows", f"{profile['n_rows']:,}")
    col_b.metric("Columns", f"{profile['n_cols']}")
    col_c.metric("Data Quality Score", f"{profile['quality_score']}/100")
    col_d.metric("Missing / Duplicates", f"{profile['total_missing']:,} / {profile['duplicate_rows']:,}")

    tab_preview, tab_quality, tab_prep = st.tabs(
        ["🔍 Data Preview & Filtering", "🩺 Data Quality Report", "🧹 Column Manager & Cleaning"]
    )

    with tab_preview:
        search_txt = st.text_input("Quick row search across all columns", placeholder="Type keyword or ID...")
        view_df = filtered_df
        if search_txt.strip():
            mask = view_df.astype(str).apply(lambda col: col.str.contains(search_txt.strip(), case=False, na=False)).any(axis=1)
            view_df = view_df[mask]
        st.caption(f"Displaying {min(len(view_df), 500):,} of {len(view_df):,} rows.")
        st.dataframe(view_df.head(500), width="stretch")

    with tab_quality:
        st.markdown('<div class="section-header">Automated Schema & Quality Audit</div>', unsafe_allow_html=True)
        if profile["issues"]:
            for iss in profile["issues"]:
                st.warning(iss)
        else:
            st.success("No major data hygiene issues detected (0 missing values, 0 duplicates).")

        st.dataframe(profile["quality_df"], width="stretch")

        t1, t2 = st.columns(2)
        with t1:
            st.markdown("**Detected Column Groups**")
            for gname, gcols in profile["type_groups"].items():
                st.write(f"- **{gname.title()}** ({len(gcols)}): {', '.join(gcols) if gcols else 'None'}")
        with t2:
            st.markdown("**Potential Target Variables & Leakage Flags**")
            if profile["churn_candidates"]:
                st.write("**Churn / Attrition Candidates:**")
                for cand in profile["churn_candidates"]:
                    st.write(f"- `{cand['column']}` (Confidence: {cand['confidence_score']}%, Positive: `{cand['suggested_positive_class']}`)")
            else:
                st.info("No churn-like target column detected in this dataset.")
            st.write(f"**Classification Targets:** {', '.join(profile['classification_targets']) or 'None'}")
            st.write(f"**Regression Targets:** {', '.join(profile['regression_targets']) or 'None'}")
            if profile["leakage_cols"]:
                st.write(f"**Excluded Leakage / ID Columns:** {', '.join(profile['leakage_cols'])}")

    with tab_prep:
        raw_df: pd.DataFrame = st.session_state["raw_df"]
        st.markdown("#### 1. Select / Exclude & Rename Columns")
        selected_cols = st.multiselect(
            "Active Columns to Include",
            options=list(raw_df.columns),
            default=[c for c in st.session_state["selected_columns"] if c in raw_df.columns] or list(raw_df.columns),
        )

        with st.expander("Rename Columns", expanded=False):
            rename_inputs: dict[str, str] = {}
            rcols = st.columns(3)
            for idx, cname in enumerate(selected_cols):
                rename_inputs[cname] = rcols[idx % 3].text_input(
                    f"Rename `{cname}`",
                    value=st.session_state["rename_map"].get(cname, cname),
                    key=f"ren_{cname}",
                )

        st.markdown("#### 2. Data Cleaning Options")
        c1, c2, c3 = st.columns(3)
        drop_dups = c1.checkbox("Remove duplicate rows", value=False)
        miss_strat = c2.selectbox(
            "Missing Value Handling",
            ["none", "impute_median_mode", "impute_mean_mode", "drop_rows"],
            format_func=lambda x: {
                "none": "Keep missing values as-is",
                "impute_median_mode": "Impute (Median / Mode)",
                "impute_mean_mode": "Impute (Mean / Mode)",
                "drop_rows": "Drop rows with missing values",
            }[x],
        )
        cap_out = c3.checkbox("Cap statistical outliers (IQR bounds)", value=False)

        b1, b2 = st.columns([1, 1])
        if b1.button("Apply Schema & Cleaning Changes", type="primary"):
            if not selected_cols:
                st.error("Please select at least one column.")
            else:
                prepped = apply_column_selection_and_rename(
                    raw_df, selected_columns=selected_cols, rename_map=rename_inputs
                )
                cleaned, log = clean_dataset(
                    prepped,
                    drop_duplicates=drop_dups,
                    missing_strategy=miss_strat,
                    cap_outliers=cap_out,
                )
                st.session_state["working_df"] = cleaned
                st.session_state["selected_columns"] = selected_cols
                st.session_state["rename_map"] = rename_inputs
                st.session_state["cleaning_log"] = log
                st.session_state["model_bundle"] = None
                st.session_state["scored_df"] = None
                st.success("Dataset updated! Refreshing workspace...")
                st.rerun()

        if b2.button("Reset to Original Uploaded Dataset"):
            _set_new_dataset(raw_df, st.session_state["dataset_meta"], st.session_state["active_source_sig"])
            st.rerun()

        if st.session_state["cleaning_log"]:
            st.info("Applied Cleaning Log: " + " | ".join(st.session_state["cleaning_log"]))


# ==============================================================================
# PAGE 3: AUTOMATED EDA
# ==============================================================================
elif active_page == "Automated EDA":
    num_cols = filtered_profile["type_groups"]["numerical"]
    cat_cols = filtered_profile["type_groups"]["categorical"] + filtered_profile["type_groups"]["boolean"]

    tab_stats, tab_uni, tab_bi, tab_corr = st.tabs(
        ["📋 Summary Statistics", "📊 Univariate Analysis", "🔀 Bivariate Relationships", "🔥 Correlation & Statistical Plots"]
    )

    with tab_stats:
        if num_cols:
            st.markdown("**Numerical Feature Summary**")
            st.dataframe(compute_numeric_summary(filtered_df, num_cols), width="stretch")
        if cat_cols:
            st.markdown("**Categorical & Boolean Feature Summary**")
            st.dataframe(compute_categorical_summary(filtered_df, cat_cols), width="stretch")

    with tab_uni:
        u1, u2 = st.columns(2)
        with u1:
            if num_cols:
                sel_num = st.selectbox("Select Numerical Feature", num_cols, key="eda_num")
                hue_opt = st.selectbox("Color / Split By", ["None"] + cat_cols, key="eda_num_hue")
                st.plotly_chart(
                    plot_numeric_distribution(filtered_df, sel_num, None if hue_opt == "None" else hue_opt),
                    width="stretch",
                )
            else:
                st.info("No numerical columns available.")
        with u2:
            if cat_cols:
                sel_cat = st.selectbox("Select Categorical Feature", cat_cols, key="eda_cat")
                split_opt = st.selectbox("Group By", ["None"] + cat_cols, key="eda_cat_hue")
                st.plotly_chart(
                    plot_categorical_bar(filtered_df, sel_cat, color_col=None if split_opt == "None" else split_opt),
                    width="stretch",
                )
            else:
                st.info("No categorical columns available.")

    with tab_bi:
        b1, b2 = st.columns(2)
        with b1:
            if len(num_cols) >= 2:
                x_sc = st.selectbox("Scatter X-Axis", num_cols, index=0)
                y_sc = st.selectbox("Scatter Y-Axis", num_cols, index=min(1, len(num_cols) - 1))
                c_sc = st.selectbox("Color Grouping", ["None"] + cat_cols, key="eda_sc_col")
                st.plotly_chart(
                    plot_scatter_relationship(filtered_df, x_sc, y_sc, None if c_sc == "None" else c_sc),
                    width="stretch",
                )
            else:
                st.info("Need at least 2 numerical columns for scatter analysis.")
        with b2:
            if num_cols and cat_cols:
                box_num = st.selectbox("Numeric Metric (Box Plot)", num_cols, key="eda_box_n")
                box_cat = st.selectbox("Category (Box Plot)", cat_cols, key="eda_box_c")
                st.plotly_chart(plot_box_comparison(filtered_df, box_num, box_cat), width="stretch")
            else:
                st.info("Need both numerical and categorical columns for box plot comparison.")

    with tab_corr:
        if len(num_cols) >= 2:
            method = st.radio("Correlation Method", ["pearson", "spearman"], horizontal=True)
            hm = plot_correlation_heatmap(filtered_df, num_cols, method=method)
            if hm is not None:
                st.plotly_chart(hm, width="stretch")

            st.markdown("**Seaborn / Matplotlib Density & Distribution Grid**")
            hue_sb = filtered_profile["semantic_map"].get("churn_col")
            sb_fig = create_seaborn_statistical_grid(filtered_df, num_cols, hue_col=hue_sb)
            if sb_fig is not None:
                st.pyplot(sb_fig)
        else:
            st.info("At least 2 numerical columns are required for correlation analysis.")


# ==============================================================================
# PAGE 4: CUSTOMER ANALYTICS
# ==============================================================================
elif active_page == "Customer Analytics":
    sem = filtered_profile["semantic_map"]
    has_customer_signals = bool(sem.get("churn_col") or sem.get("tenure_col") or sem.get("subscription_col") or sem.get("segment_col"))

    if not has_customer_signals:
        st.info(
            f"This dataset was identified as **{filtered_profile['domain_info']['domain_label']}**. "
            "Some retention metrics (like churn rate or tenure) are omitted because no churn or tenure columns were detected. "
            "Segmentation below adapts to the available revenue/entity columns."
        )

    ret_metrics = compute_retention_metrics(
        filtered_df,
        filtered_profile,
        scored_df=st.session_state["scored_df"],
    )

    kpis_ret = [{"label": "Total Entities / Customers", "value": f"{ret_metrics['total_customers']:,}", "delta": f"{len(filtered_df):,} records", "tone": "navy"}]
    if ret_metrics["active_customers"] is not None:
        kpis_ret.append({"label": "Active Customers", "value": f"{ret_metrics['active_customers']:,}", "delta": f"Retention {ret_metrics['retention_rate']}%", "tone": "green"})
        kpis_ret.append({"label": "Churned / Lost", "value": f"{ret_metrics['churned_customers']:,}", "delta": f"Churn Rate {ret_metrics['churn_rate']}%", "tone": "red"})
    if ret_metrics["avg_tenure"] is not None:
        kpis_ret.append({"label": f"Avg {ret_metrics['tenure_col']}", "value": f"{ret_metrics['avg_tenure']:.1f}", "delta": "Customer lifespan metric", "tone": "teal"})
    if ret_metrics["avg_revenue"] is not None:
        kpis_ret.append({"label": f"Avg {ret_metrics['revenue_col']}", "value": f"${ret_metrics['avg_revenue']:,.2f}", "delta": "Per record / customer", "tone": "blue"})
    _render_kpi_row(kpis_ret[:5])

    st.markdown("<br>", unsafe_allow_html=True)
    c_clv, c_hr = st.columns(2)
    with c_clv:
        if ret_metrics["clv_value"] is not None:
            st.metric("Estimated Customer Lifetime Value (CLV)", f"${ret_metrics['clv_value']:,.2f}")
            st.caption(f"Assumption: {ret_metrics['clv_method']}")
        else:
            st.info("CLV is not displayed because insufficient revenue + tenure/churn information was detected.")
    with c_hr:
        if ret_metrics["high_risk_count"] is not None:
            st.metric("High-Risk Customers (ML Model)", f"{ret_metrics['high_risk_count']:,}")
            st.caption("Based on trained Churn Prediction model estimates.")
        else:
            st.info("Run **Churn Prediction** to populate ML-based High-Risk customer counts.")

    st.markdown('<div class="section-header">Configurable Customer Segmentation</div>', unsafe_allow_html=True)
    with st.expander("⚙️ Configure Segmentation Thresholds", expanded=False):
        s1, s2, s3, s4 = st.columns(4)
        hv_pct = s1.slider("High-Value Top Percentile", 0.50, 0.95, 0.75, 0.05)
        new_max = s2.number_input("New Customer Max Tenure", min_value=1.0, max_value=36.0, value=6.0, step=1.0)
        loyal_min = s3.number_input("Loyal Customer Min Tenure", min_value=3.0, max_value=60.0, value=12.0, step=1.0)
        tick_min = s4.number_input("At-Risk Support Tickets >=", min_value=1.0, max_value=20.0, value=3.0, step=1.0)

    seg_df, seg_summary, assumptions = segment_customers(
        filtered_df,
        filtered_profile,
        high_value_percentile=hv_pct,
        new_tenure_max=new_max,
        loyal_tenure_min=loyal_min,
        ticket_risk_min=tick_min,
        scored_df=st.session_state["scored_df"],
    )

    col_chart, col_tbl = st.columns([1.1, 1])
    with col_chart:
        st.plotly_chart(plot_segment_distribution(seg_summary), width="stretch")
    with col_tbl:
        st.markdown("**Segment Breakdown**")
        st.dataframe(seg_summary, width="stretch")
        with st.expander("Segmentation Logic & Assumptions", expanded=True):
            for a in assumptions:
                st.markdown(f"- {a}")


# ==============================================================================
# PAGE 5: CHURN PREDICTION & RISK SCORING
# ==============================================================================
elif active_page == "Churn Prediction":
    churn_candidates = filtered_profile["churn_candidates"]
    binary_targets = filtered_profile["classification_targets"]

    if not churn_candidates:
        st.warning(
            "**Automatic Churn Target Detection:** No churn, attrition, or retention target column was automatically identified in this dataset "
            f"(detected domain: **{filtered_profile['domain_info']['domain_label']}**). "
            "Insight360 never forces churn predictions onto unrelated datasets like pure sales or marketing logs."
        )
        allow_manual = st.checkbox("Manually select a binary/categorical target column anyway (Advanced)", value=False)
        if not allow_manual:
            st.stop()

    target_options = [c["column"] for c in churn_candidates] + [c for c in binary_targets if c not in [x["column"] for x in churn_candidates]]
    if not target_options:
        st.error("No binary or low-cardinality target columns (2–10 classes) exist in this dataset for classification modeling.")
        st.stop()

    st.markdown('<div class="section-header">1. Model Configuration & Leakage Prevention</div>', unsafe_allow_html=True)
    cfg1, cfg2, cfg3 = st.columns(3)
    target_col = cfg1.selectbox("Churn / Target Column", target_options, index=0)

    unique_classes = sorted(filtered_df[target_col].dropna().unique().tolist(), key=lambda x: str(x))
    default_pos = suggest_positive_class(filtered_df[target_col])
    pos_idx = unique_classes.index(default_pos) if default_pos in unique_classes else 0
    positive_class = cfg2.selectbox("Positive Churn Class", unique_classes, index=pos_idx)

    id_options = ["Auto-Generate ID"] + list(filtered_df.columns)
    detected_id = filtered_profile["semantic_map"].get("id_col")
    id_default_idx = id_options.index(detected_id) if detected_id in id_options else 0
    selected_id_opt = cfg3.selectbox("Customer / Entity ID Column", id_options, index=id_default_idx)
    id_col = None if selected_id_opt == "Auto-Generate ID" else selected_id_opt

    # Leakage detection
    leakage_cols = detect_leakage_columns(filtered_df, filtered_profile["col_types"], target_col=target_col)
    if id_col and id_col not in leakage_cols:
        leakage_cols.append(id_col)

    date_cols = filtered_profile["type_groups"]["date"]
    text_cols = filtered_profile["type_groups"]["text"]
    excluded_defaults = set(leakage_cols + date_cols + text_cols + [target_col])

    available_predictors = [c for c in filtered_df.columns if c != target_col]
    default_predictors = [c for c in available_predictors if c not in excluded_defaults]

    if leakage_cols:
        st.info(f"🛡️ **Data Leakage Protection:** Automatically excluded identifier & post-churn columns from predictors: `{', '.join(leakage_cols)}`")

    selected_predictors = st.multiselect(
        "Predictor Features",
        options=available_predictors,
        default=default_predictors,
        help="IDs, raw dates, and post-churn columns are excluded by default to prevent data leakage.",
    )

    c_split, c_cv, c_btn = st.columns([1, 1, 1.2])
    test_pct = c_split.slider("Test Split Size (%)", 15, 40, 25, 5) / 100.0
    use_cv = c_cv.checkbox("Run Stratified Cross-Validation", value=True)
    if c_btn.button("🚀 Train & Compare 4 ML Models", type="primary", width="stretch"):
        with st.spinner("Training Logistic Regression, Decision Tree, Random Forest & Gradient Boosting..."):
            try:
                bundle = train_and_evaluate_churn_models(
                    filtered_df,
                    target_col=target_col,
                    positive_class=positive_class,
                    feature_cols=selected_predictors,
                    test_size=test_pct,
                    use_cv=use_cv,
                )
                st.session_state["model_bundle"] = bundle
                st.session_state["scored_df"] = score_customer_risk(
                    filtered_df, bundle, id_col=id_col
                )
                st.success(f"Training complete! Top model by F1 / ROC-AUC: **{bundle['best_model_name']}**")
            except Exception as exc:
                st.error(f"Model Training Error: {exc}")

    bundle = st.session_state["model_bundle"]
    if bundle is not None:
        st.markdown('<div class="section-header">2. Model Evaluation & Imbalance-Aware Comparison</div>', unsafe_allow_html=True)
        if bundle["is_imbalanced"]:
            st.warning(
                f"⚖️ **Class Imbalance Detected ({bundle['positive_rate']}% positive class):** "
                "Applied `class_weight='balanced'` / balanced sample weighting. Do not evaluate imbalanced churn models using Accuracy alone—focus on **F1-Score, Recall, Precision, and ROC-AUC**."
            )

        st.dataframe(bundle["comparison_df"], width="stretch")

        m1, m2 = st.columns(2)
        with m1:
            st.plotly_chart(plot_model_comparison(bundle["comparison_df"]), width="stretch")
        with m2:
            st.plotly_chart(plot_roc_curves(bundle["roc_data"]), width="stretch")

        insp_model = st.selectbox(
            "Inspect Confusion Matrix & Feature Importance for Model:",
            list(bundle["trained_pipelines"].keys()),
            index=list(bundle["trained_pipelines"].keys()).index(bundle["best_model_name"]),
        )
        d1, d2 = st.columns(2)
        with d1:
            cm = bundle["confusion_matrices"][insp_model]
            st.plotly_chart(plot_confusion_matrix(cm, insp_model, str(bundle["positive_class"])), width="stretch")
        with d2:
            imp_df = bundle["feature_importances"][insp_model]
            st.plotly_chart(plot_feature_importance(imp_df, insp_model), width="stretch")

        # Section 6: Individual Customer Churn Risk Prediction
        st.markdown('<div class="section-header">3. Individual Customer Churn Risk Scoring</div>', unsafe_allow_html=True)
        st.caption(
            "⚠️ **Disclaimer:** Predicted churn probabilities are statistical model estimates based on historical patterns—not guarantees of future customer behavior."
        )

        r1, r2, r3, r4 = st.columns(4)
        scoring_model = r1.selectbox("Scoring Model", list(bundle["trained_pipelines"].keys()), index=list(bundle["trained_pipelines"].keys()).index(bundle["best_model_name"]), key="risk_model_pick")
        low_t = r2.slider("Low / Medium Threshold", 0.10, 0.50, 0.35, 0.05)
        high_t = r3.slider("Medium / High Threshold", 0.45, 0.90, 0.65, 0.05)
        risk_filter = r4.multiselect("Filter Risk Tier", ["High Risk", "Medium Risk", "Low Risk"], default=["High Risk", "Medium Risk", "Low Risk"])

        scored_df = score_customer_risk(
            filtered_df,
            bundle,
            selected_model_name=scoring_model,
            id_col=id_col,
            low_thresh=low_t,
            high_thresh=high_t,
        )
        st.session_state["scored_df"] = scored_df

        k1, k2, k3 = st.columns(3)
        k1.metric("High Risk Customers", f"{(scored_df['Risk Category'] == 'High Risk').sum():,}")
        k2.metric("Medium Risk Customers", f"{(scored_df['Risk Category'] == 'Medium Risk').sum():,}")
        k3.metric("Low Risk Customers", f"{(scored_df['Risk Category'] == 'Low Risk').sum():,}")

        risk_search = st.text_input("Search Customer ID or Risk Factor", placeholder="e.g., CUST-100 or Ticket...")
        disp_risk = scored_df[scored_df["Risk Category"].isin(risk_filter)]
        if risk_search.strip():
            mask = disp_risk.astype(str).apply(lambda col: col.str.contains(risk_search.strip(), case=False, na=False)).any(axis=1)
            disp_risk = disp_risk[mask]

        st.dataframe(disp_risk.head(500), width="stretch")


# ==============================================================================
# PAGE 6: RETENTION STRATEGIES
# ==============================================================================
elif active_page == "Retention Strategies":
    bundle_ins = generate_business_insights(
        filtered_df,
        filtered_profile,
        scored_df=st.session_state["scored_df"],
    )

    col_i, col_r = st.columns(2)
    with col_i:
        st.markdown('<div class="section-header">🔍 Calculated Business Insights</div>', unsafe_allow_html=True)
        _render_insight_cards(bundle_ins["insights"])
    with col_r:
        st.markdown('<div class="section-header">🎯 Actionable Strategic Recommendations</div>', unsafe_allow_html=True)
        _render_insight_cards(bundle_ins["recommendations"])

    if st.session_state["scored_df"] is not None:
        st.markdown('<div class="section-header">🚨 Priority High-Risk Customer Action Queue</div>', unsafe_allow_html=True)
        hr_queue = st.session_state["scored_df"][st.session_state["scored_df"]["Risk Category"] == "High Risk"].head(25)
        if not hr_queue.empty:
            st.dataframe(hr_queue, width="stretch")
        else:
            st.success("No customers currently fall into the High Risk tier.")


# ==============================================================================
# PAGE 7: AI DATA ASSISTANT
# ==============================================================================
elif active_page == "AI Data Assistant":
    st.info(
        "🔒 **Local Analytical Assistant:** Answers are computed directly from your active filtered dataset using deterministic statistical calculations. "
        "Calculated findings and analytical interpretations are presented separately so nothing is fabricated."
    )

    suggested_qs = [
        "What is the most important insight in this dataset?",
        "Which customers are at high risk of churn?",
        "What is the average revenue?",
        "Which category performs best?",
        "Explain the churn trend.",
        "Give me five actionable business recommendations.",
    ]

    st.markdown("**Quick Questions:**")
    q_cols = st.columns(3)
    picked_q = None
    for idx, sq in enumerate(suggested_qs):
        if q_cols[idx % 3].button(sq, key=f"sq_{idx}", width="stretch"):
            picked_q = sq

    user_q = st.chat_input("Ask any question about your dataset...")
    active_q = picked_q or user_q

    if active_q:
        ans = answer_natural_language_question(
            active_q,
            filtered_df,
            filtered_profile,
            scored_df=st.session_state["scored_df"],
        )
        st.session_state["chat_history"].append({"question": active_q, **ans})

    for msg in reversed(st.session_state["chat_history"]):
        with st.container(border=True):
            st.markdown(f"**🧑 You:** {msg['question']}")
            st.markdown("**📊 Calculated Dataset Findings:**")
            st.markdown(msg["facts"])
            st.caption(f"💡 **Analytical Interpretation:** {msg['interpretation']}")


# ==============================================================================
# PAGE 8: REPORTS & DOWNLOADS
# ==============================================================================
elif active_page == "Reports & Downloads":
    st.markdown('<div class="section-header">Export Datasets, Predictions & Executive Reports</div>', unsafe_allow_html=True)

    kpis = compute_dynamic_kpis(filtered_df, filtered_profile)
    insights_bundle = generate_business_insights(
        filtered_df, filtered_profile, scored_df=st.session_state["scored_df"]
    )
    num_summary = compute_numeric_summary(filtered_df, filtered_profile["type_groups"]["numerical"])
    cat_summary = compute_categorical_summary(
        filtered_df, filtered_profile["type_groups"]["categorical"] + filtered_profile["type_groups"]["boolean"]
    )

    d1, d2, d3 = st.columns(3)
    with d1:
        with st.container(border=True):
            st.markdown("#### 📄 Cleaned Dataset (CSV)")
            st.caption(f"{len(working_df):,} rows × {working_df.shape[1]} columns")
            st.download_button(
                "Download Cleaned CSV",
                data=df_to_csv_bytes(working_df),
                file_name="insight360_cleaned_dataset.csv",
                mime="text/csv",
                width="stretch",
            )
    with d2:
        with st.container(border=True):
            st.markdown("#### 🔍 Filtered Dataset (CSV)")
            st.caption(f"{len(filtered_df):,} rows matching active filters")
            st.download_button(
                "Download Filtered CSV",
                data=df_to_csv_bytes(filtered_df),
                file_name="insight360_filtered_dataset.csv",
                mime="text/csv",
                width="stretch",
            )
    with d3:
        with st.container(border=True):
            st.markdown("#### ⚠️ Customer Risk Report (CSV)")
            if st.session_state["scored_df"] is not None:
                st.caption(f"{len(st.session_state['scored_df']):,} scored records")
                st.download_button(
                    "Download Risk Report CSV",
                    data=df_to_csv_bytes(st.session_state["scored_df"]),
                    file_name="insight360_customer_risk_report.csv",
                    mime="text/csv",
                    width="stretch",
                )
            else:
                st.caption("Train a churn model on **Churn Prediction** to enable risk export.")

    st.markdown("<br>", unsafe_allow_html=True)
    r1, r2, r3 = st.columns(3)
    with r1:
        with st.container(border=True):
            st.markdown("#### 📊 Excel Analysis Report (.xlsx)")
            st.caption("Multi-sheet workbook: KPIs, Quality Audit, Stats, Insights & Data.")
            excel_bytes = build_excel_analysis_report(
                filtered_df=filtered_df,
                profile=filtered_profile,
                kpis=kpis,
                insights_bundle=insights_bundle,
                numeric_summary=num_summary,
                categorical_summary=cat_summary,
                model_bundle=st.session_state["model_bundle"],
                scored_df=st.session_state["scored_df"],
            )
            st.download_button(
                "Download Excel Report",
                data=excel_bytes,
                file_name="insight360_analysis_report.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                width="stretch",
            )
    with r2:
        with st.container(border=True):
            st.markdown("#### 📑 Executive PDF Report (.pdf)")
            st.caption("Presentation-ready PDF summary of KPIs, Insights & ML Metrics.")
            pdf_bytes = build_pdf_report(
                dataset_name=dataset_name,
                filtered_df=filtered_df,
                profile=filtered_profile,
                kpis=kpis,
                insights_bundle=insights_bundle,
                model_bundle=st.session_state["model_bundle"],
            )
            st.download_button(
                "Download PDF Report",
                data=pdf_bytes,
                file_name="insight360_executive_report.pdf",
                mime="application/pdf",
                width="stretch",
            )
    with r3:
        with st.container(border=True):
            st.markdown("#### 📈 Interactive Dashboard Chart (HTML)")
            charts = generate_automatic_charts(filtered_df, filtered_profile)
            if charts:
                chart_choice = st.selectbox(
                    "Select Chart to Export",
                    range(len(charts)),
                    format_func=lambda idx: charts[idx]["title"],
                    key="export_chart_pick",
                )
                st.download_button(
                    "Download Interactive Chart",
                    data=fig_to_html_bytes(charts[chart_choice]["fig"]),
                    file_name=f"insight360_chart_{chart_choice + 1}.html",
                    mime="text/html",
                    width="stretch",
                )
            else:
                st.caption("No charts available to export.")

    if st.session_state["model_bundle"] is not None:
        st.markdown("<br>", unsafe_allow_html=True)
        with st.container(border=True):
            mb = st.session_state["model_bundle"]
            st.markdown(f"#### 🤖 Trained ML Pipeline (`{mb['best_model_name']}`)")
            st.caption("Download your session's serialized scikit-learn preprocessing + classifier pipeline (.joblib).")
            st.download_button(
                "Download Best Churn Model (.joblib)",
                data=serialize_best_model_bytes(mb),
                file_name="insight360_best_churn_model.joblib",
                mime="application/octet-stream",
            )
