from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder

from translations import TRANSLATIONS

# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="ScrollSense: Student Stress Classifier",
    page_icon=":material/psychology:",
    layout="wide",
)

st.html(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Jost:wght@400;500;600;700&family=Playfair+Display:ital,wght@0,600;0,700;0,800;1,500;1,600&display=swap');
    :root {
        --st-font: 'Jost', sans-serif;
        --st-heading-font: 'Jost', sans-serif;
    }
    html, body, .stApp, h2, h3, h4, h5, h6 {
        font-family: 'Jost', sans-serif;
    }
    h1 {
        font-size: 2.35rem !important;
        letter-spacing: 0.01em;
    }
    [data-testid="stCaptionContainer"] p {
        font-size: 1.05rem !important;
        letter-spacing: 0.01em;
    }
    .stMainBlockContainer {
        max-width: 1460px;
        margin-left: auto;
        margin-right: auto;
        padding-top: 4rem;
        padding-bottom: 1.5rem;
        padding-left: 2.5rem;
        padding-right: 2.5rem;
    }
    .st-key-lang_btn {
        display: flex !important;
        justify-content: flex-end !important;
        width: 100% !important;
    }
    .st-key-lang_btn > div {
        width: auto !important;
        margin-left: auto !important;
    }
    .st-key-lang_btn button {
        width: 34px !important;
        height: 34px !important;
        min-width: 34px !important;
        min-height: 34px !important;
        padding: 0 !important;
        border-radius: 50% !important;
        background-color: #eaf4f2 !important;
        border: 1.5px solid #0d9488 !important;
        color: #0d9488 !important;
        font-weight: 700 !important;
        font-size: 0.75rem !important;
        display: flex !important;
        align-items: center !important;
        justify-content: center !important;
        box-shadow: 0 2px 6px rgba(13, 148, 136, 0.14);
        transition: all 0.15s ease;
    }
    .st-key-lang_btn button:hover {
        background-color: #0d9488 !important;
        color: #ffffff !important;
        transform: scale(1.05);
    }
    .st-key-lang_btn button:hover * {
        color: #ffffff !important;
    }
    [data-testid="stForm"] {
        height: 100%;
    }
    .stTabs {
        margin-top: -0.65rem;
    }
    .stTabs [role="tablist"] {
        background-color: #eaf4f2 !important;
        width: fit-content !important;
        max-width: 100% !important;
        margin: 0 auto !important;
        padding: 0.3rem 0.45rem !important;
        border-radius: 12px !important;
        border: 1px solid #cde3df !important;
        gap: 0.35rem !important;
        justify-content: center !important;
        flex-wrap: wrap !important;
    }
    .stTabs [role="tab"] {
        border-radius: 8px !important;
        padding: 0.4rem 0.9rem !important;
        margin: 0 !important;
        font-weight: 500 !important;
        color: #1e3a36 !important;
        border: none !important;
        transition: background-color 0.15s ease, color 0.15s ease;
    }
    .stTabs [role="tab"]:hover {
        background-color: #d5ede9 !important;
        color: #0f766e !important;
    }
    .stTabs [role="tab"]:focus,
    .stTabs [role="tab"]:focus-visible,
    .stTabs [role="tab"]:active {
        outline: none !important;
        border: none !important;
        box-shadow: none !important;
    }
    .stTabs [role="tab"][aria-selected="true"] {
        background-color: #0d9488 !important;
        color: #ffffff !important;
        font-weight: 600 !important;
        box-shadow: 0 2px 6px rgba(13, 148, 136, 0.25) !important;
    }
    .stTabs [role="tab"][aria-selected="true"] p,
    .stTabs [role="tab"][aria-selected="true"] span {
        color: #ffffff !important;
    }
    .stTabs [role="tablist"] div:empty,
    .stTabs [data-baseweb="tab-highlight"],
    .stTabs [data-baseweb="tab-border"],
    [data-baseweb="tab-highlight"],
    [data-baseweb="tab-border"] {
        display: none !important;
        height: 0 !important;
        opacity: 0 !important;
        background: transparent !important;
        border-color: transparent !important;
    }
    .stTabs [role="tab"]::after,
    .stTabs [role="tab"]::before {
        display: none !important;
        content: none !important;
    }
    </style>
    """
)

DATA_PATH = Path(__file__).parent / "data" / "social_media_wellbeing.csv"
DATASET_URL = (
    "https://github.com/Hardik-Rawat/"
    "End-to-End-Machine-Learning-Pipeline-for-Behavioral-Health"
)
STRESS_ORDER = ["Low", "Medium", "High", "Very High"]
STRESS_PALETTE = {
    "Low": "#0d9488",
    "Medium": "#e9c46a",
    "High": "#e76f51",
    "Very High": "#b51736",
}

sns.set_theme(
    style="whitegrid",
    rc={
        "figure.facecolor": "#f7fbfa",
        "axes.facecolor": "#f7fbfa",
        "axes.edgecolor": "#cde3df",
        "grid.color": "#dfece9",
        "text.color": "#132a27",
        "axes.labelcolor": "#132a27",
        "xtick.color": "#132a27",
        "ytick.color": "#132a27",
        "axes.spines.top": False,
        "axes.spines.right": False,
    },
)


# ---------------------------------------------------------------------------
# Data loading & cached model training (leakage-free)
# ---------------------------------------------------------------------------
@st.cache_data
def load_data() -> pd.DataFrame:
    """Load the student social media and mental health impact dataset."""
    return pd.read_csv(DATA_PATH)


def clip_negative_activity(df_in: pd.DataFrame) -> pd.DataFrame:
    """Clip physically impossible negative Physical_Activity_Hours to 0.0."""
    df_out = df_in.copy()
    if "Physical_Activity_Hours" in df_out.columns:
        df_out["Physical_Activity_Hours"] = df_out["Physical_Activity_Hours"].clip(
            lower=0.0
        )
    return df_out


@st.cache_resource
def train_pipeline(test_size: float = 0.2, n_estimators: int = 150):
    """Split data, build a leakage-free Pipeline, and fit Random Forest on train only."""
    df = load_data()
    X = df.drop(columns=["Stress_Level"])
    y = df["Stress_Level"]

    num_cols = X.select_dtypes(include="number").columns.tolist()
    cat_cols = X.select_dtypes(exclude="number").columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", "passthrough", num_cols),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                cat_cols,
            ),
        ]
    )

    pipeline = Pipeline(
        steps=[
            ("clip_activity", FunctionTransformer(clip_negative_activity)),
            ("preprocessor", preprocessor),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=n_estimators, random_state=42, n_jobs=-1
                ),
            ),
        ]
    )

    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    err = 1.0 - acc

    return {
        "pipeline": pipeline,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "y_pred": y_pred,
        "accuracy": acc,
        "error_rate": err,
        "num_cols": num_cols,
        "cat_cols": cat_cols,
    }


@st.cache_data
def compute_grouped_feature_importance(_pipeline, num_cols: list[str], cat_cols: list[str]) -> pd.DataFrame:
    """Aggregate Random Forest feature importances back to the 12 original predictors."""
    preprocessor = _pipeline.named_steps["preprocessor"]
    clf = _pipeline.named_steps["classifier"]
    importances = clf.feature_importances_

    ohe = preprocessor.named_transformers_["cat"]
    cat_feature_names = ohe.get_feature_names_out(cat_cols)
    all_encoded_names = list(num_cols) + list(cat_feature_names)

    encoded_df = pd.DataFrame(
        {"encoded_feature": all_encoded_names, "importance": importances}
    )

    # Map each encoded column back to its original feature name
    def map_to_original(col_name: str) -> str:
        if col_name in num_cols:
            return col_name
        for cat in cat_cols:
            if col_name.startswith(f"{cat}_"):
                return cat
        return col_name

    encoded_df["Feature"] = encoded_df["encoded_feature"].apply(map_to_original)
    grouped = (
        encoded_df.groupby("Feature", as_index=False)["importance"]
        .sum()
        .rename(columns={"importance": "Importance"})
        .sort_values("Importance", ascending=False)
        .reset_index(drop=True)
    )
    grouped["Importance (%)"] = (grouped["Importance"] * 100).round(2)
    return grouped


# ---------------------------------------------------------------------------
# Load data and train default model
# ---------------------------------------------------------------------------
raw_df = load_data()
model_bundle = train_pipeline(test_size=0.2, n_estimators=150)

# ---------------------------------------------------------------------------
# Language selector (top-right round toggle) & Header & Sidebar
# ---------------------------------------------------------------------------
if "lang" not in st.session_state:
    st.session_state["lang"] = "EN"


def toggle_lang() -> None:
    """Toggle UI language between English and Turkish."""
    st.session_state["lang"] = "TR" if st.session_state["lang"] == "EN" else "EN"


_, lang_col = st.columns([11.0, 1.0])
with lang_col:
    st.button(
        st.session_state["lang"],
        on_click=toggle_lang,
        key="lang_btn",
        help="Switch language (EN / TR)",
    )
lang = st.session_state["lang"]
t = TRANSLATIONS[lang]

st.html(
    f"""
    <h1 style="text-align: center; font-size: 2.55rem; line-height: 1.15; margin: -0.5rem 0 0.35rem 0; color: #132a27;">
        <span style="font-family: 'Playfair Display', Georgia, serif !important; font-style: italic; font-weight: 600; color: #0d9488;">ScrollSense:</span>
        <span style="font-family: 'Jost', sans-serif !important; font-style: normal; font-weight: 700;"> {t["title_suffix"]}</span>
    </h1>
    <p style="text-align: center; font-family: 'Jost', sans-serif !important; font-style: normal; font-size: 1.05rem; color: #465d59; margin: 0;">
        {t["subtitle"]}
    </p>
    """
)

with st.sidebar:
    st.header(t["sidebar_header"])
    st.badge(t["sidebar_badge"], icon=":material/verified_user:", color="green")
    st.write(t["sidebar_algo_label"])
    st.write(t["sidebar_split_label"])
    st.metric(t["sidebar_acc"], f"{model_bundle['accuracy']:.1%}", border=True)
    st.metric(t["sidebar_err"], f"{model_bundle['error_rate']:.1%}", border=True)
    st.caption(t["sidebar_caption"])

# ---------------------------------------------------------------------------
# Six-tab layout
# ---------------------------------------------------------------------------
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(t["tabs"])

# ===========================================================================
# TAB 1 - DATA OVERVIEW
# ===========================================================================
with tab1:
    st.subheader(t["t1_problem_header"])
    st.write(t["t1_problem_body"])

    with st.container(border=True):
        st.markdown(t["t1_dataset_card"].format(url=DATASET_URL))

    k1, k2, k3, k4 = st.columns(4, gap="medium")
    k1.metric(
        t["kpi_rows"],
        f"{raw_df.shape[0]:,}",
        delta=t["kpi_rows_delta"],
        delta_color="off",
        delta_arrow="off",
        border=True,
        height="stretch",
    )
    k2.metric(
        t["kpi_cols"],
        f"{raw_df.shape[1]}",
        delta=t["kpi_cols_delta"],
        delta_color="off",
        delta_arrow="off",
        border=True,
        height="stretch",
    )
    k3.metric(
        t["kpi_feats"],
        "12",
        delta=t["kpi_feats_delta"],
        delta_color="off",
        delta_arrow="off",
        border=True,
        height="stretch",
    )
    k4.metric(
        t["kpi_classes"],
        "4",
        delta=t["kpi_classes_delta"],
        delta_color="off",
        delta_arrow="off",
        border=True,
        height="stretch",
    )

    st.subheader(t["t1_preview"])
    st.dataframe(raw_df.head(20), width="stretch", height=220)

    col_left, col_right = st.columns(2, gap="medium")
    with col_left:
        with st.container(border=True, height="stretch"):
            st.markdown(f"#### {t['t1_schema']}")
            schema_cols = t["schema_cols"]
            schema_df = pd.DataFrame(
                {
                    schema_cols[0]: raw_df.columns,
                    schema_cols[1]: [
                        t["role_target"] if c == "Stress_Level" else t["role_predictor"]
                        for c in raw_df.columns
                    ],
                    schema_cols[2]: [str(t_val) for t_val in raw_df.dtypes],
                    schema_cols[3]: [raw_df[c].nunique() for c in raw_df.columns],
                    schema_cols[4]: [int(raw_df[c].isna().sum()) for c in raw_df.columns],
                }
            )
            st.dataframe(schema_df, width="stretch", hide_index=True, height=300)

    with col_right:
        with st.container(border=True, height="stretch"):
            st.markdown(f"#### {t['t1_dist']}")
            counts = raw_df["Stress_Level"].value_counts().reindex(STRESS_ORDER)
            fig, ax = plt.subplots(figsize=(6.2, 3.1))
            sns.barplot(
                x=counts.index,
                y=counts.values,
                hue=counts.index,
                palette=STRESS_PALETTE,
                legend=False,
                ax=ax,
            )
            ax.set_title(t["t1_dist_chart_title"])
            ax.set_xlabel(t["t1_dist_xlabel"])
            ax.set_ylabel(t["t1_dist_ylabel"])
            ax.set_ylim(0, counts.max() * 1.16)
            for i, v in enumerate(counts.values):
                ax.text(i, v + counts.max() * 0.025, f"{v:,}", ha="center", fontweight="bold")
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

    st.subheader(t["t1_stats"])
    st.dataframe(raw_df.describe().T.round(2), width="stretch")

# ===========================================================================
# TAB 2 - DATA VISUALIZATION
# ===========================================================================
with tab2:
    st.subheader(t["t2_header"])
    st.write(t["t2_intro"])

    num_cols = model_bundle["num_cols"]

    # Chart 1: Scatter plot
    with st.container(border=True):
        st.markdown(t["t2_c1_title"])
        sc_col1, sc_col2 = st.columns(2, gap="medium")
        with sc_col1:
            x_var = st.selectbox(
                t["t2_c1_x"],
                num_cols,
                index=num_cols.index("Avg_Daily_Usage_Hours"),
                format_func=lambda c: c.replace("_", " "),
                key="scatter_x",
            )
        with sc_col2:
            y_var = st.selectbox(
                t["t2_c1_y"],
                num_cols,
                index=num_cols.index("Sleep_Hours_Per_Night"),
                format_func=lambda c: c.replace("_", " "),
                key="scatter_y",
            )

        st.space("small")
        c1, c2 = st.columns([1.45, 1.0], gap="large")
        with c1:
            fig, ax = plt.subplots(figsize=(7, 3.7))
            sns.scatterplot(
                data=raw_df.sample(n=1200, random_state=42),
                x=x_var,
                y=y_var,
                hue="Stress_Level",
                hue_order=STRESS_ORDER,
                palette=STRESS_PALETTE,
                alpha=0.75,
                s=36,
                ax=ax,
            )
            ax.set_title(
                f"{y_var.replace('_', ' ')} vs. {x_var.replace('_', ' ')} ({t['t2_c1_sample']})",
                pad=34,
                fontsize=11.5,
                fontweight="semibold",
            )
            ax.set_xlabel(x_var.replace("_", " "))
            ax.set_ylabel(y_var.replace("_", " "))
            ax.legend(
                title=None,
                loc="lower center",
                bbox_to_anchor=(0.5, 1.01),
                ncol=4,
                frameon=False,
            )
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
        with c2:
            with st.container(border=True, height="stretch"):
                st.markdown(t["t2_interp_title"])
                st.write(t["t2_c1_interp"])

    st.space("small")

    # Chart 2: Box plot
    with st.container(border=True):
        st.markdown(t["t2_c2_title"])
        box_var = st.selectbox(
            t["t2_c2_var"],
            num_cols,
            index=num_cols.index("Daily_Unlocks"),
            format_func=lambda c: c.replace("_", " "),
            key="box_var",
        )

        st.space("small")
        c3, c4 = st.columns([1.45, 1.0], gap="large")
        with c3:
            fig, ax = plt.subplots(figsize=(8.2, 3.2))
            sns.boxplot(
                data=raw_df,
                x="Stress_Level",
                y=box_var,
                order=STRESS_ORDER,
                hue="Stress_Level",
                hue_order=STRESS_ORDER,
                palette=STRESS_PALETTE,
                legend=False,
                ax=ax,
            )
            ax.set_title(
                t["t2_c2_chart"].format(var=box_var.replace("_", " ")),
                pad=14,
                fontsize=11.5,
                fontweight="semibold",
            )
            ax.set_xlabel(t["t1_dist_xlabel"])
            ax.set_ylabel(box_var.replace("_", " "))
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
        with c4:
            with st.container(border=True, height="stretch"):
                st.markdown(t["t2_interp_title"])
                st.write(t["t2_c2_interp"])

    st.space("small")

    # Chart 3: Histogram
    with st.container(border=True):
        st.markdown(t["t2_c3_title"])
        hist_var = st.selectbox(
            t["t2_c3_var"],
            num_cols,
            index=num_cols.index("Mental_Health_Score"),
            format_func=lambda c: c.replace("_", " "),
            key="hist_var",
        )

        st.space("small")
        c5, c6 = st.columns([1.45, 1.0], gap="large")
        with c5:
            fig, ax = plt.subplots(figsize=(7, 3.7))
            sns.histplot(
                data=raw_df,
                x=hist_var,
                hue="Stress_Level",
                hue_order=STRESS_ORDER,
                palette=STRESS_PALETTE,
                kde=True,
                element="step",
                ax=ax,
            )
            ax.set_title(
                t["t2_c3_chart"].format(var=hist_var.replace("_", " ")),
                pad=34,
                fontsize=11.5,
                fontweight="semibold",
            )
            ax.set_xlabel(hist_var.replace("_", " "))
            ax.set_ylabel(t["t2_c3_ylabel"])
            sns.move_legend(
                ax,
                "lower center",
                bbox_to_anchor=(0.5, 1.01),
                ncol=4,
                title=None,
                frameon=False,
            )
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
        with c6:
            with st.container(border=True, height="stretch"):
                st.markdown(t["t2_interp_title"])
                st.write(t["t2_c3_interp"])

# ===========================================================================
# TAB 3 - DATA PRE-PROCESSING
# ===========================================================================
with tab3:
    st.subheader(t["t3_header"])
    st.write(t["t3_intro"])

    # 1. Missing values check
    st.markdown(t["t3_s1"])
    total_missing = int(raw_df.isna().sum().sum())
    st.success(t["t3_s1_msg"].format(n=total_missing))

    # 2. Correlation analysis
    st.markdown(t["t3_s2"])
    corr_col1, corr_col2 = st.columns([1.4, 1.0], gap="medium")
    with corr_col1:
        with st.container(border=True, height="stretch"):
            corr_matrix = raw_df[model_bundle["num_cols"]].corr()
            clean_labels = [c.replace("_", " ") for c in corr_matrix.columns]
            fig, ax = plt.subplots(figsize=(6.8, 4.2))
            sns.heatmap(
                corr_matrix,
                annot=True,
                fmt=".2f",
                cmap="RdBu_r",
                center=0,
                vmin=-1,
                vmax=1,
                xticklabels=clean_labels,
                yticklabels=clean_labels,
                annot_kws={"size": 9},
                ax=ax,
            )
            ax.set_title(t["t3_s2_chart"])
            plt.xticks(rotation=35, ha="right", fontsize=9)
            plt.yticks(rotation=0, fontsize=9)
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
    with corr_col2:
        with st.container(border=True, height="stretch"):
            st.markdown(t["t2_interp_title"])
            st.write(t["t3_s2_interp"])

    st.space("small")

    # 3. Domain-validity / anomaly handling
    st.markdown(t["t3_s3"])
    neg_count = int((raw_df["Physical_Activity_Hours"] < 0).sum())
    st.write(t["t3_s3_desc"].format(n=neg_count))

    cleaned_preview = clip_negative_activity(raw_df)
    ba_cols = t["t3_s3_cols"]
    before_after_df = pd.DataFrame(
        {
            ba_cols[0]: t["t3_s3_metrics"],
            ba_cols[1]: [
                round(float(raw_df["Physical_Activity_Hours"].min()), 2),
                neg_count,
                round(float(raw_df["Physical_Activity_Hours"].mean()), 3),
                round(float(raw_df["Physical_Activity_Hours"].std()), 3),
            ],
            ba_cols[2]: [
                round(float(cleaned_preview["Physical_Activity_Hours"].min()), 2),
                int((cleaned_preview["Physical_Activity_Hours"] < 0).sum()),
                round(float(cleaned_preview["Physical_Activity_Hours"].mean()), 3),
                round(float(cleaned_preview["Physical_Activity_Hours"].std()), 3),
            ],
        }
    )
    st.dataframe(before_after_df, width="stretch", hide_index=True)

    st.space("small")

    # 4. Categorical encoding
    st.markdown(t["t3_s4"])
    st.write(t["t3_s4_desc"])
    prep = model_bundle["pipeline"].named_steps["preprocessor"]
    n_encoded_cols = len(prep.get_feature_names_out())
    enc_col1, enc_col2 = st.columns(2, gap="medium")
    enc_col1.metric(
        t["t3_s4_m1"],
        "12",
        border=True,
        height="stretch",
    )
    enc_col2.metric(
        t["t3_s4_m2"],
        f"{n_encoded_cols}",
        border=True,
        height="stretch",
    )

    st.space("small")

    # 5. Scale check
    st.markdown(t["t3_s5"])
    scale_df = raw_df[model_bundle["num_cols"]].describe().T[["min", "mean", "max"]].round(2)
    st.dataframe(scale_df, width="stretch")
    with st.container(border=True):
        st.markdown(t["t3_s5_title"])
        st.write(t["t3_s5_body"])

# ===========================================================================
# TAB 4 - FEATURE IMPORTANCE & SELECTION
# ===========================================================================
with tab4:
    st.subheader(t["t4_header"])
    st.write(t["t4_intro"])

    imp_df = compute_grouped_feature_importance(
        model_bundle["pipeline"],
        model_bundle["num_cols"],
        model_bundle["cat_cols"],
    )

    fi_col1, fi_col2 = st.columns([1.3, 1.0], gap="medium")
    with fi_col1:
        with st.container(border=True, height="stretch"):
            imp_plot_df = imp_df.copy()
            imp_plot_df["Label"] = imp_plot_df["Feature"].str.replace("_", " ")
            fig, ax = plt.subplots(figsize=(8.2, 3.2))
            sns.barplot(
                data=imp_plot_df,
                x="Importance (%)",
                y="Label",
                color="#0d9488",
                ax=ax,
            )
            ax.set_title(t["t4_chart"])
            ax.set_xlabel(t["t4_xlabel"])
            ax.set_ylabel(t["t4_ylabel"])
            max_imp = imp_plot_df["Importance (%)"].max()
            ax.set_xlim(0, max_imp * 1.18)
            for i, v in enumerate(imp_plot_df["Importance (%)"]):
                ax.text(v + max_imp * 0.015, i, f"{v:.1f}%", va="center", fontsize=9)
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

    with fi_col2:
        with st.container(border=True, height="stretch"):
            st.dataframe(
                imp_df[["Feature", "Importance (%)"]],
                width="stretch",
                hide_index=True,
                height=290,
            )

    with st.container(border=True):
        st.markdown(t["t4_interp_title"])
        top_3 = ", ".join(f"`{f}`" for f in imp_df["Feature"].head(3))
        bottom_2 = ", ".join(f"`{f}`" for f in imp_df["Feature"].tail(2))
        st.write(t["t4_interp_body"].format(top_3=top_3, bottom_2=bottom_2))

# ===========================================================================
# TAB 5 - CLASSIFICATION MODEL
# ===========================================================================
with tab5:
    st.subheader(t["t5_header"])
    m_col1, m_col2 = st.columns([1.5, 1.0], gap="medium")

    with m_col1:
        with st.container(border=True, height="stretch"):
            st.write(t["t5_why"])

    with m_col2:
        with st.container(border=True, height="stretch"):
            st.markdown(t["t5_perf_title"])
            p1, p2 = st.columns(2)
            p1.metric(t["t5_acc"], f"{model_bundle['accuracy']:.2%}", border=True, height="stretch")
            p2.metric(t["t5_err"], f"{model_bundle['error_rate']:.2%}", border=True, height="stretch")
            st.caption(t["t5_perf_cap"].format(n=f"{len(model_bundle['y_test']):,}"))

    st.space("small")

    cm_col, rep_col = st.columns(2, gap="medium")
    with cm_col:
        with st.container(border=True, height="stretch"):
            st.markdown(t["t5_cm_title"])
            cm = confusion_matrix(
                model_bundle["y_test"], model_bundle["y_pred"], labels=STRESS_ORDER
            )
            fig, ax = plt.subplots(figsize=(5.2, 3.4))
            sns.heatmap(
                cm,
                annot=True,
                fmt="d",
                cmap="BuGn",
                xticklabels=STRESS_ORDER,
                yticklabels=STRESS_ORDER,
                ax=ax,
            )
            ax.set_title(t["t5_cm_chart"])
            ax.set_xlabel(t["t5_cm_xlabel"])
            ax.set_ylabel(t["t5_cm_ylabel"])
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

    with rep_col:
        with st.container(border=True, height="stretch"):
            st.markdown(t["t5_rep_title"])
            report_dict = classification_report(
                model_bundle["y_test"],
                model_bundle["y_pred"],
                labels=STRESS_ORDER,
                output_dict=True,
            )
            report_rows = STRESS_ORDER + ["macro avg", "weighted avg"]
            report_df = (
                pd.DataFrame(report_dict)
                .T.loc[report_rows, ["precision", "recall", "f1-score", "support"]]
                .round(3)
            )
            report_df["support"] = report_df["support"].astype(int)
            st.dataframe(
                report_df,
                width="stretch",
                height="stretch",
                row_height=54,
            )

# ===========================================================================
# TAB 6 - MAKE A PREDICTION
# ===========================================================================
with tab6:
    st.subheader(t["t6_header"])
    st.write(t["t6_intro"])

    pred_form_col, pred_side_col = st.columns([1.7, 1.0])

    with pred_side_col:
        with st.container(border=True, height="stretch"):
            st.markdown(t["t6_rel_title"])
            r1, r2 = st.columns(2)
            r1.metric(t["sidebar_acc"], f"{model_bundle['accuracy']:.2%}", border=True, height="stretch")
            r2.metric(t["sidebar_err"], f"{model_bundle['error_rate']:.2%}", border=True, height="stretch")
            st.caption(t["t6_rel_cap"])

    with pred_form_col:
        with st.form("prediction_form"):
            f1, f2, f3, f4 = st.columns(4)
            with f1:
                age = st.number_input(t["f_age"], min_value=15, max_value=35, value=21)
                gender = st.selectbox(
                    t["f_gender"], sorted(raw_df["Gender"].unique().tolist())
                )
                academic_level = st.selectbox(
                    t["f_academic"],
                    sorted(raw_df["Academic_Level"].unique().tolist()),
                )

            with f2:
                country = st.selectbox(
                    t["f_country"],
                    ["Other"]
                    + sorted(
                        c for c in raw_df["Country"].unique() if c != "Other"
                    ),
                )
                platform = st.selectbox(
                    t["f_platform"],
                    sorted(raw_df["Most_Used_Platform"].unique().tolist()),
                )
                purpose = st.selectbox(
                    t["f_purpose"],
                    sorted(raw_df["Purpose_Of_Use"].unique().tolist()),
                )

            with f3:
                avg_usage = st.slider(
                    t["f_usage"],
                    min_value=0.5,
                    max_value=12.0,
                    value=5.0,
                    step=0.1,
                )
                daily_unlocks = st.slider(
                    t["f_unlocks"],
                    min_value=20,
                    max_value=300,
                    value=160,
                    step=5,
                )
                study_hours = st.slider(
                    t["f_study"],
                    min_value=0.0,
                    max_value=10.0,
                    value=3.0,
                    step=0.1,
                )

            with f4:
                physical_activity = st.slider(
                    t["f_activity"],
                    min_value=0.0,
                    max_value=5.0,
                    value=1.5,
                    step=0.1,
                )
                sleep_hours = st.slider(
                    t["f_sleep"],
                    min_value=3.0,
                    max_value=10.0,
                    value=6.5,
                    step=0.1,
                )
                mental_health = st.slider(
                    t["f_mental"],
                    min_value=1.0,
                    max_value=10.0,
                    value=6.0,
                    step=0.1,
                )

            submitted = st.form_submit_button(
                t["f_submit"],
                type="primary",
                icon=":material/psychology:",
            )

    if submitted:
        input_df = pd.DataFrame(
            [
                {
                    "Age": age,
                    "Gender": gender,
                    "Country": country,
                    "Academic_Level": academic_level,
                    "Most_Used_Platform": platform,
                    "Purpose_Of_Use": purpose,
                    "Avg_Daily_Usage_Hours": avg_usage,
                    "Daily_Unlocks": daily_unlocks,
                    "Study_Hours": study_hours,
                    "Physical_Activity_Hours": physical_activity,
                    "Sleep_Hours_Per_Night": sleep_hours,
                    "Mental_Health_Score": mental_health,
                }
            ]
        )

        pipeline = model_bundle["pipeline"]
        prediction = pipeline.predict(input_df)[0]
        probs = pipeline.predict_proba(input_df)[0]
        classes = list(pipeline.classes_)

        prob_df = (
            pd.DataFrame({"Stress_Level": classes, "Probability": probs})
            .set_index("Stress_Level")
            .reindex(STRESS_ORDER)
            .reset_index()
        )
        prob_df["Probability (%)"] = (prob_df["Probability"] * 100).round(1)

        result_colors = {
            "Low": "#0d9488",
            "Medium": "#d97706",
            "High": "#e76f51",
            "Very High": "#b51736",
        }
        res_color = result_colors.get(prediction, "#0d9488")
        top_prob = float(
            prob_df.loc[prob_df["Stress_Level"] == prediction, "Probability (%)"].iloc[0]
        )
        st.space("small")
        st.html('<div id="prediction-result-anchor" style="scroll-margin-top: 4.5rem;"></div>')
        with st.container(border=True):
            st.markdown(t["t6_res_title"])
            res_c1, res_c2, res_c3 = st.columns([0.9, 1.4, 1.0], gap="large")
            with res_c1:
                with st.container(border=True, height="stretch"):
                    st.caption(t["t6_res_label"])
                    st.html(
                        f"<div style='font-size: 2.15rem; font-weight: 700; "
                        f"line-height: 1.15; color: {res_color}; margin: 0.25rem 0;'>"
                        f"{prediction}</div>"
                    )
                    st.caption(t["t6_res_conf"].format(prob=top_prob))
            with res_c2:
                fig, ax = plt.subplots(figsize=(5.0, 2.2))
                sns.barplot(
                    data=prob_df,
                    x="Probability (%)",
                    y="Stress_Level",
                    hue="Stress_Level",
                    palette=STRESS_PALETTE,
                    legend=False,
                    ax=ax,
                )
                ax.set_xlim(0, 118)
                ax.set_xlabel(t["t6_prob_xlabel"])
                ax.set_ylabel("")
                for i, v in enumerate(prob_df["Probability (%)"]):
                    ax.text(v + 1.8, i, f"{v:.1f}%", va="center", fontsize=9)
                plt.tight_layout()
                st.pyplot(fig)
                plt.close(fig)
            with res_c3:
                display_prob = prob_df[["Stress_Level", "Probability (%)"]].rename(
                    columns={
                        "Stress_Level": t["t6_prob_col"],
                        "Probability (%)": t["t6_prob_xlabel"],
                    }
                )
                st.dataframe(
                    display_prob,
                    width="stretch",
                    hide_index=True,
                )
        st.html(
            """
            <script>
            setTimeout(() => {
                const el = document.getElementById("prediction-result-anchor");
                if (el) {
                    el.scrollIntoView({ behavior: "smooth", block: "start" });
                }
            }, 150);
            </script>
            """,
            unsafe_allow_javascript=True,
        )
