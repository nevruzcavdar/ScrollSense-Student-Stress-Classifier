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
    @import url('https://fonts.googleapis.com/css2?family=Playfair+Display:ital,wght@0,600;0,700;0,800;1,500;1,600&display=swap');
    :root {
        --st-font: -apple-system, BlinkMacSystemFont, "SF Pro Text", "SF Pro Display", system-ui, "Segoe UI", sans-serif;
        --st-heading-font: -apple-system, BlinkMacSystemFont, "SF Pro Display", "SF Pro Text", system-ui, "Segoe UI", sans-serif;
    }
    html, body, .stApp, h1, h2, h3, h4, h5, h6 {
        font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "SF Pro Text", system-ui, "Segoe UI", sans-serif;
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
    [data-testid="stForm"] {
        height: 100%;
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
# Header & Sidebar (global model metrics always accessible)
# ---------------------------------------------------------------------------
st.html(
    """
    <h1 style="text-align: center; font-family: 'Playfair Display', Georgia, serif !important; font-size: 2.65rem; line-height: 1.15; margin: 0 0 0.25rem 0; color: #132a27;">
        <span style="font-style: italic; font-weight: 500; color: #0d9488;">ScrollSense:</span>
        <span style="font-style: normal; font-weight: 800;"> Student Stress Classifier</span>
    </h1>
    """
)
st.caption(
    "An interactive data science workflow exploring how daily social media habits, "
    "sleep and lifestyle factors relate to student stress levels.",
    text_alignment="center",
)

with st.sidebar:
    st.header("Model summary")
    st.badge("Leakage-free", icon=":material/verified_user:", color="green")
    st.write("**Algorithm:** Random Forest Classifier")
    st.write("**Split:** 80% train / 20% test (`random_state=42`)")
    st.metric("Test accuracy", f"{model_bundle['accuracy']:.1%}", border=True)
    st.metric("Test error rate", f"{model_bundle['error_rate']:.1%}", border=True)
    st.caption(
        "All preprocessing steps are fitted on the training set only inside a "
        "scikit-learn Pipeline to prevent data leakage."
    )

# ---------------------------------------------------------------------------
# Six-tab layout
# ---------------------------------------------------------------------------
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
    [
        ":material/dataset: Data overview",
        ":material/bar_chart: Data visualization",
        ":material/tune: Data pre-processing",
        ":material/star: Feature importance",
        ":material/model_training: Classification model",
        ":material/online_prediction: Make a prediction",
    ]
)

# ===========================================================================
# TAB 1 - DATA OVERVIEW
# ===========================================================================
with tab1:
    st.subheader("Problem statement and relevance")
    st.write(
        "Excessive social media use, frequent phone checking, and sleep disruption "
        "have become central challenges for student digital wellbeing. Predicting a "
        "student's **stress level** (`Low`, `Medium`, `High`, `Very High`) from "
        "daily screen habits and lifestyle routines helps university counseling "
        "centers, educators, and digital wellbeing tools identify high-risk patterns "
        "early and encourage healthier screen-life balance."
    )

    with st.container(border=True):
        st.markdown(
            f"**Dataset:** Student Social Media and Mental Health Impact  \n"
            f"**Source:** [GitHub — End-to-End ML Pipeline for Behavioral Health]"
            f"({DATASET_URL})  \n"
            f"**Unit of observation:** Each row represents **one student** with their "
            f"demographics, daily social media usage, lifestyle habits, and self-reported "
            f"stress level."
        )

    k1, k2, k3, k4 = st.columns(4, gap="medium")
    k1.metric(
        "Total rows",
        f"{raw_df.shape[0]:,}",
        delta="Student records",
        delta_color="off",
        delta_arrow="off",
        border=True,
        height="stretch",
    )
    k2.metric(
        "Total columns",
        f"{raw_df.shape[1]}",
        delta="12 predictors · 1 target",
        delta_color="off",
        delta_arrow="off",
        border=True,
        height="stretch",
    )
    k3.metric(
        "Predictive features",
        "12",
        delta="7 numeric · 5 categorical",
        delta_color="off",
        delta_arrow="off",
        border=True,
        height="stretch",
    )
    k4.metric(
        "Target classes",
        "4",
        delta="Low to Very High",
        delta_color="off",
        delta_arrow="off",
        border=True,
        height="stretch",
    )

    st.subheader("Dataset preview")
    st.dataframe(raw_df.head(20), width="stretch", height=220)

    col_left, col_right = st.columns(2, gap="medium")
    with col_left:
        with st.container(border=True, height="stretch"):
            st.markdown("#### Column types and missing values")
            schema_df = pd.DataFrame(
                {
                    "Column": raw_df.columns,
                    "Role": [
                        "Target" if c == "Stress_Level" else "Predictor"
                        for c in raw_df.columns
                    ],
                    "Data type": [str(t) for t in raw_df.dtypes],
                    "Unique values": [raw_df[c].nunique() for c in raw_df.columns],
                    "Missing": [int(raw_df[c].isna().sum()) for c in raw_df.columns],
                }
            )
            st.dataframe(schema_df, width="stretch", hide_index=True, height=300)

    with col_right:
        with st.container(border=True, height="stretch"):
            st.markdown("#### Target class distribution (Stress_Level)")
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
            ax.set_title("Distribution of stress level classes")
            ax.set_xlabel("Stress level")
            ax.set_ylabel("Number of students")
            ax.set_ylim(0, counts.max() * 1.16)
            for i, v in enumerate(counts.values):
                ax.text(i, v + counts.max() * 0.025, f"{v:,}", ha="center", fontweight="bold")
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

    st.subheader("Summary statistics (numeric variables)")
    st.dataframe(raw_df.describe().T.round(2), width="stretch")

# ===========================================================================
# TAB 2 - DATA VISUALIZATION
# ===========================================================================
with tab2:
    st.subheader("Exploratory visualizations")
    st.write(
        "Select variables below to explore how daily digital habits and lifestyle "
        "metrics differ across the four `Stress_Level` classes."
    )

    num_cols = model_bundle["num_cols"]

    # Chart 1: Scatter plot
    with st.container(border=True):
        st.markdown("#### 1. Scatter plot: two numeric variables by stress level")
        sc_col1, sc_col2 = st.columns(2, gap="medium")
        with sc_col1:
            x_var = st.selectbox(
                "X-axis variable",
                num_cols,
                index=num_cols.index("Avg_Daily_Usage_Hours"),
                format_func=lambda c: c.replace("_", " "),
                key="scatter_x",
            )
        with sc_col2:
            y_var = st.selectbox(
                "Y-axis variable",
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
                f"{y_var.replace('_', ' ')} vs. {x_var.replace('_', ' ')} (1,200-row sample)",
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
                st.markdown("##### :material/insights: Interpretation")
                st.write(
                    "**What this chart shows:** Each point represents a student, colored by "
                    "their stress level.\n\n"
                    "**Observation:** Students with higher daily social media usage and fewer "
                    "hours of sleep cluster strongly in the `High` and `Very High` stress "
                    "classes, while `Low` stress students concentrate in lower-usage, "
                    "higher-sleep regions.\n\n"
                    "**Meaning for classification:** Because the classes form visible diagonal "
                    "bands with some overlap in the middle, non-linear decision boundaries "
                    "(such as Random Forest) are well suited to separate them."
                )

    st.space("small")

    # Chart 2: Box plot
    with st.container(border=True):
        st.markdown("#### 2. Box plot: comparing a numeric variable across stress classes")
        box_var = st.selectbox(
            "Variable to compare across stress classes",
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
                f"{box_var.replace('_', ' ')} across stress classes",
                pad=14,
                fontsize=11.5,
                fontweight="semibold",
            )
            ax.set_xlabel("Stress level")
            ax.set_ylabel(box_var.replace("_", " "))
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
        with c4:
            with st.container(border=True, height="stretch"):
                st.markdown("##### :material/insights: Interpretation")
                st.write(
                    "**What this chart shows:** The median, interquartile range (IQR), and "
                    "outliers of the selected variable for each stress group.\n\n"
                    "**Observation:** For `Daily_Unlocks`, the median rises steadily from "
                    "`Low` (~115 unlocks/day) to `Very High` (~210 unlocks/day) with clear "
                    "separation between the `Low` and `Very High` interquartile ranges.\n\n"
                    "**Meaning for classification:** Strong monotonic shifts across classes "
                    "make this variable a high-signal predictor for classifying stress."
                )

    st.space("small")

    # Chart 3: Histogram
    with st.container(border=True):
        st.markdown("#### 3. Histogram: distribution of a numeric variable")
        hist_var = st.selectbox(
            "Variable for histogram",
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
                f"Distribution of {hist_var.replace('_', ' ')} by stress level",
                pad=34,
                fontsize=11.5,
                fontweight="semibold",
            )
            ax.set_xlabel(hist_var.replace("_", " "))
            ax.set_ylabel("Count")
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
                st.markdown("##### :material/insights: Interpretation")
                st.write(
                    "**What this chart shows:** The frequency distribution and smoothed density "
                    "of the selected numeric feature split by stress class.\n\n"
                    "**Observation:** `Mental_Health_Score` is roughly bell-shaped overall "
                    "around 6.2, but its distribution shifts sharply leftward for `Very High` "
                    "stress students and rightward for `Low` stress students.\n\n"
                    "**Meaning for classification:** Distinct class peaks confirm that "
                    "mental health and usage intensity carry complementary predictive signal."
                )

# ===========================================================================
# TAB 3 - DATA PRE-PROCESSING
# ===========================================================================
with tab3:
    st.subheader("Pre-processing steps and data quality checks")
    st.write(
        "Every pre-processing step below is justified by the dataset's actual "
        "properties. Note that all data-dependent steps used for modeling are fitted "
        "**on the training set only** inside a scikit-learn `Pipeline` to prevent "
        "data leakage."
    )

    # 1. Missing values check
    st.markdown("#### 1. Missing value detection")
    total_missing = int(raw_df.isna().sum().sum())
    st.success(
        f"Missing value check complete: **{total_missing} missing values** found "
        "across all 5,000 rows and 13 columns. No imputation is required."
    )

    # 2. Correlation analysis
    st.markdown("#### 2. Correlation analysis of numeric variables")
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
            ax.set_title("Correlation heatmap of numeric predictors")
            plt.xticks(rotation=35, ha="right", fontsize=9)
            plt.yticks(rotation=0, fontsize=9)
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
    with corr_col2:
        with st.container(border=True, height="stretch"):
            st.markdown("##### :material/insights: Interpretation")
            st.write(
                "- `Avg_Daily_Usage_Hours` and `Mental_Health_Score` show a strong "
                "negative correlation (**-0.82**): heavier social media use is strongly "
                "associated with lower mental health scores.\n"
                "- `Daily_Unlocks` also correlates negatively with `Mental_Health_Score` "
                "(**-0.79**) and positively with `Avg_Daily_Usage_Hours` (**+0.78**).\n"
                "- `Sleep_Hours_Per_Night` and `Study_Hours` correlate positively with "
                "`Mental_Health_Score` (**+0.77** and **+0.75**).\n"
                "- Because tree ensembles handle correlated features well without "
                "multicollinearity instability, we retain all predictors and evaluate their "
                "individual importance in Tab 4."
            )

    st.space("small")

    # 3. Domain-validity / anomaly handling
    st.markdown("#### 3. Anomaly handling: negative `Physical_Activity_Hours`")
    neg_count = int((raw_df["Physical_Activity_Hours"] < 0).sum())
    st.write(
        f"Inspecting `describe()` reveals **{neg_count} rows** where "
        "`Physical_Activity_Hours` is negative (minimum `-0.4` hours), which is "
        "physically impossible. Inside our Pipeline (`FunctionTransformer`), we clip "
        "values below `0.0` to `0.0`. Because `0.0` is a fixed domain bound rather "
        "than a statistic learned from data, this step introduces zero data leakage."
    )

    cleaned_preview = clip_negative_activity(raw_df)
    before_after_df = pd.DataFrame(
        {
            "Metric": ["Minimum", "Count < 0", "Mean", "Std Dev"],
            "Before clipping": [
                round(float(raw_df["Physical_Activity_Hours"].min()), 2),
                neg_count,
                round(float(raw_df["Physical_Activity_Hours"].mean()), 3),
                round(float(raw_df["Physical_Activity_Hours"].std()), 3),
            ],
            "After clipping": [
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
    st.markdown("#### 4. Encoding of categorical variables (`OneHotEncoder`)")
    st.write(
        "The dataset contains 5 categorical predictors (`Gender`, `Country`, "
        "`Academic_Level`, `Most_Used_Platform`, `Purpose_Of_Use`). Scikit-learn's "
        "`RandomForestClassifier` requires numeric inputs, so we apply "
        "`OneHotEncoder(handle_unknown='ignore')` inside a `ColumnTransformer` "
        "fitted **only on the training set**."
    )
    prep = model_bundle["pipeline"].named_steps["preprocessor"]
    n_encoded_cols = len(prep.get_feature_names_out())
    enc_col1, enc_col2 = st.columns(2, gap="medium")
    enc_col1.metric(
        "Raw predictor columns (before encoding)",
        "12",
        border=True,
        height="stretch",
    )
    enc_col2.metric(
        "Model input columns (after OneHotEncoder on train set)",
        f"{n_encoded_cols}",
        border=True,
        height="stretch",
    )

    st.space("small")

    # 5. Scale check
    st.markdown("#### 5. Scale check and normalization decision")
    scale_df = raw_df[model_bundle["num_cols"]].describe().T[["min", "mean", "max"]].round(2)
    st.dataframe(scale_df, width="stretch")
    with st.container(border=True):
        st.markdown("##### :material/balance: Scale check decision")
        st.write(
            "The numeric features operate on very different scales — for example, "
            "`Daily_Unlocks` ranges from `62` to `273`, whereas `Physical_Activity_Hours` "
            "ranges from `0.0` to `4.1` and `Avg_Daily_Usage_Hours` from `1.0` to `8.8`.\n\n"
            "If we used a distance-based algorithm like **k-Nearest Neighbors (kNN)**, "
            "normalization (`StandardScaler`) would be mandatory so `Daily_Unlocks` does not "
            "dominate Euclidean distances. However, because we use **Random Forest** in Tab 5 "
            "— a tree-based model that splits each feature independently by threshold — "
            "normalization is **not needed** and would not change tree splits."
        )

# ===========================================================================
# TAB 4 - FEATURE IMPORTANCE & SELECTION
# ===========================================================================
with tab4:
    st.subheader("Feature importance on the training set")
    st.write(
        "To avoid data leakage, feature importance is computed **only on the 80% "
        "training set** using the fitted `RandomForestClassifier` (`random_state=42`). "
        "For one-hot encoded categorical variables, we sum the Gini importances of "
        "all dummy columns belonging to each original feature."
    )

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
            ax.set_title("Random Forest feature importance (training set)")
            ax.set_xlabel("Relative importance (%)")
            ax.set_ylabel("Predictor")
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
        st.markdown("##### :material/insights: Interpretation of feature ranking")
        top_3 = ", ".join(f"`{f}`" for f in imp_df["Feature"].head(3))
        bottom_2 = ", ".join(f"`{f}`" for f in imp_df["Feature"].tail(2))
        st.write(
            f"- **Most important predictors:** {top_3} contribute the largest share of "
            "predictive power. This aligns directly with our Tab 2 visualizations, where "
            "heavy daily screen time, frequent phone unlocks, low sleep, and lower "
            "mental health scores clearly separated `High` and `Very High` stress "
            "students from `Low` stress students.\n"
            f"- **Least important predictors:** {bottom_2} contribute very little, "
            "indicating that stress is driven far more by *how much* and *how compulsively* "
            "students use social media and rest than by demographic labels."
        )

# ===========================================================================
# TAB 5 - CLASSIFICATION MODEL
# ===========================================================================
with tab5:
    st.subheader("Model selection and leakage-free Pipeline")
    m_col1, m_col2 = st.columns([1.5, 1.0], gap="medium")

    with m_col1:
        with st.container(border=True, height="stretch"):
            st.write(
                "**Why Random Forest (`RandomForestClassifier`)?**\n"
                "1. **Mixed data types:** Our dataset combines 7 numeric features and "
                "5 categorical features (including high-cardinality `Country`).\n"
                "2. **Non-linear interactions:** Stress arises from interactions between "
                "screen time, sleep deprivation, and study load, which decision trees "
                "capture naturally.\n"
                "3. **Scale invariance:** As noted in Tab 3, Random Forest does not "
                "require feature scaling.\n\n"
                "**Pipeline structure (fitted on 80% training set only):**\n"
                "1. `FunctionTransformer(clip_negative_activity)` — clips negative "
                "`Physical_Activity_Hours` to `0.0`.\n"
                "2. `ColumnTransformer` — passes numeric features through and applies "
                "`OneHotEncoder(handle_unknown='ignore')` to categorical features.\n"
                "3. `RandomForestClassifier(n_estimators=150, random_state=42)`."
            )

    with m_col2:
        with st.container(border=True, height="stretch"):
            st.markdown("#### Test set performance")
            p1, p2 = st.columns(2)
            p1.metric("Accuracy", f"{model_bundle['accuracy']:.2%}", border=True, height="stretch")
            p2.metric("Error rate", f"{model_bundle['error_rate']:.2%}", border=True, height="stretch")
            st.caption(
                f"Evaluated on {len(model_bundle['y_test']):,} unseen test samples "
                "(20% stratified split)."
            )

    st.space("small")

    cm_col, rep_col = st.columns(2, gap="medium")
    with cm_col:
        with st.container(border=True, height="stretch"):
            st.markdown("#### Confusion matrix (test set)")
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
            ax.set_title("Confusion matrix on test set")
            ax.set_xlabel("Predicted label")
            ax.set_ylabel("True label")
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

    with rep_col:
        with st.container(border=True, height="stretch"):
            st.markdown("#### Per-class classification report")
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
    st.subheader("Predict student stress level")
    st.write(
        "Enter a student's daily digital habits and lifestyle values below. "
        "Your input is passed through the exact same fitted scikit-learn `Pipeline` "
        "used in Tab 5."
    )

    pred_form_col, pred_side_col = st.columns([1.7, 1.0])

    with pred_side_col:
        with st.container(border=True, height="stretch"):
            st.markdown("#### Model reliability")
            r1, r2 = st.columns(2)
            r1.metric("Test accuracy", f"{model_bundle['accuracy']:.2%}", border=True, height="stretch")
            r2.metric("Test error rate", f"{model_bundle['error_rate']:.2%}", border=True, height="stretch")
            st.caption(
                "Predictions are produced by the Random Forest Pipeline trained on "
                "4,000 student records and verified on 1,000 unseen test records."
            )

    with pred_form_col:
        with st.form("prediction_form"):
            f1, f2, f3, f4 = st.columns(4)
            with f1:
                age = st.number_input("Age", min_value=15, max_value=35, value=21)
                gender = st.selectbox(
                    "Gender", sorted(raw_df["Gender"].unique().tolist())
                )
                academic_level = st.selectbox(
                    "Academic level",
                    sorted(raw_df["Academic_Level"].unique().tolist()),
                )

            with f2:
                country = st.selectbox(
                    "Country",
                    ["Other"]
                    + sorted(
                        c for c in raw_df["Country"].unique() if c != "Other"
                    ),
                )
                platform = st.selectbox(
                    "Most used platform",
                    sorted(raw_df["Most_Used_Platform"].unique().tolist()),
                )
                purpose = st.selectbox(
                    "Purpose of use",
                    sorted(raw_df["Purpose_Of_Use"].unique().tolist()),
                )

            with f3:
                avg_usage = st.slider(
                    "Daily usage (hrs)",
                    min_value=0.5,
                    max_value=12.0,
                    value=5.0,
                    step=0.1,
                )
                daily_unlocks = st.slider(
                    "Daily phone unlocks",
                    min_value=20,
                    max_value=300,
                    value=160,
                    step=5,
                )
                study_hours = st.slider(
                    "Study (hrs/day)",
                    min_value=0.0,
                    max_value=10.0,
                    value=3.0,
                    step=0.1,
                )

            with f4:
                physical_activity = st.slider(
                    "Physical activity (hrs)",
                    min_value=0.0,
                    max_value=5.0,
                    value=1.5,
                    step=0.1,
                )
                sleep_hours = st.slider(
                    "Sleep (hrs/night)",
                    min_value=3.0,
                    max_value=10.0,
                    value=6.5,
                    step=0.1,
                )
                mental_health = st.slider(
                    "Mental health (1–10)",
                    min_value=1.0,
                    max_value=10.0,
                    value=6.0,
                    step=0.1,
                )

            submitted = st.form_submit_button(
                "Predict stress level",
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
            st.markdown("#### Prediction result")
            res_c1, res_c2, res_c3 = st.columns([0.9, 1.4, 1.0], gap="large")
            with res_c1:
                with st.container(border=True, height="stretch"):
                    st.caption("Predicted stress level")
                    st.html(
                        f"<div style='font-size: 2.15rem; font-weight: 700; "
                        f"line-height: 1.15; color: {res_color}; margin: 0.25rem 0;'>"
                        f"{prediction}</div>"
                    )
                    st.caption(f"Confidence: {top_prob:.1f}%")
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
                ax.set_xlabel("Probability (%)")
                ax.set_ylabel("")
                for i, v in enumerate(prob_df["Probability (%)"]):
                    ax.text(v + 1.8, i, f"{v:.1f}%", va="center", fontsize=9)
                plt.tight_layout()
                st.pyplot(fig)
                plt.close(fig)
            with res_c3:
                display_prob = prob_df[["Stress_Level", "Probability (%)"]].rename(
                    columns={"Stress_Level": "Stress level"}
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
