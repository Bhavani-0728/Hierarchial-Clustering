import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
import os

from sklearn.cluster import AgglomerativeClustering
from sklearn.preprocessing import StandardScaler
from scipy.cluster.hierarchy import dendrogram, linkage


# --------------------------------------------------
# PAGE CONFIG
# --------------------------------------------------

st.set_page_config(
    page_title="Hierarchical Clustering",
    layout="wide"
)

# --------------------------------------------------
# MOONLIGHT SILVER THEME CSS
# --------------------------------------------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Cormorant+Garamond:ital,wght@0,300;0,500;0,700;1,300&family=Lexend:wght@300;400;600&display=swap');

:root {
    --void:       #0d0e14;
    --deep:       #111318;
    --surface:    #181b24;
    --raised:     #1f2330;
    --border:     #2e3347;
    --muted:      #4a5068;
    --comment:    #6b7394;
    --silver:     #c8cfe8;
    --frost:      #e2e8f8;
    --white:      #f0f4ff;
    --moonbeam:   #d4deff;
    --blue-pale:  #8ba4d4;
    --blue-mid:   #5b7abf;
    --blue-glow:  #3d5fa8;
    --aurora:     #a8b8e8;
    --ice:        #ccd8f0;
    --shimmer:    #b0c4de;
}

/* ── Global ── */
html, body,
[data-testid="stAppViewContainer"],
[data-testid="stApp"],
[data-testid="stMain"],
[data-testid="stMainBlockContainer"],
.main, .block-container {
    background-color: var(--void) !important;
    color: var(--silver) !important;
    font-family: 'Lexend', sans-serif !important;
    font-size: 15px;
    font-weight: 300;
}

/* ── Moonlight halo at top ── */
[data-testid="stAppViewContainer"]::before {
    content: "";
    position: fixed;
    top: 0; left: 0; right: 0;
    height: 260px;
    background:
        radial-gradient(ellipse 55% 100% at 50% -10%,
            rgba(180,200,240,0.09) 0%,
            transparent 80%);
    pointer-events: none;
    z-index: 0;
}

/* ── Full-page silver noise grain ── */
[data-testid="stAppViewContainer"]::after {
    content: "";
    position: fixed;
    inset: 0;
    background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='200' height='200'%3E%3Cfilter id='g'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='0.9' numOctaves='4' stitchTiles='stitch'/%3E%3CfeColorMatrix type='saturate' values='0'/%3E%3C/filter%3E%3Crect width='200' height='200' filter='url(%23g)' opacity='0.03'/%3E%3C/svg%3E");
    pointer-events: none;
    z-index: 0;
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background-color: var(--deep) !important;
    border-right: 1px solid var(--border) !important;
}

/* ── H1 — main title ── */
h1 {
    font-family: 'Cormorant Garamond', serif !important;
    font-weight: 700 !important;
    font-size: 3rem !important;
    color: var(--white) !important;
    letter-spacing: 0.06em;
    text-shadow:
        0 0 60px rgba(180,200,255,0.25),
        0 0 20px rgba(180,200,255,0.12),
        0 1px 0 rgba(0,0,0,0.8);
    border-bottom: 1px solid var(--border);
    padding-bottom: 0.6rem;
    margin-bottom: 1.6rem !important;
}

/* ── H2 — section headers ── */
h2 {
    font-family: 'Lexend', sans-serif !important;
    font-weight: 600 !important;
    color: var(--blue-pale) !important;
    letter-spacing: 0.18em;
    text-transform: uppercase;
    font-size: 0.78rem !important;
    margin-top: 2.2rem !important;
    margin-bottom: 0.7rem !important;
    padding: 0 !important;
    border: none !important;
    background: none !important;
}

/* ── H3 subheaders ── */
h3 {
    font-family: 'Cormorant Garamond', serif !important;
    font-weight: 500 !important;
    color: var(--moonbeam) !important;
    font-size: 1.3rem !important;
    letter-spacing: 0.04em;
}

h4, h5, h6 {
    font-family: 'Lexend', sans-serif !important;
    color: var(--silver) !important;
}

/* ── Primary button ── */
.stButton > button {
    background: linear-gradient(135deg,
        var(--blue-glow) 0%,
        var(--blue-mid) 100%) !important;
    color: var(--white) !important;
    font-family: 'Lexend', sans-serif !important;
    font-weight: 600 !important;
    font-size: 0.78rem !important;
    letter-spacing: 0.2em;
    text-transform: uppercase;
    border: 1px solid rgba(180,200,255,0.15) !important;
    border-radius: 4px !important;
    padding: 0.55rem 2rem !important;
    transition: all 0.25s ease !important;
    box-shadow:
        0 2px 12px rgba(61,95,168,0.4),
        inset 0 1px 0 rgba(255,255,255,0.08) !important;
}
.stButton > button:hover {
    background: linear-gradient(135deg,
        var(--blue-mid) 0%,
        var(--blue-pale) 100%) !important;
    box-shadow:
        0 4px 20px rgba(91,122,191,0.5),
        inset 0 1px 0 rgba(255,255,255,0.12) !important;
    transform: translateY(-1px) !important;
    color: var(--void) !important;
}

/* ── Download button ── */
.stDownloadButton > button {
    background: transparent !important;
    border: 1px solid var(--border) !important;
    color: var(--shimmer) !important;
    font-family: 'Lexend', sans-serif !important;
    font-weight: 600 !important;
    font-size: 0.78rem !important;
    letter-spacing: 0.15em;
    text-transform: uppercase;
    border-radius: 4px !important;
    transition: all 0.2s ease !important;
}
.stDownloadButton > button:hover {
    border-color: var(--shimmer) !important;
    background: rgba(176,196,222,0.08) !important;
    color: var(--white) !important;
}

/* ── Selectbox & multiselect ── */
.stSelectbox > div > div,
.stMultiSelect > div > div {
    background-color: var(--surface) !important;
    border: 1px solid var(--border) !important;
    border-radius: 4px !important;
    color: var(--silver) !important;
}
.stMultiSelect span[data-baseweb="tag"] {
    background-color: var(--raised) !important;
    color: var(--moonbeam) !important;
    border: 1px solid var(--border) !important;
    font-weight: 400 !important;
}

/* ── Sliders ── */
.stSlider [data-baseweb="slider"] div[role="slider"] {
    background-color: var(--blue-pale) !important;
    border-color: var(--frost) !important;
    box-shadow: 0 0 8px rgba(139,164,212,0.5) !important;
}
.stSlider [data-testid="stSliderTrackFill"] {
    background: linear-gradient(90deg,
        var(--blue-glow), var(--blue-pale)) !important;
}

/* ── Checkboxes ── */
.stCheckbox > label > div:first-child {
    border-color: var(--border) !important;
    background-color: var(--surface) !important;
}
.stCheckbox > label > div:first-child[aria-checked="true"] {
    background-color: var(--blue-mid) !important;
    border-color: var(--blue-pale) !important;
}

/* ── File uploader ── */
[data-testid="stFileUploader"] {
    background-color: var(--surface) !important;
    border: 1px dashed var(--border) !important;
    border-radius: 4px !important;
    padding: 0.8rem !important;
}

/* ── DataFrames — outer only ── */
[data-testid="stDataFrame"] {
    border: 1px solid var(--border) !important;
    border-radius: 4px !important;
    overflow: hidden;
}

/* ── Alerts ── */
.stAlert { border-radius: 4px !important; }
[data-testid="stAlert"][data-type="success"] {
    background-color: rgba(100,140,100,0.12) !important;
    border-left: 2px solid #7ab897 !important;
    color: #9dd4b5 !important;
}
[data-testid="stAlert"][data-type="info"] {
    background-color: rgba(91,122,191,0.12) !important;
    border-left: 2px solid var(--blue-mid) !important;
    color: var(--moonbeam) !important;
}
[data-testid="stAlert"][data-type="warning"] {
    background-color: rgba(180,160,100,0.12) !important;
    border-left: 2px solid #c4aa6a !important;
    color: #d4be8a !important;
}

/* ── Prose ── */
p, .stMarkdown p, [data-testid="stText"] {
    font-family: 'Lexend', sans-serif !important;
    color: var(--silver) !important;
    line-height: 1.75;
    font-weight: 300;
}

strong { color: var(--frost) !important; font-weight: 600 !important; }

code {
    font-family: 'Courier New', monospace !important;
    background-color: var(--raised) !important;
    color: var(--aurora) !important;
    padding: 1px 5px;
    border-radius: 3px;
    font-size: 0.85em;
    border: 1px solid var(--border);
}

/* ── Labels ── */
label, .stSelectbox label, .stMultiSelect label,
.stSlider label, .stCheckbox label {
    color: var(--comment) !important;
    font-family: 'Lexend', sans-serif !important;
    font-size: 0.75rem !important;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    font-weight: 400 !important;
}

/* ── HR ── */
hr { border-color: var(--border) !important; opacity: 0.5; }

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 4px; }
::-webkit-scrollbar-track { background: var(--void); }
::-webkit-scrollbar-thumb { background: var(--border); border-radius: 2px; }
::-webkit-scrollbar-thumb:hover { background: var(--muted); }
</style>

<div style="display:flex;align-items:center;gap:0.9rem;margin-bottom:0.2rem;">
    <span style="font-size:1.6rem; filter:drop-shadow(0 0 8px rgba(180,200,255,0.5));">🌕</span>
    <span style="
        font-family:'Lexend',sans-serif;
        font-size:0.63rem;
        letter-spacing:0.4em;
        text-transform:uppercase;
        color:#4a5068;
        font-weight:400;
    ">Hierarchical Clustering · Moonlight Edition</span>
</div>
""", unsafe_allow_html=True)


# --------------------------------------------------
# FOLDER PATHS
# --------------------------------------------------

BASE = os.path.dirname(
    os.path.abspath(__file__)
)

DATA_DIR = os.path.join(BASE, "data")
RAW_DIR = os.path.join(DATA_DIR, "raw")
CLEANED_DIR = os.path.join(DATA_DIR, "cleaned")
MODEL_DIR = os.path.join(BASE, "models")

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(RAW_DIR, exist_ok=True)
os.makedirs(CLEANED_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)


# --------------------------------------------------
# DATASET SECTION
# --------------------------------------------------

st.title("Hierarchical Clustering App")

st.header("1. Dataset Selection")

df = None

dataset_files = [
    file for file in os.listdir(RAW_DIR)
    if file.endswith(".csv")
]

if dataset_files:

    selected_dataset = st.selectbox(
        "Choose Existing Dataset",
        dataset_files
    )

    dataset_path = os.path.join(
        RAW_DIR,
        selected_dataset
    )

    df = pd.read_csv(dataset_path)

uploaded_file = st.file_uploader(
    "Or Upload CSV File",
    type=["csv"]
)

if uploaded_file is not None:

    df = pd.read_csv(uploaded_file)

    uploaded_path = os.path.join(
        RAW_DIR,
        "uploaded_dataset.csv"
    )

    df.to_csv(
        uploaded_path,
        index=False
    )

    st.success(
        "Dataset uploaded and saved!"
    )


# --------------------------------------------------
# DATA PREVIEW
# --------------------------------------------------

if df is not None:

    st.header("2. Dataset Preview")

    st.dataframe(df.head(), use_container_width=True)

    st.markdown(
        f"**Shape:** `{df.shape[0]} rows × {df.shape[1]} cols`"
    )

    st.markdown(
        "**Columns:** " + " · ".join([f"`{c}`" for c in df.columns])
    )


    # --------------------------------------------------
    # FEATURE SELECTION
    # --------------------------------------------------

    st.header("3. Select Numerical Features")

    numeric_columns = df.select_dtypes(
        include=np.number
    ).columns.tolist()

    selected_features = st.multiselect(
        "Choose Features",
        numeric_columns,
        default=numeric_columns[:2]
    )

    if len(selected_features) >= 2:

        X = df[selected_features]


        # --------------------------------------------------
        # PREPROCESSING
        # --------------------------------------------------

        st.header("4. Preprocessing")

        scaling = st.checkbox(
            "Apply Feature Scaling",
            value=True
        )

        if scaling:

            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X)
            st.success("Scaling Applied Successfully")

        else:

            X_scaled = X.values
            st.info("Scaling Not Applied")


        # --------------------------------------------------
        # MODEL PARAMETERS
        # --------------------------------------------------

        st.header(
            "5. Apply Hierarchical Clustering"
        )

        n_clusters = st.slider(
            "Select Number of Clusters",
            min_value=2,
            max_value=10,
            value=3
        )

        linkage_method = st.selectbox(
            "Select Linkage Method",
            ["ward", "complete", "average", "single"]
        )

        if st.button("Run Hierarchical Clustering"):

            model = AgglomerativeClustering(
                n_clusters=n_clusters,
                linkage=linkage_method
            )

            clusters = model.fit_predict(X_scaled)
            df["Cluster"] = clusters


            # --------------------------------------------------
            # RESULTS
            # --------------------------------------------------

            st.header("6. Results")

            st.markdown("**Clustered Dataset**")
            st.dataframe(df.head(), use_container_width=True)


            # --------------------------------------------------
            # VISUALIZATION — Moonlight Silver palette
            # --------------------------------------------------

            st.header("7. Visualization")

            MOON_PALETTE = [
                "#8ba4d4",  # blue-pale
                "#b0c4de",  # shimmer
                "#7ab897",  # sage green
                "#c4aa6a",  # warm gold
                "#a89bd4",  # lavender
                "#6b9eb8",  # steel blue
                "#c8cfe8",  # silver
                "#9db8a0",  # muted sage
                "#a8b8e8",  # aurora
                "#7a9abf",  # slate blue
            ]

            # — Scatter plot —
            fig, ax = plt.subplots(figsize=(8, 5))
            fig.patch.set_facecolor("#0d0e14")
            ax.set_facecolor("#111318")

            point_colors = [
                MOON_PALETTE[c % len(MOON_PALETTE)]
                for c in clusters
            ]

            ax.scatter(
                X_scaled[:, 0],
                X_scaled[:, 1],
                c=point_colors,
                alpha=0.82,
                edgecolors=(0, 0, 0, 0.3),
                linewidths=0.4,
                s=55,
                zorder=2
            )

            ax.set_xlabel(
                selected_features[0],
                color="#c8cfe8", fontsize=11
            )

            ax.set_ylabel(
                selected_features[1],
                color="#c8cfe8", fontsize=11
            )

            ax.set_title(
                "Hierarchical Clustering",
                color="#d4deff",
                fontsize=14,
                fontweight="bold",
                pad=12
            )

            ax.tick_params(colors="#6b7394")
            for spine in ax.spines.values():
                spine.set_edgecolor("#2e3347")

            ax.grid(
                color="#1f2330",
                linestyle="--",
                linewidth=0.5,
                alpha=0.8
            )

            st.pyplot(fig)


            # — Dendrogram —
            st.subheader("Dendrogram")

            fig2, ax2 = plt.subplots(figsize=(10, 5))
            fig2.patch.set_facecolor("#0d0e14")
            ax2.set_facecolor("#111318")

            linked = linkage(X_scaled, method=linkage_method)

            dendrogram(
                linked,
                ax=ax2,
                color_threshold=0,
                above_threshold_color="#8ba4d4",
                link_color_func=lambda k: MOON_PALETTE[k % len(MOON_PALETTE)]
            )

            ax2.set_title(
                "Hierarchical Dendrogram",
                color="#d4deff",
                fontsize=14,
                fontweight="bold",
                pad=12
            )

            ax2.tick_params(colors="#6b7394")
            ax2.set_xlabel("Sample Index", color="#c8cfe8", fontsize=10)
            ax2.set_ylabel("Distance",     color="#c8cfe8", fontsize=10)

            for spine in ax2.spines.values():
                spine.set_edgecolor("#2e3347")

            ax2.grid(
                color="#1f2330",
                linestyle="--",
                linewidth=0.4,
                alpha=0.7
            )

            st.pyplot(fig2)


            # --------------------------------------------------
            # SAVE CLEANED DATA
            # --------------------------------------------------

            cleaned_path = os.path.join(
                CLEANED_DIR,
                "cleaned_dataset.csv"
            )

            df.to_csv(cleaned_path, index=False)
            st.success("Cleaned dataset saved!")


            # --------------------------------------------------
            # CONCLUSION
            # --------------------------------------------------

            st.header("8. Conclusion")

            st.markdown(
                f"Hierarchical clustering successfully created "
                f"**{n_clusters} clusters** using **{linkage_method}** linkage."
            )


            # --------------------------------------------------
            # SAVE MODEL
            # --------------------------------------------------

            st.header("9. Save Model")

            model_path = os.path.join(
                MODEL_DIR,
                "hierarchical_model.pkl"
            )

            joblib.dump(model, model_path)
            st.success("Model Saved Successfully!")

            with open(model_path, "rb") as file:

                st.download_button(
                    label="Download Model",
                    data=file,
                    file_name="hierarchical_model.pkl",
                    mime="application/octet-stream"
                )

    else:

        st.warning(
            "Please select at least "
            "2 numerical features."
        )