"""
VibeSort – AI-Powered Music Genre Classifier
Streamlit App
"""

import os
import io
import time
import pickle
import tempfile
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="VibeSort",
    page_icon="🎵",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Imports from project ───────────────────────────────────────────────────────
from features import extract_features, extract_from_file, FEATURE_NAMES
from model_train import train_and_evaluate, generate_synthetic_dataset, GENRES

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Syne:wght@400;600;800&display=swap');

:root {
    --bg: #0a0a0f;
    --card: #13131c;
    --border: #2a2a3d;
    --accent: #7c5cfc;
    --accent2: #fc5c7d;
    --text: #e8e8f0;
    --muted: #6b6b8a;
    --green: #5cfca3;
}

html, body, [class*="css"] {
    font-family: 'Syne', sans-serif;
    background-color: var(--bg);
    color: var(--text);
}

.main { background: var(--bg); }

/* Header */
.vibesort-header {
    background: linear-gradient(135deg, #1a0a2e 0%, #0d1117 50%, #0a1628 100%);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 2rem 2.5rem;
    margin-bottom: 2rem;
    position: relative;
    overflow: hidden;
}
.vibesort-header::before {
    content: '';
    position: absolute;
    top: -50%;
    left: -50%;
    width: 200%;
    height: 200%;
    background: radial-gradient(circle at 30% 40%, rgba(124,92,252,0.12) 0%, transparent 50%),
                radial-gradient(circle at 70% 60%, rgba(252,92,125,0.08) 0%, transparent 50%);
    pointer-events: none;
}
.vibesort-title {
    font-size: 3rem;
    font-weight: 800;
    letter-spacing: -1px;
    background: linear-gradient(90deg, #7c5cfc, #fc5c7d, #5cfca3);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin: 0;
    line-height: 1;
}
.vibesort-sub {
    font-family: 'Space Mono', monospace;
    color: var(--muted);
    font-size: 0.85rem;
    margin-top: 0.5rem;
    letter-spacing: 0.05em;
}

/* Metric cards */
.metric-grid { display: flex; gap: 1rem; margin-bottom: 1.5rem; flex-wrap: wrap; }
.metric-card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 1.2rem 1.5rem;
    flex: 1;
    min-width: 150px;
}
.metric-label {
    font-family: 'Space Mono', monospace;
    font-size: 0.7rem;
    color: var(--muted);
    text-transform: uppercase;
    letter-spacing: 0.1em;
    margin-bottom: 0.4rem;
}
.metric-value {
    font-size: 1.8rem;
    font-weight: 800;
    color: var(--accent);
}
.metric-sub {
    font-size: 0.75rem;
    color: var(--muted);
    margin-top: 0.2rem;
}

/* Genre badge */
.genre-badge {
    display: inline-block;
    background: linear-gradient(135deg, var(--accent), var(--accent2));
    color: white;
    font-weight: 700;
    font-size: 1.4rem;
    padding: 0.6rem 1.4rem;
    border-radius: 50px;
    letter-spacing: 0.05em;
    text-transform: uppercase;
}

/* Probability bars */
.prob-row {
    display: flex;
    align-items: center;
    gap: 0.8rem;
    margin-bottom: 0.5rem;
}
.prob-label {
    font-family: 'Space Mono', monospace;
    font-size: 0.8rem;
    color: var(--text);
    width: 90px;
    text-transform: uppercase;
}
.prob-bar-bg {
    flex: 1;
    height: 8px;
    background: var(--border);
    border-radius: 4px;
    overflow: hidden;
}
.prob-bar-fill {
    height: 100%;
    border-radius: 4px;
    transition: width 0.6s ease;
}
.prob-pct {
    font-family: 'Space Mono', monospace;
    font-size: 0.75rem;
    color: var(--muted);
    width: 45px;
    text-align: right;
}

/* Section label */
.section-label {
    font-family: 'Space Mono', monospace;
    font-size: 0.7rem;
    color: var(--accent);
    text-transform: uppercase;
    letter-spacing: 0.2em;
    margin-bottom: 0.8rem;
    display: flex;
    align-items: center;
    gap: 0.5rem;
}
.section-label::before {
    content: '//';
    color: var(--muted);
}

/* Stleft panel */
[data-testid="stSidebar"] {
    background: var(--card) !important;
    border-right: 1px solid var(--border) !important;
}
[data-testid="stSidebar"] .stMarkdown { color: var(--text); }

/* Override streamlit buttons */
.stButton > button {
    background: linear-gradient(135deg, var(--accent), var(--accent2)) !important;
    color: white !important;
    border: none !important;
    border-radius: 8px !important;
    font-family: 'Space Mono', monospace !important;
    font-weight: 700 !important;
    letter-spacing: 0.05em !important;
    padding: 0.6rem 1.5rem !important;
}

/* Tab styling */
.stTabs [data-baseweb="tab-list"] {
    background: var(--card);
    border-radius: 8px;
    border: 1px solid var(--border);
    gap: 0;
    padding: 4px;
}
.stTabs [data-baseweb="tab"] {
    font-family: 'Space Mono', monospace;
    font-size: 0.8rem;
    border-radius: 6px;
    color: var(--muted) !important;
}
.stTabs [aria-selected="true"] {
    background: var(--accent) !important;
    color: white !important;
}

/* Info box */
.info-box {
    background: rgba(124,92,252,0.08);
    border: 1px solid rgba(124,92,252,0.3);
    border-radius: 10px;
    padding: 1rem 1.2rem;
    margin-bottom: 1rem;
}

/* Hide streamlit chrome */
#MainMenu { visibility: hidden; }
footer { visibility: hidden; }
header { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

# ── Session state initialisation ───────────────────────────────────────────────
if "model_results" not in st.session_state:
    st.session_state.model_results = None
if "prediction" not in st.session_state:
    st.session_state.prediction = None


# ══════════════════════════════════════════════════════════════════════════════
# Helper functions
# ══════════════════════════════════════════════════════════════════════════════

GENRE_COLORS = {
    "blues":     "#4a9eff",
    "classical": "#a78bfa",
    "country":   "#fbbf24",
    "disco":     "#f472b6",
    "hiphop":    "#f97316",
    "jazz":      "#34d399",
    "metal":     "#ef4444",
    "pop":       "#ec4899",
    "reggae":    "#10b981",
    "rock":      "#8b5cf6",
}

GENRE_EMOJI = {
    "blues":"🎸", "classical":"🎻", "country":"🤠", "disco":"🪩",
    "hiphop":"🎤", "jazz":"🎷", "metal":"🤘", "pop":"⭐",
    "reggae":"🌿", "rock":"🔥",
}


def make_confusion_matrix_fig(cm, labels):
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    fig = go.Figure(go.Heatmap(
        z=cm_norm,
        x=labels,
        y=labels,
        colorscale=[[0,"#0a0a0f"],[0.5,"#3d1f6e"],[1,"#7c5cfc"]],
        text=cm,
        texttemplate="%{text}",
        textfont={"size": 11, "family": "Space Mono"},
        showscale=True,
        colorbar=dict(
            title="Norm.",
            titlefont=dict(color="#6b6b8a", size=11),
            tickfont=dict(color="#6b6b8a", size=10),
        ),
        hovertemplate="True: %{y}<br>Pred: %{x}<br>Count: %{text}<extra></extra>",
    ))
    fig.update_layout(
        paper_bgcolor="#0a0a0f",
        plot_bgcolor="#0a0a0f",
        font=dict(family="Space Mono", color="#e8e8f0"),
        xaxis=dict(title="Predicted", tickfont=dict(size=11), gridcolor="#2a2a3d"),
        yaxis=dict(title="True Label", tickfont=dict(size=11), gridcolor="#2a2a3d"),
        margin=dict(l=80, r=20, t=20, b=80),
        height=440,
    )
    return fig


def make_feature_importance_fig(importances, feature_names, top_n=20):
    idx = np.argsort(importances)[::-1][:top_n]
    feats = [feature_names[i] for i in idx]
    vals  = importances[idx]
    colors = [f"rgba(124,92,252,{0.4 + 0.6*v/vals.max()})" for v in vals]

    fig = go.Figure(go.Bar(
        x=vals[::-1],
        y=feats[::-1],
        orientation="h",
        marker_color=colors[::-1],
        hovertemplate="%{y}: %{x:.4f}<extra></extra>",
    ))
    fig.update_layout(
        paper_bgcolor="#0a0a0f",
        plot_bgcolor="#0a0a0f",
        font=dict(family="Space Mono", color="#e8e8f0", size=10),
        xaxis=dict(title="Importance", gridcolor="#2a2a3d", tickfont=dict(size=10)),
        yaxis=dict(gridcolor="#2a2a3d", tickfont=dict(size=10)),
        margin=dict(l=160, r=20, t=10, b=50),
        height=540,
    )
    return fig


def make_cv_fig(cv_scores):
    rounds = [f"Fold {i+1}" for i in range(len(cv_scores))]
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=rounds,
        y=cv_scores,
        marker_color=["#7c5cfc" if v == cv_scores.max() else "#3d1f6e" for v in cv_scores],
        text=[f"{v:.3f}" for v in cv_scores],
        textposition="outside",
        textfont=dict(family="Space Mono", size=11, color="#e8e8f0"),
        hovertemplate="%{x}: %{y:.3f}<extra></extra>",
    ))
    fig.add_hline(y=cv_scores.mean(), line_dash="dot", line_color="#fc5c7d",
                  annotation_text=f"Mean: {cv_scores.mean():.3f}",
                  annotation_font=dict(color="#fc5c7d", family="Space Mono", size=11))
    fig.update_layout(
        paper_bgcolor="#0a0a0f",
        plot_bgcolor="#0a0a0f",
        font=dict(family="Space Mono", color="#e8e8f0"),
        xaxis=dict(gridcolor="#2a2a3d"),
        yaxis=dict(title="Accuracy", gridcolor="#2a2a3d", range=[0.5, 1.0]),
        margin=dict(l=60, r=20, t=20, b=50),
        height=280,
        showlegend=False,
    )
    return fig


def make_per_class_fig(report):
    genres = [g for g in GENRES if g in report]
    precision = [report[g]["precision"] for g in genres]
    recall    = [report[g]["recall"]    for g in genres]
    f1        = [report[g]["f1-score"]  for g in genres]

    fig = go.Figure()
    for name, vals, color in [
        ("Precision", precision, "#7c5cfc"),
        ("Recall",    recall,    "#fc5c7d"),
        ("F1-Score",  f1,        "#5cfca3"),
    ]:
        fig.add_trace(go.Bar(
            name=name, x=genres, y=vals,
            marker_color=color,
            hovertemplate=f"{name}: %{{y:.3f}}<extra></extra>",
        ))
    fig.update_layout(
        paper_bgcolor="#0a0a0f",
        plot_bgcolor="#0a0a0f",
        font=dict(family="Space Mono", color="#e8e8f0", size=10),
        barmode="group",
        xaxis=dict(gridcolor="#2a2a3d"),
        yaxis=dict(title="Score", gridcolor="#2a2a3d", range=[0, 1.05]),
        legend=dict(bgcolor="#13131c", bordercolor="#2a2a3d", font=dict(size=11)),
        margin=dict(l=60, r=20, t=20, b=60),
        height=320,
    )
    return fig


def make_radar_fig(proba_dict):
    genres = list(proba_dict.keys())
    probs  = list(proba_dict.values())
    # close the loop
    fig = go.Figure(go.Scatterpolar(
        r=probs + [probs[0]],
        theta=genres + [genres[0]],
        fill="toself",
        fillcolor="rgba(124,92,252,0.2)",
        line=dict(color="#7c5cfc", width=2),
        marker=dict(color="#fc5c7d", size=6),
    ))
    fig.update_layout(
        paper_bgcolor="#0a0a0f",
        polar=dict(
            bgcolor="#13131c",
            radialaxis=dict(visible=True, range=[0,1],
                            gridcolor="#2a2a3d", tickfont=dict(size=9, color="#6b6b8a")),
            angularaxis=dict(gridcolor="#2a2a3d",
                             tickfont=dict(size=10, color="#e8e8f0", family="Space Mono")),
        ),
        font=dict(family="Space Mono", color="#e8e8f0"),
        margin=dict(l=40, r=40, t=30, b=30),
        height=320,
        showlegend=False,
    )
    return fig


def render_probability_bars(proba_dict):
    sorted_items = sorted(proba_dict.items(), key=lambda x: x[1], reverse=True)
    bars_html = ""
    for genre, prob in sorted_items:
        color = GENRE_COLORS.get(genre, "#7c5cfc")
        pct = prob * 100
        emoji = GENRE_EMOJI.get(genre, "🎵")
        bars_html += f"""
        <div class="prob-row">
            <span class="prob-label">{emoji} {genre}</span>
            <div class="prob-bar-bg">
                <div class="prob-bar-fill" style="width:{pct:.1f}%; background:{color};"></div>
            </div>
            <span class="prob-pct">{pct:.1f}%</span>
        </div>"""
    return bars_html


def extract_features_from_upload(uploaded_file):
    """Save uploaded file to temp path and extract features."""
    suffix = "." + uploaded_file.name.split(".")[-1]
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as f:
        f.write(uploaded_file.read())
        tmp_path = f.name
    try:
        feats = extract_from_file(tmp_path)
    finally:
        os.unlink(tmp_path)
    return feats


def download_youtube_audio(url):
    """Download audio from YouTube using yt-dlp, return temp path."""
    import subprocess
    tmp_dir = tempfile.mkdtemp()
    out_tmpl = os.path.join(tmp_dir, "audio.%(ext)s")
    cmd = [
        "yt-dlp",
        "-x", "--audio-format", "mp3",
        "--audio-quality", "5",
        "-o", out_tmpl,
        "--no-playlist",
        "--max-filesize", "50m",
        url,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    if result.returncode != 0:
        raise RuntimeError(result.stderr[-500:])
    # Find the downloaded file
    for fn in os.listdir(tmp_dir):
        if fn.startswith("audio"):
            return os.path.join(tmp_dir, fn)
    raise FileNotFoundError("yt-dlp did not produce a file.")


# ══════════════════════════════════════════════════════════════════════════════
# Sidebar
# ══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("""
    <div style="padding:1rem 0;">
        <div style="font-family:'Space Mono',monospace;font-size:0.7rem;color:#6b6b8a;
                    text-transform:uppercase;letter-spacing:0.2em;margin-bottom:0.5rem;">
            // VIBESORT
        </div>
        <div style="font-size:1.3rem;font-weight:800;color:#e8e8f0;">
            Model Control
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    st.markdown("**Model Settings**")
    n_estimators = st.slider("Trees (n_estimators)", 50, 500, 200, 50)
    max_depth    = st.select_slider("Max depth", options=["None",5,10,15,20,30], value="None")
    n_per_genre  = st.slider("Samples per genre", 100, 500, 300, 50)

    train_btn = st.button("🚀 Train Model", use_container_width=True)

    st.divider()
    st.markdown("**Supported Genres**")
    for g in GENRES:
        st.markdown(f"{GENRE_EMOJI[g]} `{g}`")

    st.divider()
    st.markdown("""
    <div style="font-family:'Space Mono',monospace;font-size:0.65rem;color:#6b6b8a;">
    FEATURES EXTRACTED<br>
    ─────────────────<br>
    • MFCCs (10 coefficients)<br>
    • Spectral Centroid<br>
    • Spectral Rolloff<br>
    • Spectral Bandwidth<br>
    • Spectral Contrast<br>
    • Chroma Features<br>
    • Zero Crossing Rate<br>
    • RMS Energy<br>
    • Tempo (BPM)<br>
    • Harmonic / Percussive<br>
    • Onset Strength
    </div>
    """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# Header
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<div class="vibesort-header">
    <h1 class="vibesort-title">VibeSort</h1>
    <div class="vibesort-sub">AI-POWERED MUSIC GENRE CLASSIFIER • RANDOM FOREST • 10 GENRES</div>
    <div style="margin-top:1rem;font-size:0.9rem;color:#9999bb;">
        Extract deep audio features · Train a Random Forest model · Classify songs in real-time
    </div>
</div>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# Train on button press or if no model yet
# ══════════════════════════════════════════════════════════════════════════════
if train_btn or st.session_state.model_results is None:
    with st.spinner("Training Random Forest on audio features..."):
        # Patch settings from sidebar
        import model_train as mt
        original_train = mt.train_and_evaluate

        def patched_train():
            X, y = generate_synthetic_dataset(n_per_genre=n_per_genre)
            from sklearn.model_selection import train_test_split, cross_val_score
            from sklearn.preprocessing import StandardScaler
            from sklearn.metrics import classification_report, confusion_matrix
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42, stratify=y
            )
            scaler = StandardScaler()
            X_train_s = scaler.fit_transform(X_train)
            X_test_s  = scaler.transform(X_test)

            md = None if max_depth == "None" else int(max_depth)
            from sklearn.ensemble import RandomForestClassifier
            clf = RandomForestClassifier(
                n_estimators=int(n_estimators),
                max_depth=md,
                min_samples_split=4,
                min_samples_leaf=2,
                max_features="sqrt",
                class_weight="balanced",
                random_state=42,
                n_jobs=-1,
            )
            clf.fit(X_train_s, y_train)
            cv_scores = cross_val_score(clf, X_train_s, y_train, cv=5, scoring="accuracy")
            y_pred = clf.predict(X_test_s)
            report = classification_report(y_test, y_pred, output_dict=True)
            cm = confusion_matrix(y_test, y_pred, labels=GENRES)
            return {
                "clf": clf, "scaler": scaler,
                "X_train": X_train_s, "X_test": X_test_s,
                "y_train": y_train, "y_test": y_test, "y_pred": y_pred,
                "cv_scores": cv_scores, "report": report, "cm": cm,
                "feature_importances": clf.feature_importances_,
                "test_accuracy": report["accuracy"],
            }

        st.session_state.model_results = patched_train()
    st.success(f"✅ Model trained! Test accuracy: {st.session_state.model_results['test_accuracy']:.1%}")

res = st.session_state.model_results

# ══════════════════════════════════════════════════════════════════════════════
# Metric cards
# ══════════════════════════════════════════════════════════════════════════════
cv = res["cv_scores"]
report = res["report"]
macro_f1 = report["macro avg"]["f1-score"]
best_genre = max([g for g in GENRES if g in report], key=lambda g: report[g]["f1-score"])

st.markdown(f"""
<div class="metric-grid">
    <div class="metric-card">
        <div class="metric-label">Test Accuracy</div>
        <div class="metric-value">{res['test_accuracy']:.1%}</div>
        <div class="metric-sub">Hold-out set</div>
    </div>
    <div class="metric-card">
        <div class="metric-label">CV Mean ± Std</div>
        <div class="metric-value">{cv.mean():.1%}</div>
        <div class="metric-sub">± {cv.std():.3f} over 5 folds</div>
    </div>
    <div class="metric-card">
        <div class="metric-label">Macro F1</div>
        <div class="metric-value">{macro_f1:.1%}</div>
        <div class="metric-sub">Balanced across genres</div>
    </div>
    <div class="metric-card">
        <div class="metric-label">Best Genre</div>
        <div class="metric-value" style="font-size:1.3rem;">{GENRE_EMOJI[best_genre]} {best_genre.title()}</div>
        <div class="metric-sub">F1: {report[best_genre]['f1-score']:.1%}</div>
    </div>
    <div class="metric-card">
        <div class="metric-label">Features</div>
        <div class="metric-value">{len(FEATURE_NAMES)}</div>
        <div class="metric-sub">Audio descriptors</div>
    </div>
    <div class="metric-card">
        <div class="metric-label">Trees</div>
        <div class="metric-value">{n_estimators}</div>
        <div class="metric-sub">Random Forest</div>
    </div>
</div>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# Main Tabs
# ══════════════════════════════════════════════════════════════════════════════
tab1, tab2, tab3, tab4 = st.tabs(["🎵 Classify Song", "📊 Model Performance", "🔍 Feature Analysis", "📋 Per-Class Report"])

# ─────────────────────────────────────────────────────────────────
# TAB 1: Classify
# ─────────────────────────────────────────────────────────────────
with tab1:
    col_a, col_b = st.columns([1.1, 1], gap="large")

    with col_a:
        st.markdown('<div class="section-label">INPUT SOURCE</div>', unsafe_allow_html=True)

        input_mode = st.radio(
            "Choose input mode",
            ["📁 Upload Audio File", "🔗 YouTube URL"],
            horizontal=True,
            label_visibility="collapsed",
        )

        feats = None

        if input_mode == "📁 Upload Audio File":
            uploaded = st.file_uploader(
                "Drop an audio file",
                type=["mp3","wav","ogg","flac","m4a","aac"],
                label_visibility="collapsed",
            )
            if uploaded:
                st.audio(uploaded)
                with st.spinner("Extracting audio features..."):
                    try:
                        feats = extract_features_from_upload(uploaded)
                        st.success("✅ Features extracted successfully")
                    except Exception as e:
                        st.error(f"Feature extraction failed: {e}")

        else:
            yt_url = st.text_input(
                "YouTube URL",
                placeholder="https://www.youtube.com/watch?v=...",
                label_visibility="collapsed",
            )
            if yt_url and st.button("🎬 Download & Analyze"):
                with st.spinner("Downloading audio from YouTube..."):
                    try:
                        tmp_path = download_youtube_audio(yt_url)
                        st.success("✅ Audio downloaded")
                        with st.spinner("Extracting features..."):
                            feats = extract_from_file(tmp_path)
                        os.unlink(tmp_path)
                        st.success("✅ Features extracted")
                    except Exception as e:
                        st.error(f"Error: {e}")

        if feats is not None:
            # Store & predict
            clf    = res["clf"]
            scaler = res["scaler"]
            feats_s = scaler.transform(feats.reshape(1, -1))
            pred_label = clf.predict(feats_s)[0]
            pred_proba = clf.predict_proba(feats_s)[0]
            proba_dict = dict(zip(clf.classes_, pred_proba))
            st.session_state.prediction = {
                "label": pred_label,
                "proba": proba_dict,
                "feats": feats,
            }

        # Demo classify button
        st.markdown("---")
        st.markdown('<div class="section-label">DEMO MODE</div>', unsafe_allow_html=True)
        demo_genre = st.selectbox("Simulate a genre", GENRES, label_visibility="collapsed")
        if st.button("🎲 Demo Classify"):
            from model_train import generate_synthetic_dataset
            X_demo, y_demo = generate_synthetic_dataset(n_per_genre=5, noise_scale=0.6, seed=int(time.time()))
            idx = list(GENRES).index(demo_genre)
            demo_feats = X_demo[idx * 5]
            clf    = res["clf"]
            scaler = res["scaler"]
            feats_s = scaler.transform(demo_feats.reshape(1, -1))
            pred_label = clf.predict(feats_s)[0]
            pred_proba = clf.predict_proba(feats_s)[0]
            proba_dict = dict(zip(clf.classes_, pred_proba))
            st.session_state.prediction = {
                "label": pred_label,
                "proba": proba_dict,
                "feats": demo_feats,
                "demo_true": demo_genre,
            }

    with col_b:
        st.markdown('<div class="section-label">PREDICTION</div>', unsafe_allow_html=True)

        if st.session_state.prediction:
            pred = st.session_state.prediction
            label = pred["label"]
            proba = pred["proba"]

            st.markdown(f"""
            <div class="info-box" style="text-align:center;padding:1.5rem;">
                <div style="font-family:'Space Mono',monospace;font-size:0.7rem;
                            color:#6b6b8a;letter-spacing:0.2em;margin-bottom:0.8rem;">
                    DETECTED GENRE
                </div>
                <div style="font-size:2.5rem;margin-bottom:0.5rem;">{GENRE_EMOJI[label]}</div>
                <span class="genre-badge">{label}</span>
                <div style="margin-top:1rem;font-size:0.85rem;color:#9999bb;">
                    Confidence: {proba[label]:.1%}
                </div>
            </div>
            """, unsafe_allow_html=True)

            if "demo_true" in pred:
                true_g = pred["demo_true"]
                icon = "✅" if true_g == label else "❌"
                st.markdown(f'<div style="text-align:center;font-family:Space Mono,monospace;'
                           f'font-size:0.8rem;color:#6b6b8a;margin-top:0.5rem;">'
                           f'{icon} True: <b>{true_g}</b></div>', unsafe_allow_html=True)

            st.markdown('<br><div class="section-label">GENRE PROBABILITIES</div>', unsafe_allow_html=True)
            st.markdown(render_probability_bars(proba), unsafe_allow_html=True)

            st.markdown('<br>', unsafe_allow_html=True)
            st.plotly_chart(make_radar_fig(proba), use_container_width=True, config={"displayModeBar": False})

        else:
            st.markdown("""
            <div class="info-box" style="text-align:center;padding:2rem;color:#6b6b8a;">
                <div style="font-size:3rem;margin-bottom:1rem;">🎵</div>
                <div style="font-family:'Space Mono',monospace;font-size:0.85rem;">
                    Upload a song or use Demo Mode<br>to see genre predictions
                </div>
            </div>
            """, unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────
# TAB 2: Model Performance
# ─────────────────────────────────────────────────────────────────
with tab2:
    col_a, col_b = st.columns(2, gap="large")

    with col_a:
        st.markdown('<div class="section-label">CONFUSION MATRIX</div>', unsafe_allow_html=True)
        st.plotly_chart(
            make_confusion_matrix_fig(res["cm"], GENRES),
            use_container_width=True,
            config={"displayModeBar": False},
        )

    with col_b:
        st.markdown('<div class="section-label">CROSS-VALIDATION SCORES</div>', unsafe_allow_html=True)
        st.plotly_chart(
            make_cv_fig(res["cv_scores"]),
            use_container_width=True,
            config={"displayModeBar": False},
        )

        st.markdown('<br><div class="section-label">PER-CLASS METRICS</div>', unsafe_allow_html=True)
        st.plotly_chart(
            make_per_class_fig(res["report"]),
            use_container_width=True,
            config={"displayModeBar": False},
        )

# ─────────────────────────────────────────────────────────────────
# TAB 3: Feature Importance
# ─────────────────────────────────────────────────────────────────
with tab3:
    st.markdown('<div class="section-label">TOP FEATURE IMPORTANCES (RF GINI)</div>', unsafe_allow_html=True)
    st.plotly_chart(
        make_feature_importance_fig(res["feature_importances"], FEATURE_NAMES, top_n=20),
        use_container_width=True,
        config={"displayModeBar": False},
    )

    # Distribution of top 3 features across genres
    st.markdown('<div class="section-label">FEATURE DISTRIBUTION ACROSS GENRES</div>', unsafe_allow_html=True)

    top3_idx = np.argsort(res["feature_importances"])[::-1][:3]
    top3_names = [FEATURE_NAMES[i] for i in top3_idx]

    X_raw, y_raw = generate_synthetic_dataset(n_per_genre=80, seed=7)
    df_viz = pd.DataFrame(X_raw, columns=FEATURE_NAMES)
    df_viz["genre"] = y_raw

    cols3 = st.columns(3)
    for ci, (feat_name, col) in enumerate(zip(top3_names, cols3)):
        with col:
            fig = px.box(
                df_viz, x="genre", y=feat_name,
                color="genre",
                color_discrete_map=GENRE_COLORS,
                template="plotly_dark",
            )
            fig.update_layout(
                paper_bgcolor="#0a0a0f",
                plot_bgcolor="#13131c",
                font=dict(family="Space Mono", size=9),
                showlegend=False,
                margin=dict(l=40, r=10, t=30, b=60),
                height=260,
                title=dict(text=feat_name, font=dict(size=11, color="#9999bb")),
                xaxis=dict(tickangle=-40, tickfont=dict(size=8)),
            )
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

# ─────────────────────────────────────────────────────────────────
# TAB 4: Per-Class Report
# ─────────────────────────────────────────────────────────────────
with tab4:
    st.markdown('<div class="section-label">CLASSIFICATION REPORT</div>', unsafe_allow_html=True)

    rows = []
    for g in GENRES:
        if g in report:
            r = report[g]
            rows.append({
                "Genre": f"{GENRE_EMOJI[g]} {g.title()}",
                "Precision": f"{r['precision']:.3f}",
                "Recall": f"{r['recall']:.3f}",
                "F1-Score": f"{r['f1-score']:.3f}",
                "Support": int(r["support"]),
            })
    df_rep = pd.DataFrame(rows)

    # Style the dataframe
    st.dataframe(
        df_rep,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Genre": st.column_config.TextColumn("Genre", width="medium"),
            "Precision": st.column_config.TextColumn("Precision"),
            "Recall": st.column_config.TextColumn("Recall"),
            "F1-Score": st.column_config.TextColumn("F1-Score"),
            "Support": st.column_config.NumberColumn("Support"),
        },
    )

    st.markdown('<br><div class="section-label">AGGREGATE STATISTICS</div>', unsafe_allow_html=True)
    agg_cols = st.columns(3)
    for col, avg_type in zip(agg_cols, ["macro avg", "weighted avg", "accuracy"]):
        with col:
            if avg_type == "accuracy":
                val = f"{report['accuracy']:.3f}"
                label = "Overall Accuracy"
                sub = f"{int(report['macro avg']['support'] * 1)}"
            else:
                r = report[avg_type]
                val = f"{r['f1-score']:.3f}"
                label = avg_type.title() + " F1"
                sub = f"P: {r['precision']:.3f}  R: {r['recall']:.3f}"
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">{label}</div>
                <div class="metric-value" style="font-size:1.5rem;">{val}</div>
                <div class="metric-sub">{sub}</div>
            </div>
            """, unsafe_allow_html=True)

    # Tree structure insight
    st.markdown('<br><div class="section-label">FOREST COMPOSITION</div>', unsafe_allow_html=True)
    clf = res["clf"]
    depths = [e.tree_.max_depth for e in clf.estimators_]
    nodes  = [e.tree_.node_count for e in clf.estimators_]

    fig_forest = make_subplots(rows=1, cols=2,
        subplot_titles=["Tree Depth Distribution", "Node Count Distribution"])
    fig_forest.add_trace(
        go.Histogram(x=depths, nbinsx=20, marker_color="#7c5cfc", name="Depth"), row=1, col=1)
    fig_forest.add_trace(
        go.Histogram(x=nodes, nbinsx=20, marker_color="#fc5c7d", name="Nodes"), row=1, col=2)
    fig_forest.update_layout(
        paper_bgcolor="#0a0a0f",
        plot_bgcolor="#13131c",
        font=dict(family="Space Mono", color="#e8e8f0", size=10),
        showlegend=False,
        height=250,
        margin=dict(l=40, r=20, t=40, b=40),
        bargap=0.05,
    )
    for ax in ["xaxis", "xaxis2", "yaxis", "yaxis2"]:
        fig_forest.update_layout(**{ax: dict(gridcolor="#2a2a3d")})
    st.plotly_chart(fig_forest, use_container_width=True, config={"displayModeBar": False})
