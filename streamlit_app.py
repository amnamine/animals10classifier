"""
Animals10 Classifier — Streamlit UI  (FIXED CLASS NAMES)
=========================================================
Run: streamlit run animals10_streamlit.py

The dataset folders are Italian. tf.keras sorts them alphabetically:
  idx 0→cane(dog)  1→cavallo(horse)  2→elefante(elephant)
      3→farfalla(butterfly)  4→gallina(chicken)  5→gatto(cat)
      6→mucca(cow)  7→pecora(sheep)  8→ragno(spider)  9→scoiattolo(squirrel)

Requires: tensorflow, pillow, numpy, streamlit
Model   : Hardcoded to 'animal.keras' (Must be in the same directory)
"""

import os
import numpy as np
import streamlit as st
from PIL import Image

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Animals10 Classifier",
    page_icon="🐾",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Class mapping — MUST match alphabetical Italian folder order ───────────────
ITALIAN_SORTED = [
    "cane",       # 0  → dog
    "cavallo",    # 1  → horse
    "elefante",   # 2  → elephant
    "farfalla",   # 3  → butterfly
    "gallina",    # 4  → chicken
    "gatto",      # 5  → cat
    "mucca",      # 6  → cow
    "pecora",     # 7  → sheep
    "ragno",      # 8  → spider
    "scoiattolo", # 9  → squirrel
]
IT_TO_EN = {
    "cane": "dog", "cavallo": "horse", "elefante": "elephant",
    "farfalla": "butterfly", "gallina": "chicken", "gatto": "cat",
    "mucca": "cow", "pecora": "sheep", "ragno": "spider",
    "scoiattolo": "squirrel",
}
CLASS_NAMES_IT = ITALIAN_SORTED
CLASS_NAMES_EN = [IT_TO_EN[it] for it in ITALIAN_SORTED]

EMOJI_MAP = {
    "dog": "🐶", "horse": "🐴", "elephant": "🐘", "butterfly": "🦋",
    "chicken": "🐔", "cat": "🐱", "cow": "🐄",
    "sheep": "🐑", "spider": "🕷️", "squirrel": "🐿️",
}
IMG_SIZE = (224, 224)

# ── Global CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap');
  html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
  .stApp { background: #0f0f1a; color: #eaeaea; }
  header[data-testid="stHeader"] { background: transparent; }
  [data-testid="stSidebar"] {
    background: #1a1a2e !important;
    border-right: 1px solid #2a2a4e;
  }
  .hero-title {
    font-size: 2.4rem; font-weight: 700;
    background: linear-gradient(135deg, #e94560, #4ecca3);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
  }
  .hero-sub { color: #8888aa; font-size: 0.9rem; margin-top: -10px; }

  .info-bar {
    background: #0a0a16; border: 1px solid #1e1e3e;
    border-radius: 8px; padding: 8px 14px;
    font-family: 'Courier New', monospace; font-size: 0.78rem;
    color: #556688; margin-bottom: 12px;
  }

  .card {
    background: #16213e; border-radius: 14px;
    padding: 20px 24px; margin-bottom: 16px;
    border: 1px solid #2a2a4e;
  }
  .metric-box {
    background: #16213e; border-radius: 14px;
    padding: 20px; text-align: center;
    border: 1px solid #2a2a4e; margin-bottom: 12px;
  }
  .metric-label { color: #8888aa; font-size: 0.78rem; text-transform: uppercase; letter-spacing:.1em; }
  .metric-value { color: #4ecca3; font-size: 2.2rem; font-weight: 700; }
  .metric-name  { color: #eaeaea; font-size: 1.2rem; font-weight: 700; }
  .metric-it    { color: #556688; font-size: 0.8rem; }

  .rank-row { display:flex; align-items:center; gap:10px; margin-bottom:8px; }
  .rank-label { color:#eaeaea; width:105px; font-size:.88rem; }
  .rank-it    { color:#556688; width:95px;  font-size:.78rem; font-family:monospace; }
  .rank-bar-bg  { flex:1; height:13px; background:#0d0d1e; border-radius:7px; overflow:hidden; }
  .rank-bar-fill{ height:100%; border-radius:7px; background:linear-gradient(90deg,#0f3460,#4ecca3); }
  .rank-pct  { color:#8888aa; font-size:.82rem; width:48px; text-align:right; }
  .rank-top .rank-bar-fill { background:linear-gradient(90deg,#e94560,#4ecca3); }
  .rank-top .rank-label    { color:#4ecca3; font-weight:700; }
  .rank-top .rank-pct      { color:#e94560; font-weight:700; }

  div[data-testid="stButton"] > button {
    background: linear-gradient(135deg,#e94560,#c73652) !important;
    color:white !important; border:none !important;
    border-radius:10px !important; font-weight:700 !important;
    font-size:1rem !important; height:48px !important;
    width:100% !important;
  }
  div[data-testid="stButton"]:nth-child(2) > button {
    background: linear-gradient(135deg,#0f3460,#1a5090) !important;
  }
  [data-testid="stImage"] img {
    border-radius:12px; border:2px solid #2a2a4e;
  }
  [data-testid="stFileUploader"] {
    background:#16213e !important;
    border:2px dashed #2a2a4e !important;
    border-radius:12px !important;
  }
  .legend-row { display:flex; gap:8px; flex-wrap:wrap; margin-top:4px; }
  .legend-pill {
    background:#16213e; border:1px solid #2a2a4e;
    border-radius:20px; padding:3px 10px;
    font-size:.78rem; color:#8888aa;
  }
  .legend-pill span { color:#eaeaea; }
</style>
""", unsafe_allow_html=True)

# ── Session state ──────────────────────────────────────────────────────────────
for k, v in [("model", None), ("result", None),
             ("reset_flag", False), ("upload_key", 0)]:
    if k not in st.session_state:
        st.session_state[k] = v

# ── Cached model loader ────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_model(path: str):
    import tensorflow as tf
    return tf.keras.models.load_model(path)

# ── Inference ─────────────────────────────────────────────────────────────────
def predict_image(img: Image.Image, model) -> np.ndarray:
    from tensorflow.keras.applications.resnet50 import preprocess_input
    arr = np.array(img.convert("RGB").resize(IMG_SIZE), dtype="float32")
    arr = preprocess_input(arr)
    return model.predict(np.expand_dims(arr, 0), verbose=0)[0]

# ── Header ─────────────────────────────────────────────────────────────────────
st.markdown('<h1 class="hero-title">🐾 Animals10 Classifier</h1>', unsafe_allow_html=True)
st.markdown('<p class="hero-sub">ResNet50 Transfer Learning · Italian dataset folders · 10 classes</p>',
            unsafe_allow_html=True)

# Mapping info bar
pills = "".join(
    f'<span class="legend-pill">[{i}] <span>{it}</span> → <b style="color:#4ecca3">{IT_TO_EN[it]}</b></span>'
    for i, it in enumerate(ITALIAN_SORTED)
)
st.markdown(f'<div class="info-bar">📂 Folder → Model index mapping (alphabetical Italian)<br>'
            f'<div class="legend-row">{pills}</div></div>', unsafe_allow_html=True)

st.divider()

# ── Sidebar & Background Loading ────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Model Status")
    
    # HARDCODED MODEL PATH HERE
    HARDCODED_MODEL = "animal.keras"
    
    if st.session_state.model is None:
        if os.path.exists(HARDCODED_MODEL):
            with st.spinner(f"Loading '{HARDCODED_MODEL}'..."):
                try:
                    st.session_state.model = load_model(HARDCODED_MODEL)
                    st.success(f"✅ Model loaded automatically!")
                except Exception as e:
                    st.error(f"❌ Failed to load model: {e}")
        else:
            st.error(f"❌ '{HARDCODED_MODEL}' not found in the current directory.")
    else:
         st.success(f"✅ Model '{HARDCODED_MODEL}' is ready!")

    st.markdown("---")
    st.markdown("### 📋 Class Map")
    st.markdown("Model output index → English")
    for i, (it, en) in enumerate(zip(CLASS_NAMES_IT, CLASS_NAMES_EN)):
        st.markdown(
            f"`[{i}]` **{EMOJI_MAP[en]} {en}** ← folder `{it}`"
        )

# ── Main layout ────────────────────────────────────────────────────────────────
col_l, col_r = st.columns([1, 1], gap="large")

with col_l:
    st.markdown("#### 🖼️ Image")

    if st.session_state.reset_flag:
        st.session_state.reset_flag = False
        st.session_state.upload_key += 1
        st.session_state.result = None

    uploaded = st.file_uploader(
        "Drop or browse an animal photo",
        type=["jpg", "jpeg", "png", "bmp", "webp"],
        key=f"uploader_{st.session_state.upload_key}",
        label_visibility="collapsed",
    )

    if uploaded:
        img = Image.open(uploaded).convert("RGB")
        st.image(img, use_container_width=True, caption=uploaded.name)

    b1, b2 = st.columns(2)
    with b1:
        predict_clicked = st.button("🔍  Predict", disabled=(uploaded is None))
    with b2:
        if st.button("🔄  Reset"):
            st.session_state.reset_flag = True
            st.rerun()

    if predict_clicked and uploaded:
        if st.session_state.model is None:
            st.error(f"⚠️ Cannot predict. The file '{HARDCODED_MODEL}' is missing or failed to load.")
        else:
            with st.spinner("Running inference…"):
                img = Image.open(uploaded).convert("RGB")
                preds = predict_image(img, st.session_state.model)
                st.session_state.result = preds
            st.rerun()

with col_r:
    st.markdown("#### 🎯 Results")

    if st.session_state.result is None:
        st.markdown("""
        <div class="card" style="text-align:center;padding:52px 24px;">
          <div style="font-size:3rem;">🤖</div>
          <div style="color:#8888aa;margin-top:10px;">
            Upload an image and hit <strong>Predict</strong>
          </div>
        </div>""", unsafe_allow_html=True)
    else:
        preds    = st.session_state.result
        top_idx  = int(np.argmax(preds))
        top_en   = CLASS_NAMES_EN[top_idx]
        top_it   = CLASS_NAMES_IT[top_idx]
        top_conf = preds[top_idx] * 100
        em       = EMOJI_MAP[top_en]

        # Hero card
        st.markdown(f"""
        <div class="metric-box">
          <div style="font-size:3.2rem;">{em}</div>
          <div class="metric-name">{top_en.upper()}</div>
          <div class="metric-it">folder: {top_it} &nbsp;·&nbsp; model index: {top_idx}</div>
          <div class="metric-value">{top_conf:.1f}%</div>
          <div class="metric-label">Confidence</div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("**Top-5 Probabilities**")
        for idx in np.argsort(preds)[::-1][:5]:
            en    = CLASS_NAMES_EN[idx]
            it    = CLASS_NAMES_IT[idx]
            conf  = preds[idx] * 100
            is_top = (idx == top_idx)
            row_cls = "rank-row rank-top" if is_top else "rank-row"
            fill = max(1, conf)
            st.markdown(f"""
            <div class="{row_cls}">
              <span class="rank-label">{EMOJI_MAP[en]} {en}</span>
              <span class="rank-it">({it})</span>
              <div class="rank-bar-bg">
                <div class="rank-bar-fill" style="width:{fill}%"></div>
              </div>
              <span class="rank-pct">{conf:.1f}%</span>
            </div>""", unsafe_allow_html=True)

        # All 10 in expander
        with st.expander("Show all 10 classes"):
            for idx in np.argsort(preds)[::-1]:
                en   = CLASS_NAMES_EN[idx]
                it   = CLASS_NAMES_IT[idx]
                conf = preds[idx] * 100
                st.markdown(
                    f"`[{idx}]` {EMOJI_MAP[en]} **{en}** *(folder: {it})* — `{conf:.2f}%`"
                )
                st.progress(float(conf) / 100)

# ── Footer ─────────────────────────────────────────────────────────────────────
st.divider()
st.markdown(
    "<p style='text-align:center;color:#222244;font-size:.8rem;'>"
    "Animals10 · ResNet50 · "
    "<a href='https://www.kaggle.com/datasets/alessiocorrado99/animals10' "
    "style='color:#4ecca3;'>Kaggle Dataset</a></p>",
    unsafe_allow_html=True,
)