import io
import time

import requests
import streamlit as st
from PIL import Image

# ── Config ────────────────────────────────────────────────────────────────────
API_URL = "http://localhost:8000/predict"
API_HEALTH = "http://localhost:8000/health"

st.set_page_config(
    page_title="Pawsight · Cat vs Dog",
    page_icon="🐾",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* ---------- global ---------- */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700;900&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

.block-container { padding-top: 2rem; max-width: 780px; }

/* ---------- header ---------- */
.paw-header {
    text-align: center;
    padding: 2rem 0 1rem;
}
.paw-header h1 {
    font-size: 3.2rem;
    font-weight: 900;
    letter-spacing: -1px;
    margin: 0;
    background: linear-gradient(135deg, #f97316, #ec4899);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.paw-header p {
    color: #6b7280;
    font-size: 1.05rem;
    margin-top: .4rem;
}

/* ---------- upload zone ---------- */
[data-testid="stFileUploader"] {
    border: 2px dashed #e5e7eb;
    border-radius: 16px;
    padding: 1rem;
    background: #fafafa;
    transition: border-color .2s;
}
[data-testid="stFileUploader"]:hover { border-color: #f97316; }

/* ---------- result card ---------- */
.result-card {
    border-radius: 20px;
    padding: 2rem 2rem 1.6rem;
    text-align: center;
    color: white;
    margin-top: .5rem;
    box-shadow: 0 8px 32px rgba(0,0,0,.15);
    animation: pop .35s cubic-bezier(.175,.885,.32,1.275);
}
.result-card.dog {
    background: linear-gradient(135deg, #f97316 0%, #ef4444 100%);
}
.result-card.cat {
    background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 100%);
}
.result-card .animal-emoji {
    font-size: 4rem;
    display: block;
    margin-bottom: .3rem;
    filter: drop-shadow(0 4px 8px rgba(0,0,0,.2));
}
.result-card .label {
    font-size: 2rem;
    font-weight: 900;
    letter-spacing: 2px;
    text-transform: uppercase;
}
.result-card .conf-text {
    font-size: .95rem;
    opacity: .85;
    margin-top: .25rem;
}

/* ---------- confidence bar ---------- */
.conf-bar-wrap {
    background: rgba(255,255,255,.25);
    border-radius: 999px;
    height: 12px;
    margin: 1rem 0 .5rem;
    overflow: hidden;
}
.conf-bar-fill {
    height: 100%;
    border-radius: 999px;
    background: white;
    transition: width 1s ease;
}

/* ---------- api badge ---------- */
.api-badge {
    display: inline-flex;
    align-items: center;
    gap: .4rem;
    font-size: .78rem;
    font-weight: 600;
    padding: .25rem .75rem;
    border-radius: 999px;
}
.api-badge.ok   { background:#d1fae5; color:#065f46; }
.api-badge.fail { background:#fee2e2; color:#991b1b; }

/* ---------- pop animation ---------- */
@keyframes pop {
    0%   { transform: scale(.85); opacity:0; }
    100% { transform: scale(1);   opacity:1; }
}

/* ---------- history card ---------- */
.hist-item {
    display: flex;
    align-items: center;
    gap: .75rem;
    background: #f9fafb;
    border-radius: 12px;
    padding: .6rem 1rem;
    margin-bottom: .5rem;
    font-size: .9rem;
    border: 1px solid #f3f4f6;
}
.hist-item .hist-emoji { font-size: 1.4rem; }
.hist-item .hist-label { font-weight: 700; flex: 1; }
.hist-item .hist-conf  { color: #6b7280; }

/* ---------- footer ---------- */
.footer {
    text-align: center;
    color: #9ca3af;
    font-size: .78rem;
    margin-top: 3rem;
    padding-bottom: 1rem;
}
</style>
""", unsafe_allow_html=True)

# ── Session state ─────────────────────────────────────────────────────────────
if "history" not in st.session_state:
    st.session_state.history = []

# ── API health check ──────────────────────────────────────────────────────────
def check_api() -> bool:
    try:
        r = requests.get(API_HEALTH, timeout=2)
        return r.status_code == 200
    except Exception:
        return False

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="paw-header">
    <h1>🐾 Pawsight</h1>
    <p>Drop a photo — our CNN will tell you if it's a <b>cat</b> or a <b>dog</b></p>
</div>
""", unsafe_allow_html=True)

# API status badge (top-right via columns trick)
_, badge_col = st.columns([5, 1])
with badge_col:
    api_ok = check_api()
    if api_ok:
        st.markdown('<span class="api-badge ok">● API live</span>', unsafe_allow_html=True)
    else:
        st.markdown('<span class="api-badge fail">● API down</span>', unsafe_allow_html=True)

st.markdown("---")

# ── Upload ────────────────────────────────────────────────────────────────────
uploaded = st.file_uploader(
    "Upload a cat or dog photo",
    type=["jpg", "jpeg", "png", "webp", "bmp"],
    label_visibility="collapsed",
)

if uploaded:
    img_bytes = uploaded.read()
    image = Image.open(io.BytesIO(img_bytes)).convert("RGB")

    img_col, res_col = st.columns([1, 1], gap="large")

    with img_col:
        st.image(image, use_container_width=True, caption=uploaded.name)

    with res_col:
        if not api_ok:
            st.error("The API is not reachable. Make sure `uvicorn app.main:app` is running on port 8000.")
        else:
            with st.spinner("Analyzing…"):
                time.sleep(0.4)  # tiny delay so the spinner is visible
                try:
                    resp = requests.post(
                        API_URL,
                        files={"file": (uploaded.name, img_bytes, uploaded.type or "image/jpeg")},
                        timeout=15,
                    )
                    resp.raise_for_status()
                    data = resp.json()
                except requests.exceptions.ConnectionError:
                    st.error("Cannot connect to the API. Is `uvicorn` running?")
                    st.stop()
                except Exception as e:
                    st.error(f"API error: {e}")
                    st.stop()

            label      = data["label"]           # "cat" | "dog"
            confidence = data["confidence"]       # 0–1
            pct        = int(confidence * 100)
            emoji      = "🐶" if label == "dog" else "🐱"
            card_class = label                    # "dog" | "cat"
            bar_width  = pct

            st.markdown(f"""
            <div class="result-card {card_class}">
                <span class="animal-emoji">{emoji}</span>
                <div class="label">{label}</div>
                <div class="conf-bar-wrap">
                    <div class="conf-bar-fill" style="width:{bar_width}%"></div>
                </div>
                <div class="conf-text">Confidence &nbsp;·&nbsp; <b>{pct}%</b></div>
            </div>
            """, unsafe_allow_html=True)

            # Save to history
            st.session_state.history.insert(0, {
                "name": uploaded.name,
                "label": label,
                "emoji": emoji,
                "conf": pct,
            })
            # Keep last 10
            st.session_state.history = st.session_state.history[:10]

# ── History ───────────────────────────────────────────────────────────────────
if st.session_state.history:
    st.markdown("---")
    st.markdown("#### Recent predictions")

    for item in st.session_state.history:
        st.markdown(f"""
        <div class="hist-item">
            <span class="hist-emoji">{item['emoji']}</span>
            <span class="hist-label">{item['label'].upper()}</span>
            <span class="hist-conf">{item['name']} · {item['conf']}%</span>
        </div>
        """, unsafe_allow_html=True)

    if st.button("Clear history", use_container_width=False):
        st.session_state.history = []
        st.rerun()

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="footer">
    Pawsight · CNN trained with TensorFlow · served via FastAPI · UI built with Streamlit
</div>
""", unsafe_allow_html=True)
