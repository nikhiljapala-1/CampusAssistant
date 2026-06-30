"""
Campus Orientation Assistant - Streamlit Application
======================================================
Premium multi-page Streamlit app for BSBI campus orientation.
"""

import os
import sys
import json
import streamlit as st

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

st.set_page_config(
    page_title="Campus Assistant - BSBI",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Minimal CSS (theme handles colors) ────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

.stApp { font-family: 'Inter', sans-serif; }

.hero-title {
    font-size: 2.8rem;
    font-weight: 800;
    background: linear-gradient(135deg, #667eea 0%, #a78bfa 50%, #f093fb 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    text-align: center;
    margin: 0;
}

.hero-subtitle {
    text-align: center;
    color: #94a3b8;
    font-size: 1.1rem;
    margin-top: 0.5rem;
}

.card-box {
    background: rgba(26, 20, 64, 0.7);
    border: 1px solid rgba(102, 126, 234, 0.25);
    border-radius: 16px;
    padding: 1.5rem;
    text-align: center;
    min-height: 180px;
    transition: transform 0.3s ease, box-shadow 0.3s ease;
}

.card-box:hover {
    transform: translateY(-4px);
    box-shadow: 0 12px 40px rgba(102, 126, 234, 0.15);
}

.card-title {
    font-size: 1.2rem;
    font-weight: 700;
    color: #f1f5f9;
    margin-bottom: 0.5rem;
}

.card-desc {
    font-size: 0.85rem;
    color: #94a3b8;
    line-height: 1.6;
}

.stat-box {
    text-align: center;
    padding: 1rem;
}

.stat-number {
    font-size: 2rem;
    font-weight: 800;
    background: linear-gradient(135deg, #667eea, #a78bfa);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}

.stat-label {
    font-size: 0.8rem;
    color: #94a3b8;
    text-transform: uppercase;
    letter-spacing: 1px;
}

.arch-node {
    background: rgba(15, 12, 41, 0.6);
    border: 1px solid rgba(102, 126, 234, 0.2);
    border-radius: 12px;
    padding: 1.2rem;
    text-align: center;
}

.arch-name { font-size: 0.95rem; font-weight: 600; color: #e2e8f0; }
.arch-tech { font-size: 0.75rem; color: #94a3b8; margin-top: 0.25rem; }

.loc-pill {
    display: inline-block;
    background: rgba(102, 126, 234, 0.1);
    border: 1px solid rgba(102, 126, 234, 0.2);
    border-radius: 30px;
    padding: 0.4rem 0.9rem;
    font-size: 0.85rem;
    color: #c4b5fd;
    margin: 0.25rem;
}

div.stButton > button {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%) !important;
    color: white !important;
    border: none !important;
    border-radius: 12px !important;
    font-weight: 600 !important;
    box-shadow: 0 4px 20px rgba(102, 126, 234, 0.3) !important;
}

.gradient-divider {
    height: 2px;
    background: linear-gradient(90deg, transparent, rgba(102, 126, 234, 0.5), transparent);
    margin: 2rem 0;
    border: none;
}
</style>
""", unsafe_allow_html=True)


@st.cache_data
def load_knowledge_base():
    kb_path = os.path.join(BASE_DIR, "knowledge_base", "campus_kb.json")
    with open(kb_path, "r", encoding="utf-8") as f:
        return json.load(f)


def main():
    kb = load_knowledge_base()

    with st.sidebar:
        st.markdown("## Campus Assistant")
        st.divider()
        st.markdown("### Navigation")
        st.markdown("- **Home** — Overview & Architecture")
        st.markdown("- **Assistant** — Ask Questions")
        st.markdown("- **Analytics** — Model Performance")
        st.markdown("- **Campus Map** — All Locations")
        st.divider()
        st.markdown(f"**{len(kb)}** campus locations indexed")
        st.markdown("**4** AI models integrated")
        st.markdown("**3** input modalities supported")

    # ── Hero ──
    st.markdown('<h1 class="hero-title">Campus Orientation Assistant</h1>', unsafe_allow_html=True)
    st.markdown('<p class="hero-subtitle">AI-powered multimodal guide for BSBI campus — Upload images, speak, or type your query</p>', unsafe_allow_html=True)

    st.markdown("")

    # ── Stats ──
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f'<div class="stat-box"><div class="stat-number">{len(kb)}</div><div class="stat-label">Campus Locations</div></div>', unsafe_allow_html=True)
    with c2:
        st.markdown('<div class="stat-box"><div class="stat-number">4</div><div class="stat-label">AI Models</div></div>', unsafe_allow_html=True)
    with c3:
        st.markdown('<div class="stat-box"><div class="stat-number">3</div><div class="stat-label">Input Modalities</div></div>', unsafe_allow_html=True)
    with c4:
        st.markdown('<div class="stat-box"><div class="stat-number">1,976</div><div class="stat-label">Training Images</div></div>', unsafe_allow_html=True)

    st.markdown('<div class="gradient-divider"></div>', unsafe_allow_html=True)

    # ── Feature Cards ──
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("""
        <div class="card-box">
            <div class="card-title">Image Recognition</div>
            <div class="card-desc">Upload a photo of any campus building. CLIP ViT-B/32 encodes the image and FAISS finds the closest match.</div>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown("""
        <div class="card-box">
            <div class="card-title">Voice Queries</div>
            <div class="card-desc">Record or upload a voice question. OpenAI Whisper transcribes your speech, then DistilBERT classifies intent.</div>
        </div>
        """, unsafe_allow_html=True)
    with col3:
        st.markdown("""
        <div class="card-box">
            <div class="card-title">Text Questions</div>
            <div class="card-desc">Type any campus-related question. Fine-tuned DistilBERT identifies intent and retrieves information.</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown('<div class="gradient-divider"></div>', unsafe_allow_html=True)

    # ── Architecture ──
    st.markdown("### System Architecture")
    a1, a2, a3, a4 = st.columns(4)
    with a1:
        st.markdown('<div class="arch-node"><div class="arch-name">Vision Encoder</div><div class="arch-tech">CLIP ViT-B/32 + FAISS</div></div>', unsafe_allow_html=True)
    with a2:
        st.markdown('<div class="arch-node"><div class="arch-name">Speech-to-Text</div><div class="arch-tech">Whisper (base)</div></div>', unsafe_allow_html=True)
    with a3:
        st.markdown('<div class="arch-node"><div class="arch-name">Intent Classifier</div><div class="arch-tech">DistilBERT (fine-tuned)</div></div>', unsafe_allow_html=True)
    with a4:
        st.markdown('<div class="arch-node"><div class="arch-name">Multimodal Fusion</div><div class="arch-tech">2-layer MLP</div></div>', unsafe_allow_html=True)

    st.markdown('<div class="gradient-divider"></div>', unsafe_allow_html=True)

    # ── Campus Locations ──
    st.markdown("### Available Campus Locations")
    pills = "".join(f'<span class="loc-pill">{r["building"]}</span>' for r in kb)
    st.markdown(f'<div style="text-align: center;">{pills}</div>', unsafe_allow_html=True)

    st.markdown("")
    st.markdown("---")
    st.caption("Campus Orientation Assistant | BSBI | Built with CLIP, Whisper, DistilBERT & Streamlit")


if __name__ == "__main__":
    main()
