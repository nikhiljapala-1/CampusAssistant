"""
Campus Assistant - Streamlit Web Application
===============================================
Professional UI supporting three input modalities:
  1. Image Upload (campus photos)
  2. Audio Upload (voice queries)
  3. Text Input (typed questions)

Displays matched location info: name, description, hours, events, directions.
"""

import os, sys, json, tempfile
import streamlit as st
from PIL import Image
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

# ── Page Configuration ────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Campus Assistant - BSBI",
    page_icon="🏫",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

.stApp {
    font-family: 'Inter', sans-serif;
}

.main-header {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    padding: 2rem;
    border-radius: 16px;
    color: white;
    text-align: center;
    margin-bottom: 2rem;
    box-shadow: 0 10px 40px rgba(102, 126, 234, 0.3);
}

.main-header h1 {
    font-size: 2.2rem;
    font-weight: 700;
    margin: 0;
}

.main-header p {
    font-size: 1.1rem;
    opacity: 0.9;
    margin-top: 0.5rem;
}

.result-card {
    background: linear-gradient(145deg, #ffffff, #f5f7fa);
    border: 1px solid #e1e8ed;
    border-radius: 16px;
    padding: 1.5rem;
    margin: 0.75rem 0;
    box-shadow: 0 4px 15px rgba(0,0,0,0.06);
    transition: transform 0.2s ease;
}

.result-card:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 25px rgba(0,0,0,0.1);
}

.location-name {
    font-size: 1.5rem;
    font-weight: 700;
    color: #2d3748;
    margin-bottom: 0.5rem;
}

.category-badge {
    display: inline-block;
    background: linear-gradient(135deg, #667eea, #764ba2);
    color: white;
    padding: 4px 14px;
    border-radius: 20px;
    font-size: 0.85rem;
    font-weight: 500;
}

.info-row {
    display: flex;
    align-items: center;
    margin: 0.6rem 0;
    font-size: 0.95rem;
    color: #4a5568;
}

.info-icon {
    font-size: 1.2rem;
    margin-right: 0.75rem;
    width: 24px;
    text-align: center;
}

.confidence-bar {
    height: 8px;
    border-radius: 4px;
    background: #e2e8f0;
    margin-top: 0.5rem;
    overflow: hidden;
}

.confidence-fill {
    height: 100%;
    border-radius: 4px;
    background: linear-gradient(90deg, #667eea, #764ba2);
    transition: width 0.5s ease;
}

.input-section {
    background: #f7fafc;
    border-radius: 12px;
    padding: 1.5rem;
    border: 1px solid #e2e8f0;
    margin-bottom: 1rem;
}

.stButton > button {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    color: white;
    border: none;
    border-radius: 8px;
    padding: 0.6rem 2rem;
    font-weight: 600;
    font-size: 1rem;
    transition: all 0.3s ease;
}

.stButton > button:hover {
    box-shadow: 0 6px 20px rgba(102, 126, 234, 0.4);
    transform: translateY(-1px);
}
</style>
""", unsafe_allow_html=True)


# ── Load Models (cached) ─────────────────────────────────────────────────────
@st.cache_resource
def load_clip_model():
    from models.clip_model import CampusImageRetriever
    kb_path = os.path.join(BASE_DIR, "knowledge_base", "campus_kb.json")
    return CampusImageRetriever(kb_path)


@st.cache_resource
def load_whisper_model():
    from models.whisper_model import CampusASR
    return CampusASR()


@st.cache_resource
def load_distilbert_model():
    from models.distilbert_model import CampusIntentClassifier
    model_dir = os.path.join(BASE_DIR, "trained_models", "distilbert_intent")
    if os.path.isdir(model_dir):
        return CampusIntentClassifier(model_dir)
    return CampusIntentClassifier()


@st.cache_resource
def load_fusion_model():
    from models.fusion_model import CampusFusionModel
    model_path = os.path.join(BASE_DIR, "trained_models", "fusion_mlp.pth")
    kb_path = os.path.join(BASE_DIR, "knowledge_base", "campus_kb.json")
    with open(kb_path, "r") as f:
        kb = json.load(f)
    if os.path.isfile(model_path):
        return CampusFusionModel(num_classes=len(kb), model_path=model_path)
    return CampusFusionModel(num_classes=len(kb))


@st.cache_data
def load_knowledge_base():
    kb_path = os.path.join(BASE_DIR, "knowledge_base", "campus_kb.json")
    with open(kb_path, "r") as f:
        return json.load(f)


def find_kb_record_by_text(text, kb):
    """Simple keyword matching to find relevant KB record from text."""
    text_lower = text.lower()
    best_match = None
    best_score = 0
    for record in kb:
        score = 0
        for keyword in [record["building"].lower(), record["category"].lower(),
                        record["dataset_class"].lower()]:
            if keyword in text_lower:
                score += len(keyword)
        if score > best_score:
            best_score = score
            best_match = record
    return best_match


def display_result(record, confidence=None, source=""):
    """Display a campus location result in a styled card."""
    st.markdown(f"""
    <div class="result-card">
        <div class="location-name">📍 {record['building']}</div>
        <span class="category-badge">{record['category']}</span>
        {'<div class="confidence-bar"><div class="confidence-fill" style="width: ' + str(int(confidence*100)) + '%;"></div></div><small style="color:#718096;">Confidence: ' + str(round(confidence*100, 1)) + '%</small>' if confidence else ''}
        <div style="margin-top: 1rem;">
            <div class="info-row"><span class="info-icon">📝</span><strong>Description:&nbsp;</strong>{record['description']}</div>
            <div class="info-row"><span class="info-icon">🕐</span><strong>Opening Hours:&nbsp;</strong>{record['hours']}</div>
            <div class="info-row"><span class="info-icon">📅</span><strong>Events:&nbsp;</strong>{record['events']}</div>
            <div class="info-row"><span class="info-icon">🗺️</span><strong>Directions:&nbsp;</strong>{record['location']}</div>
            <div class="info-row"><span class="info-icon">📌</span><strong>GPS:&nbsp;</strong>{record.get('gps', 'N/A')}</div>
        </div>
    </div>
    """, unsafe_allow_html=True)


# ── Main App ──────────────────────────────────────────────────────────────────
def main():
    # Header
    st.markdown("""
    <div class="main-header">
        <h1>🏫 Campus Orientation Assistant</h1>
        <p>Your AI-powered guide to BSBI campus — Upload images, speak, or type your query</p>
    </div>
    """, unsafe_allow_html=True)

    # Sidebar
    with st.sidebar:
        st.markdown("### 🎯 How to Use")
        st.markdown("""
        1. **📸 Upload Image** — Take a photo of a campus building
        2. **🎤 Upload Audio** — Record your voice query
        3. **⌨️ Type Query** — Ask about any campus facility

        The assistant will identify the location and provide:
        - Building name & description
        - Opening hours
        - Upcoming events
        - Directions
        """)

        st.markdown("---")
        st.markdown("### 🏗️ Architecture")
        st.markdown("""
        - **Vision**: CLIP ViT-B/32 + FAISS
        - **Speech**: Whisper (base)
        - **NLP**: DistilBERT (fine-tuned)
        - **Fusion**: 2-layer MLP
        """)

        st.markdown("---")
        st.markdown("### 📊 Knowledge Base")
        kb = load_knowledge_base()
        st.markdown(f"**{len(kb)} campus locations** available")
        for r in kb:
            st.markdown(f"- {r['building']} ({r['category']})")

    # Main content area - Three input columns
    col1, col2, col3 = st.columns(3)

    image_result = None
    audio_result = None
    text_result = None

    # ── Image Input ──
    with col1:
        st.markdown("### 📸 Image Input")
        uploaded_image = st.file_uploader(
            "Upload a campus photo",
            type=["jpg", "jpeg", "png", "bmp"],
            key="image_upload"
        )
        if uploaded_image:
            image = Image.open(uploaded_image).convert("RGB")
            st.image(image, caption="Uploaded Image", use_container_width=True)

    # ── Audio Input ──
    with col2:
        st.markdown("### 🎤 Audio Input")
        uploaded_audio = st.file_uploader(
            "Upload a voice query (MP3/WAV)",
            type=["mp3", "wav", "m4a", "ogg"],
            key="audio_upload"
        )
        if uploaded_audio:
            st.audio(uploaded_audio)

    # ── Text Input ──
    with col3:
        st.markdown("### ⌨️ Text Input")
        text_query = st.text_input(
            "Type your question",
            placeholder="e.g., Where is the library?",
            key="text_input"
        )

    # ── Process Button ──
    st.markdown("---")

    if st.button("🔍 Get Campus Information", use_container_width=True):
        kb = load_knowledge_base()

        has_input = uploaded_image or uploaded_audio or text_query
        if not has_input:
            st.warning("⚠️ Please provide at least one input (image, audio, or text).")
            return

        results_col1, results_col2 = st.columns([2, 1])

        with results_col1:
            st.markdown("## 📋 Results")

            # Process Image
            if uploaded_image:
                with st.spinner("🔍 Analysing image with CLIP + FAISS..."):
                    retriever = load_clip_model()
                    image = Image.open(uploaded_image).convert("RGB")
                    results = retriever.retrieve(image, top_k=3)
                    image_result = results[0] if results else None

                if image_result:
                    st.markdown("#### 📸 Image Recognition Result")
                    display_result(image_result, image_result.get("similarity_score"))

                    if len(results) > 1:
                        with st.expander("🔗 Other possible matches"):
                            for r in results[1:]:
                                st.markdown(f"- **{r['building']}** ({r['category']}) — Score: {r['similarity_score']:.3f}")

            # Process Audio
            if uploaded_audio:
                with st.spinner("🎤 Transcribing audio with Whisper..."):
                    asr = load_whisper_model()
                    # Save uploaded audio to temp file
                    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as tmp:
                        tmp.write(uploaded_audio.read())
                        tmp_path = tmp.name
                    transcription = asr.transcribe_text_only(tmp_path)
                    os.unlink(tmp_path)

                st.markdown("#### 🎤 Voice Query Transcription")
                st.info(f"📝 Transcribed: *\"{transcription}\"*")

                # Process transcription with DistilBERT
                with st.spinner("🧠 Analysing intent with DistilBERT..."):
                    clf = load_distilbert_model()
                    intent_result = clf.predict_intent(transcription)

                st.markdown(f"**Intent:** `{intent_result['intent']}` (confidence: {intent_result['confidence']:.1%})")

                # Find KB record
                audio_match = find_kb_record_by_text(transcription, kb)
                if audio_match:
                    display_result(audio_match, intent_result["confidence"])
                    audio_result = audio_match

            # Process Text
            if text_query:
                with st.spinner("⌨️ Processing text query with DistilBERT..."):
                    clf = load_distilbert_model()
                    intent_result = clf.predict_intent(text_query)

                st.markdown("#### ⌨️ Text Query Result")
                st.markdown(f"**Intent:** `{intent_result['intent']}` (confidence: {intent_result['confidence']:.1%})")

                # Intent scores chart
                scores = intent_result["all_scores"]
                st.bar_chart(scores)

                text_match = find_kb_record_by_text(text_query, kb)
                if text_match:
                    display_result(text_match, intent_result["confidence"])
                    text_result = text_match
                else:
                    # If no keyword match, use the first KB record as fallback
                    st.info("💡 No exact match found. Showing closest general result.")
                    display_result(kb[0], intent_result["confidence"])

        with results_col2:
            st.markdown("## 🔧 Processing Details")

            if uploaded_image:
                st.markdown("✅ Image processed with **CLIP ViT-B/32**")
                st.markdown("✅ Similarity search via **FAISS**")

            if uploaded_audio:
                st.markdown("✅ Audio transcribed with **Whisper (base)**")
                st.markdown("✅ Intent classified with **DistilBERT**")

            if text_query:
                st.markdown("✅ Text analysed with **DistilBERT**")

            st.markdown("---")
            st.markdown("### 📊 Model Info")
            st.markdown("""
            | Component | Model |
            |-----------|-------|
            | Vision | CLIP ViT-B/32 |
            | Speech | Whisper base |
            | NLP | DistilBERT |
            | Fusion | 2-layer MLP |
            """)


if __name__ == "__main__":
    main()
