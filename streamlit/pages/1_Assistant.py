"""
Campus Assistant - Interactive Query Page
==============================================
Supports three input modalities:
  1. Image Upload - CLIP + FAISS retrieval
  2. Audio Upload - Whisper - DistilBERT
  3. Text Input - DistilBERT intent classification
"""

import os
import sys
import json
import tempfile
import streamlit as st
from PIL import Image

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, BASE_DIR)

st.set_page_config(page_title="Campus Assistant", page_icon="", layout="wide")

# ── Minimal CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
.stApp { font-family: 'Inter', sans-serif; }

.hero-title {
    font-size: 2.5rem; font-weight: 800;
    background: linear-gradient(135deg, #667eea, #a78bfa, #f093fb);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    background-clip: text; text-align: center; margin: 0;
}

.hero-sub { text-align: center; color: #94a3b8; font-size: 1rem; margin-top: 0.3rem; }

div.stButton > button {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%) !important;
    color: white !important; border: none !important;
    border-radius: 12px !important; font-weight: 600 !important;
    box-shadow: 0 4px 20px rgba(102, 126, 234, 0.3) !important;
}

.gradient-divider {
    height: 2px;
    background: linear-gradient(90deg, transparent, rgba(102, 126, 234, 0.5), transparent);
    margin: 1.5rem 0; border: none;
}
</style>
""", unsafe_allow_html=True)


# ── Cached Model Loaders ─────────────────────────────────────────────────────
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


@st.cache_data
def load_knowledge_base():
    kb_path = os.path.join(BASE_DIR, "knowledge_base", "campus_kb.json")
    with open(kb_path, "r", encoding="utf-8") as f:
        return json.load(f)


def find_kb_record_by_text(text, kb):
    """Keyword matching to find the most relevant KB record."""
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


def display_result_card(record, confidence=None):
    """Display a result card using native Streamlit components."""
    st.markdown("---")

    # Title and category
    st.markdown(f"## {record['building']}")
    st.markdown(f"**Category:** `{record['category']}`")

    # Confidence bar
    if confidence is not None:
        st.progress(min(confidence, 1.0), text=f"Confidence: {confidence * 100:.1f}%")

    # Info grid using columns
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Description**")
        st.info(record['description'])

        st.markdown("**Events**")
        st.info(record['events'])

    with col2:
        st.markdown("**Opening Hours**")
        st.info(record['hours'])

        st.markdown("**Directions**")
        location_text = record['location']
        gps = record.get('gps', 'N/A')
        st.info(f"{location_text}\n\nGPS: {gps}")

    st.markdown("---")


# ── Main Page ─────────────────────────────────────────────────────────────────
def main():
    st.markdown('<h1 class="hero-title">Campus Assistant</h1>', unsafe_allow_html=True)
    st.markdown('<p class="hero-sub">Ask about any campus facility using image, voice, or text</p>', unsafe_allow_html=True)

    with st.sidebar:
        st.markdown("## Assistant")
        st.divider()
        st.markdown("### Try These Queries")
        st.markdown("""
**Image:** Upload a photo of a library, gym, or cafeteria

**Audio:** Record *"Where is the library?"*

**Text:**
- *"Where is the cafeteria?"*
- *"What time does the gym open?"*
- *"Any events at the auditorium?"*
- *"Tell me about the science lab"*
        """)
        st.divider()
        st.markdown("### Supported Intents")
        st.markdown("""
| Intent | Example |
|--------|---------|
| `find_location` | Where is X? |
| `ask_hours` | When does X open? |
| `find_event` | Events at X? |
| `ask_description` | Tell me about X |
        """)

    # ── Input Tabs ──
    tab_image, tab_audio, tab_text = st.tabs(["Image Upload", "Audio Upload", "Text Query"])

    uploaded_image = None
    uploaded_audio = None
    text_query = ""

    with tab_image:
        st.markdown("### Image Recognition")
        st.markdown("Upload a photo of any campus building to identify it using CLIP + FAISS retrieval.")
        uploaded_image = st.file_uploader(
            "Upload a campus photo",
            type=["jpg", "jpeg", "png", "bmp"],
            key="img_upload",
        )
        if uploaded_image:
            image = Image.open(uploaded_image).convert("RGB")
            st.image(image, caption="Uploaded Campus Photo", use_container_width=True)

    with tab_audio:
        st.markdown("### Voice Query")
        st.markdown("Upload a spoken question — Whisper will transcribe it, then DistilBERT classifies the intent.")
        uploaded_audio = st.file_uploader(
            "Upload a voice query",
            type=["mp3", "wav", "m4a", "ogg"],
            key="audio_upload",
        )
        if uploaded_audio:
            st.audio(uploaded_audio, format="audio/mp3")

    with tab_text:
        st.markdown("### Text Query")
        st.markdown("Type a question about any campus facility — DistilBERT identifies your intent.")
        text_query = st.text_input(
            "Type your campus question",
            placeholder="e.g., Where is the library? / What time does the cafeteria close?",
            key="text_input",
        )

    # ── Process Button ──
    st.markdown('<div class="gradient-divider"></div>', unsafe_allow_html=True)

    has_input = uploaded_image or uploaded_audio or text_query
    if st.button("Get Campus Information", use_container_width=True, disabled=not has_input):
        kb = load_knowledge_base()

        # ── Process Image ──
        if uploaded_image:
            st.markdown("### Image Recognition Result")
            with st.spinner("Analysing image with CLIP ViT-B/32 + FAISS..."):
                retriever = load_clip_model()
                image = Image.open(uploaded_image).convert("RGB")
                results = retriever.retrieve(image, top_k=3)
                image_result = results[0] if results else None

            if image_result:
                st.success("Image encoded with CLIP ViT-B/32 — FAISS search complete — Top matches retrieved")
                display_result_card(image_result, image_result.get("similarity_score"))

                if len(results) > 1:
                    with st.expander("Other possible matches"):
                        for r in results[1:]:
                            st.markdown(
                                f"**{r['building']}** ({r['category']}) — "
                                f"Similarity: `{r['similarity_score']:.3f}`"
                            )

        # ── Process Audio ──
        if uploaded_audio:
            st.markdown("### Voice Query Result")
            with st.spinner("Transcribing audio with OpenAI Whisper..."):
                asr = load_whisper_model()
                with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as tmp:
                    tmp.write(uploaded_audio.read())
                    tmp_path = tmp.name
                transcription = asr.transcribe_text_only(tmp_path)
                os.unlink(tmp_path)

            st.markdown(f'> **Transcription:** *"{transcription}"*')

            with st.spinner("Classifying intent with DistilBERT..."):
                clf = load_distilbert_model()
                intent_result = clf.predict_intent(transcription)

            st.success(f"Intent: **{intent_result['intent']}** — Confidence: **{intent_result['confidence']:.1%}**")

            audio_match = find_kb_record_by_text(transcription, kb)
            if audio_match:
                display_result_card(audio_match, intent_result["confidence"])

        # ── Process Text ──
        if text_query:
            st.markdown("### Text Query Result")
            with st.spinner("Processing text query with DistilBERT..."):
                clf = load_distilbert_model()
                intent_result = clf.predict_intent(text_query)

            st.success(f"Intent: **{intent_result['intent']}** — Confidence: **{intent_result['confidence']:.1%}**")

            # Intent score breakdown
            scores = intent_result["all_scores"]
            score_cols = st.columns(len(scores))
            for i, (intent_name, score) in enumerate(scores.items()):
                with score_cols[i]:
                    pct = int(score * 100)
                    st.metric(label=intent_name, value=f"{pct}%")

            text_match = find_kb_record_by_text(text_query, kb)
            if text_match:
                display_result_card(text_match, intent_result["confidence"])
            else:
                st.info("No exact location match found. Showing the top-ranked result.")
                display_result_card(kb[0], intent_result["confidence"])


if __name__ == "__main__":
    main()
