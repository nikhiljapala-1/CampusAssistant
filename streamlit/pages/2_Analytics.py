"""
Model Analytics & Performance Dashboard
=============================================
Displays training metrics, model evaluation results, and data exploration plots.
"""

import os
import sys
import json
import streamlit as st

# ── Path Setup ────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, BASE_DIR)

# ── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(page_title="Analytics - Campus Assistant", page_icon="", layout="wide")

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

.stApp {
    font-family: 'Inter', sans-serif;
    background: linear-gradient(180deg, #0f0c29 0%, #1a1440 40%, #24243e 100%);
    color: #e2e8f0;
}

.page-header { text-align: center; padding: 2rem 1rem 1rem; }

.page-header h1 {
    font-size: 2.5rem; font-weight: 800;
    background: linear-gradient(135deg, #667eea, #a78bfa, #f093fb);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    background-clip: text; margin: 0;
}

.page-header p { color: #94a3b8; font-size: 1.1rem; margin-top: 0.5rem; }

.metric-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
    gap: 1.2rem; margin: 1.5rem 0;
}

.metric-card {
    background: linear-gradient(145deg, rgba(30, 27, 75, 0.8), rgba(20, 18, 55, 0.9));
    border: 1px solid rgba(102, 126, 234, 0.2);
    border-radius: 16px; padding: 1.5rem; text-align: center;
    transition: all 0.3s ease; position: relative; overflow: hidden;
}

.metric-card::before {
    content: ''; position: absolute; top: 0; left: 0; right: 0; height: 3px;
    background: var(--accent, linear-gradient(90deg, #667eea, #764ba2));
}

.metric-card:hover {
    transform: translateY(-4px);
    border-color: rgba(102, 126, 234, 0.4);
    box-shadow: 0 12px 40px rgba(102, 126, 234, 0.15);
}

.metric-value {
    font-size: 2.2rem; font-weight: 800;
    background: linear-gradient(135deg, #667eea, #a78bfa);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    background-clip: text; line-height: 1.2;
}

.metric-label {
    font-size: 0.8rem; color: #94a3b8; font-weight: 500;
    text-transform: uppercase; letter-spacing: 1px; margin-top: 0.4rem;
}

.metric-sublabel { font-size: 0.75rem; color: #64748b; margin-top: 0.2rem; }

.section-card {
    background: linear-gradient(145deg, rgba(30, 27, 75, 0.8), rgba(20, 18, 55, 0.9));
    border: 1px solid rgba(102, 126, 234, 0.2);
    border-radius: 20px; padding: 2rem; margin: 1.5rem 0;
}

.progress-bg {
    height: 8px; border-radius: 4px;
    background: rgba(15, 12, 41, 0.5); overflow: hidden;
}

.progress-fill {
    height: 100%; border-radius: 4px; transition: width 1s ease;
}

.progress-fill.blue { background: linear-gradient(90deg, #667eea, #5a67d8); }
.progress-fill.purple { background: linear-gradient(90deg, #a78bfa, #8b5cf6); }

.gradient-divider {
    height: 2px;
    background: linear-gradient(90deg, transparent, rgba(102, 126, 234, 0.5), transparent);
    margin: 2rem 0; border: none;
}

section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #1a1440 0%, #0f0c29 100%);
    border-right: 1px solid rgba(102, 126, 234, 0.15);
}

.stTabs [data-baseweb="tab-list"] {
    gap: 0.5rem; background: rgba(30, 27, 75, 0.5);
    border-radius: 12px; padding: 0.5rem;
}

.stTabs [data-baseweb="tab"] { border-radius: 8px; color: #94a3b8; font-weight: 500; }

.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, #667eea, #764ba2) !important;
    color: white !important;
}

.class-table {
    width: 100%; border-collapse: separate; border-spacing: 0; margin-top: 1rem;
}

.class-table th {
    background: rgba(102, 126, 234, 0.15); color: #a78bfa;
    padding: 0.8rem 1rem; text-align: left; font-size: 0.8rem;
    text-transform: uppercase; letter-spacing: 1px; font-weight: 600;
}

.class-table th:first-child { border-radius: 8px 0 0 0; }
.class-table th:last-child { border-radius: 0 8px 0 0; }

.class-table td {
    padding: 0.7rem 1rem; border-bottom: 1px solid rgba(102, 126, 234, 0.1);
    color: #e2e8f0; font-size: 0.9rem;
}

.class-table tr:hover td { background: rgba(102, 126, 234, 0.05); }
</style>
""", unsafe_allow_html=True)


def load_metrics(filename):
    path = os.path.join(BASE_DIR, "trained_models", filename)
    if os.path.exists(path):
        with open(path, "r") as f:
            return json.load(f)
    return None


def main():
    st.markdown("""
    <div class="page-header">
        <h1>Model Analytics</h1>
        <p>Training metrics, evaluation results, and data exploration</p>
    </div>
    """, unsafe_allow_html=True)

    with st.sidebar:
        st.markdown("## Analytics")
        st.markdown("---")

    bert_m = load_metrics("distilbert_metrics.json")
    clip_m = load_metrics("clip_metrics.json")
    whisper_m = load_metrics("whisper_metrics.json")
    fusion_m = load_metrics("fusion_metrics.json")

    # ── Top-Level Metrics ──
    st.markdown("### Overall Performance")
    metrics_html = '<div class="metric-grid">'

    if bert_m:
        metrics_html += f"""
        <div class="metric-card" style="--accent: linear-gradient(90deg, #667eea, #5a67d8);">
            <div class="metric-value">{bert_m['accuracy'] * 100:.1f}%</div>
            <div class="metric-label">DistilBERT Accuracy</div>
            <div class="metric-sublabel">Intent Classification</div>
        </div>
        <div class="metric-card" style="--accent: linear-gradient(90deg, #a78bfa, #8b5cf6);">
            <div class="metric-value">{bert_m['f1_score'] * 100:.1f}%</div>
            <div class="metric-label">DistilBERT F1</div>
            <div class="metric-sublabel">Weighted Average</div>
        </div>"""

    if clip_m:
        metrics_html += f"""
        <div class="metric-card" style="--accent: linear-gradient(90deg, #f093fb, #f472b6);">
            <div class="metric-value">{clip_m['top1_accuracy'] * 100:.1f}%</div>
            <div class="metric-label">CLIP Top-1</div>
            <div class="metric-sublabel">Image Retrieval</div>
        </div>
        <div class="metric-card" style="--accent: linear-gradient(90deg, #4ade80, #22c55e);">
            <div class="metric-value">{clip_m['top3_accuracy'] * 100:.1f}%</div>
            <div class="metric-label">CLIP Top-3</div>
            <div class="metric-sublabel">Image Retrieval</div>
        </div>"""

    if whisper_m:
        metrics_html += f"""
        <div class="metric-card" style="--accent: linear-gradient(90deg, #fbbf24, #f59e0b);">
            <div class="metric-value">{whisper_m.get('overall_wer', 0) * 100:.1f}%</div>
            <div class="metric-label">Whisper WER</div>
            <div class="metric-sublabel">Word Error Rate</div>
        </div>"""

    if fusion_m:
        metrics_html += f"""
        <div class="metric-card" style="--accent: linear-gradient(90deg, #38bdf8, #0ea5e9);">
            <div class="metric-value">{fusion_m['accuracy'] * 100:.1f}%</div>
            <div class="metric-label">Fusion MLP</div>
            <div class="metric-sublabel">End-to-End Accuracy</div>
        </div>"""

    metrics_html += '</div>'

    if bert_m or clip_m or whisper_m or fusion_m:
        st.markdown(metrics_html, unsafe_allow_html=True)
    else:
        st.info("No metrics found. Run `python train_pipeline.py` first.")
        return

    st.markdown('<div class="gradient-divider"></div>', unsafe_allow_html=True)

    # ── Detailed Tabs ──
    tab_bert, tab_clip, tab_whisper, tab_fusion, tab_data = st.tabs([
        "DistilBERT", "CLIP+FAISS", "Whisper", "Fusion MLP", "Data Overview"
    ])

    with tab_bert:
        if bert_m:
            st.markdown("#### DistilBERT Intent Classifier")
            col1, col2 = st.columns(2)
            with col1:
                st.markdown("**Per-Class Metrics**")
                report = bert_m.get("classification_report", "")
                if report:
                    st.code(report, language="text")
            with col2:
                history = bert_m.get("history", {})
                if history:
                    import matplotlib
                    matplotlib.use('Agg')
                    import matplotlib.pyplot as plt
                    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
                    fig.patch.set_facecolor('#1a1440')
                    epochs = range(1, len(history["train_loss"]) + 1)
                    for ax in [ax1, ax2]:
                        ax.set_facecolor('#0f0c29')
                        ax.tick_params(colors='#94a3b8')
                        ax.grid(True, alpha=0.15, color='#667eea')
                        for spine in ax.spines.values():
                            spine.set_color('#667eea'); spine.set_alpha(0.3)
                    ax1.plot(epochs, history["train_loss"], '#667eea', lw=2, marker='o', ms=4, label='Train')
                    ax1.plot(epochs, history["val_loss"], '#f093fb', lw=2, marker='o', ms=4, label='Val')
                    ax1.set_title("Loss Curves", color='#e2e8f0', fontweight='bold')
                    ax1.legend(facecolor='#1a1440', edgecolor='#667eea', labelcolor='#e2e8f0')
                    ax2.plot(epochs, history["val_accuracy"], '#4ade80', lw=2, marker='o', ms=4)
                    ax2.set_title("Validation Accuracy", color='#e2e8f0', fontweight='bold')
                    plt.tight_layout()
                    st.pyplot(fig)

    with tab_clip:
        if clip_m:
            st.markdown("#### CLIP + FAISS Image Retrieval")
            col1, col2 = st.columns(2)
            with col1:
                top1 = clip_m['top1_accuracy'] * 100
                top3 = clip_m['top3_accuracy'] * 100
                st.markdown(f"""
                <div style="margin: 1rem 0;">
                    <div style="display: flex; justify-content: space-between; color: #94a3b8; font-size: 0.85rem;">
                        <span>Top-1 Accuracy</span><span>{top1:.1f}%</span>
                    </div>
                    <div class="progress-bg" style="margin-top: 0.3rem;">
                        <div class="progress-fill blue" style="width: {top1}%;"></div>
                    </div>
                </div>
                <div style="margin: 1rem 0;">
                    <div style="display: flex; justify-content: space-between; color: #94a3b8; font-size: 0.85rem;">
                        <span>Top-3 Accuracy</span><span>{top3:.1f}%</span>
                    </div>
                    <div class="progress-bg" style="margin-top: 0.3rem;">
                        <div class="progress-fill purple" style="width: {top3}%;"></div>
                    </div>
                </div>
                """, unsafe_allow_html=True)
            with col2:
                st.markdown(f"""
                | Metric | Value |
                |--------|-------|
                | Total Images | {clip_m['total_images']:,} |
                | Top-1 Correct | {clip_m['top1_correct']:,} |
                | Top-3 Correct | {clip_m['top3_correct']:,} |
                | Classes | 15 |
                | Model | CLIP ViT-B/32 |
                | Index | FAISS (Inner Product) |
                """)

    with tab_whisper:
        if whisper_m:
            st.markdown("#### Whisper ASR Evaluation")
            wer_val = whisper_m.get('overall_wer', 0)
            st.markdown(f"""
            <div class="metric-grid">
                <div class="metric-card">
                    <div class="metric-value">{wer_val * 100:.1f}%</div>
                    <div class="metric-label">Word Error Rate</div>
                    <div class="metric-sublabel">Lower is better</div>
                </div>
                <div class="metric-card">
                    <div class="metric-value">{(1 - wer_val) * 100:.1f}%</div>
                    <div class="metric-label">Word Accuracy</div>
                    <div class="metric-sublabel">1 - WER</div>
                </div>
            </div>
            """, unsafe_allow_html=True)
            st.markdown(f"""
            | Metric | Value |
            |--------|-------|
            | Model | Whisper (base) |
            | Samples | {whisper_m.get('num_samples', 50)} |
            | Audio Format | MP3 (gTTS) |
            | Sample Rate | 16 kHz |
            """)

    with tab_fusion:
        if fusion_m:
            st.markdown("#### Multimodal Fusion MLP")
            acc = fusion_m['accuracy'] * 100
            st.markdown(f"""
            <div class="metric-grid">
                <div class="metric-card">
                    <div class="metric-value">{acc:.1f}%</div>
                    <div class="metric-label">Validation Accuracy</div>
                    <div class="metric-sublabel">End-to-End</div>
                </div>
            </div>
            """, unsafe_allow_html=True)
            st.markdown("""
            | Parameter | Value |
            |-----------|-------|
            | Input Dim | 1280 (512 + 768) |
            | Hidden Dim | 512 - 256 |
            | Output Classes | 15 |
            | Dropout | 0.3 |
            | Optimizer | Adam (lr=1e-3) |
            """)
            curves_path = os.path.join(BASE_DIR, "trained_models", "fusion_training_curves.png")
            if os.path.exists(curves_path):
                st.markdown("**Training Curves**")
                st.image(curves_path, use_container_width=True)

    with tab_data:
        st.markdown("#### Dataset Overview")
        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown("""
            <div class="metric-card">
                <div class="metric-value">1,976</div>
                <div class="metric-label">Indoor Scene Images</div>
                <div class="metric-sublabel">15 classes</div>
            </div>
            """, unsafe_allow_html=True)
        with col2:
            st.markdown("""
            <div class="metric-card">
                <div class="metric-value">260</div>
                <div class="metric-label">Text Queries</div>
                <div class="metric-sublabel">4 intents</div>
            </div>
            """, unsafe_allow_html=True)
        with col3:
            st.markdown("""
            <div class="metric-card">
                <div class="metric-value">50</div>
                <div class="metric-label">Audio Samples</div>
                <div class="metric-sublabel">gTTS MP3</div>
            </div>
            """, unsafe_allow_html=True)

        # Training curve images
        curves_dir = os.path.join(BASE_DIR, "trained_models")
        curve_files = [f for f in os.listdir(curves_dir)
                       if f.endswith(".png") and os.path.isfile(os.path.join(curves_dir, f))]
        if curve_files:
            st.markdown('<div class="gradient-divider"></div>', unsafe_allow_html=True)
            st.markdown("#### Training Curves")
            for cf in sorted(curve_files):
                name = cf.replace("_", " ").replace(".png", "").title()
                st.markdown(f"**{name}**")
                st.image(os.path.join(curves_dir, cf), use_container_width=True)


if __name__ == "__main__":
    main()
