# Campus Orientation Assistant - Implementation Plan

A proof-of-concept multimodal chatbot for BSBI campus orientation that processes image, voice, and text inputs to help students and visitors navigate campus facilities.

## Architecture Overview

```mermaid
graph TD
    A["📸 Image Input<br/>Campus photo"] --> B["CLIP ViT-B/32<br/>Frozen encoder"]
    C["🎤 Voice Input<br/>Spoken query"] --> D["Whisper ASR<br/>Frozen, base model"]
    E["⌨️ Text Input<br/>Typed question"] --> F["DistilBERT<br/>Fine-tuned classifier"]
    
    B --> G["FAISS Index<br/>Cosine similarity"]
    D --> H["Transcript<br/>ASR text output"]
    H --> F
    
    G --> I["Multimodal Fusion<br/>MLP + zero-masking"]
    F --> I
    
    I --> J["Campus Knowledge Base<br/>JSON, 15 records"]
    J --> K["Response Generation<br/>Formatted answer"]
    
    style A fill:#e3f2fd
    style C fill:#e8f5e9
    style E fill:#f3e5f5
    style I fill:#fff3e0
    style J fill:#f1f8e9
    style K fill:#fce4ec
```

## Project Status

### Completed ✅

| Component | Status | Details |
|-----------|--------|---------|
| Project structure | ✅ Done | All directories and files created |
| Knowledge Base | ✅ Done | 15 campus locations in `campus_kb.json` |
| Image Dataset | ✅ Done | 1,976 images across 15 classes (MIT Indoor Scenes) |
| Audio Dataset | ✅ Done | 50 synthetic MP3 files via gTTS |
| Text Dataset | ✅ Done | 260 queries, 4 intent classes (65 each) |
| CLIP + FAISS Model | ✅ Done | Zero-shot retrieval, no training needed |
| Whisper Module | ✅ Done | Base model, local ASR with WER evaluation |
| DistilBERT Module | ✅ Done | Intent classifier with training loop |
| Fusion MLP Module | ✅ Done | 2-layer MLP with zero-vector masking |
| Preprocessing Pipelines | ✅ Done | Image (OpenCV/torchvision), Audio (MFCC/librosa), Text |
| Training Pipeline | ✅ Done | End-to-end script for all components |
| Data Exploration Script | ✅ Done | Plots: class distributions, MFCC, text analysis |
| Streamlit Web App | ✅ Done | 3-modality UI with styled output cards |
| Dockerfile | ✅ Done | Python 3.10, ffmpeg, Streamlit entrypoint |
| Requirements.txt | ✅ Done | All dependencies listed |

### Pending - Requires Running 🔄

| Step | Action | Command |
|------|--------|---------|
| Install dependencies | Install all Python packages | `pip install -r requirements.txt` |
| Run training pipeline | Train DistilBERT + Fusion MLP + evaluate all | `python train_pipeline.py` |
| Data exploration plots | Generate report visualizations | `python data_exploration.py` |
| Launch Streamlit app | Start the web interface | `streamlit run app.py` |

---

## Proposed Changes (Completed)

### Knowledge Base
#### [NEW] [campus_kb.json](file:///c:/Users/User/Downloads/CampusAssistant/knowledge_base/campus_kb.json)
- 15 campus location records with fields: building, dataset_class, category, description, hours, location, GPS, events
- Maps each indoor scene class to a campus facility name

---

### Dataset Generation

#### [NEW] [copy_dataset.py](file:///c:/Users/User/Downloads/CampusAssistant/copy_dataset.py)
- Copies 15 selected classes from `Images/` to `dataset/indoor_images/`
- Class mapping: library→Central Library, classroom→Lecture Hall, etc.

#### [NEW] [generate_text_queries.py](file:///c:/Users/User/Downloads/CampusAssistant/generate_text_queries.py)
- Generates 260 synthetic text queries across 4 intents
- Templates × 15 locations + 20 extra diverse queries
- Output: `dataset/text_queries.csv`

#### [NEW] [generate_audio.py](file:///c:/Users/User/Downloads/CampusAssistant/generate_audio.py)
- Generates 50 MP3 audio files using Google TTS
- Covers all 4 intents with diverse campus queries
- Includes `audio_manifest.csv` with ground-truth text

---

### Models

#### [NEW] [clip_model.py](file:///c:/Users/User/Downloads/CampusAssistant/models/clip_model.py)
- `CampusImageRetriever` class using CLIP ViT-B/32 + FAISS
- Encodes KB descriptions as text embeddings, builds FAISS index
- `retrieve(image, top_k)` → returns top-k matched locations
- `evaluate_retrieval()` → computes Top-1 and Top-3 accuracy

#### [NEW] [whisper_model.py](file:///c:/Users/User/Downloads/CampusAssistant/models/whisper_model.py)
- `CampusASR` class using Whisper (base)
- `transcribe()` → full transcription with segments
- `compute_wer()` → Word Error Rate evaluation

#### [NEW] [distilbert_model.py](file:///c:/Users/User/Downloads/CampusAssistant/models/distilbert_model.py)
- `CampusIntentClassifier` with 4 intents
- Full training loop with early stopping, LR scheduling, weight decay
- `predict_intent()` → intent + confidence scores
- `get_text_embedding()` → 768-dim [CLS] embedding for fusion

#### [NEW] [fusion_model.py](file:///c:/Users/User/Downloads/CampusAssistant/models/fusion_model.py)
- `FusionMLP`: 1280 → 512 → 256 → 15 (with BatchNorm + Dropout)
- `fuse_embeddings()` → concatenates CLIP (512) + DistilBERT (768), zero-masks missing modalities
- `predict()` → KB record index from fused embeddings

---

### Preprocessing & Training

#### [NEW] [preprocessing.py](file:///c:/Users/User/Downloads/CampusAssistant/preprocessing.py)
- **Image Pipeline**: Resize, normalize, augment (crop, rotate, color jitter), tensor conversion
- **Audio Pipeline**: MFCC extraction via librosa, normalization, padding
- **Text Pipeline**: Lowercasing, stop word removal, tokenization analysis

#### [NEW] [train_pipeline.py](file:///c:/Users/User/Downloads/CampusAssistant/train_pipeline.py)
- 5-step orchestrated pipeline:
  1. Prepare datasets (copy images, generate text/audio)
  2. Train DistilBERT intent classifier
  3. Evaluate CLIP + FAISS retrieval (Top-1, Top-3)
  4. Evaluate Whisper WER
  5. Train Fusion MLP on precomputed embeddings

#### [NEW] [data_exploration.py](file:///c:/Users/User/Downloads/CampusAssistant/data_exploration.py)
- Class distribution bar chart
- Sample images grid (15 classes)
- Text query analysis (intent pie chart, word frequencies)
- Audio MFCC spectrograms

---

### Deployment

#### [NEW] [app.py](file:///c:/Users/User/Downloads/CampusAssistant/app.py)
- Streamlit web app with 3 input modalities
- Image upload → CLIP + FAISS retrieval
- Audio upload → Whisper transcription → DistilBERT intent
- Text input → DistilBERT intent classification
- Styled result cards showing: location, description, hours, events, directions

#### [NEW] [Dockerfile](file:///c:/Users/User/Downloads/CampusAssistant/Dockerfile)
- Base: `python:3.10-slim`
- System deps: ffmpeg, libsndfile1, libgl1-mesa-glx
- Entrypoint: `streamlit run app.py`

#### [NEW] [requirements.txt](file:///c:/Users/User/Downloads/CampusAssistant/requirements.txt)
- PyTorch, Transformers, CLIP, FAISS, Whisper, Librosa, OpenCV, Streamlit, etc.

---

## Evaluation Metrics

| Component | Metric | Method |
|-----------|--------|--------|
| CLIP Vision | Top-1 Retrieval Accuracy | Test on indoor_images/ vs KB |
| CLIP Vision | Top-3 Retrieval Accuracy | Test on indoor_images/ vs KB |
| DistilBERT NLP | Accuracy, Precision, Recall, F1 | 80/20 train/val split |
| Whisper ASR | Word Error Rate (WER) | Compare transcriptions vs ground truth |
| Full System | End-to-End Retrieval Accuracy | Fusion MLP validation accuracy |

## Dataset Summary

| Dataset | Count | Format |
|---------|-------|--------|
| Indoor Scene Images | 1,976 images, 15 classes | JPG in subdirectories |
| Text Queries | 260 queries, 4 intents | CSV (text, intent) |
| Audio Queries | 50 files | MP3 + manifest CSV |
| Knowledge Base | 15 records | JSON |

## Verification Plan

### Automated Tests
```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run full training & evaluation pipeline
python train_pipeline.py

# 3. Generate data exploration plots
python data_exploration.py

# 4. Launch Streamlit app
streamlit run app.py
```

### Manual Verification (5 Test Scenarios)
1. **Image Test**: Upload a library photo → should return "Central Library"
2. **Audio Test**: Upload "Where is the student union?" audio → should transcribe and match
3. **Text Test**: Type "Is the cafeteria open on Sundays?" → should return Cafeteria hours
4. **Event Test**: Type "Any events at the auditorium?" → should return event info
5. **Multi-modal**: Upload gym image + type "opening hours" → should combine signals

## File Structure

```
CampusAssistant/
├── dataset/
│   ├── indoor_images/          # 15 class subdirectories (1,976 images)
│   ├── audio/                  # 50 MP3 files + audio_manifest.csv
│   └── text_queries.csv        # 260 labelled queries
├── knowledge_base/
│   └── campus_kb.json          # 15 campus location records
├── models/
│   ├── __init__.py
│   ├── clip_model.py           # CLIP + FAISS retriever
│   ├── whisper_model.py        # Whisper ASR module
│   ├── distilbert_model.py     # DistilBERT intent classifier
│   └── fusion_model.py         # Multimodal fusion MLP
├── trained_models/             # (created during training)
│   ├── distilbert_intent/      # Fine-tuned DistilBERT weights
│   ├── fusion_mlp.pth          # Trained fusion MLP
│   ├── *_metrics.json          # Evaluation results
│   └── *_training_curves.png   # Loss/accuracy plots
├── report/
│   └── plots/                  # Data exploration visualizations
├── app.py                      # Streamlit web application
├── preprocessing.py            # Image/Audio/Text pipelines
├── train_pipeline.py           # Complete training orchestrator
├── data_exploration.py         # Visualization & analysis
├── copy_dataset.py             # Image dataset organizer
├── generate_text_queries.py    # Synthetic text generator
├── generate_audio.py           # Synthetic audio generator
├── requirements.txt            # Python dependencies
└── Dockerfile                  # Container configuration
```
