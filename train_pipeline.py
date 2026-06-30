"""
Training & Evaluation Pipeline for Campus Assistant
======================================================
Runs the complete training pipeline:
1. Generate datasets (text, audio, images)
2. Train DistilBERT intent classifier
3. Generate fusion training data (CLIP + DistilBERT embeddings)
4. Train Fusion MLP
5. Evaluate all components
6. Evaluate Whisper WER
"""

import os, sys, json, numpy as np, torch
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for Windows
from PIL import Image
from tqdm import tqdm

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

from models.clip_model import CampusImageRetriever
from models.whisper_model import CampusASR
from models.distilbert_model import CampusIntentClassifier
from models.fusion_model import CampusFusionModel


def step1_prepare_data():
    """Run data generation scripts."""
    print("\n" + "="*60)
    print("STEP 1: Preparing Datasets")
    print("="*60)

    # Copy images
    print("\n[1a] Copying indoor scene images...")
    from copy_dataset import copy_dataset
    copy_dataset()

    # Generate text queries
    print("\n[1b] Generating text queries...")
    from generate_text_queries import generate_queries
    import csv
    rows = generate_queries()
    csv_path = os.path.join(BASE_DIR, "dataset", "text_queries.csv")
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["text", "intent"])
        w.writeheader(); w.writerows(rows)
    print(f"  Generated {len(rows)} text queries")

    # Generate audio
    print("\n[1c] Generating audio files...")
    from generate_audio import generate_audio
    generate_audio()


def step2_train_distilbert():
    """Train the DistilBERT intent classifier."""
    print("\n" + "="*60)
    print("STEP 2: Training DistilBERT Intent Classifier")
    print("="*60)

    csv_path = os.path.join(BASE_DIR, "dataset", "text_queries.csv")
    out_dir = os.path.join(BASE_DIR, "trained_models", "distilbert_intent")
    plot_path = os.path.join(BASE_DIR, "trained_models", "distilbert_training_curves.png")

    clf = CampusIntentClassifier()
    metrics = clf.train_model(csv_path, out_dir, epochs=15, batch_size=16)
    clf.plot_training_history(metrics["history"], save_path=plot_path)

    # Save metrics
    m_path = os.path.join(BASE_DIR, "trained_models", "distilbert_metrics.json")
    safe_metrics = {k: v for k, v in metrics.items() if k != "history"}
    safe_metrics["history"] = {k: [float(x) for x in v] for k, v in metrics["history"].items()}
    with open(m_path, "w") as f:
        json.dump(safe_metrics, f, indent=2)
    print(f"  Metrics saved to {m_path}")
    return metrics


def step3_evaluate_clip():
    """Evaluate CLIP + FAISS retrieval accuracy."""
    print("\n" + "="*60)
    print("STEP 3: Evaluating CLIP + FAISS Retrieval")
    print("="*60)

    kb_path = os.path.join(BASE_DIR, "knowledge_base", "campus_kb.json")
    img_dir = os.path.join(BASE_DIR, "dataset", "indoor_images")

    retriever = CampusImageRetriever(kb_path)
    metrics = retriever.evaluate_retrieval(img_dir)

    print(f"\n  Top-1 Accuracy: {metrics['top1_accuracy']}")
    print(f"  Top-3 Accuracy: {metrics['top3_accuracy']}")
    print(f"  Total images evaluated: {metrics['total_images']}")

    m_path = os.path.join(BASE_DIR, "trained_models", "clip_metrics.json")
    os.makedirs(os.path.dirname(m_path), exist_ok=True)
    with open(m_path, "w") as f:
        json.dump(metrics, f, indent=2)
    return metrics


def step4_evaluate_whisper():
    """Evaluate Whisper WER on generated audio."""
    print("\n" + "="*60)
    print("STEP 4: Evaluating Whisper WER")
    print("="*60)

    import csv
    manifest_path = os.path.join(BASE_DIR, "dataset", "audio", "audio_manifest.csv")
    audio_dir = os.path.join(BASE_DIR, "dataset", "audio")

    with open(manifest_path, "r") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    refs = [r["text"] for r in rows]
    paths = [os.path.join(audio_dir, r["filename"]) for r in rows]

    asr = CampusASR()
    wer_results = asr.compute_wer(refs, paths)

    print(f"\n  Overall WER: {wer_results['overall_wer']}")
    print(f"  Samples evaluated: {wer_results['num_samples']}")

    m_path = os.path.join(BASE_DIR, "trained_models", "whisper_metrics.json")
    with open(m_path, "w") as f:
        json.dump({"overall_wer": wer_results["overall_wer"],
                   "num_samples": wer_results["num_samples"]}, f, indent=2)
    return wer_results


def step5_train_fusion():
    """Generate embeddings and train the Fusion MLP."""
    print("\n" + "="*60)
    print("STEP 5: Training Fusion MLP")
    print("="*60)

    kb_path = os.path.join(BASE_DIR, "knowledge_base", "campus_kb.json")
    img_dir = os.path.join(BASE_DIR, "dataset", "indoor_images")

    with open(kb_path, "r") as f:
        kb = json.load(f)

    class_to_idx = {r["dataset_class"]: i for i, r in enumerate(kb)}

    # Load models for embedding extraction
    retriever = CampusImageRetriever(kb_path)
    model_dir = os.path.join(BASE_DIR, "trained_models", "distilbert_intent")
    clf = CampusIntentClassifier(model_dir if os.path.isdir(model_dir) else None)

    print("  Generating fusion training embeddings...")
    embeddings, labels = [], []

    for class_name, class_idx in class_to_idx.items():
        cls_dir = os.path.join(img_dir, class_name)
        if not os.path.isdir(cls_dir): continue
        building = kb[class_idx]["building"]

        files = [f for f in os.listdir(cls_dir) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
        for f in files[:30]:  # Limit for speed
            try:
                img = Image.open(os.path.join(cls_dir, f)).convert("RGB")
                img_emb = retriever.get_image_embedding(img)

                # Generate a synthetic text query for this location
                text = f"where is the {building.lower()}"
                txt_emb = clf.get_text_embedding(text)

                fusion = CampusFusionModel()
                fused = fusion.fuse_embeddings(img_emb, txt_emb)
                embeddings.append(fused)
                labels.append(class_idx)
            except Exception:
                continue

    # Also add text-only samples (image modality masked)
    import pandas as pd
    csv_path = os.path.join(BASE_DIR, "dataset", "text_queries.csv")
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        for _, row in df.iterrows():
            txt_emb = clf.get_text_embedding(row["text"])
            # Find a reasonable KB match for this text
            for i, r in enumerate(kb):
                if r["building"].lower() in row["text"].lower() or \
                   r["category"].lower() in row["text"].lower() or \
                   r["dataset_class"] in row["text"].lower():
                    fusion = CampusFusionModel()
                    fused = fusion.fuse_embeddings(None, txt_emb)
                    embeddings.append(fused)
                    labels.append(i)
                    break

    embeddings = np.array(embeddings, dtype=np.float32)
    labels = np.array(labels, dtype=np.int64)
    print(f"  Total fusion samples: {len(labels)}")

    # Train
    fusion_model = CampusFusionModel(num_classes=len(kb))
    out_path = os.path.join(BASE_DIR, "trained_models", "fusion_mlp.pth")
    plot_path = os.path.join(BASE_DIR, "trained_models", "fusion_training_curves.png")
    metrics = fusion_model.train_model(embeddings, labels, out_path, epochs=30)
    fusion_model.plot_training(metrics["history"], save_path=plot_path)

    m_path = os.path.join(BASE_DIR, "trained_models", "fusion_metrics.json")
    with open(m_path, "w") as f:
        json.dump({"accuracy": metrics["accuracy"]}, f, indent=2)
    return metrics


def run_full_pipeline():
    """Execute the complete training and evaluation pipeline."""
    print("=" * 60)
    print("  Campus Assistant - Full Training Pipeline")
    print("=" * 60)

    # Skip step1 if datasets already exist
    csv_path = os.path.join(BASE_DIR, "dataset", "text_queries.csv")
    if not os.path.exists(csv_path):
        step1_prepare_data()
    else:
        print("\n[Step 1] Datasets already exist, skipping...")
    bert_metrics = step2_train_distilbert()
    clip_metrics = step3_evaluate_clip()
    whisper_metrics = step4_evaluate_whisper()
    fusion_metrics = step5_train_fusion()

    print("\n" + "="*60)
    print("FINAL SUMMARY")
    print("="*60)
    print(f"  CLIP Top-1 Accuracy:      {clip_metrics['top1_accuracy']}")
    print(f"  CLIP Top-3 Accuracy:      {clip_metrics['top3_accuracy']}")
    print(f"  DistilBERT Accuracy:      {bert_metrics['accuracy']}")
    print(f"  DistilBERT F1:            {bert_metrics['f1_score']}")
    print(f"  Whisper WER:              {whisper_metrics['overall_wer']}")
    print(f"  Fusion MLP Accuracy:      {fusion_metrics['accuracy']}")
    print("\nAll models and metrics saved to trained_models/")


if __name__ == "__main__":
    run_full_pipeline()
