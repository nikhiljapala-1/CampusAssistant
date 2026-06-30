"""
Preprocessing Pipelines for Campus Assistant
===============================================
Image, Audio, and Text preprocessing pipelines as required by the assignment.
"""

import os, numpy as np, torch, cv2, librosa
from PIL import Image
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import re

# ── Image Preprocessing Pipeline ──────────────────────────────────────────────

# Training augmentation pipeline
image_train_transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.RandomCrop(224),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.48145466, 0.4578275, 0.40821073],
                         std=[0.26862954, 0.26130258, 0.27577711]),  # CLIP norms
])

# Validation / inference pipeline (no augmentation)
image_val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.48145466, 0.4578275, 0.40821073],
                         std=[0.26862954, 0.26130258, 0.27577711]),
])


class CampusImageDataset(Dataset):
    """PyTorch Dataset for campus images with class labels."""
    def __init__(self, root_dir, transform=None, class_to_idx=None):
        self.root_dir = root_dir
        self.transform = transform or image_val_transform
        self.samples = []
        self.class_to_idx = class_to_idx or {}

        if not class_to_idx:
            classes = sorted([d for d in os.listdir(root_dir) if os.path.isdir(os.path.join(root_dir, d))])
            self.class_to_idx = {c: i for i, c in enumerate(classes)}

        for cls_name, cls_idx in self.class_to_idx.items():
            cls_dir = os.path.join(root_dir, cls_name)
            if not os.path.isdir(cls_dir): continue
            for f in os.listdir(cls_dir):
                if f.lower().endswith((".jpg", ".jpeg", ".png")):
                    self.samples.append((os.path.join(cls_dir, f), cls_idx))

    def __len__(self): return len(self.samples)
    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        if self.transform: img = self.transform(img)
        return img, label


def preprocess_image_opencv(image_path, target_size=(224, 224)):
    """Preprocess a single image using OpenCV (for demonstration)."""
    img = cv2.imread(image_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, target_size)
    img = img.astype(np.float32) / 255.0
    # Normalize with CLIP means/stds
    mean = np.array([0.48145466, 0.4578275, 0.40821073])
    std = np.array([0.26862954, 0.26130258, 0.27577711])
    img = (img - mean) / std
    return img


# ── Audio Preprocessing Pipeline ─────────────────────────────────────────────

def extract_mfcc(audio_path, sr=16000, n_mfcc=13, max_len=100):
    """
    Extract MFCC features from an audio file using librosa.
    Returns normalised, padded MFCC array of shape (n_mfcc, max_len).
    """
    y, sr = librosa.load(audio_path, sr=sr)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)

    # Normalise
    mfcc = (mfcc - np.mean(mfcc)) / (np.std(mfcc) + 1e-8)

    # Pad or truncate to max_len
    if mfcc.shape[1] < max_len:
        mfcc = np.pad(mfcc, ((0, 0), (0, max_len - mfcc.shape[1])))
    else:
        mfcc = mfcc[:, :max_len]

    return mfcc


def extract_mel_spectrogram(audio_path, sr=16000, n_mels=64, max_len=100):
    """Extract Mel spectrogram from audio file."""
    y, sr = librosa.load(audio_path, sr=sr)
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=n_mels)
    mel_db = librosa.power_to_db(mel, ref=np.max)
    mel_db = (mel_db - np.mean(mel_db)) / (np.std(mel_db) + 1e-8)

    if mel_db.shape[1] < max_len:
        mel_db = np.pad(mel_db, ((0, 0), (0, max_len - mel_db.shape[1])))
    else:
        mel_db = mel_db[:, :max_len]

    return mel_db


# ── Text Preprocessing Pipeline ──────────────────────────────────────────────

STOP_WORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been",
    "being", "have", "has", "had", "do", "does", "did", "will",
    "would", "shall", "should", "may", "might", "must", "can",
    "could", "i", "me", "my", "we", "our", "you", "your", "it",
    "its", "they", "them", "their", "this", "that", "these",
    "those", "am", "in", "on", "at", "to", "for", "of", "with",
    "and", "but", "or", "not", "no", "so", "if", "then",
}


def preprocess_text(text):
    """Lowercase, remove punctuation, remove stop words."""
    text = text.lower().strip()
    text = re.sub(r"[^\w\s]", "", text)  # Remove punctuation
    tokens = text.split()
    tokens = [t for t in tokens if t not in STOP_WORDS]
    return " ".join(tokens)


def tokenize_and_analyze(csv_path):
    """Load text queries, tokenize, and print vocabulary analysis."""
    df = pd.read_csv(csv_path)
    df["cleaned"] = df["text"].apply(preprocess_text)

    all_tokens = []
    for text in df["cleaned"]:
        all_tokens.extend(text.split())

    vocab = set(all_tokens)
    from collections import Counter
    freq = Counter(all_tokens)

    print(f"Total samples: {len(df)}")
    print(f"Vocabulary size: {len(vocab)}")
    print(f"Intent distribution:\n{df['intent'].value_counts().to_string()}")
    print(f"\nTop 20 tokens: {freq.most_common(20)}")

    return df


# ── Demonstration ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    base = os.path.dirname(__file__)

    # Image demo
    img_dir = os.path.join(base, "dataset", "indoor_images", "library")
    if os.path.isdir(img_dir):
        sample = os.path.join(img_dir, os.listdir(img_dir)[0])
        img = preprocess_image_opencv(sample)
        print(f"Image preprocessed: shape={img.shape}, dtype={img.dtype}")

    # Audio demo
    audio_dir = os.path.join(base, "dataset", "audio")
    if os.path.isdir(audio_dir):
        files = [f for f in os.listdir(audio_dir) if f.endswith(".mp3")]
        if files:
            mfcc = extract_mfcc(os.path.join(audio_dir, files[0]))
            print(f"MFCC features: shape={mfcc.shape}")

    # Text demo
    csv_path = os.path.join(base, "dataset", "text_queries.csv")
    if os.path.exists(csv_path):
        tokenize_and_analyze(csv_path)
