"""
Data Exploration & Visualization Script
==========================================
Generates plots and statistics for the report:
- Class distributions (image counts per campus facility)
- Sample images display
- Text query vocabulary analysis
- Audio feature visualization (MFCC)
"""

import os, json, numpy as np, pandas as pd
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import seaborn as sns
from collections import Counter

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PLOT_DIR = os.path.join(BASE_DIR, "report", "plots")
os.makedirs(PLOT_DIR, exist_ok=True)

CLASS_MAPPING = {
    "library": "Central Library", "classroom": "Lecture Hall",
    "computerroom": "Computer Lab", "office": "Admin Office",
    "auditorium": "Auditorium", "meeting_room": "Seminar Room",
    "lobby": "Student Union", "bookstore": "Bookstore",
    "gym": "Sports Centre", "laboratorywet": "Science Lab",
    "restaurant": "Cafeteria", "restaurant_kitchen": "Food Court",
    "corridor": "Corridor", "stairscase": "Staircase",
    "waitingroom": "Waiting Area",
}


def plot_class_distribution():
    """Plot bar chart of image counts per campus facility."""
    img_dir = os.path.join(BASE_DIR, "dataset", "indoor_images")
    if not os.path.isdir(img_dir):
        img_dir = os.path.join(BASE_DIR, "Images")

    counts = {}
    for cls, campus in CLASS_MAPPING.items():
        cls_dir = os.path.join(img_dir, cls)
        if os.path.isdir(cls_dir):
            n = len([f for f in os.listdir(cls_dir) if f.lower().endswith((".jpg",".jpeg",".png"))])
            counts[campus] = n

    fig, ax = plt.subplots(figsize=(12, 6))
    colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(counts)))
    bars = ax.barh(list(counts.keys()), list(counts.values()), color=colors)
    ax.set_xlabel("Number of Images", fontsize=12)
    ax.set_title("Image Class Distribution (Campus Facilities)", fontsize=14, fontweight="bold")
    for bar, val in zip(bars, counts.values()):
        ax.text(bar.get_width() + 1, bar.get_y() + bar.get_height()/2, str(val),
                va="center", fontsize=10)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "class_distribution.png"), dpi=150)
    plt.show()
    print(f"Total images: {sum(counts.values())} across {len(counts)} classes")


def display_sample_images():
    """Display 2 sample images per class in a grid."""
    img_dir = os.path.join(BASE_DIR, "dataset", "indoor_images")
    if not os.path.isdir(img_dir):
        img_dir = os.path.join(BASE_DIR, "Images")

    classes = list(CLASS_MAPPING.keys())
    fig, axes = plt.subplots(3, 5, figsize=(20, 12))
    axes = axes.flatten()

    for i, cls in enumerate(classes):
        cls_dir = os.path.join(img_dir, cls)
        if os.path.isdir(cls_dir):
            files = [f for f in os.listdir(cls_dir) if f.lower().endswith((".jpg",".jpeg",".png"))]
            if files:
                img = mpimg.imread(os.path.join(cls_dir, files[0]))
                axes[i].imshow(img)
        axes[i].set_title(CLASS_MAPPING[cls], fontsize=10, fontweight="bold")
        axes[i].axis("off")

    plt.suptitle("Sample Campus Facility Images (1 per class)", fontsize=16, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "sample_images.png"), dpi=150)
    plt.show()


def plot_text_analysis():
    """Analyze and plot text query statistics."""
    csv_path = os.path.join(BASE_DIR, "dataset", "text_queries.csv")
    if not os.path.exists(csv_path):
        print("Text queries CSV not found. Run generate_text_queries.py first.")
        return

    df = pd.read_csv(csv_path)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Intent distribution
    intent_counts = df["intent"].value_counts()
    colors = ["#667eea", "#764ba2", "#f093fb", "#4fd1c5"]
    axes[0].pie(intent_counts.values, labels=intent_counts.index, autopct="%1.1f%%",
                colors=colors, startangle=90)
    axes[0].set_title("Intent Distribution", fontweight="bold")

    # Query length distribution
    df["word_count"] = df["text"].str.split().str.len()
    axes[1].hist(df["word_count"], bins=15, color="#667eea", edgecolor="white", alpha=0.8)
    axes[1].set_xlabel("Number of Words")
    axes[1].set_ylabel("Frequency")
    axes[1].set_title("Query Length Distribution", fontweight="bold")

    # Top words
    all_words = " ".join(df["text"]).lower().split()
    word_freq = Counter(all_words).most_common(15)
    words, freqs = zip(*word_freq)
    axes[2].barh(list(words)[::-1], list(freqs)[::-1], color="#764ba2")
    axes[2].set_xlabel("Frequency")
    axes[2].set_title("Top 15 Words in Queries", fontweight="bold")

    plt.suptitle("Text Query Dataset Analysis", fontsize=16, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "text_analysis.png"), dpi=150)
    plt.show()

    print(f"Total queries: {len(df)}")
    print(f"Vocabulary size: {len(set(all_words))}")
    print(f"Intent distribution:\n{intent_counts.to_string()}")


def plot_audio_features():
    """Plot MFCC features for sample audio files."""
    import librosa, librosa.display

    audio_dir = os.path.join(BASE_DIR, "dataset", "audio")
    if not os.path.isdir(audio_dir):
        print("Audio directory not found. Run generate_audio.py first.")
        return

    files = sorted([f for f in os.listdir(audio_dir) if f.endswith(".mp3")])[:4]
    if not files:
        print("No audio files found.")
        return

    fig, axes = plt.subplots(2, 2, figsize=(14, 8))
    axes = axes.flatten()

    for i, f in enumerate(files):
        y, sr = librosa.load(os.path.join(audio_dir, f), sr=16000)
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
        librosa.display.specshow(mfcc, x_axis="time", ax=axes[i], sr=sr)
        axes[i].set_title(f"MFCC: {f}", fontsize=10, fontweight="bold")
        axes[i].set_ylabel("MFCC Coefficients")

    plt.suptitle("Audio Feature Extraction (MFCC)", fontsize=16, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "audio_mfcc.png"), dpi=150)
    plt.show()


if __name__ == "__main__":
    print("Generating data exploration plots...\n")
    plot_class_distribution()
    display_sample_images()
    plot_text_analysis()
    plot_audio_features()
    print(f"\nAll plots saved to {PLOT_DIR}")
