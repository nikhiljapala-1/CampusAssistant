"""
Copy and Organise Indoor Scene Images for Campus Dataset
==========================================================
Copies images from the source Indoor Scenes dataset into the
project's dataset/indoor_images/ directory, selecting only
the 15 classes needed for campus facility mapping.
"""

import os, shutil
from collections import Counter

# Mapping: source folder name -> campus facility name (for reference)
CLASS_MAPPING = {
    "library":            "Central Library",
    "classroom":          "Lecture Hall",
    "computerroom":       "Computer Lab",
    "office":             "Administration Office",
    "auditorium":         "Auditorium",
    "meeting_room":       "Seminar Room",
    "lobby":              "Student Union",
    "bookstore":          "Campus Bookstore",
    "gym":                "Sports Centre",
    "laboratorywet":      "Science Lab",
    "restaurant":         "Cafeteria",
    "restaurant_kitchen": "Food Court",
    "corridor":           "Building Corridor",
    "stairscase":         "Staircase",        # Note: dataset uses 'stairscase'
    "waitingroom":        "Student Waiting Area",
}

# Max images per class (to keep dataset manageable)
MAX_PER_CLASS = 150


def copy_dataset():
    base = os.path.dirname(__file__)
    src_dir = os.path.join(base, "Images")
    dst_dir = os.path.join(base, "dataset", "indoor_images")
    os.makedirs(dst_dir, exist_ok=True)

    stats = {}
    for class_name, campus_name in CLASS_MAPPING.items():
        src_class = os.path.join(src_dir, class_name)
        dst_class = os.path.join(dst_dir, class_name)
        os.makedirs(dst_class, exist_ok=True)

        if not os.path.isdir(src_class):
            print(f"  WARNING: Source directory not found: {src_class}")
            stats[class_name] = 0
            continue

        files = [f for f in os.listdir(src_class)
                 if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp"))]
        files = files[:MAX_PER_CLASS]

        for f in files:
            shutil.copy2(os.path.join(src_class, f), os.path.join(dst_class, f))

        stats[class_name] = len(files)
        print(f"  {class_name:20s} -> {campus_name:25s} : {len(files)} images")

    total = sum(stats.values())
    print(f"\nTotal: {total} images across {len(stats)} classes -> {dst_dir}")
    return stats


if __name__ == "__main__":
    print("Copying indoor scene images to dataset/indoor_images/...\n")
    copy_dataset()
