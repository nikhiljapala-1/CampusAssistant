"""Utility script to strip all emoji characters from the Streamlit app files."""
import os, re, shutil

STREAMLIT_DIR = os.path.dirname(os.path.abspath(__file__))

# Comprehensive emoji regex pattern
EMOJI_PATTERN = re.compile(
    "["
    "\U0001F600-\U0001F64F"  # emoticons
    "\U0001F300-\U0001F5FF"  # symbols & pictographs
    "\U0001F680-\U0001F6FF"  # transport & map symbols
    "\U0001F1E0-\U0001F1FF"  # flags
    "\U0001FA00-\U0001FA6F"  # chess symbols & extended-A
    "\U0001FA70-\U0001FAFF"  # symbols & pictographs extended-A
    "\U00002702-\U000027B0"  # dingbats
    "\U000024C2-\U0001F251"
    "\U0001F900-\U0001F9FF"  # supplemental symbols
    "\U00002600-\U000026FF"  # misc symbols
    "\U0000FE00-\U0000FE0F"  # variation selectors
    "\U0000200D"             # zero width joiner
    "\U00002B50"             # star
    "\U0000203C-\U00003299"  # misc
    "]+",
    flags=re.UNICODE,
)

def strip_emojis(text):
    """Remove all emoji characters, then clean up leftover whitespace."""
    cleaned = EMOJI_PATTERN.sub("", text)
    # Clean double spaces left behind
    cleaned = re.sub(r"  +", " ", cleaned)
    return cleaned

def process_file(filepath):
    """Strip emojis from a single Python file."""
    with open(filepath, "r", encoding="utf-8") as f:
        content = f.read()
    cleaned = strip_emojis(content)
    with open(filepath, "w", encoding="utf-8") as f:
        f.write(cleaned)
    print(f"  Cleaned: {os.path.basename(filepath).encode('ascii', 'replace').decode()}")

def rename_page_files():
    """Rename page files to remove emojis from filenames."""
    pages_dir = os.path.join(STREAMLIT_DIR, "pages")
    if not os.path.isdir(pages_dir):
        return

    renames = {
        "1_🤖_Assistant.py": "1_Assistant.py",
        "2_📊_Analytics.py": "2_Analytics.py",
        "3_🗺️_Campus_Map.py": "3_Campus_Map.py",
    }

    for old_name, new_name in renames.items():
        old_path = os.path.join(pages_dir, old_name)
        new_path = os.path.join(pages_dir, new_name)
        if os.path.exists(old_path):
            # Process content first, then rename
            process_file(old_path)
            if old_path != new_path:
                shutil.move(old_path, new_path)
                print(f"  Renamed: {old_name.encode('ascii','replace').decode()} -> {new_name}")

if __name__ == "__main__":
    print("Stripping emojis from Streamlit app files...\n")

    # Process Home.py
    home = os.path.join(STREAMLIT_DIR, "Home.py")
    if os.path.exists(home):
        process_file(home)

    # Process and rename page files
    rename_page_files()

    # Clean up this script itself
    print("\nDone! All emojis removed.")
