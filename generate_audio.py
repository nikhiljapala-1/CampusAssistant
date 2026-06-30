"""
Generate Synthetic Audio Dataset using gTTS
=============================================
Creates 50 audio files from campus-related voice queries.
Each file is saved as MP3 with a corresponding manifest CSV.
"""

import os, csv
from gtts import gTTS

AUDIO_QUERIES = [
    # find_location (15)
    ("Where is the library", "find_location"),
    ("How do I get to the computer lab", "find_location"),
    ("Show me the cafeteria", "find_location"),
    ("Take me to the auditorium", "find_location"),
    ("Where is the lecture hall", "find_location"),
    ("I need to find the seminar room", "find_location"),
    ("Can you direct me to the student union", "find_location"),
    ("Where can I find the bookstore", "find_location"),
    ("Navigate to the sports centre", "find_location"),
    ("How to reach the science lab", "find_location"),
    ("Where is the administration office", "find_location"),
    ("Find the food court for me", "find_location"),
    ("Which building has the waiting area", "find_location"),
    ("I am looking for the staircase to the second floor", "find_location"),
    ("Point me to the building corridor", "find_location"),
    # ask_hours (12)
    ("What are the opening hours of the library", "ask_hours"),
    ("When does the cafeteria close", "ask_hours"),
    ("Is the computer lab open now", "ask_hours"),
    ("What time does the gym open", "ask_hours"),
    ("Is the bookstore open on weekends", "ask_hours"),
    ("When does the auditorium open", "ask_hours"),
    ("Is the library open on Sundays", "ask_hours"),
    ("What time does the food court close", "ask_hours"),
    ("Opening hours of the administration office", "ask_hours"),
    ("Is the student union open today", "ask_hours"),
    ("When can I visit the science lab", "ask_hours"),
    ("What are the seminar room hours", "ask_hours"),
    # find_event (12)
    ("Are there any events today", "find_event"),
    ("Show me events at the student union", "find_event"),
    ("What activities are happening in the auditorium", "find_event"),
    ("Any workshops at the computer lab", "find_event"),
    ("Events this week at the library", "find_event"),
    ("Is there a seminar today", "find_event"),
    ("What events are planned at the sports centre", "find_event"),
    ("Any career fairs coming up", "find_event"),
    ("Student club meetings this week", "find_event"),
    ("Upcoming events at the science lab", "find_event"),
    ("What is happening at the cafeteria today", "find_event"),
    ("Are there any activities at the food court", "find_event"),
    # ask_description (11)
    ("Tell me about the library", "ask_description"),
    ("What is the computer lab", "ask_description"),
    ("Describe the auditorium", "ask_description"),
    ("What facilities does the sports centre have", "ask_description"),
    ("Information about the seminar room", "ask_description"),
    ("What services are available at the administration office", "ask_description"),
    ("What can I do at the student union", "ask_description"),
    ("Tell me about the science laboratory", "ask_description"),
    ("What does the bookstore offer", "ask_description"),
    ("Details about the cafeteria", "ask_description"),
    ("What equipment is in the computer lab", "ask_description"),
]


def generate_audio():
    out_dir = os.path.join(os.path.dirname(__file__), "dataset", "audio")
    os.makedirs(out_dir, exist_ok=True)

    manifest = []
    for i, (text, intent) in enumerate(AUDIO_QUERIES):
        filename = f"audio_{i+1:03d}.mp3"
        filepath = os.path.join(out_dir, filename)

        print(f"  [{i+1}/{len(AUDIO_QUERIES)}] Generating: {text}")
        tts = gTTS(text=text, lang="en")
        tts.save(filepath)

        manifest.append({
            "filename": filename,
            "text": text,
            "intent": intent,
        })

    # Save manifest
    manifest_path = os.path.join(out_dir, "audio_manifest.csv")
    with open(manifest_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["filename", "text", "intent"])
        writer.writeheader()
        writer.writerows(manifest)

    print(f"\nGenerated {len(manifest)} audio files -> {out_dir}")
    print(f"Manifest saved -> {manifest_path}")


if __name__ == "__main__":
    generate_audio()
