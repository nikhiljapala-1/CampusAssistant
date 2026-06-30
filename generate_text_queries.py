"""
Generate Synthetic Text Queries Dataset
========================================
Creates ~200 synthetic campus queries with intent labels for DistilBERT training.
Intents: find_location, ask_hours, find_event, ask_description
"""

import csv, os

# ── Campus locations from knowledge base ──
LOCATIONS = [
    "library", "lecture hall", "computer lab", "administration office",
    "auditorium", "seminar room", "student union", "bookstore",
    "sports centre", "science lab", "cafeteria", "food court",
    "corridor", "staircase", "waiting area"
]

LOCATION_FULL = [
    "Central Library", "Lecture Hall A", "Computer Lab", "Administration Office",
    "Auditorium", "Seminar Room", "Student Union", "Campus Bookstore",
    "Sports Centre", "Science Lab", "Cafeteria", "Food Court",
    "Building Corridor", "Staircase", "Student Waiting Area"
]

# ── Query templates per intent ──
FIND_LOCATION_TEMPLATES = [
    "where is the {loc}", "how do I get to the {loc}", "show me the {loc}",
    "take me to the {loc}", "find the {loc}", "I need to go to the {loc}",
    "can you direct me to the {loc}", "where can I find the {loc}",
    "I am looking for the {loc}", "navigate to the {loc}",
    "directions to the {loc}", "which building is the {loc} in",
    "point me to the {loc}", "how to reach the {loc}",
]

ASK_HOURS_TEMPLATES = [
    "what are the opening hours of the {loc}", "when does the {loc} open",
    "when does the {loc} close", "is the {loc} open now",
    "is the {loc} open today", "what time does the {loc} close",
    "what time does the {loc} open", "is the {loc} open on weekends",
    "is the {loc} open on Sundays", "{loc} opening hours",
    "{loc} schedule", "when can I visit the {loc}",
    "operating hours of the {loc}", "is the {loc} available now",
]

FIND_EVENT_TEMPLATES = [
    "any events at the {loc}", "what events are happening at the {loc}",
    "show me events at the {loc}", "are there any activities at the {loc}",
    "events today at the {loc}", "what is going on at the {loc}",
    "upcoming events at the {loc}", "any workshops at the {loc}",
    "is there anything happening at the {loc} today",
    "what activities are planned at the {loc}",
    "show me the schedule for the {loc}", "events this week at the {loc}",
    "any events today", "what events are happening on campus",
]

ASK_DESCRIPTION_TEMPLATES = [
    "tell me about the {loc}", "what is the {loc}", "describe the {loc}",
    "what facilities does the {loc} have", "information about the {loc}",
    "what can I do at the {loc}", "details about the {loc}",
    "what services are available at the {loc}", "explain the {loc}",
    "{loc} description", "what is available at the {loc}",
    "give me info about the {loc}", "what does the {loc} offer",
    "tell me more about the {loc}",
]


def generate_queries():
    """Generate ~200 queries with intent labels."""
    rows = []

    for loc in LOCATIONS:
        for tmpl in FIND_LOCATION_TEMPLATES[:4]:
            rows.append({"text": tmpl.format(loc=loc), "intent": "find_location"})

    for loc in LOCATIONS:
        for tmpl in ASK_HOURS_TEMPLATES[:4]:
            rows.append({"text": tmpl.format(loc=loc), "intent": "ask_hours"})

    for loc in LOCATIONS:
        for tmpl in FIND_EVENT_TEMPLATES[:4]:
            rows.append({"text": tmpl.format(loc=loc), "intent": "find_event"})

    for loc in LOCATIONS:
        for tmpl in ASK_DESCRIPTION_TEMPLATES[:4]:
            rows.append({"text": tmpl.format(loc=loc), "intent": "ask_description"})

    # Extra diverse queries
    extras = [
        ("where is the nearest bathroom", "find_location"),
        ("I need a quiet study area", "find_location"),
        ("find a quiet study area near the cafeteria", "find_location"),
        ("where do I submit my assignment", "find_location"),
        ("how do I get to the main entrance", "find_location"),
        ("what time does campus open", "ask_hours"),
        ("are facilities open during holidays", "ask_hours"),
        ("can I access the gym on Sunday", "ask_hours"),
        ("weekend hours for the library", "ask_hours"),
        ("closing time of the bookstore", "ask_hours"),
        ("any career fairs coming up", "find_event"),
        ("student club meetings today", "find_event"),
        ("when is the next seminar", "find_event"),
        ("cultural festival dates", "find_event"),
        ("hackathon registration", "find_event"),
        ("what courses are taught in lecture hall", "ask_description"),
        ("does the computer lab have printers", "ask_description"),
        ("tell me about campus facilities", "ask_description"),
        ("what equipment is in the science lab", "ask_description"),
        ("does the student union have vending machines", "ask_description"),
    ]
    for text, intent in extras:
        rows.append({"text": text, "intent": intent})

    return rows


if __name__ == "__main__":
    out_dir = os.path.join(os.path.dirname(__file__), "dataset")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "text_queries.csv")

    rows = generate_queries()
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["text", "intent"])
        writer.writeheader()
        writer.writerows(rows)

    # Print stats
    from collections import Counter
    counts = Counter(r["intent"] for r in rows)
    print(f"Generated {len(rows)} queries -> {out_path}")
    for intent, count in sorted(counts.items()):
        print(f"  {intent}: {count}")
