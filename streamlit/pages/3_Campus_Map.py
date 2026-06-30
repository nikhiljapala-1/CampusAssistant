"""
Campus Map - All Locations Browser
========================================
Browse all 15 campus facilities with details, search, and filter.
"""

import os
import sys
import json
import streamlit as st

# ── Path Setup ────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, BASE_DIR)

# ── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(page_title="Campus Map - Campus Assistant", page_icon="", layout="wide")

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

.loc-card {
    background: linear-gradient(145deg, rgba(30, 27, 75, 0.8), rgba(20, 18, 55, 0.9));
    border: 1px solid rgba(102, 126, 234, 0.2);
    border-radius: 20px; padding: 2rem; margin: 1rem 0;
    backdrop-filter: blur(10px); position: relative; overflow: hidden;
    transition: all 0.4s cubic-bezier(0.4, 0, 0.2, 1);
}

.loc-card::before {
    content: ''; position: absolute; top: 0; left: 0; right: 0; height: 4px;
    background: var(--card-gradient, linear-gradient(90deg, #667eea, #764ba2));
}

.loc-card:hover {
    transform: translateY(-4px);
    border-color: rgba(102, 126, 234, 0.4);
    box-shadow: 0 16px 50px rgba(102, 126, 234, 0.12);
}

.loc-header {
    display: flex; justify-content: space-between;
    align-items: flex-start; margin-bottom: 1rem;
}

.loc-name {
    font-size: 1.5rem; font-weight: 800;
    background: linear-gradient(135deg, #667eea, #a78bfa);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    background-clip: text;
}

.loc-id {
    background: rgba(102, 126, 234, 0.15); color: #a78bfa;
    padding: 4px 12px; border-radius: 20px; font-size: 0.75rem; font-weight: 600;
}

.loc-category {
    display: inline-block;
    background: linear-gradient(135deg, #667eea, #764ba2);
    color: white; padding: 4px 16px; border-radius: 20px;
    font-size: 0.8rem; font-weight: 600; margin-bottom: 1rem;
}

.loc-grid {
    display: grid; grid-template-columns: repeat(2, 1fr);
    gap: 1rem; margin-top: 1rem;
}

.loc-detail {
    background: rgba(15, 12, 41, 0.5);
    border: 1px solid rgba(102, 126, 234, 0.1);
    border-radius: 12px; padding: 1rem; transition: all 0.3s ease;
}

.loc-detail:hover { border-color: rgba(102, 126, 234, 0.3); }

.loc-detail-label {
    font-size: 0.7rem; color: #a78bfa; font-weight: 600;
    text-transform: uppercase; letter-spacing: 1px; margin-bottom: 0.4rem;
}

.loc-detail-value { font-size: 0.9rem; color: #e2e8f0; line-height: 1.5; }

.stats-bar {
    display: flex; justify-content: center; gap: 2rem; padding: 1.5rem;
    background: rgba(30, 27, 75, 0.5); border-radius: 16px;
    border: 1px solid rgba(102, 126, 234, 0.15); margin: 1.5rem 0;
}

.stats-bar-item { text-align: center; }

.stats-bar-number {
    font-size: 1.8rem; font-weight: 800;
    background: linear-gradient(135deg, #667eea, #a78bfa);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    background-clip: text;
}

.stats-bar-label {
    font-size: 0.75rem; color: #94a3b8;
    text-transform: uppercase; letter-spacing: 1px;
}

section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #1a1440 0%, #0f0c29 100%);
    border-right: 1px solid rgba(102, 126, 234, 0.15);
}

.gradient-divider {
    height: 2px;
    background: linear-gradient(90deg, transparent, rgba(102, 126, 234, 0.5), transparent);
    margin: 1.5rem 0; border: none;
}
</style>
""", unsafe_allow_html=True)


@st.cache_data
def load_knowledge_base():
    kb_path = os.path.join(BASE_DIR, "knowledge_base", "campus_kb.json")
    with open(kb_path, "r", encoding="utf-8") as f:
        return json.load(f)


CATEGORY_GRADIENTS = {
    "Library": "linear-gradient(90deg, #667eea, #5a67d8)",
    "Lecture Hall": "linear-gradient(90deg, #a78bfa, #8b5cf6)",
    "Laboratory": "linear-gradient(90deg, #f093fb, #f472b6)",
    "Office": "linear-gradient(90deg, #fbbf24, #f59e0b)",
    "Auditorium": "linear-gradient(90deg, #f87171, #ef4444)",
    "Seminar Room": "linear-gradient(90deg, #4ade80, #22c55e)",
    "Student Union": "linear-gradient(90deg, #38bdf8, #0ea5e9)",
    "Bookstore": "linear-gradient(90deg, #fb923c, #f97316)",
    "Sports Centre": "linear-gradient(90deg, #34d399, #10b981)",
    "Cafeteria": "linear-gradient(90deg, #fbbf24, #eab308)",
    "Food Court": "linear-gradient(90deg, #fb7185, #f43f5e)",
    "Corridor": "linear-gradient(90deg, #94a3b8, #64748b)",
    "Staircase": "linear-gradient(90deg, #a78bfa, #7c3aed)",
    "Waiting Area": "linear-gradient(90deg, #67e8f9, #22d3ee)",
}


def main():
    kb = load_knowledge_base()

    st.markdown("""
    <div class="page-header">
        <h1>Campus Map</h1>
        <p>Browse all campus facilities, filter by category, and search by name</p>
    </div>
    """, unsafe_allow_html=True)

    with st.sidebar:
        st.markdown("## Campus Map")
        st.markdown("---")
        st.markdown(f"### {len(kb)} Locations")
        for r in kb:
            st.markdown(f"- {r['building']}")

    categories = list(set(r['category'] for r in kb))
    st.markdown(f"""
    <div class="stats-bar">
        <div class="stats-bar-item">
            <div class="stats-bar-number">{len(kb)}</div>
            <div class="stats-bar-label">Locations</div>
        </div>
        <div class="stats-bar-item">
            <div class="stats-bar-number">{len(categories)}</div>
            <div class="stats-bar-label">Categories</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Filters ──
    col_search, col_category = st.columns([2, 1])
    with col_search:
        search_query = st.text_input(
            "Search locations",
            placeholder="Search by name, category, or description...",
            key="search_locations",
        )
    with col_category:
        all_categories = ["All"] + sorted(set(r["category"] for r in kb))
        selected_category = st.selectbox("Filter by category", all_categories, key="category_filter")

    filtered_kb = kb
    if search_query:
        q = search_query.lower()
        filtered_kb = [r for r in filtered_kb
                       if q in r["building"].lower()
                       or q in r["category"].lower()
                       or q in r["description"].lower()]
    if selected_category != "All":
        filtered_kb = [r for r in filtered_kb if r["category"] == selected_category]

    st.markdown(f"*Showing {len(filtered_kb)} of {len(kb)} locations*")
    st.markdown('<div class="gradient-divider"></div>', unsafe_allow_html=True)

    # ── Location Cards ──
    for i in range(0, len(filtered_kb), 2):
        cols = st.columns(2)
        for j, col in enumerate(cols):
            idx = i + j
            if idx >= len(filtered_kb):
                break
            record = filtered_kb[idx]
            gradient = CATEGORY_GRADIENTS.get(record['category'],
                                              "linear-gradient(90deg, #667eea, #764ba2)")
            with col:
                st.markdown(f"""
                <div class="loc-card" style="--card-gradient: {gradient};">
                    <div class="loc-header">
                        <div class="loc-name">{record['building']}</div>
                        <span class="loc-id">ID #{record['id']}</span>
                    </div>
                    <span class="loc-category">{record['category']}</span>
                    <div class="loc-grid">
                        <div class="loc-detail">
                            <div class="loc-detail-label">Description</div>
                            <div class="loc-detail-value">{record['description']}</div>
                        </div>
                        <div class="loc-detail">
                            <div class="loc-detail-label">Hours</div>
                            <div class="loc-detail-value">{record['hours']}</div>
                        </div>
                        <div class="loc-detail">
                            <div class="loc-detail-label">Events</div>
                            <div class="loc-detail-value">{record['events']}</div>
                        </div>
                        <div class="loc-detail">
                            <div class="loc-detail-label">Location</div>
                            <div class="loc-detail-value">{record['location']}<br/>
                            <span style="color: #94a3b8; font-size: 0.8rem;">GPS: {record.get('gps', 'N/A')}</span></div>
                        </div>
                    </div>
                </div>
                """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
