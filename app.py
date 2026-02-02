import streamlit as st
import pandas as pd
from data_loader import load_watchlist, save_review, load_reviews
from engine import WatchlistEngine

st.set_page_config(page_title="Global Watchlist Matcher", layout="wide")

st.title("Global Watchlist Matcher 🔎")
st.markdown("A three-tiered watchlist name-matching tool (String, Phonetic, Semantic). ⚖️")

# Sidebar: Sensitivity Threshold
threshold = st.sidebar.slider("Sensitivity Threshold (%) — higher reduces false positives", min_value=50, max_value=100, value=80, step=1)
st.sidebar.markdown("**Tip:** Setting a higher threshold reduces noise at the cost of missing borderline matches.")

# Load data and engine (cached via st.cache_resource to avoid reloading the model on every interaction)
@st.cache_data
def _load_data():
    df = load_watchlist()
    return df

@st.cache_resource
def _get_engine(df, cache_version=2):  # Increment version to bust cache
    return WatchlistEngine(df)

watch_df = _load_data()
engine = _get_engine(watch_df, cache_version=2)

# Input form
with st.form(key="match_form"):
    st.subheader("Customer to screen")
    name = st.text_input("Full name", placeholder="e.g., John Smyth")
    dob = st.text_input("Date of Birth (optional) — YYYY-MM-DD", placeholder="1980-01-01")
    submit = st.form_submit_button("Run Match")

if submit:
    if not name.strip():
        st.warning("Please enter a name to screen.")
    else:
        with st.spinner("Running match engine..."):
            candidates = engine.match(name, dob, top_k=25)
        # Filter by threshold
        filtered = [c for c in candidates if c["overall_score"] >= threshold]

        st.subheader(f"Matches for '{name}' (threshold: {threshold}%) — {len(filtered)} found")

        if not filtered:
            st.success("No matches above threshold. Consider lowering the sensitivity threshold to see more candidates.")
        else:
            for i, c in enumerate(filtered):
                cols = st.columns([1, 3, 2, 2])
                with cols[0]:
                    st.metric(label="#", value=i + 1)
                with cols[1]:
                    st.markdown(f"**Watchlist Name:** {c['watch_name']}")
                    st.markdown(f"**Watch DOB:** {c.get('watch_dob', '')}")
                with cols[2]:
                    st.markdown(f"**Score:** {c['overall_score']:.0f}%")
                with cols[3]:
                    if st.button(f"Mark True Positive - {i}"):
                        save_review({
                            "input_name": name,
                            "input_dob": dob,
                            "watch_name": c["watch_name"],
                            "watch_dob": c.get("watch_dob", ""),
                            "score": c["overall_score"],
                            "decision": "True Positive",
                            "evidence": c["evidence"],
                        })
                        st.experimental_rerun()
                    if st.button(f"Mark False Positive - {i}"):
                        save_review({
                            "input_name": name,
                            "input_dob": dob,
                            "watch_name": c["watch_name"],
                            "watch_dob": c.get("watch_dob", ""),
                            "score": c["overall_score"],
                            "decision": "False Positive",
                            "evidence": c["evidence"],
                        })
                        st.experimental_rerun()
                # Evidence box
                with st.expander("Match Evidence"):
                    st.write(c["evidence"]) 

# Compliance Dashboard
st.sidebar.header("Compliance Dashboard 📋")
if st.sidebar.checkbox("Show manual reviews", value=False):
    revs = load_reviews()
    st.subheader("Manual Reviews")
    if revs.empty:
        st.info("No manual reviews captured yet.")
    else:
        st.dataframe(revs.sort_values("timestamp", ascending=False))

# Footer: explanation of the system
st.markdown("---")
st.markdown("**How matches are determined (Match Reasoner):**")
st.markdown("- Level 1: String similarity (RapidFuzz token sort ratio).\n- Level 2: Phonetic matching (Metaphone via Jellyfish).\n- Level 3: Semantic embeddings (Sentence-Transformers).")
st.markdown("The system combines these signals into a single score (string: 50%, phonetic: 20%, semantic: 30%). Use the Sensitivity Threshold slider to manage false positives.")

st.caption("Built for demonstration / testing purposes. Not for production use without further validation and audit.")