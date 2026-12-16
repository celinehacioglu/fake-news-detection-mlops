"""
This file is the project’s web interface. The user pastes a news headline and the text of the
article;
the interface sends this to the API and displays the result. The screen shows whether the news is
real or fake,
the probability that it is fake, and the words that most influenced the decision.
If the probability is between 35% and 65%, a message states that the model is unsure.
The side panel displays the model type, score, the number of news articles used for training, and
its limitations.
There is also a ready-made sample news article for testing. The interface communicates with the
model exclusively via the API.
To run it, use the following command: “streamlit run app/streamlit_app.py”
"""

import os

import pandas as pd
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")

EXAMPLE_TITLE = "Senate passes budget bill after late-night session"
EXAMPLE_TEXT = (
    "The Senate approved a two-year budget agreement early on Friday, sending the measure "
    "to the House of Representatives after a brief overnight lapse in government funding. "
    "The bill passed by a vote of 71 to 28, lawmakers said. The agreement raises spending "
    "limits for defence and domestic programmes and extends the federal borrowing limit "
    "until March next year, according to a summary released by the budget committee."
)

st.set_page_config(page_title="Fake News Detector", page_icon="📰", layout="centered")
st.title("Fake News Detector")
st.caption("Paste an English news article to see how the model classifies it and why.")


@st.cache_data(ttl=60)
def fetch_model_info() -> dict | None:
    try:
        return requests.get(f"{API_URL}/model-info", timeout=5).json()
    except requests.RequestException:
        return None


with st.sidebar:
    st.header("Model")
    info = fetch_model_info()
    if info is None:
        st.error(f"The API is not reachable at {API_URL}.")
    else:
        st.write(f"**Type:** {info['model'].replace('_', ' ')}")
        st.write(f"**Registry version:** {info['mlflow']['version']} ({info['mlflow']['alias']})")
        st.write(f"**Validation F1:** {info['validation_metrics']['f1']:.3f}")
        st.write(f"**Trained on:** {info['train_rows']:,} articles")
        st.write(f"**Code version:** `{info['git_commit']}`")
    st.divider()
    st.subheader("Limitations")
    st.write(
        "The model learned from US political news published between 2015 and 2018. "
        "It recognises writing style, not facts: it cannot verify a claim. On other "
        "topics, such as celebrity news, its accuracy drops sharply. Treat the result "
        "as a signal for review, not as a verdict."
    )

if st.button("Load an example"):
    st.session_state["title"] = EXAMPLE_TITLE
    st.session_state["text"] = EXAMPLE_TEXT

title = st.text_input("Headline (optional)", key="title")
text = st.text_area("Article text", height=260, key="text")

if st.button("Analyse", type="primary", disabled=not text.strip()):
    try:
        response = requests.post(
            f"{API_URL}/predict", json={"title": title, "text": text}, timeout=30
        )
    except requests.RequestException:
        st.error("The API did not respond. Is it running?")
        st.stop()

    if response.status_code != 200:
        detail = response.json().get("detail", "The request was rejected.")
        st.warning(detail if isinstance(detail, str) else "Please check the article text.")
        st.stop()

    result = response.json()
    probability = result["fake_probability"]
    left, right = st.columns(2)
    left.metric("Classification", "Likely fake" if result["label"] == "fake" else "Likely real")
    right.metric("Probability of being fake", f"{probability:.0%}")
    st.progress(probability)
    if 0.35 < probability < 0.65:
        st.info("The model is uncertain about this article.")

    st.subheader("Which words drove the result?")
    terms = pd.DataFrame(result["top_terms"])
    if terms.empty:
        st.write("None of the words in this article are known to the model.")
    else:
        terms = terms.set_index("term")
        chart = pd.DataFrame(
            {
                "towards fake": terms["contribution"].clip(lower=0),
                "towards real": terms["contribution"].clip(upper=0),
            }
        )
        st.bar_chart(chart, horizontal=True, color=["#e34948", "#2a78d6"])
        st.caption(
            "Each bar is the exact contribution of a term to the model's decision score "
            f"({result['word_count']} words analysed)."
        )
