"""Streamlit demo: type a keyword -> predicted search intent + topic + content advice.
Run from the project root:  streamlit run app.py"""
import os
import numpy as np, pandas as pd, streamlit as st, torch
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForSequenceClassification

LABELS = ["commercial", "informational", "navigational", "transactional"]   # same order as training
ADVICE = {
    "informational": "Write a blog post or guide that answers the question.",
    "commercial": "Build a comparison or 'best of' page.",
    "transactional": "Build a product or service landing page with a clear call to action.",
    "navigational": "The searcher wants one specific site or page (a brand or login page).",
}
# local model if it exists, otherwise download it from Hugging Face (used when deployed)
MODEL_PATH = "models/distilbert-intent" if os.path.isdir("models/distilbert-intent") else "AmyKx007/intent-distilbert"
st.set_page_config(page_title="Search Intent Classifier", layout="wide")

@st.cache_resource(show_spinner="Loading models (first time takes a minute)...")
def load_all():
    path = MODEL_PATH
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(path).float().eval()
    enc = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    kw = pd.read_csv("results/keywords_with_intent.csv")
    summ = pd.read_csv("results/cluster_summary.csv")
    names = {r.cluster: ", ".join(str(r.top_words).split(", ")[:3]) for r in summ.itertuples()}
    path = "results/keyword_embeddings.npy"
    if os.path.exists(path):
        E = np.load(path)
    else:
        E = enc.encode(kw["query"].astype(str).tolist(), batch_size=64, normalize_embeddings=True)
        np.save(path, E)
    return tok, model, enc, kw, names, E

tok, model, enc, kw, names, E = load_all()

def predict_intent(text):
    x = tok([text], padding="max_length", truncation=True, max_length=32, return_tensors="pt")
    with torch.no_grad():
        probs = torch.softmax(model(**x).logits, dim=-1)[0].numpy()
    return dict(zip(LABELS, probs))

def find_topic(text, k=5):
    q = enc.encode([text], normalize_embeddings=True)[0]
    sims = E @ q
    top = np.argsort(-sims)[:k]
    cluster = int(kw["cluster"].iloc[top].mode().iloc[0])
    near = kw.iloc[top][["query", "final_intent"]].assign(similarity=sims[top].round(2))
    return cluster, near, float(sims[top[0]])

st.title("Search Intent Classifier + Keyword Clusterer")
st.caption("Fine-tuned DistilBERT predicts what a searcher wants. Sentence embeddings place the keyword in a topic cluster.")
tab1, tab2, tab3 = st.tabs(["Try a keyword", "Content map", "How good is it?"])

with tab1:
    examples = ["best vpn for iphone", "hotels in manali", "hdfc credit card login", "how to lose weight fast"]
    cols = st.columns(len(examples))
    for c, ex in zip(cols, examples):
        if c.button(ex):
            st.session_state["kw"] = ex
    text = st.text_input("Type a search keyword", key="kw").strip().lower()
    if text:
        probs = predict_intent(text)
        intent = max(probs, key=probs.get)
        cluster, near, top_sim = find_topic(text)
        left, right = st.columns(2)
        with left:
            st.subheader(f"Intent: {intent}")
            st.write(f"Confidence: {probs[intent]:.0%}")
            st.bar_chart(pd.Series(probs, name="probability"))
            st.info(ADVICE[intent])
        with right:
            st.subheader("Topic cluster")
            if top_sim < 0.55:
                st.write("This keyword is far from every topic in the dataset, so the topic below is a weak guess.")
            st.write(f"**{names[cluster]}**")
            st.write("Most similar keywords we know:")
            st.dataframe(near.rename(columns={"final_intent": "intent"}), hide_index=True)

with tab2:
    st.write("Intent mix per topic cluster, over all keywords. Known labels are kept; the model fills the rest.")
    st.dataframe(pd.read_csv("results/content_map.csv"), hide_index=True)
    if os.path.exists("results/content_map.png"):
        st.image("results/content_map.png")

with tab3:
    st.write("Scores on 299 hand-verified queries the models never trained on.")
    st.table(pd.DataFrame({
        "model": ["TF-IDF + Logistic Regression", "Embeddings + TF-IDF + Logistic Regression", "Fine-tuned DistilBERT"],
        "accuracy": [0.749, 0.773, 0.803],
        "macro-F1": [0.704, 0.720, 0.767],
    }))
    st.write("Label quality: a manual check of 300 rule-made labels found about 9.7% wrong. "
             "Intent predictions for unlabeled keywords are roughly 80% accurate, so the content map is approximate.")
