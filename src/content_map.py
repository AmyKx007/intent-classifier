"""Step 8: turn clusters + intent predictions into a content map.
Usage: python src/content_map.py"""
import numpy as np, pandas as pd, torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from transformers import AutoTokenizer, AutoModelForSequenceClassification

LABELS = ["commercial", "informational", "navigational", "transactional"]   # same order as training (sorted)
MAXLEN = 32

kw = pd.read_csv("results/clusters.csv")          # query, intent (known labels, else empty), cluster
summ = pd.read_csv("results/cluster_summary.csv")
tok = AutoTokenizer.from_pretrained("models/distilbert-intent")
model = AutoModelForSequenceClassification.from_pretrained("models/distilbert-intent").eval()

preds = []
with torch.no_grad():
    for i in range(0, len(kw), 128):
        enc = tok(kw["query"].iloc[i:i+128].astype(str).tolist(), padding="max_length",
                  truncation=True, max_length=MAXLEN, return_tensors="pt")
        preds += model(**enc).logits.argmax(-1).tolist()
kw["predicted_intent"] = [LABELS[p] for p in preds]
# known (hand/rule-checked) label wins; the model fills the gaps
kw["final_intent"] = kw["intent"].fillna(kw["predicted_intent"])
kw["intent_source"] = np.where(kw["intent"].notna(), "labeled", "predicted")
kw.to_csv("results/keywords_with_intent.csv", index=False)
print(kw["intent_source"].value_counts().to_dict())

# cluster names from their top words
name = {r.cluster: ", ".join(str(r.top_words).split(", ")[:3]) for r in summ.itertuples()}
kw["topic"] = kw["cluster"].map(name)
counts = pd.crosstab(kw["topic"], kw["final_intent"]).reindex(columns=LABELS, fill_value=0)
pct = (counts.div(counts.sum(1), axis=0) * 100).round(0).astype(int)
advice = {"informational": "blog posts / guides", "commercial": "comparison / best-of pages",
          "transactional": "product or service landing pages", "navigational": "brand / login pages"}
out = pct.copy()
out.insert(0, "keywords", counts.sum(1))
out["main_intent"] = pct.idxmax(1)
out["content_to_build"] = out["main_intent"].map(advice)
out = out.sort_values("keywords", ascending=False)
out.to_csv("results/content_map.csv")
print(out.to_string())

ax = pct.loc[out.index].plot(kind="barh", stacked=True, figsize=(10, 6), width=0.8)
ax.set_xlabel("% of keywords"); ax.set_ylabel(""); ax.invert_yaxis()
plt.title("Search intent by topic cluster"); plt.legend(loc="lower right", fontsize=8)
plt.tight_layout(); plt.savefig("results/content_map.png", dpi=150)
print("saved keywords_with_intent.csv, content_map.csv, content_map.png")
