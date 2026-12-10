"""Step 7: group all keywords into topic clusters (unsupervised: no labels used).
Pipeline: sentence embeddings -> PCA (50 dims) -> k-means, choose k by silhouette score.
Usage: python src/cluster_keywords.py"""
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sentence_transformers import SentenceTransformer
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.feature_extraction.text import CountVectorizer

kw = pd.read_csv("data/keywords.csv").dropna()
kw["query"] = kw["query"].astype(str).str.strip().str.lower()
kw = kw.drop_duplicates("query").reset_index(drop=True)
print(len(kw), "keywords")

# known intent labels (only for the ~2,300 queries we labeled) - used for reading clusters, not for clustering
lab = pd.concat([pd.read_csv("data/train_all.csv"), pd.read_csv("data/test_verified.csv")]).drop_duplicates("query")
kw = kw.merge(lab, on="query", how="left")

enc = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
E = enc.encode(kw["query"].tolist(), batch_size=64, show_progress_bar=True, normalize_embeddings=True)

pca = PCA(n_components=50, random_state=42).fit(E)
Z = pca.transform(E)
print(f"PCA: 384 -> 50 dims, keeps {pca.explained_variance_ratio_.sum():.1%} of the variance")

scores = {}
for k in [8, 10, 12, 15, 18, 20, 25]:
    km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(Z)
    scores[k] = silhouette_score(Z, km.labels_)
    print(f"k={k:2d} silhouette={scores[k]:.3f}")
best_k = max(scores, key=scores.get)
print("best k:", best_k)
km = KMeans(n_clusters=best_k, n_init=10, random_state=42).fit(Z)
kw["cluster"] = km.labels_

# describe each cluster: top words, closest-to-centre queries, intent mix
cv = CountVectorizer(stop_words="english", min_df=3)
rows = []
for c in range(best_k):
    idx = np.where(kw["cluster"] == c)[0]
    words = cv.fit_transform(kw.loc[idx, "query"])
    top = np.array(cv.get_feature_names_out())[np.argsort(-np.asarray(words.sum(0)).ravel())[:6]]
    d = np.linalg.norm(Z[idx] - km.cluster_centers_[c], axis=1)
    examples = kw.loc[idx[np.argsort(d)[:4]], "query"].tolist()
    mix = kw.loc[idx, "intent"].value_counts(normalize=True).round(2).to_dict()
    rows.append({"cluster": c, "size": len(idx), "top_words": ", ".join(top),
                 "examples": " | ".join(examples), "intent_mix": mix})
summary = pd.DataFrame(rows).sort_values("size", ascending=False)
summary.to_csv("results/cluster_summary.csv", index=False)
kw.to_csv("results/clusters.csv", index=False)
print(summary[["cluster", "size", "top_words"]].to_string(index=False))

# 2-D picture of the clusters
P = PCA(n_components=2, random_state=42).fit_transform(E)
plt.figure(figsize=(9, 7))
plt.scatter(P[:, 0], P[:, 1], c=kw["cluster"], cmap="tab20", s=5)
plt.title(f"Keyword clusters (k={best_k}), PCA 2-D view"); plt.tight_layout()
plt.savefig("results/cluster_plot.png", dpi=150)
print("saved results/clusters.csv, cluster_summary.csv, cluster_plot.png")
