"""Step 5 (first deep learning step): sentence embeddings + Logistic Regression.
A pretrained neural network turns each query into 384 numbers that capture its meaning.
Usage: python src/embed_eval.py"""
import numpy as np, pandas as pd
from scipy.sparse import hstack, csr_matrix
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, classification_report

tr = pd.read_csv("data/train_all.csv").dropna()
te = pd.read_csv("data/test_verified.csv").dropna()
Xtr, ytr = tr["query"].astype(str).tolist(), tr["intent"]
Xte, yte = te["query"].astype(str).tolist(), te["intent"]

print("Loading model (first run downloads ~90 MB)...")
enc = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
Etr = enc.encode(Xtr, batch_size=64, show_progress_bar=True, normalize_embeddings=True)
Ete = enc.encode(Xte, batch_size=64, normalize_embeddings=True)
np.save("results/emb_train.npy", Etr); np.save("results/emb_test.npy", Ete)

rows = {}
# A) embeddings only
for C in [1, 10, 50]:
    clf = LogisticRegression(max_iter=3000, C=C, class_weight="balanced").fit(Etr, ytr)
    p = clf.predict(Ete)
    rows[f"embeddings C={C}"] = (accuracy_score(yte, p), f1_score(yte, p, average="macro"), p)

# B) embeddings + TF-IDF together
tf = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit(Xtr)
Ctr = hstack([tf.transform(Xtr), csr_matrix(Etr)]).tocsr()
Cte = hstack([tf.transform(Xte), csr_matrix(Ete)]).tocsr()
for C in [1, 10]:
    clf = LogisticRegression(max_iter=3000, C=C, class_weight="balanced").fit(Ctr, ytr)
    p = clf.predict(Cte)
    rows[f"embeddings + tfidf C={C}"] = (accuracy_score(yte, p), f1_score(yte, p, average="macro"), p)

print("\nTF-IDF baseline for comparison: LogReg acc=0.749 macroF1=0.704\n")
out = []
for name, (a, f, _) in rows.items():
    print(f"{name:28s} acc={a:.3f} macroF1={f:.3f}")
    out.append({"setup": name, "accuracy": round(a, 3), "macro_f1": round(f, 3)})
pd.DataFrame(out).to_csv("results/embeddings.csv", index=False)

best = max(rows, key=lambda k: rows[k][1])
print(f"\nBest: {best}\n", classification_report(yte, rows[best][2], zero_division=0))
te.assign(pred=rows[best][2])[lambda d: d.intent != d.pred][["query", "intent", "pred"]].to_csv(
    "results/errors_embeddings.csv", index=False)
