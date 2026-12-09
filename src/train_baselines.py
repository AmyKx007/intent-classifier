"""Step 2: compare classical baselines with stratified k-fold CV.
Usage: python src/train_baselines.py data/labeled.csv"""
import sys, json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC, SVC
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay, f1_score, accuracy_score

df = pd.read_csv(sys.argv[1]).dropna(subset=["query", "intent"])
X, y = df["query"].astype(str), df["intent"]
k = max(2, min(5, int(y.value_counts().min())))
cv = StratifiedKFold(n_splits=k, shuffle=True, random_state=42)

def feats():
    return FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True)),
    ])

models = {
    "NaiveBayes": MultinomialNB(),
    "LogReg": LogisticRegression(max_iter=2000, class_weight="balanced"),
    "kNN": KNeighborsClassifier(n_neighbors=5, metric="cosine"),
    "LinearSVM": LinearSVC(class_weight="balanced"),
    "RBF_SVM": SVC(kernel="rbf", C=10, class_weight="balanced"),
}
rows, preds = [], {}
for name, clf in models.items():
    pipe = Pipeline([("f", feats()), ("clf", clf)])
    p = cross_val_predict(pipe, X, y, cv=cv)
    preds[name] = p
    rows.append({"model": name, "accuracy": accuracy_score(y, p), "macro_f1": f1_score(y, p, average="macro")})
    print(f"{name:11s} acc={rows[-1]['accuracy']:.3f} macroF1={rows[-1]['macro_f1']:.3f}")

res = pd.DataFrame(rows).sort_values("macro_f1", ascending=False)
res.to_csv("results/baselines.csv", index=False)
best = res.iloc[0]["model"]
print(f"\nBest: {best}\n", classification_report(y, preds[best]))
labels = sorted(y.unique())
ConfusionMatrixDisplay(confusion_matrix(y, preds[best], labels=labels), display_labels=labels).plot(xticks_rotation=30)
plt.title(f"{best} ({k}-fold CV)"); plt.tight_layout(); plt.savefig("results/confusion_matrix.png", dpi=150)
# misclassified examples for error analysis
err = df.assign(pred=preds[best])[lambda d: d.intent != d.pred][["query", "intent", "pred"]]
err.to_csv("results/errors.csv", index=False); print(f"{len(err)} errors saved to results/errors.csv")
