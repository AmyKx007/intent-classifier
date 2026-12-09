"""Step 3: fit baselines on train.csv, score on the hand-verified test set.
Usage: python src/train_eval.py"""
import pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC, SVC
from sklearn.metrics import (classification_report, confusion_matrix,
                             ConfusionMatrixDisplay, f1_score, accuracy_score)

tr = pd.read_csv("data/train_all.csv").dropna()
te = pd.read_csv("data/test_verified.csv").dropna()
Xtr, ytr = tr["query"].astype(str), tr["intent"]
Xte, yte = te["query"].astype(str), te["intent"]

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
    pipe = Pipeline([("f", feats()), ("clf", clf)]).fit(Xtr, ytr)
    p = pipe.predict(Xte); preds[name] = p
    rows.append({"model": name, "accuracy": accuracy_score(yte, p),
                 "macro_f1": f1_score(yte, p, average="macro")})
    print(f"{name:11s} acc={rows[-1]['accuracy']:.3f} macroF1={rows[-1]['macro_f1']:.3f}")

res = pd.DataFrame(rows).sort_values("macro_f1", ascending=False)
res.to_csv("results/baselines.csv", index=False)
best = res.iloc[0]["model"]
print(f"\nBest: {best}\n", classification_report(yte, preds[best], zero_division=0))
labels = sorted(yte.unique())
ConfusionMatrixDisplay(confusion_matrix(yte, preds[best], labels=labels),
                       display_labels=labels).plot(xticks_rotation=30)
plt.title(f"{best} on hand-verified test set"); plt.tight_layout()
plt.savefig("results/confusion_matrix_verified.png", dpi=150)
err = te.assign(pred=preds[best])[lambda d: d.intent != d.pred][["query", "intent", "pred"]]
err.to_csv("results/errors_verified.csv", index=False)
print(f"{len(err)} errors saved to results/errors_verified.csv")
