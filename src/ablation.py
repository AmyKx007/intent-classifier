"""Step 4: ablation - does adding handcrafted intent features help?
Usage: python src/ablation.py"""
import re
import numpy as np, pandas as pd
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.preprocessing import FunctionTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import f1_score, accuracy_score

tr = pd.read_csv("data/train_all.csv").dropna()
te = pd.read_csv("data/test_verified.csv").dropna()
Xtr, ytr = tr["query"].astype(str), tr["intent"]
Xte, yte = te["query"].astype(str), te["intent"]

# each hint = one yes/no (1/0) column
HINTS = {
    "buy_word":   r"\b(buy|price|prices|cost|cheap|order|sale|discount|offers?|rent|book|booking|under \d+|below \d+|near me)\b",
    "question":   r"\b(how|what|why|when|where|who|kya|kaise|meaning|difference|tips|benefits|guide)\b",
    "compare":    r"\b(best|top|vs|versus|compare|review|reviews|alternatives?|better|which)\b",
    "nav_word":   r"\b(login|log in|sign in|portal|official|website|customer care|helpline)\b",
    "place":      r"\b(delhi|mumbai|pune|noida|gurgaon|chennai|kolkata|bangalore|hyderabad|jaipur|lucknow|dwarka|london|texas|dubai|manali|ooty|kochi|goa)\b",
    "has_number": r"\d",
    "bank_brand": r"\b(hdfc|icici|sbi|axis|kotak|yes bank|union bank|pnb|rbl|idfc|federal bank)\b",
    "short_query": None,   # 1-2 words
}
def hint_matrix(texts):
    rows = []
    for t in texts:
        t = t.lower()
        row = [1 if (p and re.search(p, t)) else 0 for k, p in HINTS.items() if k != "short_query"]
        row.append(1 if len(t.split()) <= 2 else 0)
        rows.append(row)
    return csr_matrix(np.array(rows, dtype=float))
hints = FunctionTransformer(hint_matrix)

word = lambda: TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
char = lambda: TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True)

setups = {
    "word only":            lambda: FeatureUnion([("w", word())]),
    "char only":            lambda: FeatureUnion([("c", char())]),
    "word + char":          lambda: FeatureUnion([("w", word()), ("c", char())]),
    "word + hints":         lambda: FeatureUnion([("w", word()), ("h", hints)]),
    "word + char + hints":  lambda: FeatureUnion([("w", word()), ("c", char()), ("h", hints)]),
}
clfs = {
    "LogReg":    lambda: LogisticRegression(max_iter=2000, class_weight="balanced"),
    "LinearSVM": lambda: LinearSVC(class_weight="balanced"),
}
rows = []
for sname, sf in setups.items():
    for cname, cf in clfs.items():
        p = Pipeline([("f", sf()), ("clf", cf())]).fit(Xtr, ytr).predict(Xte)
        rows.append({"features": sname, "model": cname,
                     "accuracy": round(accuracy_score(yte, p), 3),
                     "macro_f1": round(f1_score(yte, p, average="macro"), 3)})
res = pd.DataFrame(rows)
print(res.to_string(index=False))
res.to_csv("results/ablation.csv", index=False)
