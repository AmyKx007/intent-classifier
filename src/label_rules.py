"""Step 1: weak-label queries with rules, then YOU correct the labels by hand.
Usage: python src/label_rules.py data/keywords.csv data/labeled.csv
Input CSV needs a `query` column. Output adds `intent` and `rule_hit`.
Open labeled.csv, fix rows where rule_hit is False first, then keep going until 1500+ are verified."""
import re, sys
import pandas as pd

RULES = [  # order = priority
    ("transactional", r"\b(buy|price|prices|pricing|cost|cheap|discount|coupon|deal|order|hire|quote|book|booking|for sale|near me|appointment|subscribe|download|free trial)\b"),
    ("commercial", r"\b(best|top|review|reviews|vs|versus|compare|comparison|alternative|alternatives|rated|worth it)\b"),
    ("navigational", r"\b(login|log in|sign in|signin|official|website|contact|customer service|app)\b|\.com\b|\.org\b"),
    ("informational", r"\b(how|what|why|when|where|who|which|guide|tutorial|tips|examples|meaning|ideas|learn|can|does|is|are)\b"),
]

def label(q: str):
    q = q.lower()
    for intent, pat in RULES:
        if re.search(pat, q):
            return intent, True
    return "informational", False  # default, needs manual check

if __name__ == "__main__":
    src, dst = sys.argv[1], sys.argv[2]
    df = pd.read_csv(src)
    df["query"] = df["query"].astype(str).str.strip()
    df = df.drop_duplicates("query")
    df[["intent", "rule_hit"]] = df["query"].apply(lambda q: pd.Series(label(q)))
    df.sort_values("rule_hit").to_csv(dst, index=False)  # unsure rows first
    print(df["intent"].value_counts(), f"\nrule_hit=False (review first): {(~df.rule_hit).sum()}")
