# Search Intent Classifier + Keyword Clusterer

**Live demo:** https://intent-classifier-bpmiyos8z6rkuuek8ftkqo.streamlit.app/

Predicts **what a searcher wants** (search intent) for any keyword, and groups keywords into **topic clusters**. Combined, they give an SEO team a **content map**: for each topic, which kind of page to build.

Built as an end-to-end ML/DL project: data collection, labeling, baselines, ablation, a fine-tuned DistilBERT, clustering and a Streamlit demo.

## Results

Scores on **299 hand-verified queries** that no model trained on.

| Model | Accuracy | Macro-F1 |
|---|---|---|
| TF-IDF + Logistic Regression | 0.749 | 0.704 |
| Sentence embeddings + TF-IDF + Logistic Regression | 0.773 | 0.720 |
| **Fine-tuned DistilBERT** | **0.803** | **0.767** |

Macro-F1 is the main metric because the classes are unbalanced (navigational is rare).

### Classical baselines (same test set)

| Model | Accuracy | Macro-F1 |
|---|---|---|
| Naive Bayes | 0.635 | 0.409 |
| k-NN (cosine) | 0.635 | 0.579 |
| RBF SVM | 0.769 | 0.659 |
| Linear SVM | 0.789 | 0.695 |
| Logistic Regression | 0.749 | 0.704 |

### Ablation: do handcrafted intent features help?

| Features | LogReg macro-F1 | LinearSVM macro-F1 |
|---|---|---|
| word TF-IDF only | 0.698 | 0.670 |
| char TF-IDF only | 0.686 | 0.670 |
| word + char | **0.704** | **0.695** |
| word + handcrafted hints | 0.688 | 0.672 |
| word + char + hints | 0.695 | 0.693 |

The hint features (buy words, question words, place names, bank names) did **not** help. TF-IDF already sees those words. Sentence embeddings and fine-tuning helped because they capture meaning, not just words.

## Intent classes

| Intent | Meaning | Example |
|---|---|---|
| informational | wants to learn | "how does a vpn work" |
| commercial | comparing before choosing | "best running shoes for flat feet" |
| transactional | ready to buy or book | "hotels in manali" |
| navigational | wants one specific site | "hdfc credit card login" |

## Content map (topic x intent)

Intent mix per topic cluster over all 6,742 keywords. Known labels are kept and the model fills the rest.

| Topic | Main intent | Share | Content to build |
|---|---|---|---|
| hotels | transactional | 83% | landing pages |
| dentist | transactional | 75% | service pages |
| laptops | transactional | 68% | product pages |
| running shoes | transactional | 60% | product pages |
| online courses | informational | 87% | guides |
| email marketing | informational | 88% | blog posts |
| weight loss | informational | 80% | guides |
| loans / credit cards | informational | 79% | explainers |
| VPN | commercial | 44% | comparison pages |
| CRM software | informational / commercial | 50% / 41% | guides + comparisons |

## How it works

1. **Data:** 6,742 unique keywords from Google autocomplete for 13 seed topics (running shoes, VPN, CRM software, laptop, yoga, email marketing, online courses, dentist, credit card, hotels, protein powder, home loan, weight loss), India locale.
2. **Labels:** regex rules plus manual overrides, assisted by an AI model, then a **manual spot-check of 300 rows**. That check found **9.7% of the rule-made labels wrong**, and the rules were fixed from those errors.
3. **Split:** the 299 hand-verified queries are the **test set** and are never used for training. Training uses 2,036 other labeled rows.
4. **Models:** 5 classical baselines on TF-IDF (word 1-2 grams + character 2-5 grams), then sentence embeddings (all-MiniLM-L6-v2), then DistilBERT fine-tuned with class-weighted cross-entropy. The best epoch is chosen on a validation split taken from the training data, so the test set stays untouched until the end.
5. **Clustering:** sentence embeddings, PCA to 50 dimensions, k-means. k is chosen by silhouette score (k=12, silhouette 0.378).
6. **Content map:** DistilBERT predicts intent for unlabeled keywords, then intent is counted per cluster.

## Run it

```
pip install -r requirements.txt

python src/train_eval.py            # classical baselines on the verified test set
python src/ablation.py              # feature ablation table
python src/embed_eval.py            # sentence embeddings
python src/finetune_distilbert.py   # fine-tune DistilBERT, saves models/distilbert-intent (not in git)
python src/cluster_keywords.py      # topic clusters
python src/content_map.py           # topic x intent table
streamlit run app.py                # demo
```

The fine-tuned model (about 250 MB) is not stored in git. Run `finetune_distilbert.py` to create it (a few minutes on CPU).

## Project layout

```
app.py                      Streamlit demo
data/                       keywords, train set, verified test set
src/                        training, evaluation, clustering and content-map scripts
results/                    scores, errors, cluster summary, content map
```

## Limitations

- **Small, hard test set:** 299 queries, and about two thirds were picked because the labeling rules were unsure about them. Real accuracy on typical queries is probably higher, but the test number is the honest one.
- **Label noise:** training labels are about 90% correct (measured). Predicted intents for unlabeled keywords are about 80% accurate, so the content map is approximate.
- **Narrow domain:** the keywords come from 13 seed topics. Keywords outside those topics (for example pet care) get a weak topic match. The demo warns when the match is weak.
- **Navigational is rare:** only 21 test queries, so its score has a wide error margin (f1 0.69).
- **Topics, not intents, drive the clusters:** embeddings group by subject. Intent comes from the classifier.
- Some queries are genuinely ambiguous (for example "protein powder 30g protein"), and even human labelers could disagree.
