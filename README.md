# Search Intent Classifier + Keyword Clusterer
Classifies search queries (informational / commercial / navigational / transactional) and clusters keywords by topic.

## Run
```
pip install -r requirements.txt
python src/label_rules.py data/keywords.csv data/labeled.csv   # then hand-correct labeled.csv
python src/train_baselines.py data/labeled.csv
```
## Roadmap
- [x] v1 baselines (NB, LogReg, kNN, SVM) + CV
- [ ] Hyperparameter tuning + handcrafted features + ablation table
- [ ] PCA + k-means keyword clusters
- [ ] Error analysis
- [ ] Streamlit demo (HF Spaces)
- [ ] v2: MLP + DistilBERT
