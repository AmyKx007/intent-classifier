"""Step 6: fine-tune DistilBERT to classify search intent.
Usage: python src/finetune_distilbert.py"""
import copy, random
import numpy as np, pandas as pd, torch
from torch import nn
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report
from transformers import AutoTokenizer, AutoModelForSequenceClassification

SEED, EPOCHS, BATCH, LR, MAXLEN = 42, 5, 16, 5e-5, 32
MODEL = "distilbert-base-uncased"
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

tr = pd.read_csv("data/train_all.csv").dropna()
te = pd.read_csv("data/test_verified.csv").dropna()
labels = sorted(tr["intent"].unique())
l2i = {l: i for i, l in enumerate(labels)}

# hold out 10% of TRAIN as validation (used to pick the best epoch; test set stays untouched)
trn, val = train_test_split(tr, test_size=0.1, stratify=tr["intent"], random_state=SEED)
tok = AutoTokenizer.from_pretrained(MODEL)

def encode(df):
    enc = tok(df["query"].astype(str).tolist(), padding="max_length", truncation=True,
              max_length=MAXLEN, return_tensors="pt")
    return enc["input_ids"], enc["attention_mask"], torch.tensor(df["intent"].map(l2i).values)

tr_ids, tr_mask, tr_y = encode(trn)
va_ids, va_mask, va_y = encode(val)
te_ids, te_mask, te_y = encode(te)

model = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=len(labels))
device = "cpu"
model.to(device)

# rare classes (navigational) get a bigger weight in the loss
counts = np.bincount(tr_y.numpy(), minlength=len(labels))
weights = torch.tensor(len(tr_y) / (len(labels) * counts), dtype=torch.float)
loss_fn = nn.CrossEntropyLoss(weight=weights.to(device))
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)

def predict(ids, mask):
    model.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(ids), 64):
            logits = model(input_ids=ids[i:i+64].to(device), attention_mask=mask[i:i+64].to(device)).logits
            out.append(logits.argmax(-1).cpu())
    return torch.cat(out).numpy()

best_f1, best_state = -1, None
for epoch in range(1, EPOCHS + 1):
    model.train()
    perm = torch.randperm(len(tr_y))
    total = 0.0
    for i in range(0, len(perm), BATCH):
        idx = perm[i:i+BATCH]
        logits = model(input_ids=tr_ids[idx].to(device), attention_mask=tr_mask[idx].to(device)).logits
        loss = loss_fn(logits, tr_y[idx].to(device))
        opt.zero_grad(); loss.backward(); opt.step()
        total += loss.item() * len(idx)
    vp = predict(va_ids, va_mask)
    f1 = f1_score(va_y.numpy(), vp, average="macro")
    print(f"epoch {epoch}: train_loss={total/len(perm):.3f}  val_acc={accuracy_score(va_y.numpy(), vp):.3f}  val_macroF1={f1:.3f}")
    if f1 > best_f1:
        best_f1, best_state = f1, copy.deepcopy(model.state_dict())

model.load_state_dict(best_state)
p = predict(te_ids, te_mask)
y = te_y.numpy()
print(f"\nTEST (hand-verified): acc={accuracy_score(y, p):.3f}  macroF1={f1_score(y, p, average='macro'):.3f}")
print(classification_report(y, p, target_names=labels, zero_division=0))
te.assign(pred=[labels[i] for i in p])[lambda d: d.intent != d.pred][["query", "intent", "pred"]].to_csv(
    "results/errors_distilbert.csv", index=False)
model.save_pretrained("models/distilbert-intent"); tok.save_pretrained("models/distilbert-intent")
print("model saved to models/distilbert-intent")
