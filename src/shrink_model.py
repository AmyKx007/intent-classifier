"""Make a half-size (float16) copy of the fine-tuned model, split into small pieces (shards).
Small pieces upload reliably even on a weak connection.
Usage: python src/shrink_model.py"""
import shutil, os
from transformers import AutoTokenizer, AutoModelForSequenceClassification

src, dst = "models/distilbert-intent", "models/distilbert-intent-fp16"
shutil.rmtree(dst, ignore_errors=True)
tok = AutoTokenizer.from_pretrained(src)
model = AutoModelForSequenceClassification.from_pretrained(src).half()
model.save_pretrained(dst, max_shard_size="20MB"); tok.save_pretrained(dst)
for f in sorted(os.listdir(dst)):
    print(f"{f:40s} {os.path.getsize(os.path.join(dst, f))/1e6:8.1f} MB")
print("saved to", dst)
