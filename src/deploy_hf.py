"""Deploy the FULL version (fine-tuned DistilBERT) to a Hugging Face Space.
The model is uploaded in small pieces with retries, and a re-run resumes where it stopped.
Run after:  hf auth login
Usage: HF_HUB_DISABLE_XET=1 python src/deploy_hf.py"""
import os, time
from huggingface_hub import HfApi

USER = "AmyKx007"
MODEL_REPO = f"{USER}/intent-distilbert"
SPACE_REPO = f"{USER}/search-intent-classifier"
api = HfApi()

# 1) the app (small files, uploads in seconds)
api.create_repo(SPACE_REPO, repo_type="space", space_sdk="docker", exist_ok=True)
readme = """---
title: Search Intent Classifier
sdk: docker
app_port: 8501
pinned: false
---

Fine-tuned DistilBERT predicts search intent. Sentence embeddings place keywords in topic clusters.
Code: https://github.com/AmyKx007/intent-classifier
"""
reqs = "transformers\nsentence-transformers\npandas\nnumpy\nscipy\nscikit-learn\nstreamlit\n"
dockerfile = """FROM python:3.12-slim\nRUN useradd -m -u 1000 user\nUSER user\nENV HOME=/home/user PATH=/home/user/.local/bin:$PATH\nWORKDIR $HOME/app\nRUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu\nCOPY --chown=user requirements.txt .\nRUN pip install --no-cache-dir -r requirements.txt\nCOPY --chown=user . .\nEXPOSE 8501\nCMD [\"streamlit\", \"run\", \"app.py\", \"--server.port=8501\", \"--server.address=0.0.0.0\"]\n"""
api.upload_file(path_or_fileobj=readme.encode(), path_in_repo="README.md", repo_id=SPACE_REPO, repo_type="space")
api.upload_file(path_or_fileobj=reqs.encode(), path_in_repo="requirements.txt", repo_id=SPACE_REPO, repo_type="space")
api.upload_file(path_or_fileobj=dockerfile.encode(), path_in_repo="Dockerfile", repo_id=SPACE_REPO, repo_type="space")
for f in ["app.py", "results/keywords_with_intent.csv", "results/cluster_summary.csv",
          "results/content_map.csv", "results/content_map.png", "results/keyword_embeddings.npy"]:
    if os.path.exists(f):
        api.upload_file(path_or_fileobj=f, path_in_repo=f, repo_id=SPACE_REPO, repo_type="space")
        print("space file uploaded:", f)

# 2) the model, one small file at a time, with retries; safe to re-run (finished files are skipped)
FOLDER = "models/distilbert-intent-fp16" if os.path.isdir("models/distilbert-intent-fp16") else "models/distilbert-intent"
print("uploading model from", FOLDER)
api.create_repo(MODEL_REPO, repo_type="model", exist_ok=True)
done = set(api.list_repo_files(MODEL_REPO, repo_type="model"))
files = sorted(os.listdir(FOLDER))
for i, name in enumerate(files, 1):
    if name in done:
        print(f"[{i}/{len(files)}] {name} already uploaded, skipping")
        continue
    for attempt in range(1, 8):
        try:
            api.upload_file(path_or_fileobj=os.path.join(FOLDER, name), path_in_repo=name,
                            repo_id=MODEL_REPO, repo_type="model")
            print(f"[{i}/{len(files)}] {name} uploaded")
            break
        except Exception as e:
            print(f"[{i}/{len(files)}] {name} failed (try {attempt}): {type(e).__name__}. Retrying...")
            time.sleep(5)
    else:
        raise SystemExit(f"Could not upload {name}. Run the script again to resume.")
print("model uploaded:", f"https://huggingface.co/{MODEL_REPO}")
print("Done. The app restarts and opens at:")
print(f"https://huggingface.co/spaces/{SPACE_REPO}")
