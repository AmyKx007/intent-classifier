"""Upload only the fine-tuned model to the Hugging Face Hub (free). Safe to re-run.
Usage: HF_HUB_DISABLE_XET=1 python src/upload_model.py"""
import os, time
from huggingface_hub import HfApi

MODEL_REPO = "AmyKx007/intent-distilbert"
api = HfApi()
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
print("Done:", f"https://huggingface.co/{MODEL_REPO}")
