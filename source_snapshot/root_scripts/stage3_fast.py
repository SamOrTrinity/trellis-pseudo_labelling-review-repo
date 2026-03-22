import json, sys, os, time, gc
import numpy as np
from collections import Counter
from PIL import Image

# Force output flushing
sys.stdout.reconfigure(line_buffering=True)

STAGE1_FILE = "stage1_kept_indices.json"
OUTPUT_DIR = "/workspace/filtered_dataset"
TARGET_SIZE = 30000

MIN_CLIP_IMG_SIM = 0.70
MAX_CLIP_IMG_SIM = 0.98
MIN_CLIP_DIR_SIM = 0.08

print("Loading Stage 1 indices...", flush=True)
with open(STAGE1_FILE) as f:
    s1_indices = set(json.load(f))
print("  {} indices".format(len(s1_indices)), flush=True)

print("Loading CLIP...", flush=True)
import torch
import open_clip
device = "cuda"
model, _, preprocess = open_clip.create_model_and_transforms("ViT-B-32", pretrained="openai")
tokenizer = open_clip.get_tokenizer("ViT-B-32")
model = model.to(device).eval()
print("  CLIP loaded on {}".format(device), flush=True)

print("Starting CLIP scoring (streaming)...", flush=True)
from datasets import load_dataset
os.environ["HF_HOME"] = "/workspace/hf_cache"
os.environ["HF_DATASETS_CACHE"] = "/workspace/hf_cache/datasets"

dataset = load_dataset("timbrooks/instructpix2pix-clip-filtered", split="train", streaming=True)

scored = []
processed = 0
skipped = 0
total = len(s1_indices)
batch_idx = []
batch_src = []
batch_tgt = []
batch_prompts = []
BATCH = 32

def process_batch():
    global scored
    if not batch_src:
        return
    try:
        with torch.no_grad():
            sf = model.encode_image(torch.stack(batch_src).to(device))
            tf = model.encode_image(torch.stack(batch_tgt).to(device))
            xf = model.encode_text(tokenizer(batch_prompts).to(device))
            sf = sf / sf.norm(dim=-1, keepdim=True)
            tf = tf / tf.norm(dim=-1, keepdim=True)
            xf = xf / xf.norm(dim=-1, keepdim=True)
            img_sim = (sf * tf).sum(dim=-1)
            d = tf - sf
            d = d / (d.norm(dim=-1, keepdim=True) + 1e-8)
            dir_sim = (d * xf).sum(dim=-1)
        for i, idx in enumerate(batch_idx):
            scored.append({"index": idx, "img_sim": img_sim[i].item(),
                          "dir_sim": dir_sim[i].item(), "prompt": batch_prompts[i]})
    except Exception as e:
        print("  Batch error: {}".format(e), flush=True)

start = time.time()
for idx, sample in enumerate(dataset):
    if idx not in s1_indices:
        skipped += 1
        if skipped % 50000 == 0:
            print("  Skipped {} non-matching samples...".format(skipped), flush=True)
        continue
    processed += 1
    try:
        src = sample["original_image"]
        tgt = sample["edited_image"]
        if not isinstance(src, Image.Image):
            src = Image.open(src).convert("RGB")
        if not isinstance(tgt, Image.Image):
            tgt = Image.open(tgt).convert("RGB")
        batch_idx.append(idx)
        batch_src.append(preprocess(src))
        batch_tgt.append(preprocess(tgt))
        batch_prompts.append(sample["edit_prompt"])
        if len(batch_idx) >= BATCH:
            process_batch()
            batch_idx.clear()
            batch_src.clear()
            batch_tgt.clear()
            batch_prompts.clear()
    except Exception:
        continue
    if processed % 500 == 0:
        elapsed = time.time() - start
        rate = processed / elapsed
        eta = (total - processed) / rate / 3600
        print("  Scored {:,}/{:,} | {:.1f}/sec | ETA {:.1f}h".format(
            processed, total, rate, eta), flush=True)

process_batch()

# Filter
reject = Counter()
kept = []
for s in scored:
    if s["img_sim"] < MIN_CLIP_IMG_SIM:
        reject["identity_lost"] += 1
    elif s["img_sim"] > MAX_CLIP_IMG_SIM:
        reject["no_visible_change"] += 1
    elif s["dir_sim"] < MIN_CLIP_DIR_SIM:
        reject["edit_not_aligned"] += 1
    else:
        kept.append(s)

print("", flush=True)
print("Scored:   {:,}".format(len(scored)), flush=True)
print("Passed:   {:,}".format(len(kept)), flush=True)
print("Rejected: {:,}".format(len(scored)-len(kept)), flush=True)
for r, c in reject.most_common():
    print("  {:25s} {:>7,}".format(r, c), flush=True)

kept.sort(key=lambda x: x["dir_sim"], reverse=True)
if len(kept) > TARGET_SIZE:
    kept = kept[:TARGET_SIZE]
    print("Trimmed to top {:,}".format(TARGET_SIZE), flush=True)

final_indices = set(s["index"] for s in kept)
final_prompts = {s["index"]: s["prompt"] for s in kept}

os.makedirs(OUTPUT_DIR, exist_ok=True)
with open("{}/final_indices.json".format(OUTPUT_DIR), "w") as f:
    json.dump(list(final_indices), f)
print("Saved {} indices".format(len(final_indices)), flush=True)

# Export images
print("", flush=True)
print("Exporting images (streaming)...", flush=True)
os.makedirs("{}/original_images".format(OUTPUT_DIR), exist_ok=True)
os.makedirs("{}/edited_images".format(OUTPUT_DIR), exist_ok=True)

del model
torch.cuda.empty_cache()
gc.collect()

dataset2 = load_dataset("timbrooks/instructpix2pix-clip-filtered", split="train", streaming=True)
metadata = []
new_idx = 0
for idx, sample in enumerate(dataset2):
    if idx not in final_indices:
        continue
    try:
        src = sample["original_image"]
        tgt = sample["edited_image"]
        if not isinstance(src, Image.Image):
            src = Image.open(src).convert("RGB")
        if not isinstance(tgt, Image.Image):
            tgt = Image.open(tgt).convert("RGB")
        src.save("{}/original_images/{:06d}.png".format(OUTPUT_DIR, new_idx))
        tgt.save("{}/edited_images/{:06d}.png".format(OUTPUT_DIR, new_idx))
        metadata.append({"id": new_idx, "original_dataset_index": idx,
                        "edit_prompt": final_prompts.get(idx, sample["edit_prompt"]),
                        "original_image": "original_images/{:06d}.png".format(new_idx),
                        "edited_image": "edited_images/{:06d}.png".format(new_idx)})
        new_idx += 1
        if new_idx % 1000 == 0:
            print("  Exported {:,}/{:,}".format(new_idx, len(final_indices)), flush=True)
    except Exception:
        continue

with open("{}/metadata.jsonl".format(OUTPUT_DIR), "w") as f:
    for m in metadata:
        f.write(json.dumps(m) + "\n")

print("", flush=True)
print("DONE! {:,} triplets saved to {}".format(len(metadata), OUTPUT_DIR), flush=True)
