#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
stage2_3_runpod_v2.py - GPU filtering using STREAMING mode
===========================================================
Uses HuggingFace streaming so the dataset is never fully loaded into RAM.

Upload stage1_kept_indices.json, then run:
    export HF_HOME=/workspace/hf_cache
    export HF_DATASETS_CACHE=/workspace/hf_cache/datasets
    export TMPDIR=/workspace/tmp
    nohup python stage2_3_runpod_v2.py > /workspace/output.log 2>&1 &
"""

import json
import os
import sys
import time
import gc
import numpy as np
from pathlib import Path
from collections import Counter
from PIL import Image
from io import BytesIO

STAGE1_FILE = "stage1_kept_indices.json"
OUTPUT_DIR = Path("/workspace/filtered_dataset")
TARGET_SIZE = 30000

# Stage 2 thresholds
MIN_FG_RATIO = 0.08
MAX_FG_RATIO = 0.92
MIN_IMAGE_SIZE = 256

# Stage 3 thresholds
MIN_CLIP_IMG_SIM = 0.70
MAX_CLIP_IMG_SIM = 0.98
MIN_CLIP_DIR_SIM = 0.08


def main():
    start_time = time.time()
    print("=" * 60)
    print("  InstructPix2Pix Filtering: Stages 2 + 3 (streaming)")
    print("  For TRELLIS 1 Fine-Tuning")
    print("=" * 60)
    sys.stdout.flush()

    # Load Stage 1 indices
    print("\nLoading Stage 1 indices...")
    with open(STAGE1_FILE) as f:
        s1_indices = set(json.load(f))
    print("  {:,} indices to check".format(len(s1_indices)))
    sys.stdout.flush()

    # ===============================================================
    # STAGE 2: Foreground detection via rembg (streaming)
    # ===============================================================
    print("\n" + "=" * 60)
    print("  STAGE 2: Foreground Detection (streaming)")
    print("=" * 60)
    sys.stdout.flush()

    from rembg import remove, new_session
    try:
        session = new_session("birefnet-general")
        print("  Using birefnet-general model")
    except Exception:
        session = new_session("u2net")
        print("  Using u2net model (fallback)")
    sys.stdout.flush()

    from datasets import load_dataset

    print("  Streaming dataset (no full download needed)...")
    sys.stdout.flush()

    s2_kept = []
    s2_reject = Counter()
    processed = 0
    total = len(s1_indices)

    # Stream through dataset
    dataset = load_dataset(
        "timbrooks/instructpix2pix-clip-filtered",
        split="train",
        streaming=True,
    )

    for idx, sample in enumerate(dataset):
        if idx not in s1_indices:
            continue

        processed += 1

        try:
            passed = True
            for img_key in ["original_image", "edited_image"]:
                img = sample[img_key]
                if not isinstance(img, Image.Image):
                    img = Image.open(img).convert("RGB")

                w, h = img.size
                if w < MIN_IMAGE_SIZE or h < MIN_IMAGE_SIZE:
                    s2_reject["too_small"] += 1
                    passed = False
                    break

                img_small = img.resize((256, 256))
                mask = remove(img_small, session=session, only_mask=True)
                mask_arr = np.array(mask)
                fg_ratio = (mask_arr > 128).sum() / mask_arr.size

                if fg_ratio < MIN_FG_RATIO:
                    s2_reject["fg_too_small"] += 1
                    passed = False
                    break
                if fg_ratio > MAX_FG_RATIO:
                    s2_reject["fg_too_large"] += 1
                    passed = False
                    break

            if passed:
                s2_kept.append(idx)

        except Exception as e:
            s2_reject["error"] += 1

        if processed % 1000 == 0:
            print("  Stage 2: {:,}/{:,} processed, {:,} kept".format(
                processed, total, len(s2_kept)))
            sys.stdout.flush()
            gc.collect()

    print("\n  Stage 2 RESULTS:")
    print("    Input:    {:,}".format(total))
    print("    Kept:     {:,}  ({:.1f}%)".format(len(s2_kept), 100*len(s2_kept)/total))
    print("    Rejected: {:,}".format(total - len(s2_kept)))
    for reason, count in s2_reject.most_common(10):
        print("      {:20s}  {:>7,}".format(reason, count))
    sys.stdout.flush()

    # Save Stage 2 checkpoint
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_DIR / "stage2_kept_indices.json", "w") as f:
        json.dump(s2_kept, f)
    print("  Saved Stage 2 indices")
    sys.stdout.flush()

    # Free rembg memory
    del session
    gc.collect()

    # ===============================================================
    # STAGE 3: CLIP scoring (streaming)
    # ===============================================================
    print("\n" + "=" * 60)
    print("  STAGE 3: CLIP Quality Scoring (streaming)")
    print("=" * 60)
    sys.stdout.flush()

    import torch
    import open_clip

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("  Device: {}".format(device))

    model, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-B-32", pretrained="openai"
    )
    tokenizer = open_clip.get_tokenizer("ViT-B-32")
    model = model.to(device).eval()

    s2_set = set(s2_kept)
    scored = []
    processed = 0
    total_s3 = len(s2_kept)

    # Batch collection
    batch_indices = []
    batch_src = []
    batch_tgt = []
    batch_prompts = []
    BATCH_SIZE = 32

    def process_batch():
        nonlocal scored
        if not batch_src:
            return
        try:
            with torch.no_grad():
                src_feat = model.encode_image(torch.stack(batch_src).to(device))
                tgt_feat = model.encode_image(torch.stack(batch_tgt).to(device))
                txt_feat = model.encode_text(tokenizer(batch_prompts).to(device))

                src_feat = src_feat / src_feat.norm(dim=-1, keepdim=True)
                tgt_feat = tgt_feat / tgt_feat.norm(dim=-1, keepdim=True)
                txt_feat = txt_feat / txt_feat.norm(dim=-1, keepdim=True)

                img_sim = (src_feat * tgt_feat).sum(dim=-1)
                direction = tgt_feat - src_feat
                direction = direction / (direction.norm(dim=-1, keepdim=True) + 1e-8)
                dir_sim = (direction * txt_feat).sum(dim=-1)

            for i, bidx in enumerate(batch_indices):
                scored.append({
                    "index": bidx,
                    "img_sim": img_sim[i].item(),
                    "dir_sim": dir_sim[i].item(),
                    "prompt": batch_prompts[i],
                })
        except Exception:
            pass

    print("  Streaming for CLIP scoring...")
    sys.stdout.flush()

    dataset2 = load_dataset(
        "timbrooks/instructpix2pix-clip-filtered",
        split="train",
        streaming=True,
    )

    for idx, sample in enumerate(dataset2):
        if idx not in s2_set:
            continue

        processed += 1

        try:
            src = sample["original_image"]
            tgt = sample["edited_image"]
            if not isinstance(src, Image.Image):
                src = Image.open(src).convert("RGB")
            if not isinstance(tgt, Image.Image):
                tgt = Image.open(tgt).convert("RGB")

            batch_indices.append(idx)
            batch_src.append(preprocess(src))
            batch_tgt.append(preprocess(tgt))
            batch_prompts.append(sample["edit_prompt"])

            if len(batch_indices) >= BATCH_SIZE:
                process_batch()
                batch_indices.clear()
                batch_src.clear()
                batch_tgt.clear()
                batch_prompts.clear()

        except Exception:
            continue

        if processed % 1000 == 0:
            print("  Stage 3: {:,}/{:,} scored".format(processed, total_s3))
            sys.stdout.flush()

    # Process remaining batch
    process_batch()

    # Filter by thresholds
    s3_reject = Counter()
    kept = []
    for s in scored:
        if s["img_sim"] < MIN_CLIP_IMG_SIM:
            s3_reject["identity_lost"] += 1
        elif s["img_sim"] > MAX_CLIP_IMG_SIM:
            s3_reject["no_visible_change"] += 1
        elif s["dir_sim"] < MIN_CLIP_DIR_SIM:
            s3_reject["edit_not_aligned"] += 1
        else:
            kept.append(s)

    print("\n  Stage 3 RESULTS:")
    print("    Scored:   {:,}".format(len(scored)))
    print("    Passed:   {:,}".format(len(kept)))
    print("    Rejected: {:,}".format(len(scored) - len(kept)))
    for reason, count in s3_reject.most_common():
        print("      {:25s}  {:>7,}".format(reason, count))
    sys.stdout.flush()

    # Rank and trim
    kept.sort(key=lambda x: x["dir_sim"], reverse=True)
    if len(kept) > TARGET_SIZE:
        kept = kept[:TARGET_SIZE]
        print("  Trimmed to top {:,}".format(TARGET_SIZE))

    final_indices = set(s["index"] for s in kept)
    final_prompts = {s["index"]: s["prompt"] for s in kept}

    # Save Stage 3 indices
    with open(OUTPUT_DIR / "stage3_final_indices.json", "w") as f:
        json.dump(list(final_indices), f)
    print("  Saved Stage 3 indices")
    sys.stdout.flush()

    # Free CLIP memory
    del model
    torch.cuda.empty_cache()
    gc.collect()

    # ===============================================================
    # EXPORT: Save filtered images (streaming)
    # ===============================================================
    print("\n" + "=" * 60)
    print("  EXPORTING FILTERED DATASET")
    print("=" * 60)
    sys.stdout.flush()

    img_src_dir = OUTPUT_DIR / "original_images"
    img_tgt_dir = OUTPUT_DIR / "edited_images"
    img_src_dir.mkdir(parents=True, exist_ok=True)
    img_tgt_dir.mkdir(parents=True, exist_ok=True)

    metadata = []
    new_idx = 0
    exported = 0

    dataset3 = load_dataset(
        "timbrooks/instructpix2pix-clip-filtered",
        split="train",
        streaming=True,
    )

    for idx, sample in enumerate(dataset3):
        if idx not in final_indices:
            continue

        try:
            src = sample["original_image"]
            tgt = sample["edited_image"]
            if not isinstance(src, Image.Image):
                src = Image.open(src).convert("RGB")
            if not isinstance(tgt, Image.Image):
                tgt = Image.open(tgt).convert("RGB")

            src_path = "original_images/{:06d}.png".format(new_idx)
            tgt_path = "edited_images/{:06d}.png".format(new_idx)

            src.save(OUTPUT_DIR / src_path)
            tgt.save(OUTPUT_DIR / tgt_path)

            metadata.append({
                "id": new_idx,
                "original_dataset_index": idx,
                "edit_prompt": final_prompts.get(idx, sample["edit_prompt"]),
                "original_image": src_path,
                "edited_image": tgt_path,
            })
            new_idx += 1
            exported += 1

        except Exception:
            continue

        if exported % 1000 == 0:
            print("  Exported {:,}/{:,}".format(exported, len(final_indices)))
            sys.stdout.flush()

    # Save metadata
    with open(OUTPUT_DIR / "metadata.jsonl", "w") as f:
        for entry in metadata:
            f.write(json.dumps(entry) + "\n")

    with open(OUTPUT_DIR / "filter_summary.json", "w") as f:
        json.dump({
            "total_samples": len(metadata),
            "source": "timbrooks/instructpix2pix-clip-filtered",
            "filtering": "Stage1(prompt) + Stage2(rembg) + Stage3(CLIP)",
        }, f, indent=2)

    elapsed = time.time() - start_time
    hours = int(elapsed // 3600)
    mins = int((elapsed % 3600) // 60)

    print("\n" + "=" * 60)
    print("  ALL DONE!")
    print("=" * 60)
    print("  Total time: {}h {}m".format(hours, mins))
    print("  Final dataset: {:,} triplets".format(len(metadata)))
    print("  Location: {}".format(OUTPUT_DIR))
    print("")
    print("  Next step: TRELLIS 1 pseudo-labeling")
    print("")
    sys.stdout.flush()


if __name__ == "__main__":
    main()
