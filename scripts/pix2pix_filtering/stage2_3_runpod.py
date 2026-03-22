#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
stage2_3_runpod.py - GPU-based filtering on RunPod
===================================================
Run this AFTER stage1_filter.py (which ran on your Windows PC).

Upload stage1_kept_indices.json to RunPod, then run:
    python stage2_3_runpod.py

This script:
  Stage 2: Checks both images have a clear foreground object (rembg)
  Stage 3: CLIP-scores each triplet for edit quality
  Export:  Saves the final filtered dataset
"""

import json
import os
import sys
import time
import numpy as np
from pathlib import Path
from collections import Counter

# --- Configuration ---
STAGE1_INDICES_FILE = "stage1_kept_indices.json"
OUTPUT_DIR = Path("./filtered_dataset")
TARGET_SIZE = 30000

# Stage 2 thresholds
MIN_FG_RATIO = 0.08
MAX_FG_RATIO = 0.92
MIN_IMAGE_SIZE = 256

# Stage 3 thresholds
MIN_CLIP_IMG_SIM = 0.70
MAX_CLIP_IMG_SIM = 0.98
MIN_CLIP_DIR_SIM = 0.08


def install_packages():
    """Install required packages."""
    print("Installing required packages...")
    os.system("pip install -q datasets tqdm Pillow")
    os.system("pip install -q rembg[gpu] onnxruntime-gpu")
    os.system("pip install -q open-clip-torch")
    print("Done installing packages.\n")


def load_dataset_and_indices():
    """Load the HuggingFace dataset and Stage 1 indices."""
    from datasets import load_dataset

    print("Loading Stage 1 indices...")
    if not os.path.exists(STAGE1_INDICES_FILE):
        print("ERROR: {} not found!".format(STAGE1_INDICES_FILE))
        print("Upload stage1_kept_indices.json to this directory first.")
        sys.exit(1)

    with open(STAGE1_INDICES_FILE) as f:
        s1_indices = json.load(f)
    print("  Loaded {:,} Stage 1 indices".format(len(s1_indices)))

    print("\nDownloading InstructPix2Pix dataset...")
    print("  (This may take 10-15 minutes on first run)")
    dataset = load_dataset(
        "timbrooks/instructpix2pix-clip-filtered",
        split="train",
    )
    print("  Loaded {:,} samples".format(len(dataset)))
    return dataset, s1_indices


# ===========================================================
# STAGE 2: Background removal check
# ===========================================================

def run_stage_2(dataset, s1_indices):
    """Filter by foreground object presence using rembg."""
    from tqdm import tqdm
    from PIL import Image

    print("\n" + "=" * 60)
    print("  STAGE 2: Foreground Detection (rembg)")
    print("=" * 60)

    try:
        from rembg import remove, new_session
        session = new_session("birefnet-general")
    except Exception as e:
        print("WARNING: rembg failed to load: {}".format(e))
        print("Trying with default model...")
        try:
            from rembg import remove, new_session
            session = new_session("u2net")
        except Exception as e2:
            print("ERROR: Cannot load rembg: {}".format(e2))
            print("Skipping Stage 2, passing all indices through.")
            return s1_indices

    kept_indices = []
    reject_reasons = Counter()
    total = len(s1_indices)

    print("  Processing {:,} samples...".format(total))
    print("  (This takes ~2-3 hours. Be patient.)\n")

    for i, idx in enumerate(tqdm(s1_indices, desc="Stage 2")):
        try:
            sample = dataset[idx]

            passed = True
            for img_key in ["original_image", "edited_image"]:
                img = sample[img_key]
                if not isinstance(img, Image.Image):
                    img = Image.open(img).convert("RGB")

                w, h = img.size
                if w < MIN_IMAGE_SIZE or h < MIN_IMAGE_SIZE:
                    reject_reasons["too_small"] += 1
                    passed = False
                    break

                # Resize for speed
                img_small = img.resize((256, 256))
                mask = remove(img_small, session=session, only_mask=True)
                mask_arr = np.array(mask)
                fg_ratio = (mask_arr > 128).sum() / mask_arr.size

                if fg_ratio < MIN_FG_RATIO:
                    reject_reasons["fg_too_small"] += 1
                    passed = False
                    break
                if fg_ratio > MAX_FG_RATIO:
                    reject_reasons["fg_too_large"] += 1
                    passed = False
                    break

            if passed:
                kept_indices.append(idx)

        except Exception as e:
            reject_reasons["error"] += 1
            continue

        # Progress update every 10000 samples
        if (i + 1) % 10000 == 0:
            print("  ... {:,}/{:,} processed, {:,} kept so far".format(
                i + 1, total, len(kept_indices)))

    kept = len(kept_indices)
    print("\n  Input:    {:,}".format(total))
    print("  Kept:     {:,}  ({:.1f}%)".format(kept, 100 * kept / total))
    print("  Rejected: {:,}".format(total - kept))
    print("\n  Reject reasons:")
    for reason, count in reject_reasons.most_common(10):
        print("    {:20s}  {:>7,}".format(reason, count))

    # Save checkpoint
    s2_path = OUTPUT_DIR / "stage2_kept_indices.json"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(s2_path, "w") as f:
        json.dump(kept_indices, f)
    print("\n  Saved Stage 2 indices to {}".format(s2_path))

    return kept_indices


# ===========================================================
# STAGE 3: CLIP quality scoring
# ===========================================================

def run_stage_3(dataset, s2_indices):
    """Score edit quality using CLIP directional similarity."""
    from tqdm import tqdm
    from PIL import Image
    import torch

    print("\n" + "=" * 60)
    print("  STAGE 3: CLIP Quality Scoring")
    print("=" * 60)

    try:
        import open_clip
    except ImportError:
        print("ERROR: open-clip-torch not installed")
        print("Skipping Stage 3.")
        return s2_indices

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("  Using device: {}".format(device))

    model, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-B-32", pretrained="openai"
    )
    tokenizer = open_clip.get_tokenizer("ViT-B-32")
    model = model.to(device).eval()

    scored = []
    total = len(s2_indices)
    batch_size = 32

    print("  Scoring {:,} samples...".format(total))
    print("  (This takes ~1-2 hours.)\n")

    for batch_start in tqdm(range(0, total, batch_size), desc="Stage 3"):
        batch_indices = s2_indices[batch_start:batch_start + batch_size]

        src_imgs = []
        tgt_imgs = []
        prompts = []

        for idx in batch_indices:
            try:
                sample = dataset[idx]
                src = sample["original_image"]
                tgt = sample["edited_image"]
                prompt = sample["edit_prompt"]

                if not isinstance(src, Image.Image):
                    src = Image.open(src).convert("RGB")
                if not isinstance(tgt, Image.Image):
                    tgt = Image.open(tgt).convert("RGB")

                src_imgs.append(preprocess(src))
                tgt_imgs.append(preprocess(tgt))
                prompts.append(prompt)
            except Exception:
                continue

        if not src_imgs:
            continue

        try:
            with torch.no_grad():
                src_feat = model.encode_image(torch.stack(src_imgs).to(device))
                tgt_feat = model.encode_image(torch.stack(tgt_imgs).to(device))
                txt_feat = model.encode_text(tokenizer(prompts).to(device))

                src_feat = src_feat / src_feat.norm(dim=-1, keepdim=True)
                tgt_feat = tgt_feat / tgt_feat.norm(dim=-1, keepdim=True)
                txt_feat = txt_feat / txt_feat.norm(dim=-1, keepdim=True)

                img_sim = (src_feat * tgt_feat).sum(dim=-1)

                direction = tgt_feat - src_feat
                direction = direction / (direction.norm(dim=-1, keepdim=True) + 1e-8)
                dir_sim = (direction * txt_feat).sum(dim=-1)

            for i, idx in enumerate(batch_indices[:len(src_imgs)]):
                scored.append({
                    "index": idx,
                    "img_sim": img_sim[i].item(),
                    "dir_sim": dir_sim[i].item(),
                })
        except Exception:
            continue

    # Filter by thresholds
    kept_indices = []
    reject_reasons = Counter()

    for s in scored:
        if s["img_sim"] < MIN_CLIP_IMG_SIM:
            reject_reasons["identity_lost"] += 1
        elif s["img_sim"] > MAX_CLIP_IMG_SIM:
            reject_reasons["no_visible_change"] += 1
        elif s["dir_sim"] < MIN_CLIP_DIR_SIM:
            reject_reasons["edit_not_aligned"] += 1
        else:
            kept_indices.append(s)

    print("\n  Scored:   {:,}".format(len(scored)))
    print("  Passed:   {:,}".format(len(kept_indices)))
    print("  Rejected: {:,}".format(len(scored) - len(kept_indices)))
    print("\n  Reject reasons:")
    for reason, count in reject_reasons.most_common():
        print("    {:25s}  {:>7,}".format(reason, count))

    # Rank by directional similarity and take top N
    kept_indices.sort(key=lambda x: x["dir_sim"], reverse=True)

    if len(kept_indices) > TARGET_SIZE:
        kept_indices = kept_indices[:TARGET_SIZE]
        print("\n  Trimmed to top {:,} by edit quality".format(TARGET_SIZE))

    final_indices = [s["index"] for s in kept_indices]

    # Save
    s3_path = OUTPUT_DIR / "stage3_final_indices.json"
    with open(s3_path, "w") as f:
        json.dump(final_indices, f)
    print("  Saved final indices to {}".format(s3_path))

    return final_indices


# ===========================================================
# EXPORT: Save filtered dataset
# ===========================================================

def export_dataset(dataset, final_indices):
    """Save filtered triplets as images + metadata."""
    from tqdm import tqdm
    from PIL import Image

    print("\n" + "=" * 60)
    print("  EXPORTING FILTERED DATASET")
    print("=" * 60)

    img_src_dir = OUTPUT_DIR / "original_images"
    img_tgt_dir = OUTPUT_DIR / "edited_images"
    img_src_dir.mkdir(parents=True, exist_ok=True)
    img_tgt_dir.mkdir(parents=True, exist_ok=True)

    metadata = []
    print("  Saving {:,} triplets...\n".format(len(final_indices)))

    for new_idx, old_idx in enumerate(tqdm(final_indices, desc="Exporting")):
        sample = dataset[old_idx]

        src = sample["original_image"]
        tgt = sample["edited_image"]
        prompt = sample["edit_prompt"]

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
            "original_dataset_index": old_idx,
            "edit_prompt": prompt,
            "original_image": src_path,
            "edited_image": tgt_path,
        })

    # Save metadata
    meta_path = OUTPUT_DIR / "metadata.jsonl"
    with open(meta_path, "w") as f:
        for entry in metadata:
            f.write(json.dumps(entry) + "\n")

    # Save summary
    summary = {
        "total_samples": len(metadata),
        "source": "timbrooks/instructpix2pix-clip-filtered",
        "filtering_stages": "Stage1(prompt) + Stage2(rembg) + Stage3(CLIP)",
    }
    with open(OUTPUT_DIR / "filter_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\n  Saved {:,} triplets to {}".format(len(metadata), OUTPUT_DIR))
    print("  - metadata.jsonl")
    print("  - original_images/ ({:,} files)".format(len(metadata)))
    print("  - edited_images/ ({:,} files)".format(len(metadata)))


# ===========================================================
# MAIN
# ===========================================================

def main():
    start_time = time.time()

    print("=" * 60)
    print("  InstructPix2Pix Filtering: Stages 2 + 3")
    print("  For TRELLIS 1 Fine-Tuning")
    print("=" * 60)

    install_packages()
    dataset, s1_indices = load_dataset_and_indices()

    # Stage 2
    s2_indices = run_stage_2(dataset, s1_indices)

    # Stage 3
    final_indices = run_stage_3(dataset, s2_indices)

    # Export
    export_dataset(dataset, final_indices)

    elapsed = time.time() - start_time
    hours = int(elapsed // 3600)
    mins = int((elapsed % 3600) // 60)

    print("\n" + "=" * 60)
    print("  ALL DONE!")
    print("=" * 60)
    print("  Total time: {}h {}m".format(hours, mins))
    print("  Final dataset: {:,} triplets in {}".format(
        len(final_indices), OUTPUT_DIR))
    print("")
    print("  This filtered dataset is ready for:")
    print("  -> preprocess_edit_triplets.py (TRELLIS 1 pseudo-labeling)")
    print("  -> Then DiT fine-tuning")
    print("")


if __name__ == "__main__":
    main()
