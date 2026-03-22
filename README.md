# TRELLIS 1 Architecture 1 Reviewer Pack

This documentation pack explains, in project-reviewer language, what was actually built, debugged, trained, and preserved for the TRELLIS 1 **Architecture 1: pseudo-label flow-matching fine-tune** work.

This pack is intentionally detailed. It is written for a reader who may not already know TRELLIS, 2D edit-triplet datasets, latent-space 3D supervision, or why the work had to be split into Stage 1 and Stage 2.

## What this work did

At a high level, this project adapted a 2D image editing dataset into a 3D-editing training problem for TRELLIS 1.

The core idea was:

1. Start from **Pix2Pix / InstructPix2Pix-style edit triplets** consisting of a source image, an edit prompt, and a target edited image.
2. Filter the dataset so that the samples are more likely to be reconstructable by TRELLIS 1 as object-centric 3D assets.
3. Run the **frozen TRELLIS 1 image-to-3D pipeline** on the edited target image to create a **pseudo-3D target**.
4. Encode that pseudo-3D target into the same latent spaces used by TRELLIS 1 training.
5. Fine-tune the two TRELLIS 1 DiT stages with **joint image + edit-text conditioning** using the standard flow-matching objective.

The attached Architecture 1 design note describes exactly this pseudo-labeling and two-stage fine-tuning strategy: the edited target image is converted into a pseudo-3D asset using frozen TRELLIS 1, then encoded into `z_ss_target` and `z_slat_target`, while conditioning comes from the **source image embedding** plus the **edit prompt embedding**. See the architecture note for the formal statement of the method.  

## What was actually done in this project session

The engineering work in this session followed a practical progression:

- a **filtered dataset** was prepared from Pix2Pix-style triplets;
- one example was checked first end-to-end;
- then a **100-sample subset** was created for manageable experimentation;
- training/debugging was intentionally constrained to a **10-sample working subset** for smoke tests and proof-of-concept runs;
- both TRELLIS stages were debugged and brought to the point where they could run and save checkpoints;
- a full Stage 2 proof-of-concept run reached **500 steps** successfully and produced a TensorBoard event file and checkpoints at steps **250** and **500**.

This means the project achieved a working, reviewer-demonstrable pipeline, even though it was still in an experimental debugging and proof-of-concept phase rather than a final large-scale training phase.

## Read in this order

1. `docs/01_end_to_end_story.md`
2. `docs/02_dataset_and_pseudolabel_creation.md`
3. `docs/03_stage1_stage2_training.md`
4. `docs/04_arch1_runs_and_debugging_timeline.md`
5. `docs/05_results_presentation_and_reviewer_notes.md`
6. `docs/06_git_and_preservation_guide.md`
7. `docs/07_limitations_and_next_steps.md`

## Important reviewer takeaways

- This project did **not** train a new text-to-3D model from scratch.
- It reused TRELLIS 1’s existing latent structure and made the training problem compatible with TRELLIS 1 by generating **pseudo-3D labels** offline.
- The fine-tuning target was the **two-stage TRELLIS latent prediction stack**.
- The working demonstrations were done on **small subsets** deliberately, because the main challenge in this session was making the full preprocessing + training system technically stable.
- The most useful training curve for presentation is the **TensorBoard `loss/loss` curve**, not one of the per-bin losses.

## Files included here

- end-to-end method explanation
- dataset/preprocessing explanation
- stage-by-stage training explanation
- run/debugging chronology
- results/presentation notes
- Git/repo preservation notes
- a script template for extracting the total loss curve from TensorBoard

