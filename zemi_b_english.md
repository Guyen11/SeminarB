# Round-Trip Image Reconstruction: Captioning & Spatial Grounding Ablation Study

## 1. Research Objective

This notebook (`semi_b_1_2_2.ipynb`) evaluates how effectively a compact Vision-Language Model (`Qwen/Qwen3-VL-2B-Instruct`) using structured and spatially grounded captioning preserves visual structure and object layout in a **round-trip image reconstruction pipeline** ($\text{Image} \rightarrow \text{Text} \rightarrow \text{Image}$), compared against a traditional short-caption baseline (`Salesforce/blip-image-captioning-base`).

By holding the text-to-image (T2I) generator fixed and varying only the captioning strategy, this study tests three questions:

1. How much visual fidelity is gained simply by upgrading from a standard captioner (BLIP) to a modern VLM (Qwen3-VL-2B)?
2. Does decomposing captioning into structured Visual Question Answering (VQA) and explicit 2D bounding-box spatial grounding outperform a single-pass (1-stage) VLM prompt?
3. Do self-supervised visual features (DINOv2) discriminate structural and compositional fidelity better than text-aligned semantic features (CLIP)?

## 2. Experimental Setup

* **Dataset:** 5 MS-COCO images (`coco_cats`, `coco_moped`, `coco_cake`, `coco_cattle`, `coco_kitchen`).
* **Captioning Models:**
  * `Salesforce/blip-image-captioning-base` (short-caption baseline).
  * `Qwen/Qwen3-VL-2B-Instruct` (loaded with 4-bit NF4 quantization).
* **Image Generator:** `stabilityai/sdxl-turbo` ($512 \times 512$, 4 inference steps, `guidance_scale=0.0`).
* **Multi-Seed & Token Tracking (Added in Run 3):** 3 seeds (`SEEDS = [42, 123, 999]`) per (image, strategy) pair—75 generated images total—with all metrics averaged across seeds. Exact SDXL CLIP token counts (`clip_tokens`, hard limit 77 tokens) are logged for every prompt.
* **Evaluation Metrics:**
  * **`clip_img` (`openai/clip-vit-base-patch32`):** Cosine similarity between original and reconstructed image embeddings (high-level semantic match).
  * **`dino_cls` (`facebook/dinov2-base`):** Global `[CLS]` token cosine similarity at $224 \times 224$ (`do_center_crop=False`), measuring overall scene structure, viewpoint, and composition.
  * **`dino_patch` (`facebook/dinov2-base`):** Mean pairwise cosine similarity across all $256$ spatial patch tokens ($16 \times 16$ grid), strictly penalizing spatial misalignment.

### Captioning Strategies Compared

| Strategy | Pipeline Summary |
| :--- | :--- |
| `0_baseline_blip` | Single-pass BLIP-base caption ($\approx 10$ words). |
| `1_qwen_1stage` | Single-pass Qwen3-VL prompt describing subjects, layout, background, framing, and lighting in one call. |
| `2_qwen_vqa_2stage` | Stage 1A answers 3 VQA questions (subject, background, lighting/framing); Stage 2 synthesizes them into one concise prompt. |
| `3_qwen_spatial` | Stage 1B detects up to 6 bounding boxes in $[0, 1000]$ coordinates, converts them into size, $3 \times 3$ grid position, depth, and left/right relations, and synthesizes a layout-preserving prompt. |
| `4_qwen_vqa_spatial` | Hybrid pipeline combining Stage 1A VQA answers with Stage 1B spatial hints and left/right relations in a layout-first synthesis prompt. |

## 3. Iterative Debugging & Improvements

### Fixes Applied (Run 1 $\rightarrow$ Run 2)
* **Fixed `"key"` Hallucination Bug:** Removed *"key"* from `PROMPT_BBOX`, filtered generic junk labels, added an automatic retry when fewer than 2 valid boxes are parsed, and exported `bbox_verification.png` for visual inspection.
* **Added Baseline & Symmetry:** Added `1_qwen_1stage` for same-model comparison and passed both `pos_hints` and `rel_hints` to `3_qwen_spatial` for a symmetric ablation.
* **Tightened Word Budget:** Reduced target prompt length from 65 words to 55 words (`max_new_tokens=95`).

### Verification Added (Run 3)
* **3-Seed Averaging (`SEEDS = [42, 123, 999]`):** Eliminated single-seed generation variance to verify whether strategy rankings hold consistently.
* **Exact CLIP Token Logging (`clip_tokens`):** Directly tested whether silent truncation past SDXL's 77-token limit explained performance gaps between strategies.

## 4. Quantitative Results (Run 3: Mean Across 5 Images $\times$ 3 Seeds)

### Overall Strategy Summary

| Strategy | `clip_img` | `dino_cls` | `dino_patch` | Avg Words | Avg CLIP Tokens |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`4_qwen_vqa_spatial`** | 0.7774 | **0.5693** | 0.3038 | 50.8 | 63.4 |
| **`3_qwen_spatial`** | **0.7867** | 0.5663 | **0.3069** | 44.0 | 54.4 |
| **`2_qwen_vqa_2stage`** | 0.7728 | 0.5007 | 0.2851 | 41.6 | 53.6 |
| **`1_qwen_1stage`** | 0.7629 | 0.4982 | 0.2996 | 61.0 | 76.8 |
| **`0_baseline_blip`** | 0.6399 | 0.3230 | 0.2637 | 9.6 | 11.6 |

### CLIP Token Truncation Findings
* **Only `1_qwen_1stage` hit SDXL's 77-token ceiling:** It silently truncated on 3 of the 5 images—`coco_cattle` (90 tokens), `coco_kitchen` (82 tokens), and `coco_moped` (82 tokens).
* **All structured strategies stayed safely under 77 tokens:** `2_qwen_vqa_2stage` (37–74 tokens, mean 53.6), `3_qwen_spatial` (38–64 tokens, mean 54.4), and `4_qwen_vqa_spatial` (59–68 tokens, mean 63.4) experienced zero truncation.
* **Prompt content—not truncation—drives the spatial advantage:** `2_qwen_vqa_2stage` (53.6 tokens) and `3_qwen_spatial` (54.4 tokens) operated at virtually identical token budgets with zero truncation, yet `3_qwen_spatial` outperformed `2_qwen_vqa_2stage` by $+0.0656$ on `dino_cls`.

### Per-Image Highlights (3-Seed Means)

* **`coco_cats`:** `3_qwen_spatial` led on structural metrics (`dino_cls` 0.5268, `dino_patch` 0.3265), most consistently preserving the side-by-side layout of the two cats on the pink couch.
* **`coco_moped`:** `4_qwen_vqa_spatial` led decisively across all metrics (`clip_img` 0.8116, `dino_cls` 0.6656, `dino_patch` 0.3425), avoiding both the side-trail drift of `2_qwen_vqa_2stage` (0.4531) and the double-rider artifact of `3_qwen_spatial` (0.5590).
* **`coco_cake`:** BLIP collapsed completely into a portrait of a woman in a hat (`dino_cls` 0.0232). Across 3 seeds, `1_qwen_1stage` (0.4409) and `3_qwen_spatial` (0.4375) slightly edged out `4_qwen_vqa_spatial` (0.4158), while `2_qwen_vqa_2stage` dropped to 0.3659.
* **`coco_cattle`:** Both spatially guided methods tied at the top (`4_qwen_vqa_spatial` 0.6740 `dino_cls` / `3_qwen_spatial` 0.6724), clearly beating `2_qwen_vqa_2stage` (0.6111) and the truncated 90-token `1_qwen_1stage` (0.5715).
* **`coco_kitchen`:** Concise `3_qwen_spatial` (38 tokens) swept all metrics (`clip_img` 0.8982, `dino_cls` 0.6359, `dino_patch` 0.4034), while the truncated 82-token `1_qwen_1stage` hallucinated a residential kitchen and dropped to 0.3786.

## 5. Conclusions & Next Steps

### Key Takeaways

1. **Three Clean Performance Tiers:** Averaging across 3 seeds separated the strategies into **(1) spatially guided Qwen** (`4_qwen_vqa_spatial` 0.5693, `3_qwen_spatial` 0.5663), **(2) non-spatial Qwen** (`2_qwen_vqa_2stage` 0.5007, `1_qwen_1stage` 0.4982), and **(3) BLIP baseline** (0.3230).
2. **$\approx 71\%$ Model Upgrade, $\approx 29\%$ Spatial Prompting:** Of the total $+0.2463$ `dino_cls` gain from `0_baseline_blip` (0.3230) to `4_qwen_vqa_spatial` (0.5693), upgrading BLIP to Qwen3-VL accounts for $+0.1752$ ($\approx 71\%$), while spatial/hybrid prompting on the same model adds $+0.0711$ ($\approx 29\%$).
3. **VQA Alone Does Not Beat 1-Stage Prompting:** Across 3 seeds, `2_qwen_vqa_2stage` (0.5007) tied `1_qwen_1stage` (0.4982), showing that decomposing into VQA questions without explicit spatial/layout instructions yields no structural gain.
4. **DINOv2 `[CLS]` Outperforms CLIP for Structural Evaluation:** `clip_img` compressed all methods into a narrow band ($0.64 \rightarrow 0.79$), whereas `dino_cls` spanned $0.32 \rightarrow 0.57$ and cleanly tracked compositional fidelity.

### Remaining Limitations & Next Steps

* **Label Collapse in 4-bit Qwen3-VL-2B:** `bbox_verification.png` confirms that while box geometry improved, the model still copies generic nouns from the prompt (`animal`, `furniture`, `person`, `table`, `foreground`/`background`), leaving `[Relations]` empty on 4 of 5 images. **Fix:** Extract concrete noun phrases from Stage 1A VQA answers and run closed-set grounding restricted to those exact nouns.
* **Small Image Sample Size ($N=5$):** 3-seed averaging resolved generation variance, but 5 images remains a pilot study. **Fix:** Scale to 20–30 COCO val2017 images with 95% bootstrap confidence intervals.
* **Aspect-Ratio Distortion in `dino_patch`:** Resizing rectangular MS-COCO photos to $224 \times 224$ (`do_center_crop=False`) against square $512 \times 512$ generations introduces systematic spatial noise into patch-to-patch similarity.