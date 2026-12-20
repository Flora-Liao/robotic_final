# YOLO-family real-time open-vocabulary detectors (as of Dec 2026)

Scope: YOLOE-26, YOLOE (v8/11), YOLO-World v1/v2, YOLO-UniOW, OmDet-Turbo, and newer 2026 real-time open-vocabulary detectors (WeDetect). Use case: an indoor ground robot that finds household objects by text prompt (chair, sofa, bed, bench, water dispenser, kettle, bottle, cup), ideally with masks, at 5 fps or more.

Important provenance note on "YOLOE-26":
- **The official source is the Ultralytics YOLO26 paper**, arXiv 2606.03748 (Jocher, Qiu, Liu, Lyu, Akyon, Kalfaoglu; v1 2 Jun 2026). It introduces YOLOE-26 and reports "YOLOE-26x reaches 40.6 AP on LVIS minival under text prompting" — [arXiv 2606.03748](https://arxiv.org/abs/2606.03748)
- **arXiv 2602.00168 is a separate paper.** "YOLOE-26: Integrating YOLO26 with YOLOE for Real-Time Open-Vocabulary Instance Segmentation" (29 Jan 2026) is by Sapkota & Karkee, not by Ultralytics. Its abstract gives no LVIS/speed numbers and links no code repository. Treat it as a secondary or third-party description — [arXiv 2602.00168](https://arxiv.org/abs/2602.00168)
- **Release.** Ultralytics announced YOLOE-26 with the YOLO26 launch (Jan 2026). The checkpoints require ultralytics>=8.4.0 — [BusinessWire press release](https://www.businesswire.com/news/home/20260114168538/en); [Ultralytics community post](https://community.ultralytics.com/t/yolo26-available-now/1746)

## 1. Zero-shot accuracy (LVIS / COCO / ODinW) per model size

### Takeaway
- **Best accuracy at every scale:** YOLOE-26 has the best published zero-shot LVIS minival accuracy among YOLO-style detectors:
  - text prompt (Non-E2E): n 24.7, s 30.8, m 35.4, l 37.8, x 40.6 AP
  - zero-shot LVIS val mask AP: up to 27.4
- **Comparison with the others (all box-only except the YOLO-World-Seg variant):**
  - YOLOE-11 and YOLOE-v8 are about 2–3 AP lower.
  - YOLO-World v2 is about 3–11 AP lower.
  - YOLO-UniOW-L (34.6 AP) is roughly equal to YOLOE-11-L.
- **Not a YOLO architecture but worth knowing:** WeDetect (CVPR 2026) claims 37.4 AP LVIS minival for its *Tiny* model.

### Cited Findings
**YOLOE-26 (Ultralytics, 2026)**

LVIS minival detection at 640 px, text / visual prompt. The paper's Table S12 reports two numbers per size:
- "AP e2e" is the NMS-free one-to-one head, which is what the default exported YOLO26 runs.
- "AP" is the Non-E2E (NMS) head.

| Size | AP e2e (T/V) | AP Non-E2E (T/V) | APr (T/V) | APc (T/V) | APf (T/V) | Params M (T/V) | FLOPs B |
|---|---|---|---|---|---|---|---|
| n | 23.7 / 20.9 | 24.7 / 21.9 | 20.5 / 17.6 | 24.1 / 22.3 | 26.1 / 22.4 | 3.9 / 3.1 | 6.1 |
| s | 29.9 / 27.1 | 30.8 / 28.6 | 23.9 / 25.1 | 29.6 / 27.8 | 33.0 / 29.9 | 10.7 / 11.0 | 21.9 |
| m | 35.4 / 31.3 | 35.4 / 33.9 | 31.1 / 33.4 | 34.7 / 34.0 | 36.9 / 33.8 | 21.3 / 25.1 | 70.6 |
| l | 36.8 / 33.7 | 37.8 / 36.3 | 35.1 / 37.6 | 37.6 / 36.2 | 38.5 / 36.1 | 25.5 / 29.3 | 89.0 |
| x | 39.5 / 36.2 | 40.6 / 38.5 | 37.4 / 35.3 | 40.9 / 38.8 | 41.0 / 38.8 | 55.2 / 65.2 | 197.7 |

Sources: [arXiv 2606.03748 HTML, Table S12](https://arxiv.org/html/2606.03748); the same Non-E2E numbers appear in the [Ultralytics YOLOE docs](https://docs.ultralytics.com/models/yoloe/), which state that the accuracy shown is the paper's Non-E2E figure.

- **Mask AP (Table S13):** YOLOE-26 zero-shot mask AP on LVIS val, text / visual prompt — [arXiv 2606.03748 Table S13](https://arxiv.org/html/2606.03748)
  - n 15.1 / 13.9
  - s 20.5 / 19.1
  - m 23.8 / 22.9
  - l 24.8 / 24.3
  - x 27.4 / 26.7
  - Rare-class mask AP (APm_r, text prompt): n 11.9, s 18.4, m 24.2, l 21.9, x 24.9.
  - The table is internally odd: the m model's APm_c/APm_f (25.6/29.4) exceed l's (23.3/27.8). Possible transcription or paper error, so verify against the PDF.
- **Prompt-free (Table S14):** YOLOE-26 prompt-free on LVIS minival, AP E2E / Non-E2E — [arXiv 2606.03748 Table S14](https://arxiv.org/html/2606.03748)
  - n 16.6 / 17.7
  - s 21.4 / 22.6
  - m 25.7 / 26.4
  - l 27.2 / 28.0
  - x 29.9 / 31.1
- **Ablation on YOLOE-26s with text prompt (Table 12), LVIS minival Non-E2E AP** — [arXiv 2606.03748](https://arxiv.org/html/2606.03748):
  - YOLOE-v8s baseline 27.9, then +YOLO26 backbone 29.0, +decoupled segmentation 29.5, +MobileCLIP2 text encoder 29.7, +pseudo-label data engine 31.0
  - E2E: 27.8 → 29.9
  - Training data: Objects365v1 + GoldG (GQA, Flickr30k; COCO images excluded), plus a pseudo-label engine using a teacher with a 4,585-class vocabulary.
- **Gains over earlier versions:**
  - Text-prompt Non-E2E gains: +1.9–2.9 AP over YOLOE-v8 and +2.4–3.3 over YOLOE-11 (s/m/l). The E2E head trails Non-E2E by at most 1.1 AP for text prompts.
  - The paper reports +6.2 AP over DetCLIP-T — [arXiv 2606.03748](https://arxiv.org/html/2606.03748)
- **YOLO-World comparison:** YOLOE-26S is +11.4 AP over YOLO-World-S and YOLOE-26L is +10.0 AP over YOLO-World-L on LVIS. This is secondary-source arithmetic, comparing against YOLO-World v1 640 numbers — [LearnOpenCV (via search summary)](https://learnopencv.com/yoloe-tutorial-real-time-open-vocabulary-detection/)

**YOLOE (THU-MIG, arXiv 2503.07465, ICCV 2025) — the previous generation**

LVIS minival, text / visual prompt. FPS is on a T4 with TensorRT and on an iPhone 12 with CoreML.

| Model | Params | FPS (T4 TRT / iPhone12) | AP | APr | APc | APf |
|---|---|---|---|---|---|---|
| YOLOE-v8-S | 12M / 13M | 305.8 / 64.3 | 27.9 / 26.2 | 22.3 / 21.3 | 27.8 / 27.7 | 29.0 / 25.7 |
| YOLOE-v8-M | 27M / 30M | 156.7 / 41.7 | 32.6 / 31.0 | 26.9 / 27.0 | 31.9 / 31.7 | 34.4 / 31.1 |
| YOLOE-v8-L | 45M / 50M | 102.5 / 27.2 | 35.9 / 34.2 | 33.2 / 33.2 | 34.8 / 34.6 | 37.3 / 34.1 |
| YOLOE-11-S | 10M / 12M | 301.2 / 73.3 | 27.5 / 26.3 | 21.4 / 22.5 | 26.8 / 27.1 | 29.3 / 26.4 |
| YOLOE-11-M | 21M / 27M | 168.3 / 39.2 | 33.0 / 31.4 | 26.9 / 27.1 | 32.5 / 31.9 | 34.5 / 31.7 |
| YOLOE-11-L | 26M / 32M | 130.5 / 35.1 | 35.2 / 33.7 | 29.1 / 28.1 | 35.0 / 34.6 | 36.5 / 33.8 |

Source: [THU-MIG/yoloe README](https://github.com/THU-MIG/yoloe)

- **YOLOE zero-shot mask AP on LVIS val, text / visual** — [THU-MIG/yoloe](https://github.com/THU-MIG/yoloe):
  - v8-S 17.7 / 16.8, v8-M 20.8 / 20.3, v8-L 23.5 / 22.0
  - 11-S 17.6 / 17.1, 11-M 21.1 / 21.0, 11-L 22.6 / 22.5
  - APm_r for v8-L: 21.9 (text)
- **YOLOE prompt-free on LVIS minival (FPS on T4, PyTorch)** — [THU-MIG/yoloe](https://github.com/THU-MIG/yoloe):
  - v8-S 21.0 AP (95.8 FPS), v8-M 24.7 (45.9), v8-L 27.2 (25.3)
  - 11-S 20.6 (93.0), 11-M 25.5 (42.5), 11-L 26.3 (34.9)
- **YOLOE COCO transfer after full fine-tuning (not zero-shot):** YOLOE-v8-L reaches 53.0 box AP and 42.7 mask AP; YOLOE-11-L reaches 52.6 / 42.4 — [THU-MIG/yoloe](https://github.com/THU-MIG/yoloe)
- **YOLOE vs YOLO-Worldv2 (paper claims)** — [Ultralytics YOLOE docs](https://docs.ultralytics.com/models/yoloe/):
  - YOLOE-v8s beats YOLO-Worldv2-S by 3.5 AP on LVIS, with one-third the training cost and 1.4× faster inference.
  - YOLO-Worldv2 on the same split: S 24.4, M 32.4, L 35.5.

**YOLO-World (Tencent AILab-CVC, arXiv 2401.17270, CVPR 2024) — older (2024)**
- **Paper abstract:** 35.4 AP on LVIS at 52.0 FPS on a V100 — [arXiv 2401.17270](https://arxiv.org/abs/2401.17270)
- **Repo, LVIS (full val) zero-shot** (the repo table's leftmost AP column is labeled "LVIS" alongside a separate LVIS-mini column) — [AILab-CVC/YOLO-World README](https://github.com/AILab-CVC/YOLO-World):

  | Model @640 | LVIS AP | APr | LVIS minival AP |
  |---|---|---|---|
  | S | 18.5 | 12.6 | 23.6 |
  | M | 24.1 | 16.9 | 30.6 |
  | L | 26.8 | 19.8 | 33.8 |
  | X | 28.6 | 22.0 | 35.8 |

  - L at 1280 px: 28.7 LVIS AP / 35.5 minival AP.
  - Same README, COCO zero-shot AP @640: S 36.6, M 43.0, L 44.9, X 46.7.
- **Ultralytics port, "COCO zero-shot" mAP50-95** — [Ultralytics YOLO-World docs](https://docs.ultralytics.com/models/yolo-world/):
  - v1: s 37.4, m 42.0, l 45.7, x 47.0
  - v2: s 37.7, m 43.0, l 45.8, x 47.1
  - Caveat: COCO classes are largely covered by the Objects365 pretraining vocabulary, so "zero-shot COCO" is optimistic.

**YOLO-UniOW (THU-MIG, arXiv 2412.20645, Dec 2024)**

LVIS minival zero-shot; FPS on a V100 with PyTorch, no TensorRT.

| Model | Params | AP | APr | APc | APf | FPS |
|---|---|---|---|---|---|---|
| S | 7.5M | 26.2 | 24.1 | 24.9 | 27.7 | 98.3 |
| M | 16.2M | 31.8 | 26.0 | 30.5 | 34.0 | 86.2 |
| L | 29.4M | 34.6 | 30.0 | 33.6 | 36.3 | 64.8 |

Source: [THU-MIG/YOLO-UniOW](https://github.com/THU-MIG/YOLO-UniOW)

- The abstract says 69.6 FPS for L, while the README says 64.8. The paper reports the L model at +1.6 AP over YOLO-Worldv2-L — [arXiv 2412.20645](https://arxiv.org/html/2412.20645v1)

**OmDet-Turbo (Om AI Lab, 2024)** — [om-ai-lab/OmDet](https://github.com/om-ai-lab/OmDet)
- **Tiny (Swin-T, trained on O365+GoldG):** COCO 42.5 and LVIS 30.3 AP, both listed as zero-shot.
- **Base:** ODinW 30.1 AP and OVDEval 26.86.
- No LVIS APr is given.

**WeDetect (WeChatCV, arXiv 2512.12309, CVPR 2026) — newest non-YOLO real-time competitor** — [arXiv 2512.12309](https://arxiv.org/html/2512.12309v1); [CVPR 2026 open access](https://openaccess.thecvf.com/content/CVPR2026/html/Fu_WeDetect_Fast_Open-Vocabulary_Object_Detection_as_Retrieval_CVPR_2026_paper.html)
- Dual-tower design that treats detection as retrieval.
- WeDetect-Tiny: 37.4 AP LVIS minival and 31.4 AP LVIS val at 62.5 fps, versus 54.6 fps for YOLO-World-L, which it beats by 2.0 and 4.6 AP respectively.
- WeDetect-Large: 49.4 AP LVIS, beating LLMDet by 7.4.

### Inferences
- **Indoor household targets are mostly frequent or common LVIS classes**, so APc/APf is the relevant metric. Chair, sofa, bed, bench, bottle, cup and kettle are all LVIS categories; "water cooler"/"water dispenser" is rare or ambiguous.
  - YOLOE-26s gives roughly 30–33 AP on those classes.
  - YOLOE-26m/l give roughly 35–38.
- **Use the E2E column if you export the default NMS-free YOLO26 head.** The Non-E2E numbers in the Ultralytics docs are about 1 AP optimistic for that setup.
- **Of the YOLO-family models, only YOLOE / YOLOE-26 provide masks** alongside text and visual prompts and a prompt-free mode. YOLO-World-Seg exists but is older and less documented.

### Gaps
- No ODinW numbers were found for YOLOE / YOLOE-26, and no LVIS APr for OmDet-Turbo.
- The YOLOE-26 mask-table anomaly (m vs l) needs a check against the PDF.
- I did not verify WeDetect's license, segmentation support or hardware. A secondary guide claims GPL-3.0, which is unverified.
- I found no other 2026 YOLO-style open-vocabulary detector with primary-source numbers beating YOLOE-26 at the same scale.

## 2. Speed, params/FLOPs, model sizes

### Takeaway
- **The 5 fps requirement is easy to meet on any discrete GPU.** On a T4 with TensorRT:
  - YOLOE-v8/11 run at 100–300 FPS.
  - YOLO26 detectors run at 1.7–11.8 ms.
  - YOLOE-26 should be similar to YOLO26-seg plus the text-matching head, though no official YOLOE-26 latency was found.
- **CPU-only or integrated-GPU deployment** is where s/m size matters. The large class count also adds cost there.

### Cited Findings
- **YOLO26 detectors:** 40.9–57.5 mAP on COCO at 1.7–11.8 ms T4 TensorRT latency across n–x. The paper gives no YOLOE-26-specific latency — [arXiv 2606.03748](https://arxiv.org/abs/2606.03748)
- **YOLOE-26 params/FLOPs (paper):** n 3.9M / 6.1B; s 10.7M / 21.9B; m 21.3M / 70.6B; l 25.5M / 89.0B; x 55.2M / 197.7B. Prompt-free variants have slightly fewer params (n 2.3M, x 53.1M) — [arXiv 2606.03748 Tables S12/S14](https://arxiv.org/html/2606.03748)
- **Released checkpoints are bigger than the paper counts.** A loaded `yoloe-26l-seg.pt` reports 35.4M params and 142.0B FLOPs, not 25.5M / 89.0B, presumably because the segmentation head and prompt modules are included — [Ultralytics YOLOE docs](https://docs.ultralytics.com/models/yoloe/)
- **Vocabulary size affects CPU speed.** On CPU with `yoloe-26s-seg.pt`, the forward pass grows about 19% going from 80 to 1,203 classes, and about 89% at 4,585 classes. Reported FLOPs do not change — [Ultralytics YOLOE docs](https://docs.ultralytics.com/models/yoloe/)
- **YOLOE FPS (T4 TensorRT / iPhone 12 CoreML):** v8-S 305.8 / 64.3; 11-M 168.3 / 39.2; v8-L 102.5 / 27.2. Prompt-free L on a T4 in PyTorch runs at 25–35 FPS — [THU-MIG/yoloe](https://github.com/THU-MIG/yoloe)
- **YOLO-World-L:** 52.0 FPS on a V100 (paper, older) — [arXiv 2401.17270](https://arxiv.org/abs/2401.17270)
- **YOLO-UniOW (V100, PyTorch):** S 98.3, M 86.2, L 64.8 FPS — [THU-MIG/YOLO-UniOW](https://github.com/THU-MIG/YOLO-UniOW)
- **OmDet-Turbo:** Base 100.2 FPS on an A100 (COCO val2017); Tiny 21.5 FPS in PyTorch and 140.0 FPS with TensorRT (hardware unstated) — [om-ai-lab/OmDet](https://github.com/om-ai-lab/OmDet)
- **Text encoder download size:** the YOLOE-26 text encoder `mobileclip2_b.ts` is about 254 MB — [Ultralytics YOLOE docs](https://docs.ultralytics.com/models/yoloe/)

### Inferences
- **Only background:** the user's machine has an AMD GPU running ROS 2 Jazzy (from project memory), so neither CUDA nor TensorRT applies.
  - Realistic paths are PyTorch on ROCm, ONNX Runtime (CPU, or ROCm/MIGraphX), or OpenVINO on CPU.
  - On CPU, YOLOE-26s/m at 640 px with a small vocabulary (around 10 classes) plausibly reaches 5 fps or more, but I found no measured number.
- **Keep the vocabulary small** (only the target classes). This minimizes the per-frame region-text matching cost.

### Gaps
- No official YOLOE-26 FPS/latency table.
- No AMD/ROCm or CPU benchmarks for any of these models.

## 3. Masks, prompting modes, runtime vocabulary, text encoder

### Takeaway
YOLOE / YOLOE-26 `-seg` checkpoints return boxes plus instance masks. Prompting works as follows:
- **Text prompts** are set via `set_classes()`. A one-time MobileCLIP/MobileCLIP2 text encoding is re-parameterized away, so it adds no per-frame cost.
- **Visual prompts** are given as boxes plus class IDs.
- **Prompt-free mode** uses `-pf` checkpoints with a built-in 4,585-class vocabulary.

YOLO-World is detection-only in Ultralytics.

### Cited Findings
- **Three modes:** — [Ultralytics YOLOE docs](https://docs.ultralytics.com/models/yoloe/)
  - Text prompt (`*-seg.pt`, class-name strings).
  - Visual prompt (`*-seg.pt` with `bboxes` and `cls`; results are labeled object0, object1, …).
  - Prompt-free (`*-seg-pf.pt`, 4,585-name vocabulary; `set_classes()` raises an error).
- **How `set_classes()` works:** RepRTA refines CLIP text embeddings through a small auxiliary network once per `set_classes()` call. This step is folded away at export, so it adds no per-frame cost. Region-text comparison still runs on every forward pass — [Ultralytics YOLOE docs](https://docs.ultralytics.com/models/yoloe/)
- **Text encoders by version:** YOLOE-26 uses MobileCLIP2-B (`mobileclip2_b.ts`); YOLOE-11 and YOLOE-v8 use `mobileclip_blt.ts` — [Ultralytics YOLOE docs](https://docs.ultralytics.com/models/yoloe/)
- **First-use setup:** the first text prompt pip-installs `ultralytics/CLIP` from GitHub and needs network access. Visual and prompt-free modes need no text encoder — [Ultralytics YOLOE docs](https://docs.ultralytics.com/models/yoloe/)
- **YOLOE-26 architecture:** Text prompting uses RepRTA, visual prompting uses SAVPE, and prompt-free mode uses Lazy Region Prompt Contrast. It has a decoupled segmentation head and an NMS-free E2E head — [arXiv 2606.03748](https://arxiv.org/html/2606.03748); [arXiv 2602.00168](https://arxiv.org/abs/2602.00168)
- **YOLO-World in Ultralytics:**
  - Detection-only.
  - `model.set_classes([...])` sets the vocabulary, and `model.save()` embeds it.
  - Docs suggest adding `""` as a background class.
  - Source: [Ultralytics YOLO-World docs](https://docs.ultralytics.com/models/yolo-world/)
- **YOLO-World upstream:**
  - YOLO-World-Seg was released Feb 2024.
  - YOLO-World-V2.1 (Feb 2025) added image-prompt training.
  - CLIP-Large text-encoder variants were added Mar 2024.
  - Source: [AILab-CVC/YOLO-World](https://github.com/AILab-CVC/YOLO-World)
- **YOLO-UniOW** adds open-world "unknown" detection via wildcard features. It is built on YOLO-World + YOLOv10 with mmyolo/mmcv 2.1.0 and PyTorch 2.1.2 — [THU-MIG/YOLO-UniOW](https://github.com/THU-MIG/YOLO-UniOW)
- **OmDet-Turbo** needs a CLIP ViT-B-16 checkpoint, uses a language cache during inference, and is in HF Transformers 4.45+ (`omlab/omdet-turbo-swin-tiny-hf`). It is detection only — [om-ai-lab/OmDet](https://github.com/om-ai-lab/OmDet)

### Inferences
- **Switching targets is cheap but not per-frame.** Changing the target object at runtime (e.g., "find kettle") means one `set_classes()` call, which is a single text-encoder pass, from the PyTorch `.pt` model. Calling it once per task, not per frame, is cheap.
- **Alternative to on-robot text encoding:** precompute embeddings with `save_prompt_embeddings` and `load_prompt_embeddings`. This also avoids the network-dependent CLIP install on the robot.

### Gaps
- I found no measured latency for a single `set_classes()` call.

## 4. License and export (PyTorch / ONNX / TensorRT)

### Takeaway
- **Licenses:**
  - YOLOE (THU-MIG) and Ultralytics YOLOE-26 / YOLO-World ports: AGPL-3.0
  - Upstream YOLO-World and YOLO-UniOW: GPL-3.0
  - OmDet-Turbo: Apache-2.0
- **Export bakes the vocabulary in.** Exported ONNX/TensorRT models have the classes fixed, so open vocabulary at runtime requires keeping the PyTorch model or re-exporting.

### Cited Findings
- **YOLOE:** the THU-MIG/yoloe repo is AGPL-3.0 — [THU-MIG/yoloe](https://github.com/THU-MIG/yoloe)
- **Ultralytics AGPL-3.0 terms:** — [Ultralytics License page](https://www.ultralytics.com/license)
  - Using code, models or training pipelines requires open-sourcing the entire project under AGPL-3.0 or buying an Enterprise License.
  - Academic research, university coursework and personal projects are listed as AGPL use cases, provided the project is fully open-sourced.
  - Trained models fall under AGPL-3.0 by default.
  - Embedded or robotics deployments that are not open-sourced need an Enterprise license.
- **YOLO-World upstream:** GPL-3.0, with commercial licenses available from the authors — [AILab-CVC/YOLO-World](https://github.com/AILab-CVC/YOLO-World)
- **YOLO-UniOW:** GPL-3.0 — [THU-MIG/YOLO-UniOW](https://github.com/THU-MIG/YOLO-UniOW)
- **OmDet-Turbo:** Apache-2.0 — [om-ai-lab/OmDet](https://github.com/om-ai-lab/OmDet)
- **YOLOE-26 export:** — [Ultralytics YOLOE docs](https://docs.ultralytics.com/models/yoloe/)
  - Formats: ONNX, OpenVINO, TensorRT, CoreML, LiteRT and RKNN.
  - **Classes are baked in:** a loaded export rejects `set_classes()` and `visual_prompts=`, so you must re-export from the `.pt` with new prompts.
- **YOLOE upstream export:** "After re-parameterization, YOLOE-v8 / YOLOE-11 can be exported into the identical format as YOLOv8 / YOLO11, with zero overhead for inference" — [THU-MIG/yoloe](https://github.com/THU-MIG/yoloe)
- **YOLO-World export:**
  - Ultralytics marks export as supported only for v2 weights ("exports more easily to ONNX and TensorRT") — [Ultralytics YOLO-World docs](https://docs.ultralytics.com/models/yolo-world/)
  - Upstream has ONNX and TFLite INT8 export, with TensorRT listed as "coming soon"; vocabulary embeddings are re-parameterized into the weights — [AILab-CVC/YOLO-World](https://github.com/AILab-CVC/YOLO-World)
- **OmDet-Turbo export:** ONNX export via `OmDetV2TurboInfer`; post-processing is excluded and input sizes are fixed — [om-ai-lab/OmDet](https://github.com/om-ai-lab/OmDet)

### Inferences
- **A university robotics project can use YOLOE-26 under AGPL-3.0 without a fee** if the project code is released under AGPL-3.0 (or kept private and never distributed). Note that Ultralytics' own page frames internal or unpublished R&D as needing Enterprise, which is stricter than a plain AGPL reading.
- **Apache-2.0 OmDet-Turbo is the permissive alternative**, but it has no masks and lower accuracy.
- **Practical deployment pattern:** export a fixed-class ONNX/OpenVINO model containing all target household classes (8–20 names). This makes a runtime vocabulary unnecessary and avoids shipping the 254 MB text encoder.

### Gaps
- It is unclear whether the THU-MIG MobileCLIP weights carry an extra license (Apple's MobileCLIP license); this was not checked.

## 5. Known weaknesses and indoor/robotics use

### Takeaway
I found little primary-source evidence on indoor-robot failure modes. Documented caveats are:
- the E2E head runs about 1–2.6 AP below the NMS head;
- rare-class AP (APr) is lower;
- low-AP on small or rare objects;
- weaker visual-prompt and prompt-free modes;
- a COCO-centric evaluation acknowledged by the YOLO26 authors.

### Cited Findings
- **E2E vs NMS head:** For YOLOE-26 the E2E head trails Non-E2E by up to 1.1 AP (text), 1.0–2.6 AP (visual) and 0.7–1.2 AP (prompt-free). The authors list "broader evaluation beyond COCO-centric benchmarks" as future work — [arXiv 2606.03748](https://arxiv.org/html/2606.03748)
- **Weak small-model rare classes:** YOLOE-26n has text APr of 20.5 vs APf of 26.1, and rare-class mask AP of 11.9 — [arXiv 2606.03748](https://arxiv.org/html/2606.03748)
- **Prompt-free is about 9 AP below text prompting** at the same scale (x: 31.1 vs 40.6), so it is a poor choice when target names are known — [arXiv 2606.03748](https://arxiv.org/html/2606.03748)
- **Visual-prompt results lose class names** (they come back as object0, …) — [Ultralytics YOLOE docs](https://docs.ultralytics.com/models/yoloe/)
- **Background-class tip:** Ultralytics docs suggest adding an empty "" background class to YOLO-World vocabularies, which helps in some scenarios. This implies a known false-positive or forced-assignment issue with small vocabularies — [Ultralytics YOLO-World docs](https://docs.ultralytics.com/models/yolo-world/)
- **Tutorial coverage:** a PyImageSearch tutorial on YOLOE-26 (Aug 2026) exists, but I did not read it — [PyImageSearch](https://pyimagesearch.com/2026/08/24/yolo26-open-vocabulary-object-detection-with-yoloe-26/)

### Inferences
- **Rarer or long phrases** such as "water dispenser" / "water cooler" are likely weaker than common COCO-like classes (chair, bed, bottle, cup, couch). Mitigations:
  - try several synonyms in the vocabulary;
  - use visual prompts from a reference image;
  - fine-tune on a few images. YOLOE fine-tunes well; on COCO, YOLOE-v8-L gets +0.6 AP over closed-set YOLOv8-L.
- **Small-vocabulary false positives:** single-class or small vocabularies force any object to match the nearest prompt. Raise the confidence threshold, add distractor classes (e.g., "table", "cabinet", "person") or a "" background class, and confirm detections over multiple frames or with depth.

### Gaps
- I found no published indoor-robot benchmarks of YOLOE / YOLOE-26 (e.g., on ScanNet or HM3D object-goal navigation).
- I found no quantitative false-positive analysis for long or compound phrases.
