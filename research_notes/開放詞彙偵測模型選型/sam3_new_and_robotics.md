# SAM 3, newer open-vocabulary detectors/segmenters (2025-2026), and what robot semantic-mapping systems use

Research date: 2026-12-10. Older claims are marked [older]. All numbers are self-reported by the cited source unless noted.

## Q1. SAM 3 (Segment Anything with Concepts): accuracy, size, latency, license, availability, hardware, efficient variants

### Takeaway
SAM 3 (Meta, Nov 2025; SAM 3.1 Mar 2026) is the strongest open-weight text-prompted detector+segmenter in the sources found. It reports 48.5 LVIS mask AP and 53.6 LVIS box AP zero-shot, and 54.1 cgF1 on SA-Co/Gold, about 2x OWLv2 and DINO-X on SA-Co. It is heavy: reported sizes range from about 474M to 848M params and the checkpoint is 3.45 GB. The 30 ms/image figure is on an H200. On a Jetson AGX Orin it takes about 0.46-0.76 s per image even after TensorRT INT8 optimisation. Weights are gated on Hugging Face under the custom "SAM License". The official repo targets CUDA only.

### Cited Findings
**Paper and release**
- The paper is "SAM 3: Segment Anything with Concepts" by Carion, Gustafson, ... Feichtenhofer (Meta). arXiv 2511.16719 v1 was posted 20 Nov 2025 and v2 on 28 Mar 2026 — [arXiv](https://arxiv.org/abs/2511.16719)
- Task: Promptable Concept Segmentation (PCS). Prompts are short noun phrases (e.g., "yellow school bus"), image exemplars, or both. The model returns masks and identities for every matching instance — [arXiv](https://arxiv.org/abs/2511.16719)
- Architecture: an image-level detector and a memory-based video tracker share one backbone, the aligned Perception Encoder. A "presence head" decouples recognition (is the concept in the image?) from localization — [arXiv](https://arxiv.org/abs/2511.16719); [paper HTML](https://arxiv.org/html/2511.16719v2)
- The data engine produced 4M unique concept labels, including hard negatives. The SA-Co benchmark has about 270K unique concepts — [arXiv](https://arxiv.org/abs/2511.16719); [GitHub](https://github.com/facebookresearch/sam3)
- Ultralytics dates the SAM 3 release to 19 Nov 2025 and SAM 3.1 to 27 Mar 2026 — [Ultralytics docs](https://docs.ultralytics.com/models/sam-3/)

**Accuracy (paper Table 1, zero-shot)**

| Model | LVIS mask cgF1 / AP | SA-Co/Gold mask cgF1 | LVIS box cgF1 / AP | COCO box AP | SA-Co/Gold box cgF1 |
|---|---|---|---|---|---|
| Human | – | 72.8 | – | – | 74.0 |
| SAM 3 | 37.2 / 48.5 | 54.1 | 40.6 / 53.6 | 56.4 | 55.7 |
| OWLv2 | 20.1 / – | 17.3 | 19.9 / 35.2 | 38.2 | 16.9 |
| OWLv2* | 29.3 / 43.4 | 24.6 | 30.2 / 45.5 | 46.1 | 24.5 |
| LLMDet-L | 35.1 / 36.3 | 6.5 | 39.3 / 42.0 | 55.6 | 6.8 |
| Grounding DINO-T | 14.7 / – | 3.3 | 15.1 / 20.5 | 45.7 | 3.4 |
| APE-D* | – / 53.0 (from its own paper) | 16.4 | – / 59.6 (from its own paper) | 58.3 | 17.3 |
| DINO-X | – / 38.5 (from its own paper) | 21.3 (via API) | – / 52.4 (from its own paper) | 56.0 | 22.5 (via API) |
| Gemini 2.5 | 13.4 / – | 13.0 | 16.1 / – | – | 14.4 |

Source: [SAM 3 paper HTML, Table 1](https://arxiv.org/html/2511.16719v2)

- Internal inconsistency: the paper's introduction cites 48.8 LVIS mask AP, but Table 1 gives 48.5 — [paper HTML](https://arxiv.org/html/2511.16719v2)
- Key nuance for robotics: on LVIS AP, APE-D (53.0 mask, 59.6 box) is still higher than SAM 3. SAM 3's large lead is on SA-Co cgF1, which penalises false positives on absent concepts. LLMDet-L and Grounding DINO-T collapse to 6.5 and 3.3 cgF1 there, because they hallucinate objects for prompts that are not in the image — [paper HTML](https://arxiv.org/html/2511.16719v2)
- Other results — [paper HTML](https://arxiv.org/html/2511.16719v2):
  - ODinW13: 61.0 zero-shot AP, 71.8 10-shot AP.
  - RF-100VL: 15.2 zero-shot AP, 36.5 10-shot AP.
  - CountBench: MAE 0.12, accuracy 93.8% (Gemini 2.5 Pro: 0.24 MAE, 92.4%).
  - Semantic segmentation: ADE-847 13.8 mIoU, PC-59 60.8, Cityscapes 65.2.
- Video results (cgF1 / pHOTA): SA-V test 30.3 / 58.0, YT-Temporal-1B test 50.8 / 69.9, SmartGlasses test 36.4 / 63.6 — [GitHub](https://github.com/facebookresearch/sam3)

**Size, latency, hardware**
- Parameter count conflicts across sources:
  - The GitHub README gives 848M parameters (detector and tracker sharing a vision encoder) — [GitHub](https://github.com/facebookresearch/sam3)
  - Ultralytics gives 473.6M parameters and a 3.45 GB file — [Ultralytics](https://docs.ultralytics.com/models/sam-3/)
  - The EfficientSAM3 card gives 461.84M for the SAM3 image encoder alone — [HF EfficientSAM3](https://huggingface.co/Simon7108528/EfficientSAM3)
  - Likely reading (inference): 848M is the full image+video model; about 470M is the image-only count as Ultralytics measures it.
- Latency, Meta figure: about 30 ms per image with 100+ detected objects on an H200 GPU. Video is near real-time for about 5 concurrent objects, and latency scales with object count — [paper HTML](https://arxiv.org/html/2511.16719v2)
- Latency, Ultralytics table: 2921 ms/image on an RTX PRO 6000 (torch 2.9.1, ultralytics 8.4.19), against 857 ms for SAM 2-b and 8.4 ms for YOLO26n-seg — [Ultralytics](https://docs.ultralytics.com/models/sam-3/). This figure is far from Meta's 30 ms. The benchmark protocol is unclear, so treat it with caution.
- SAM 3.1 "Object Multiplex" (27 Mar 2026) uses shared memory for joint multi-object tracking. Meta reports about a 7x speedup at 128 objects on one H100. In Ultralytics, SAM 3.1 supports images only; video tracking still uses sam3.pt — [GitHub](https://github.com/facebookresearch/sam3); [Ultralytics](https://docs.ultralytics.com/models/sam-3/)
- Edge results from the Embedl TensorRT build (INT8 with sensitive layers kept in FP16, input resized to 924) — [HF embedl/sam3](https://huggingface.co/embedl/sam3):
  - Jetson AGX Orin: 462 ms (2.17 qps), against a 763 ms FP16 baseline.
  - NVIDIA L4: 104 ms, against 137 ms with torch.compile FP16.
  - Accuracy cost: SA-Co/Gold cgF1 drops from 55.56 (FP32 ONNX) to 53.77 (INT8).
  - Only TensorRT 10.1 and 10.3 were validated; newer TensorRT versions produce incorrect masks.
  - Jetson Thor and AMD MI300X results are shown only as images.
- Orin NX 8 GB: a forum thread asks whether SAM 3 runs on it, with no confirmed answer — [NVIDIA forum](https://forums.developer.nvidia.com/t/how-to-run-sam3-on-jetson-orin-nx-8g/366188)
- Official requirements: Python ≥3.12, PyTorch ≥2.7, a CUDA-compatible GPU with CUDA ≥12.6. flash-attn-3 is optional — [GitHub](https://github.com/facebookresearch/sam3)

**License and availability**
- License is the custom "SAM License", not Apache or MIT. Checkpoints `facebook/sam3` and `facebook/sam3.1` on Hugging Face are gated: you must request access and run `hf auth login` — [GitHub](https://github.com/facebookresearch/sam3)
- Ultralytics integration:
  - Requires `pip install -U ultralytics`.
  - `SAM3SemanticPredictor` handles text and exemplar prompts on images. `SAM3VideoSemanticPredictor` handles text prompts on video.
  - `SAM("sam3.pt")` accepts point and box prompts.
  - `sam3.pt` is not auto-downloaded because of the gate.
  - Source: [Ultralytics](https://docs.ultralytics.com/models/sam-3/)
- Hugging Face transformers ships `Sam3Model`, `Sam3Processor`, `Sam3ImageProcessor`, `Sam3VisionModel` and related classes, loaded with the `facebook/sam3` checkpoint. SDPA and FlashAttention are supported — [transformers docs](https://huggingface.co/docs/transformers/main/en/model_doc/sam3)

**Efficient / distilled variants**
- EfficientSAM3 (arXiv 2511.15833, Nov 2025) uses "Progressive Hierarchical Distillation" in three stages — [arXiv](https://arxiv.org/html/2511.15833v1):
  - Stage 1 distils the image encoder into RepViT, TinyViT or EfficientViT, giving 9 students.
  - Stage 2 replaces the memory bank with a Perceiver-based module.
  - Stage 3 is end-to-end fine-tuning on PCS.
- Released EfficientSAM3 students range from 0.68M (EfficientViT-B0) to 22.4M (RepViT-M2.3) encoder parameters — [HF card](https://huggingface.co/Simon7108528/EfficientSAM3)
- Their reported accuracy is COCO mIoU from 61.6% to 66.3%. No LVIS or SA-Co numbers are given against SAM 3 — [HF card](https://huggingface.co/Simon7108528/EfficientSAM3)
- Speed is reported only as total COCO val2017 time on an RTX 4070 Ti (407-467 s), with no SAM 3 baseline — [HF card](https://huggingface.co/Simon7108528/EfficientSAM3)
- Release status: the Stage 2 and Stage 3 (end-to-end PCS) weights are still "Planned". Licence is Apache-2.0 for the repo, but upstream SAM licenses still apply — [HF card](https://huggingface.co/Simon7108528/EfficientSAM3)
- SAM3-LiteText (arXiv 2602.12173) replaces the SAM3 text encoder with distilled MobileCLIP (S0/S1/L, about 42.5M, 63.5M and 123.8M params). SA-Co/Gold cgF1 is 53.61, 53.80 and 53.95, against SAM3's 54.1 — [arXiv](https://arxiv.org/html/2602.12173); [HF card](https://huggingface.co/Simon7108528/EfficientSAM3). This only shrinks the text tower; the roughly 460M vision encoder remains.
- A 2026 livestock paper distils SAM 3 and DINOv3 for edge deployment and names EfficientSAM3 as the other SAM-3-era distillation — [arXiv 2604.27128](https://arxiv.org/pdf/2604.27128)

### Inferences
- For a robot, SAM 3's best property is the presence head and its low false-positive rate on absent concepts (high cgF1), more than raw LVIS AP. Grounding-DINO-style detectors return boxes for almost any prompt.
- SAM 3 is not real-time on edge compute: about 0.5 s/frame even INT8 on AGX Orin. It fits keyframe or on-demand querying, or an offboard workstation GPU, not per-frame mapping on an embedded board.
- The project memory says this robot uses an AMD GPU. The official SAM 3 install is CUDA-only, and I found no first-party ROCm instructions. Running on AMD would rely on PyTorch-ROCm compatibility, which is unverified. The transformers implementation (pure PyTorch, SDPA) is the most likely path.

### Gaps
- No official parameter count reconciling 848M against about 474M.
- No measured SAM 3 latency on consumer GPUs (RTX 30/40-series) or on AMD ROCm in the sources found. The Ultralytics 2921 ms figure is unexplained.
- No speed numbers for end-to-end text-prompt EfficientSAM3, since the Stage 3 weights are unreleased.

## Q2. Other notable open-vocabulary detectors/segmenters released after mid-2025

### Takeaway
No single consensus leader exists. For accuracy, SAM 3 and SAM-3-based hybrids such as VL-SAM-V3 (60.3 LVIS minival AP) lead. For real-time use, WeDetect (CVPR 2026) and Ultralytics YOLOE-26 are the practical options. All LVIS numbers are self-reported, and backbones and protocols differ.

### Cited Findings
- **VL-SAM-V3** (arXiv 2605.03456, May 2026) adds memory-guided visual priors on top of LLMDet and SAM3. It reports 60.3 AP and 64.2 APr on LVIS minival (zero-shot) — [arXiv](https://arxiv.org/pdf/2605.03456). The paper's table notes that some rows use different backbones.
- **WeDetect** (Tencent WeChat Vision; arXiv 2512.12309, Dec 2025; CVPR 2026) — [arXiv](https://arxiv.org/html/2512.12309v1); [GitHub](https://github.com/wechatcv/WeDetect); [CVPR poster](https://cvpr.thecvf.com/virtual/2026/poster/38372):
  - Design: a dual-tower, non-fusion detector that treats detection as region-text retrieval, fine-tuned from CLIP.
  - WeDetect-Tiny: 37.4 AP on LVIS minival, 31.4 AP on LVIS val, at 62.5 FPS, against 54.6 FPS for YOLO-World-L.
  - WeDetect-Large: 49.4 LVIS AP.
  - Family also includes WeDetect-Uni (proposals and retrieval) and WeDetect-Ref (LMM-based referring expressions).
  - Inference code was released 2025-12-16. The CVPR page says all models "will" be open-sourced, so checkpoint availability is not confirmed.
- **YOLOE-26** (Ultralytics, built on YOLO26) uses LVIS zero-shot, 640 px, Non-E2E protocol — [Ultralytics YOLOE docs](https://docs.ultralytics.com/models/yoloe/):
  - Text-prompt AP / APr: n 24.7 / 20.5, s 30.8 / 23.9, m 35.4 / 31.1, l 37.8 / 35.1, x 40.6 / 37.4.
  - YOLOE-11l: 35.2 AP. YOLOE-v8l: 35.9 AP. YOLO-Worldv2-L: 35.5 AP.
  - Prompt-free variants use a built-in vocabulary of 4,585 names and score 17.7-31.1 AP.
  - Requires ultralytics ≥8.4.0.
  - The original YOLOE paper claims YOLOE-v8s beats YOLO-Worldv2-S by 3.5 AP at 1.4x the speed [older, 2025].
- Ultralytics positions YOLOE as the choice for "real-time open-vocabulary detection and segmentation", and SAM 3 as the high-accuracy option — [Ultralytics SAM 3 docs](https://docs.ultralytics.com/models/sam-3/)
- **SRA-Det** (CVPR 2026): Swin-T backbone, 40.4 AP on LVIS, "omni-grained" detection beyond category names — [CVF](https://openaccess.thecvf.com/content/CVPR2026/papers/Yang_SRA-Det_Learning_Omni-Grained_Open-Vocabulary_Detection_Beyond_Category_Names_CVPR_2026_paper.pdf)
- **ExpAlign** (arXiv 2601.22666, Jan 2026): 37.1 AP on LVIS minival (fixed AP), with strong rare-class results that it attributes to referring-expression data — [arXiv](https://arxiv.org/pdf/2601.22666)
- Earlier reference points from the SAM 3 paper, cited from their original papers [older, 2024-2025]:
  - APE-D: 59.6 LVIS box AP.
  - DINO-X: 52.4 box AP.
  - LLMDet-L: 42.0 box AP.
  - OWLv2*: 45.5 box AP.
  - Source: [SAM 3 paper](https://arxiv.org/html/2511.16719v2)

### Inferences
- A realistic split for a small robot:
  - A fast closed-loop detector (YOLOE-26 s/m/l, or WeDetect-Tiny if weights are available) for per-frame proposals at tens of FPS on a desktop GPU.
  - SAM 3 run sparsely, as a high-precision verifier or segmenter on keyframes or crops.

### Gaps
- I could not open the WeDetect CVPR PDF (HTTP 403), so the GPU used for its 62.5 FPS figure is not confirmed here.
- YOLOE-26 FPS and hardware are not given on the docs page.
- I found no independent leaderboard that ranks these models under one protocol.

## Q3. What recent open-vocabulary robot mapping/navigation systems use, and lessons learned

### Takeaway
Almost every system pairs a class-agnostic segmenter (SAM, MobileSAM, FastSAM) or a tagger plus grounding detector (RAM + Grounding DINO) with CLIP features, then fuses detections across views in 3D. Runtimes on robot-class hardware are slow:
- ConceptGraphs: about 0.16 FPS
- HOV-SG: about 0.03 FPS
- Clio: about 3 FPS on an RTX 3090

Recurring lessons are false positives and duplicates, fragile similarity thresholds, and the value of task-relevance filtering, category filtering and verification. One notable result: GOAT found a closed-set Mask R-CNN more reliable than open-vocabulary models on a real robot.

### Cited Findings
**ConceptGraphs** (2023) [older] — [arXiv](https://arxiv.org/html/2309.16650):
- Pipeline: SAM provides class-agnostic masks, CLIP image features describe them, LLaVA-7B captions each object, and GPT-4 (gpt-4-0613) summarises captions and labels relations.
- The "ConceptGraphs-Detector" variant uses RAM (image tagging) and Grounding DINO (boxes).
- Multi-view merge: association threshold δsim = 1.1, voxel size and δnn = 2.5 cm. Detections are assigned greedily, features are running-averaged, and point clouds are merged.
- Limitations: node-label precision about 70% on Replica, 0-5 duplicate objects per scene, and missed small or thin objects. LLaVA-7B mislabels small objects as "toothbrushes or scissors".
- Robots: Jackal with RealSense D435i, and Spot.
- Per "Bare Necessities", ConceptGraphs uses MobileSAM — [arXiv 2412.01539](https://arxiv.org/html/2412.01539)

**HOV-SG** — [Bare Necessities, arXiv 2412.01539](https://arxiv.org/html/2412.01539):
- Uses the original SAM and CLIP ViT-H-14, with DBSCAN majority-vote fusion.
- Replica: mIoU 0.08, about 0.03 FPS, 24 GB max VRAM, on "a larger desktop".
- ConceptGraphs under the same evaluation: mIoU 0.06, 0.16 FPS, 8 GB VRAM.

**"The Bare Necessities"** (arXiv 2412.01539, Dec 2024) evaluates open-vocabulary scene-graph design choices — [arXiv](https://arxiv.org/html/2412.01539):
- Masking with SAM barely helps. A 1.5x crop gives 11.3% at about 78 ms; crop plus black-background SAM mask gives 14.6% at about 314 ms.
- Averaging CLIP features across views is far below the upper bound (13.0 vs 31.2 on ScanNet++). Selecting the single lowest-entropy view is recommended instead.
- Prompt-list choice changes accuracy by up to 5%. Feature extraction takes about 85% of runtime.
- Their own system: 0.51 FPS and 5 GB VRAM. It conflicts with itself, giving 0.27 FPS in another table.

**Clio** (MIT SPARK, 2024) [older] — [arXiv 2404.13696](https://arxiv.org/html/2404.13696):
- Uses FastSAM + CLIP ViT-L/14, with OpenCLIP ViT-H-14 in an appendix.
- About 0.30 s per frame online, "around 6 times faster than ConceptGraphs", on an RTX 3090 + i9-12900K. Spot trials used an RTX 4090 laptop, mostly off-board over WiFi.
- Task-driven filtering assigns primitives below cosine similarity α = 0.23 to a null task. On Cubicle, strict precision rises from 0.18 to 0.65, and Information Bottleneck clustering cuts 1883 primitives to 49 objects.
- Limitation: it can over-cluster similar objects, such as a fork and a knife.

**GOAT** (Go to Any Thing, 2023) [older] — [arXiv 2311.06430](https://arxiv.org/html/2311.06430):
- Uses Mask R-CNN (ResNet-50, COCO) for detection and instance segmentation, CLIP for language-to-image matching, and SuperGLUE for image-to-image matching.
- It chose a closed-set detector because open-set models were "less reliable for common categories". Open-vocabulary VLMs performed "significantly worse than a 2017 Mask R-CNN" in its real-world tests, which the authors attribute to web-scale training data that underrepresents embodied robot settings.
- Lessons:
  - Fixed thresholds during exploration are fragile; choosing the best instance after exploration gives about +6% success.
  - Filtering by goal category gives about +23% matching accuracy.
  - SuperGLUE beats CLIP by about 23%.
  - Whole-frame CLIP matching (the CLIP-on-Wheels baseline) produced both false positives and false negatives.
  - Slightly enlarged boxes match better than tight crops.
  - Thresholds are reported inconsistently in the paper (0.28/6.0 vs 0.75/3.0).

**OpenFusion** [older, 2023]:
- Uses SEEM as its vision-language model for region features, with a TSDF map.
- Needs 10 GB+ VRAM (about 5 GB for SEEM and 2.5 GB for TSDF). It claims "real-time" but gives no FPS figure on the README.
- Source: [GitHub](https://github.com/UARK-AICV/OpenFusion); [arXiv](https://arxiv.org/abs/2310.03923)

**Newer (2025-2026) mapping works:**
- FindAnything (arXiv 2504.08603) builds open-vocabulary, object-centric maps for exploration on top of an efficient SAM variant — [arXiv](https://arxiv.org/abs/2504.08603v2)
- Several 2026 mapping papers cite SAM 3, but these search snippets did not confirm that it is their segmentation front-end:
  - AOV-GS: [arXiv 2610.29374](https://arxiv.org/abs/2610.29374)
  - FUS3DMaps: [arXiv 2605.03669](https://arxiv.org/pdf/2605.03669)
  - DISC: [arXiv 2603.03935](https://arxiv.org/pdf/2603.03935)
  - Point-Level Refinable Semantic Mapping: [arXiv 2610.31476](https://arxiv.org/pdf/2610.31476)
  - Intralogistics VLM mapping: [arXiv 2606.24814](https://arxiv.org/pdf/2606.24814)

### Inferences
- Why the field has used SAM/FastSAM plus CLIP rather than one open-vocabulary detector: it keeps the map query-agnostic, since any text can be matched later. The costs are heavy compute and many spurious or duplicate segments, which need 3D fusion, task filtering (Clio) or LLM/VLM cleanup (ConceptGraphs).
- SAM 3 changes that trade-off when the query set is known in advance, such as a goal-object list. Its presence head directly reduces false positives (much higher SA-Co cgF1 than Grounding DINO or LLMDet). This is an inference; no robotics paper I found quantifies it yet.
- Practical recipe distilled from the sources:
  - Use a fast detector for candidates.
  - Fuse across multiple views (or select the best view) before committing an object to the map.
  - Use category filtering and best-match-after-exploration instead of hard thresholds (GOAT).
  - Verify with a stronger model (SAM 3, or a VLM) before acting on a detection.

### Gaps
- VLMaps (LSeg pixel features) and OVSG were not fetched in this session, so their detectors are not cited here.
- HOV-SG's own paper was not fetched; its details come from the Bare Necessities comparison.
- I found no 2026 robotics paper that reports SAM 3 FPS on robot compute. The only edge figure is the Embedl AGX Orin result (about 0.46 s/frame).
