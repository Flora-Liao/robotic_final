# Transformer / VLM open-vocabulary detectors (Grounding DINO family, OWL, Florence-2, 2025-26 newcomers) — state as of Dec 2026

Scope: Grounding DINO (orig), Grounding DINO 1.5/1.6 Pro & Edge, MM-Grounding-DINO, LLMDet, DINO-X, T-Rex2, OWL-ViT/OWLv2, Florence-2, Rex-Omni, WeDetect (CVPR 2026) and other 2026 claims. Target use: indoor ground robot, text prompts (chair, sofa, bed, bench, water dispenser, kettle, bottle, cup), masks preferred, >=5 fps on consumer AMD iGPU/CPU.

Note on metrics: LVIS "minival" (5k imgs) numbers are always higher than LVIS "val 1.0". LLMDet/MM-GDINO LVIS numbers use "fixed AP". Many headline numbers are from 2023-2025 papers (marked with year); I found no evidence they have been superseded for these specific models.

## Q1. Zero-shot accuracy (LVIS minival/val AP & APr, COCO, ODinW)

### Takeaway
The best open-weight model in this family is LLMDet (Swin-T 44.7 / Swin-L 51.1 LVIS-minival AP; Apache-2.0, in HF transformers). Next come MM-Grounding-DINO-T (up to 41.4 minival) and OWLv2 L/14 (about 44-49 LVIS AP). The original Grounding DINO-T is clearly weaker on LVIS (27.4 minival AP, APr 18.1) even though it scores 48.4 on COCO. The top numbers (DINO-X Pro 59.8 / APr 63.3, GDINO 1.6 Pro 57.7) come from API-only models.

### Cited Findings
**Grounding DINO (original, 2023)**
- GroundingDINO-T (Swin-T, O365+GoldG+Cap4M): COCO zero-shot box AP 48.4, fine-tuned 57.2. GroundingDINO-B: COCO 56.7, but that model was trained with COCO, so it is not zero-shot. The README highlights also claim "COCO zero-shot 52.5 AP", which is inconsistent with its own checkpoint table — [IDEA-Research/GroundingDINO](https://github.com/IDEA-Research/GroundingDINO)
- GDINO-T zero-shot LVIS: minival 27.4 AP / APr 18.1 (800×1333) — [Grounding DINO 1.5 paper, Table 5](https://arxiv.org/html/2405.10300). MMDet's re-evaluation gives minival 28.8 / APr 18.8 and val1.0 20.1 / APr 10.1 — [mmdetection MM-GDINO README](https://github.com/open-mmlab/mmdetection/tree/main/configs/mm_grounding_dino)
- GDINO-T ODinW13 avg 51.4, ODinW35 avg 22.7 (MMDet eval) — [mmdetection MM-GDINO](https://github.com/open-mmlab/mmdetection/tree/main/configs/mm_grounding_dino)

**MM-Grounding-DINO (OpenMMLab, 2024)**
- COCO zero-shot: T (O365,GoldG) 50.4; T (+V3Det) 50.6; B (O365,GoldG,V3Det) 52.5; L (O365V2,OIv6,GoldG) 53.0. The "_all" checkpoints (B 59.5, L 60.3) trained on COCO, so they are NOT zero-shot — [HF transformers MM-GDINO docs](https://huggingface.co/docs/transformers/model_doc/mm-grounding-dino)
- LVIS zero-shot, tiny variants (minival AP / APr; val1.0 AP / APr): O365,GoldG 35.7/28.1, 27.0/17.1; +GRIT 36.5/26.6, 27.1/17.3; +V3Det 40.5/33.0, 30.6/21.5; +GRIT+V3Det 41.4/34.2, 31.9/23.6 — [HF transformers MM-GDINO docs](https://huggingface.co/docs/transformers/model_doc/mm-grounding-dino)
- ODinW13/35: MM-GDINO-T (O365,GoldG) 45.3/20.2; MM-GDINO-T (O365,GoldG,GRIT,V3Det) 53.3/28.4 — [mmdetection MM-GDINO](https://github.com/open-mmlab/mmdetection/tree/main/configs/mm_grounding_dino)
- Zero-shot LVIS for MM-GDINO-B/L is not reported on that page.

**LLMDet (iSEE-Lab, CVPR 2025; fine-tuned from MM-GDINO using GroundingCap-1M and LLM co-training)**
- LVIS minival AP (APr/APc/APf); val1.0 AP (APr/APc/APf):
  - Swin-T: 44.7 (37.3/39.5/50.7); 34.9 (26.0/30.1/44.3)
  - Swin-B: 48.3 (40.8/43.1/54.3); 38.5 (28.2/34.3/47.8)
  - Swin-L: 51.1 (45.1/46.1/56.6); 42.0 (31.6/38.8/50.2)
  - Swin-L with chunk size 80: 52.4 minival; 43.2 val
  — [iSEE-Laboratory/LLMDet](https://github.com/iSEE-Laboratory/LLMDet). (The HF docs table shifts these columns: it lists "44.7" under APr. Use the GitHub column order.)
- COCO zero-shot for LLMDet is not on the repo page.

**Grounding DINO 1.5 / 1.6 (IDEA, 2024; API-only)**
- 1.5 Pro: COCO 54.3; LVIS-minival 55.7 / APr 56.1; LVIS-val 47.6 / APr 44.6; ODinW35 30.2; ODinW13 58.7 — [Grounding-DINO-1.5-API repo](https://github.com/IDEA-Research/Grounding-DINO-1.5-API)
- 1.6 Pro: COCO 55.4; LVIS-minival 57.7 / APr 57.5; LVIS-val 51.1 / APr 51.5 — [same](https://github.com/IDEA-Research/Grounding-DINO-1.5-API)
- 1.5 Edge (EfficientViT-L1): 640×640 COCO 42.9, LVIS-minival 33.5/APr 28.0, LVIS-val 27.3/26.3; 800×1333 COCO 45.0, minival 36.2/33.2, val 29.3/28.1 — [GDINO 1.5 paper Table 5](https://arxiv.org/html/2405.10300)
- 1.6 Edge: 800×800 COCO 44.8, minival 36.9/34.6, val 31.0/31.6; 1024×1024 COCO 46.5, minival 40.1/36.8, val 33.3/32.6 — [DINO-X paper](https://arxiv.org/html/2411.14347)

**DINO-X (IDEA, Nov 2024; API)**
- Pro (ViT-L, CLIP text encoder): COCO 56.0; LVIS-minival 59.8 / APr 63.3; LVIS-val 52.4 / APr 56.5. Mask AP is 37.9 COCO, 43.8 LVIS-minival, 38.5 LVIS-val — [DINO-X paper](https://arxiv.org/html/2411.14347)
- Edge (EfficientViT-L2): 640×640 COCO 48.7, minival 44.5/APr 41.4, val 38.4/38.9; 800×1333 COCO 50.9, minival 48.3/47.6, val 42.0/43.1 — [DINO-X paper](https://arxiv.org/html/2411.14347)

**T-Rex2 (IDEA, 2024; API)**
- Text-prompt Swin-L: COCO 52.2; LVIS-minival 54.9 / APr 49.2; LVIS-val 45.8 / APr 42.7 (as cited in DINO-X Table 1) — [DINO-X paper](https://arxiv.org/html/2411.14347)

**OWL-ViT / OWLv2 (Google, 2022/2023)**
- LVIS AP / APr (Scenic evaluator; the repo says these may differ slightly from the paper): OWLv1 B/32 19.3/16.9; B/16 20.8/17.1; L/14 34.6/31.2. OWLv2 B/16 ST 26.5/29.5; B/16 ST+FT 41.4/36.2; B/16 ST/FT ensemble 43.9/40.5; L/14 ST 32.8/34.6; L/14 ST+FT 48.8/44.0; L/14 ST/FT ensemble 44.6/42.6 — [scenic owl_vit README](https://github.com/google-research/scenic/tree/main/scenic/projects/owl_vit)
- Caveat: the "ST+FT" variants were fine-tuned on LVIS base classes, so only APr is truly zero-shot for those. Paper abstract: OWL-ST improves L/14 LVIS-rare AP from 31.2% to 44.6% — [OWLv2 HF docs / arXiv 2306.09683](https://huggingface.co/docs/transformers/model_doc/owlv2)
- No COCO or ODinW numbers appear in the Scenic table.

**Florence-2 (Microsoft, 2024)**
- Florence-2-large zero-shot COCO det val2017 mAP 37.5. The summary on the same card says 39.8, which is inconsistent. Fine-tuned (large-ft) reaches 43.4. RefCOCO RES val mIoU is 35.8 zero-shot and 80.5 fine-tuned — [HF microsoft/Florence-2-large](https://huggingface.co/microsoft/Florence-2-large)
- No official LVIS zero-shot number. A secondary 2026 guide says detection "is not Florence-2's strong point" — [Forasoft 2026 guide](https://www.forasoft.com/learn/ai-for-video-engineering/articles-ai/open-vocabulary-detection-grounding-dino-florence-2-rtdetr-rfdetr) (secondary)
- I found no official "Florence-3" or other Microsoft successor detector.

**Newer 2025-2026 models**
- Rex-Omni (IDEA, Oct 2025; CVPR 2026 per the secondary guide): a 3B MLLM (Qwen2.5-VL-3B base) that does detection by next-token prediction. The abstract claims performance "comparable to or exceeding" Grounding DINO zero-shot on COCO/LVIS, but I did not retrieve exact numbers — [arXiv 2510.12798](https://arxiv.org/abs/2510.12798), [Rex-Omni GitHub](https://github.com/IDEA-Research/Rex-Omni)
- WeDetect (Tencent WeChat, arXiv Dec 2025, CVPR 2026): a dual-tower, non-fusion "detection as retrieval" design. WeDetect-Tiny gets 37.4 LVIS-minival AP and 31.4 LVIS(val) AP at 62.5 fps, vs YOLO-World-L at 54.6 fps. WeDetect-Large gets 49.4 LVIS AP ("+7.4 over LLMDet") — [WeDetect arXiv 2512.12309](https://arxiv.org/html/2512.12309v1), [GitHub WeChatCV/WeDetect](https://github.com/wechatcv/WeDetect). The secondary guide cites WeDetect-Large at 55.0 minival — [Forasoft](https://www.forasoft.com/learn/ai-for-video-engineering/articles-ai/open-vocabulary-detection-grounding-dino-florence-2-rtdetr-rfdetr)
- VL-DINO (arXiv 2606.11546, Jun 2026): VL-DINO-T 36.3 and VL-DINO-L 38.1 zero-shot LVIS AP (split not verified) — [arXiv](https://arxiv.org/abs/2606.11546)
- SRA-Det (CVPR 2026): 40.4 AP on LVIS (search snippet only) — [CVF](https://openaccess.thecvf.com/content/CVPR2026/papers/Yang_SRA-Det_Learning_Omni-Grained_Open-Vocabulary_Detection_Beyond_Category_Names_CVPR_2026_paper.pdf)
- OV-DEIM (arXiv 2603.07022): a real-time DETR-style OVD that claims to beat prior SOTA on LVIS zero-shot AP and speed; numbers not retrieved — [arXiv](https://arxiv.org/pdf/2603.07022)

### Inferences
- For household categories (chair, sofa, bed, bench, bottle, cup) that are all COCO/LVIS "frequent" classes, APf matters more than APr. LLMDet-T has APf 50.7 minival, against about 42-46 for MM-GDINO-T. "Water dispenser / water cooler" and "kettle" are rarer (LVIS has "kettle" and "water_cooler" categories, from general knowledge, not verified here), so APr/APc are the relevant columns for those.
- Ranking among open weights by LVIS-minival AP: LLMDet-L 51.1 > OWLv2-L/14 ST+FT ~48.8 (different protocol) > LLMDet-B 48.3 > LLMDet-T 44.7 > MM-GDINO-T(GRIT,V3Det) 41.4 > GDINO-T 27.4. WeDetect-Large (49.4 LVIS) may top LLMDet, depending on the split.

### Gaps
- No verified exact LVIS split/APr for WeDetect, Rex-Omni, VL-DINO or OV-DEIM (the CVF PDF returned 403).
- No official COCO zero-shot number for LLMDet. No zero-shot LVIS number for MM-GDINO-B/L. No ODinW for LLMDet/OWLv2/DINO-X in the sources fetched.
- No official LVIS zero-shot for Florence-2.

## Q2. Speed, params, memory; open weights vs API-only (offline usability)

### Takeaway
Every IDEA "Pro/Edge" model (GDINO 1.5/1.6 Pro & Edge, DINO-X Pro/Edge, T-Rex2) is API-only via DeepDataSpace. They cannot run offline on a robot. Usable offline models: GDINO-T/B, MM-GDINO, LLMDet, OWL-ViT/OWLv2, Florence-2, Rex-Omni, WeDetect. Swin-T fusion detectors get about 1 fps on a Jetson Orin NX (FP32) and about 9 fps on an A100 with PyTorch, so none of the open DINO-family models is likely to reach 5 fps on an AMD iGPU or CPU at full resolution without heavy reduction.

### Cited Findings
- GDINO-T (800×1333): A100 9.4 FPS PyTorch / 42.6 FPS TensorRT; Jetson Orin NX 1.1 FPS — [GDINO 1.5 paper Table 5](https://arxiv.org/html/2405.10300)
- GDINO 1.5 Edge: 640×640 A100 21.7 (PyTorch) / 111.6 (TRT) FPS, Orin NX 10.7 FPS; 800×1333 A100 18.5 / 75.2 FPS, Orin NX 5.5 FPS — [same](https://arxiv.org/html/2405.10300). For comparison, OmDet-Turbo-T 640: 21.5 / 140 FPS on A100 (language cache); YOLO-Worldv2-L 37.4 FPS on A100 PyTorch — same table.
- GDINO 1.6 Edge on Orin NX FP16: 15.1 FPS at 800×800, 10.5 FPS at 1024×1024 — [DINO-X paper](https://arxiv.org/html/2411.14347)
- DINO-X Edge on Orin NX: 640×640 10.0 FPS FP32 / 20.1 FPS FP16; 800×1333 4.5 / 9.1 FPS — [DINO-X paper](https://arxiv.org/html/2411.14347)
- GDINO 1.5/1.6 are accessed through a DeepDataSpace-hosted API that needs a token. The repo has no open-weight release — [Grounding-DINO-1.5-API](https://github.com/IDEA-Research/Grounding-DINO-1.5-API). The DINO-X demo and API are at IDEA-Research/DINO-X-API, and the paper does not state open weights — [DINO-X paper](https://arxiv.org/html/2411.14347). T-Rex2 is accessed via a DDS API key and `dds-cloudapi-sdk` — [IDEA-Research/T-Rex](https://github.com/IDEA-Research/T-Rex)
- The DINO-X Pro backbone is ViT-L with a CLIP text encoder and OPT-125M language head. Edge uses EfficientViT-L2 and FP16. The paper gives no parameter counts — [DINO-X paper](https://arxiv.org/html/2411.14347)
- Florence-2: base 0.23B and large 0.77B params — [HF Florence-2-large](https://huggingface.co/microsoft/Florence-2-large). About 30-60 ms on an RTX A5000 with about 862 MB VRAM (secondary) — [Forasoft](https://www.forasoft.com/learn/ai-for-video-engineering/articles-ai/open-vocabulary-detection-grounding-dino-florence-2-rtdetr-rfdetr)
- OWLv2: about 50-80 ms on a T4 (secondary). NanoOWL (OWL-ViT, not v2) runs ViT-B/32 at about 95 FPS on Jetson AGX Orin (TensorRT) and ViT-B/16 at about 25 FPS — [Forasoft](https://www.forasoft.com/learn/ai-for-video-engineering/articles-ai/open-vocabulary-detection-grounding-dino-florence-2-rtdetr-rfdetr) (secondary). The HF OWLv2 processor resizes inputs to 960×960 by default — [HF OWLv2 docs](https://huggingface.co/docs/transformers/model_doc/owlv2)
- The secondary guide lists Grounding DINO Swin-T at 6.0 FPS (as cited in the WeDetect paper) and the original GDINO at about 100-200 ms per image on an A100 — [Forasoft](https://www.forasoft.com/learn/ai-for-video-engineering/articles-ai/open-vocabulary-detection-grounding-dino-florence-2-rtdetr-rfdetr)
- WeDetect-Tiny runs at 62.5 fps (hardware not identified in the sources I saw) — [WeDetect arXiv](https://arxiv.org/html/2512.12309v1)
- Rex-Omni is 3B params with an AWQ quantized release ("saves 50% storage"). Its examples assume an NVIDIA CUDA GPU (CUDA 12.8 wheels, vLLM). No latency figures given — [Rex-Omni GitHub](https://github.com/IDEA-Research/Rex-Omni)
- CPU: a 2026 edge-inference benchmark reports Grounding DINO on a Jetson CPU taking 13,580 ms with ONNX Runtime vs 102,720 ms with OpenVINO. On Intel desktop CPUs, OpenVINO was fastest — [arXiv 2607.11356](https://arxiv.org/pdf/2607.11356). The units and setup were not verified.

### Inferences
- On a consumer AMD iGPU (ROCm support for iGPUs is limited; often it is CPU, or ONNX Runtime with DirectML/MIGraphX), Swin-T GDINO/MM-GDINO/LLMDet-T will probably run at well under 5 fps at 800×1333. Orin NX at 1.1 fps is a rough proxy. Lowering the resolution to about 640 and caching text embeddings (prompts are fixed) helps, but this is unbenchmarked.
- Practical >=5 fps options in this family are weak: OWL-ViT B/32 (NanoOWL-style) or WeDetect-Tiny (dual-tower, so text embeddings can be cached). A common pattern is to run the heavy DINO-family model asynchronously at 1-2 Hz for verification, alongside a fast detector (YOLO-World/YOLOE — another researcher's scope).
- Rex-Omni (3B MLLM) is not realistic at >=5 fps on an iGPU or CPU.

### Gaps
- No first-party benchmarks for any of these models on AMD iGPUs (ROCm/MIGraphX) or on desktop CPU fps. No peak memory numbers for GDINO/LLMDet.
- Parameter counts for GDINO-T/B, MM-GDINO and LLMDet were not stated in the sources fetched. Commonly cited figures (GDINO-T about 172M, GDINO-B about 233M) are unverified here.

## Q3. Licenses, HF transformers availability, ONNX export

### Takeaway
GDINO, MM-GDINO/LLMDet (Apache-2.0), OWL-ViT/OWLv2 (Apache-2.0) and Florence-2 (MIT) are permissive and in HF transformers. GDINO, MM-GDINO and LLMDet load through `AutoModelForZeroShotObjectDetection`. T-Rex2 and Rex-Omni use the custom "IDEA License 1.0", and Rex-Omni also falls under the Qwen license.

### Cited Findings
- GroundingDINO: Apache-2.0, supported in HF transformers (`IDEA-Research/grounding-dino-tiny`, `-base`) — [GroundingDINO repo](https://github.com/IDEA-Research/GroundingDINO); `AutoModelForZeroShotObjectDetection` example — [HF MM-GDINO docs](https://huggingface.co/docs/transformers/model_doc/mm-grounding-dino)
- MM-GDINO is in HF transformers under `openmmlab-community/mm_grounding_dino_*` checkpoints, loaded with `AutoModelForZeroShotObjectDetection`. The same class runs LLMDet checkpoints (`iSEE-Laboratory/llmdet_tiny|base|large`) — [HF MM-GDINO docs](https://huggingface.co/docs/transformers/model_doc/mm-grounding-dino). LLMDet was merged into transformers 4.55.0 (Aug 2025) and is Apache-2.0 — [LLMDet GitHub](https://github.com/iSEE-Laboratory/LLMDet)
- ONNX: the MMGroundingDinoConfig `disable_custom_kernels` option is "necessary for the ONNX export, as custom kernels are not supported by PyTorch ONNX export" (this refers to the multi-scale deformable attention kernel) — [HF MM-GDINO docs](https://huggingface.co/docs/transformers/model_doc/mm-grounding-dino)
- Original GroundingDINO repo install pitfalls: `NameError: name '_C' is not defined` (custom op not compiled), and a CPU-only build if CUDA_HOME is unset — [GroundingDINO repo](https://github.com/IDEA-Research/GroundingDINO). The custom op is CUDA-specific, so on AMD the HF transformers path (pure PyTorch fallback) is easier.
- MM-GDINO license: not stated on the config README page. mmdetection as a whole is Apache-2.0 (general knowledge, not verified on that page).
- OWL-ViT/OWLv2: code and checkpoints are Apache-2.0 — [scenic owl_vit](https://github.com/google-research/scenic/tree/main/scenic/projects/owl_vit). HF checkpoints include `google/owlv2-base-patch16`, `google/owlv2-base-patch16-ensemble` (and large-patch14 variants). Also supports image-guided (one-shot, query-image) detection — [HF OWLv2 docs](https://huggingface.co/docs/transformers/model_doc/owlv2)
- Florence-2: MIT. The model card loads it with `AutoModelForCausalLM` plus `trust_remote_code=True` (custom code) — [HF Florence-2-large](https://huggingface.co/microsoft/Florence-2-large)
- Grounding DINO 1.5 API repo: the code is Apache-2.0, but the models are reached only through the API — [Grounding-DINO-1.5-API](https://github.com/IDEA-Research/Grounding-DINO-1.5-API)
- T-Rex: IDEA License 1.0 — [T-Rex repo](https://github.com/IDEA-Research/T-Rex). Rex-Omni: IDEA License 1.0 plus the Qwen license for the base model; weights are at `IDEA-Research/Rex-Omni` and `-AWQ` — [Rex-Omni repo](https://github.com/IDEA-Research/Rex-Omni)
- NVIDIA TAO toolkit ships a Grounding DINO fine-tuning and export pipeline (TensorRT) — [NVIDIA TAO docs](https://docs.nvidia.com/tao/tao-toolkit/7.0.1/text/cv_finetuning/pytorch/object_detection/grounding_dino.html)

### Inferences
- The lowest-friction path to AMD/CPU is LLMDet-T or MM-GDINO-T via transformers: export to ONNX with `disable_custom_kernels=True`, then run with ONNX Runtime (CPU/MIGraphX) or OpenVINO. Expect the text branch (BERT) and the deformable attention to dominate cost. OWLv2 is a plain ViT plus CLIP text tower, so it is simpler to export.
- Check WeDetect's license before adopting it. The sources I saw did not state it.

### Gaps
- No verified working ONNX export plus fps report for LLMDet specifically. WeDetect's license was not found.

## Q4. Mask support

### Takeaway
Of the models covered here, only DINO-X Pro (API) has a native mask head. All open-weight options (GDINO, MM-GDINO, LLMDet, OWLv2, Rex-Omni) produce boxes, and masks come from pairing them with SAM/SAM2 (Grounded-SAM / Grounded-SAM-2). Florence-2 can output referring-expression segmentation polygons, but its zero-shot quality is weak.

### Cited Findings
- DINO-X Pro has a mask head: mask AP 37.9 COCO / 43.8 LVIS-minival / 38.5 LVIS-val. No mask head is reported for Edge — [DINO-X paper](https://arxiv.org/html/2411.14347)
- Grounded-SAM ("Marrying Grounding DINO with Segment Anything") and Grounded-SAM-2 (Grounding DINO + SAM 2 for tracking) are official IDEA projects. Grounded SAM is supported in HF — [GroundingDINO repo](https://github.com/IDEA-Research/GroundingDINO)
- Rex-Omni outputs boxes, points, polygons and keypoints. Masks come from the "Rex-Omni + SAM" application — [Rex-Omni repo](https://github.com/IDEA-Research/Rex-Omni)
- Florence-2-large: RefCOCO RES val mIoU 35.8 zero-shot vs 80.5 fine-tuned — [HF Florence-2-large](https://huggingface.co/microsoft/Florence-2-large)
- OWL-ViT L/14 has a "+masks" checkpoint variant in Scenic (34.6 LVIS AP / 31.2 APr) — [scenic owl_vit](https://github.com/google-research/scenic/tree/main/scenic/projects/owl_vit)
- SAM 3 (Meta, Nov 2025) and SAM 3.1 (Mar 2026; claimed about 7× faster at 128 objects on an H100) are text-promptable segmenters mentioned as 2026-era alternatives — [Forasoft](https://www.forasoft.com/learn/ai-for-video-engineering/articles-ai/open-vocabulary-detection-grounding-dino-florence-2-rtdetr-rfdetr) (secondary; likely covered by another researcher)

### Inferences
- For a robot that already has depth, masks can come from running a light SAM variant (MobileSAM/EfficientSAM) only on box crops of targets that have been confirmed. That keeps mask cost off the per-frame path.

### Gaps
- No fps data was found for Grounded-SAM pipelines on CPU or iGPU.

## Q5. Known weaknesses and robotics uses

### Takeaway
Fusion detectors (GDINO family) are accurate but slow, sensitive to prompt wording, and limited to 256 text tokens. Their scores also depend on which other classes are in the prompt. OWL models take short class names and have a lower accuracy ceiling. Florence-2's `<OD>` gives no confidence scores. Even so, Grounding DINO + SAM is the de facto open-vocab front end in 3D scene-graph and mapping work such as ConceptGraphs.

### Cited Findings
- ConceptGraphs-Detect uses Grounding DINO (`groundingdino_swint_ogc.pth`) as the detector, with RAM (or Tag2Text) tags as the vocabulary and SAM ViT-H box-prompted masks. The base mode uses SAM "segment everything". MobileSAM, FastSAM and Light HQ-SAM are optional — [concept-graphs GitHub](https://github.com/concept-graphs/concept-graphs)
- Grounding DINO weaknesses (secondary): latency too high for a 30 fps pipeline, sensitive to prompt phrasing, and the 1.5/1.6 Pro and DINO-X models are API-only, so data leaves the device. OWLv2 has a lower accuracy ceiling and expects short class-name lists. Florence-2's `<OD>` returns no per-box confidence, so you cannot tune a threshold — [Forasoft 2026 guide](https://www.forasoft.com/learn/ai-for-video-engineering/articles-ai/open-vocabulary-detection-grounding-dino-florence-2-rtdetr-rfdetr)
- MM-GDINO config: `max_text_len` defaults to 256 tokens and `num_queries` to 900 — [HF MM-GDINO docs](https://huggingface.co/docs/transformers/model_doc/mm-grounding-dino)
- Florence-2 card caveat: this continued-pretrained version (4k context, about 0.1B samples) "might not be trained well" — [HF Florence-2-large](https://huggingface.co/microsoft/Florence-2-large)
- A survey notes that real-time open-vocabulary models still trail server-class models by about 20 AP on LVIS (search snippet) — [preprints.org survey 202611.2992](https://www.preprints.org/manuscript/202611.2992)
- LLMDet was fine-tuned from MM-GDINO checkpoints, so it shares the GDINO architecture and its speed — [LLMDet GitHub](https://github.com/iSEE-Laboratory/LLMDet)

### Inferences
- For this robot's 8 fixed prompts, a closed prompt list such as "chair . sofa . bed . bench . water dispenser . kettle . bottle . cup ." fits well within the 256-token limit. The text features can be precomputed once. Expect confusion between sofa/bench/chair and between kettle/bottle, so add per-class thresholds and temporal or multi-view voting in the map.
- Suggested open-weight ranking for this use case: (1) LLMDet-T via transformers, for accuracy at Swin-T cost but likely below 5 fps on an iGPU, so use it as a 1-2 Hz verifier. (2) OWLv2-B/16 or OWL-ViT-B/32, for simpler export. (3) WeDetect-Tiny, if its weights and license check out, as the only one here built for real-time. Pair any of them with SAM2/MobileSAM on demand for masks. DINO-X / GDINO 1.6 Pro are cloud-only and unsuitable offline.

### Gaps
- No published accuracy figures specifically for "water dispenser / water cooler" in any of these models.
- No head-to-head indoor-robot benchmark (e.g., HM3D/ScanNet object-goal) comparing LLMDet vs OWLv2 vs GDINO was found within this budget.
