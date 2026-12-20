# Running PyTorch / ONNX vision models (YOLO, Grounding DINO, OWLv2, SAM) on AMD Ryzen AI Max+ 395 "Strix Halo" / Radeon 8060S (gfx1151), Linux, as of Dec 2026

Research date: 2026-12-10. **Labels:** [OFFICIAL] means AMD, Ultralytics or ONNX Runtime docs. [COMMUNITY] means a user report, blog or GitHub issue. Dates are given where the source shows one.

**Local machine snapshot** (checked directly on this host, 2026-12-10; not from a web source):
- Kernel `6.14.0-1020-oem`.
- `/opt/rocm-7.2.0` is installed.
- KFD reports `gfx_target_version 110501`, which is gfx1151.
- `/sys/module/ttm/parameters/pages_limit` = 4078207 pages, about 15.6 GiB. This is the default of roughly 50% of RAM.
- `free` shows about 31 GiB total RAM visible to the OS.
- PyTorch is not installed in the system python3.

## 1. Official ROCm support status for gfx1151, PyTorch wheels, env vars, known bugs

### Takeaway
gfx1151 is officially supported on Linux.
- **When it started:** official support dates from the ROCm 7.x Radeon/Ryzen line (7.1 or 7.2.1 matrices).
- **Where it is now:** it is listed in the current ROCm Core SDK 10.2.0 (2026-11-18). The version line jumped from 7.14 to 10.x after the move to TheRock.
- **Which wheels:** use AMD-hosted arch-specific wheels such as `torch[device-gfx1151]` from `stable.repo.amd.com/rocm/whl-next/`, not upstream pytorch.org wheels.
- **No override needed:** `HSA_OVERRIDE_GFX_VERSION` is no longer needed with these native gfx1151 builds.
- **Kernel is the main gate:** you need a kernel with specific KFD fixes. Ubuntu 24.04 OEM must be ≥ 6.14.0-1018, and this host's 6.14.0-1020-oem qualifies.

### Cited Findings
**Official support status**
- [OFFICIAL] The ROCm Core SDK 10.2.0 release notes are dated 2026-11-18.
  - They list gfx1151 for Ryzen AI Max 300 Series (Strix Halo, Radeon 8060S/8050S) and Ryzen AI Max PRO 300/400 Series.
  - Ryzen components listed include MIOpen, hipBLAS, hipBLASLt and rocBLAS.
  - Supported Linux for Ryzen: Ubuntu 26.04.1 (inbox 7.0 kernel) and Ubuntu 24.04.5 (HWE 7.0, or 6.17 OEM kernel or later).
  - Frameworks listed: PyTorch 2.15.0, ONNX Runtime 1.29.0 (Python 3.12) and MIGraphX 2.19.0 are supported. PyTorch 2.13/2.14 on Linux are Instinct-only in that table.
  - "Since ROCm 7.14, ROCm uses TheRock as its build and release system."
  - hipBLASLt adds custom gfx1151 assembly kernels for bf16/fp16 w4a16 GEMM.
  - Source: [ROCm 10.2.0 release notes](https://rocm.docs.amd.com/en/latest/about/release-notes.html)
- [OFFICIAL] The 10.2.0 notes flag a known issue: AI workloads on gfx1151 and other Ryzen APUs **under WSL2** may fail with illegal-memory-access errors (PyTorch, llama.cpp). This is not a native-Linux issue. — [ROCm 10.2.0 release notes (search snippet)](https://rocm.docs.amd.com/en/latest/about/release-notes.html)
- [OFFICIAL] The ROCm 7.14.0 notes list newly added gfx1151 parts (Ryzen AI Max+ PRO 495 / PRO 490) with PyTorch 2.12.0. — [ROCm 7.14.0 release notes](https://rocm.docs.amd.com/en/docs-7.14.0/about/release-notes.html)
- [OFFICIAL] The Radeon/Ryzen Linux support matrix (ROCm 7.2.1 section) lists:
  - architectures gfx1150 and gfx1151, on Ubuntu 24.04.4;
  - Ryzen AI Max+ 395, Max 390 and Max 385 explicitly;
  - PyTorch 2.9.1 + ROCm 7.2.1 + Python 3.12 as production support;
  - the caveat: "Only FP16 has been officially validated, but other data types may work as well."
  - Source: [Radeon/Ryzen native Linux compatibility](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/compatibility/compatibilityryz/native_linux/native_linux_compatibility.html)
- [OFFICIAL] The ROCm 7.1 Radeon/Ryzen Linux matrix also lists gfx1151. — [ROCm 7.1 matrix](https://rocm.docs.amd.com/projects/radeon-ryzen/en/docs-7.1/docs/compatibility/compatibilityryz/native_linux/native_linux_compatibility.html)
- [COMMUNITY, Feb 18 2026] A blog states gfx1151 was "not listed on AMD's official ROCm support matrix" and calls ROCm "functional but experimental". This **conflicts** with the AMD Radeon/Ryzen matrix above. The author was likely looking at the Instinct-oriented main matrix. — [tinycomputers.io](https://tinycomputers.io/posts/upgrading-rocm-7.0-to-7.2-on-amd-strix-halo-gfx1151.html)
- [COMMUNITY] A ROCm docs GitHub issue on "confusing rocm support for gfx1151" quotes an AMD contributor: "ROCm 7.0.2 is out now with support for gfx1150 and gfx1151 on Linux". The same contributor says the 7.11 preview stream continues support. — [ROCm/legacy-rocm-build#5339](https://github.com/ROCm/legacy-rocm-build/issues/5339)

**Kernel and driver requirements**
- [OFFICIAL] The RDNA3.5 / Strix Halo system optimization page (ROCm 10.2.0 docs) requires KFD commits 7f26af7 and 7445db6. That means:
  - Ubuntu 24.04 HWE ≥ 6.17.0-19.19~24.04.2;
  - Ubuntu 24.04 **OEM ≥ 6.14.0-1018**;
  - other distributions ≥ 6.18.4;
  - Fedora 43, Ubuntu 26.04 and Arch 2026.02.01 include the fixes natively.
  - Source: [AMD RDNA3.5 system optimization](https://rocm.docs.amd.com/en/latest/reference/system-optimization/rdna3-5.html)
- [OFFICIAL] Same page, compatibility table:
  - Stable on supported kernels: ROCm 10.0/10.1, 7.14.x, and 7.2.1–7.2.4.
  - 7.2.0 is "unsupported on other distributions below 6.18.4".
  - 7.1.x and 6.4.x are unsupported on Ubuntu HWE/OEM and on other distributions at ≥ 6.18.4.
  - Source: [AMD RDNA3.5 system optimization](https://rocm.docs.amd.com/en/latest/reference/system-optimization/rdna3-5.html)

**PyTorch wheels**
- [OFFICIAL] The AMD PyTorch install page gives gfx1151 pip commands, for example:
  - ROCm 10.2.0: `pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ "torch[device-gfx1151]==2.15.0+rocm10.2.0" "torchvision[device-gfx1151]==0.29.2+rocm10.2.0"`
  - ROCm 7.14.x: `--index-url https://repo.amd.com/rocm/whl-multi-arch/ "torch[device-gfx1151]==2.12.0+rocm7.14.1" "torchvision[device-gfx1151]==0.27.0+rocm7.14.1"`
  - Python 3.11–3.14 are supported.
  - The Ryzen prerequisite is the inbox kernel driver on a supported Ubuntu.
  - Docker tags exist, such as `rocm/pytorch:rocm10.2.0_ubuntu24.04_py3.12_pytorch_release_2.15.0`.
  - Source: [Install PyTorch for ROCm](https://rocm.docs.amd.com/projects/ai-ecosystem/en/latest/frameworks/pytorch/install.html)
- [OFFICIAL, 2025] AMD introduced "wheel variant" support with PyTorch 2.9, which is the mechanism behind `torch[device-gfxXXXX]`. — [AMD technical article](https://www.amd.com/en/developer/resources/technical-articles/2025/pytorch-2-9-wheel-variant-support-expands-to-rocm.html)
- [OFFICIAL] The older path for ROCm 7.1/7.2 used `repo.radeon.com/rocm/manylinux/rocm-rel-7.x/`. A 7.1 wheel build script there lists gfx1150/gfx1151 among its target architectures. — [repo.radeon.com rel-7.1 build script](https://repo.radeon.com/rocm/manylinux/rocm-rel-7.1/torch-2.9.1%2Brocm7.1.0.lw.git351ff442-cp311-cp311-linux_x86_64.sh)
- [COMMUNITY, Mar 31 2026] On ROCm 7.2.0, upstream pytorch.org wheels segfaulted on gfx1151. AMD's `pip install torch --index-url https://repo.radeon.com/rocm/manylinux/rocm-rel-7.2/` worked. — [Kokoro-FastAPI#454](https://github.com/remsky/Kokoro-FastAPI/issues/454)
- [COMMUNITY, Feb 2026] One user installed torch 2.9.1+rocm7.2.0, torchvision 0.24.0+rocm7.2.0 and triton 3.5.1 from repo.radeon.com rel-7.2. Triton must be installed first.
  - The author claims these wheels "target gfx1100" and run on gfx1151 via ISA compatibility. This is **unverified** and contradicted by AMD's arch lists, which include gfx1151.
  - Source: [tinycomputers.io](https://tinycomputers.io/posts/upgrading-rocm-7.0-to-7.2-on-amd-strix-halo-gfx1151.html)
- [COMMUNITY] TheRock nightly and prerelease gfx1151 indexes exist: `https://rocm.nightlies.amd.com/v2/gfx1151/` and `https://rocm.prereleases.amd.com/whl/gfx1151/`. The 2026 builds there are torch 2.10 + rocm7.12. — [nightly index](https://rocm.nightlies.amd.com/v2/gfx1151/torch); [prerelease index](https://rocm.prereleases.amd.com/whl/gfx1151/torch)
- [COMMUNITY] Installs from these indexes break when a distro or system ROCm of another version is also present, because the libraries clash. — [Framework forum, Jan 2026 stable configs](https://community.frame.work/t/linux-rocm-january-2026-stable-configurations-update/79876?page=2)
- [COMMUNITY] The older scottt/rocm-TheRock gfx1151 wheel (torch 2.7, ROCm 6.5rc) is now obsolete. — [GitHub release](https://github.com/scottt/rocm-TheRock/releases/tag/v6.5.0rc-pytorch)

**Known bugs (community)**
- [COMMUNITY] ROCm 7.1 had a driver bug that segfaulted `torch.grouped_mm` on gfx1150/1151.
- [COMMUNITY] A TheRock gfx1151 nightly fixed a segfault but hit an "invalid kernel image" error.
- Both are reported in search summaries of [strix-halo-unsloth](https://github.com/1ordo/strix-halo-unsloth) and related threads. Treat them as historical, from early 2026.

### Inferences
- "ROCm 7.x" is no longer the current line. As of Dec 2026, the current releases are 7.14.x and 10.0–10.2.
  - For a new install on Ubuntu 24.04, ROCm 7.2.1+ (repo.radeon.com) or 10.x (stable.repo.amd.com whl-next) is the officially sanctioned path.
  - This host's `/opt/rocm-7.2.0` is the one 7.2 build the AMD table calls problematic on some kernels. Upgrading to ≥ 7.2.1 is advisable, though the OEM 6.14.0-1020 kernel itself meets the KFD-fix requirement.
- Since PyTorch wheels such as the TheRock/whl-next wheels bundle their own ROCm runtime libraries, a pip-only install may work without touching `/opt/rocm`.
  - Mixing a pip ROCm runtime with an older system ROCm is a known source of breakage.
  - This is an inference from the install docs plus the Framework forum report.
- Do **not** set `HSA_OVERRIDE_GFX_VERSION=11.0.0`. That trick was for older wheels lacking gfx1151 kernels; native gfx1151 builds now exist. No 2026 source recommends it for gfx1151.

### Gaps
- No source found confirming whether the **upstream download.pytorch.org ROCm wheels** include gfx1151 in their arch list as of late 2026. The only evidence is one segfault report on 7.2 (Mar 2026).
- The second half of the 10.2.0 release notes (~100k chars) was not read. gfx1151-specific MIOpen known issues there were not verified.

## 2. Performance of YOLO / transformer detectors on Radeon 8060S; MIOpen issues; memory (GTT)

### Takeaway
Ultralytics' own docs benchmark on a Radeon 8060S (Ryzen AI Max+ PRO 395), FP32, batch 1, excluding pre/post-processing:
- YOLO26n detect: **4.1 ms** in PyTorch-ROCm, **2.1 ms** in ONNX + MIGraphX.
- YOLO26x: 37.4 ms and 27.1 ms respectively.

So small and medium YOLO is real-time with large margin. No published gfx1151 numbers exist for Grounding DINO, OWLv2 or SAM.

The main practical pitfalls are:
- MIOpen per-shape kernel search causing very slow first runs; fix with `MIOPEN_FIND_MODE`;
- MIGraphX compile on first run;
- the GTT/TTM memory limit, which defaults to about 50% of RAM.

### Cited Findings
**YOLO benchmarks on the 8060S**
- [OFFICIAL – Ultralytics] Benchmark machine: Radeon 8060S / Ryzen AI Max+ PRO 395, Ultralytics 8.4.165. All figures are ms/image, FP32, batch 1, excluding pre/post-processing and the one-time MIGraphX compile. mAP is identical between backends (YOLO26n mAP50-95 0.4089).

  | Model | PyTorch-ROCm | ONNX + MIGraphX |
  |---|---|---|
  | YOLO26n detect | 4.1 | 2.1 |
  | YOLO26x detect | 37.4 | 27.1 |
  | YOLO26n-cls | 1.8 | 0.6 |
  | YOLO26n-depth | 5.6 | 6.0 |
  | YOLO26n-sem | 21.3 | 18.6 |

  Source: [Ultralytics AMD integration docs](https://docs.ultralytics.com/integrations/amd)
- [COMMUNITY, old] On an older AMD iGPU with ROCm 5.7 (not Strix Halo), YOLOv8n 640 ran at about 20 ms median (~50 fps) and about 140 fps at 320 px. This is a weak proxy only. — [harakas/amd_igpu_yolo_v8](https://github.com/harakas/amd_igpu_yolo_v8)

**MIOpen kernel compile/tuning**
- [COMMUNITY, Mar 31 2026] On gfx1151 with ROCm 7.2, MIOpen compiles kernels per tensor shape.
  - Without caching, the first call at each new shape took **5–60 s**, and each new process re-searched.
  - The fix was `MIOPEN_FIND_MODE=2` (FAST), which uses the disk cache in `~/.config/miopen/`. The cache is invalidated by PyTorch/ROCm upgrades.
  - Other env vars used: `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1`.
  - An alternative report used `MIOPEN_FIND_MODE=FAST` plus `torch.backends.cudnn.enabled=False` to avoid a missing `rocrand_xorwow.h` error.
  - The GPU gave a 3.6–14× speedup vs CPU on a TTS conv model.
  - Source: [Kokoro-FastAPI#454](https://github.com/remsky/Kokoro-FastAPI/issues/454)
- [OFFICIAL – Ultralytics] MIGraphX compilation makes the first ONNX inference slow.
  - Compiled programs are cached (`ORT_MIGRAPHX_CACHE_DIR`; the 8 most recent models are kept). Delete the cache after a ROCm/MIGraphX upgrade.
  - Ultralytics sets `MIGRAPHX_DISABLE_WINOGRAD=1` by default to cut cold-compile time.
  - Static shapes (`dynamic=False`) are recommended so MIGraphX can specialize the program and use zero-copy IO binding.
  - Source: [Ultralytics AMD docs](https://docs.ultralytics.com/integrations/amd)
- [OFFICIAL – Ultralytics] ROCm AMP may produce NaN losses or zero mAP across some PyTorch/ROCm versions. Use `amp=False` if you see this (relevant to training/fine-tuning). — [Ultralytics AMD docs](https://docs.ultralytics.com/integrations/amd)

**Memory (unified memory, GTT/TTM)**
- [OFFICIAL] AMD's RDNA3.5 optimization guidance:
  - Keep the BIOS VRAM carve-out small (for example 0.5 GB). GTT defaults to about 50% of system RAM.
  - GTT is the pool PyTorch uses.
  - To raise it, run `pipx install amd-debug-tools; amd-ttm --set <GB>`, which writes `/etc/modprobe.d/ttm.conf`, then reboot. `amd-ttm --clear` reverts.
  - The value at `/sys/module/ttm/parameters/pages_limit` is in 4 KiB pages.
  - Source: [AMD RDNA3.5 system optimization](https://rocm.docs.amd.com/en/latest/reference/system-optimization/rdna3-5.html)
- [COMMUNITY] `amdgpu.gttsize` is described as deprecated in favour of TTM limits. — [Framework forum](https://community.frame.work/t/igpu-vram-how-much-can-be-assigned/73081/7); [Level1Techs](https://forum.level1techs.com/t/rocm-can-only-use-half-of-the-unified-memory-on-my-strix-halo/253152)
- [COMMUNITY] `rocm-smi` shows 0% VRAM on the APU because it tracks only discrete VRAM.
- [COMMUNITY] Moving large models to the GPU can be slow due to unified-memory page migration.
- Both points above: [tinycomputers.io](https://tinycomputers.io/posts/upgrading-rocm-7.0-to-7.2-on-amd-strix-halo-gfx1151.html)

**Transformer detectors (Grounding DINO / OWLv2 / SAM)**
- [COMMUNITY] I found no gfx1151-specific reports. The only ROCm-related item is an old Grounded-SAM runtime error that appeared on ROCm 6 but not 5.7, on a different GPU. — [GroundingDINO#243](https://github.com/IDEA-Research/GroundingDINO/issues/243)

### Inferences
- From Ultralytics' 2.1–4.1 ms for YOLO26n, YOLO-s/m on the 8060S should be roughly in the 5–20 ms range at 640 px, FP32. That is my interpolation between n (4.1/2.1 ms) and x (37.4/27.1 ms); s/m were not published.
  - End-to-end per-frame time will be higher once you add pre/post-processing and NMS.
  - MIGraphX EP does not support embedded NMS (ROCm/AMDMIGraphX#5246), so NMS runs on CPU.
- Transformer detectors such as Grounding DINO, OWLv2 and SAM are mostly GEMM/attention.
  - They should benefit from hipBLASLt gfx1151 kernels and AOTriton/SDPA (the env var `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1` may be needed on older wheels).
  - Grounding DINO's custom CUDA op (MultiScaleDeformableAttention) typically fails to build for ROCm. Use the HF `transformers` implementation, which has a pure-PyTorch fallback, rather than the IDEA-Research repo. This is an inference, not verified on gfx1151.
- With only about 31 GiB of RAM visible on this host and TTM at about 15.6 GiB, the GPU can use roughly 15 GiB. That is enough for YOLO, OWLv2-base/large, Grounding DINO-T/B and SAM-B/L in FP16/FP32.
  - Raise it with `amd-ttm --set` if running several models plus ROS together.
- Warm up every input shape once at startup, or use fixed `imgsz`/static shapes. This avoids MIOpen and MIGraphX first-call stalls in a robot loop.

### Gaps
- No published fps for Grounding DINO, OWLv2, SAM/SAM2 or YOLO-World on gfx1151.
- No Phoronix vision-model (non-LLM) GPU benchmark on Strix Halo was found.
- YOLO11/YOLO26 s/m latencies on the 8060S were not published. Only n and x are in Ultralytics' table.

## 3. ONNX Runtime EPs on AMD (ROCm EP vs MIGraphX), CPU latency on Zen 5, NPU (XDNA2) on Linux

### Takeaway
- **ROCm EP:** removed from ONNX Runtime. MIGraphX is the only AMD GPU EP and is now shipped as a pip plugin (`onnxruntime-ep-migraphx`). gfx1151 is officially listed for it under ROCm 10.1/10.2.
- **CPU:** no clean Zen 5 YOLO latency numbers found.
- **NPU (XDNA2) on Linux:** officially, Ryzen AI SW Linux support targets "Strix Point and newer" for the NPU. Strix Halo is not explicitly named, and one hands-on report found the Strix Halo NPU stack on Linux not production-ready. The GPU path is far more mature.

### Cited Findings
**ROCm EP vs MIGraphX EP**
- [OFFICIAL – ORT repo] The commit "Delete ROCM EP (#25181)" removed the ROCm EP because there was no active development and MIGraphX already serves as the AMD GPU EP. It also removed the `onnxruntime_USE_ROCM` and composable-kernel CMake options. — [onnxruntime commit via semanticdiff](https://app.semanticdiff.com/gh/microsoft/onnxruntime/commit/739e7375448995d21224e58722eca98e625ac8ee); [ORT ROCm EP docs](https://onnxruntime.ai/docs/execution-providers/ROCm-ExecutionProvider.html)
- [OFFICIAL – AMD] ONNX Runtime on ROCm 10.1/10.2 (ORT 1.29.0):
  - Supported GPUs include Ryzen AI gfx1150, gfx1151, gfx1152 and gfx1153. ROCm 10.0 omits the Ryzen APUs; 7.14.x lists only gfx942/gfx950.
  - Install: `pip install --extra-index-url https://stable.repo.amd.com/rocm/onnxruntime/whl-next/ "onnxruntime-ep-migraphx==1.0.0+rocm10.2.0"`.
  - MIGraphX itself must be pip-installed, and the EP plugin must be registered before listing providers.
  - Source: [AMD ONNX Runtime install](https://rocm.docs.amd.com/projects/ai-ecosystem/en/latest/inference/onnxruntime.html)
- [OFFICIAL – Ultralytics] On the first ONNX inference on ROCm, Ultralytics auto-installs `onnxruntime-ep-migraphx` and `migraphx-libs`, then auto-selects `MIGraphXExecutionProvider`. Requirements and caveats:
  - Python ≥ 3.11; otherwise it falls back to CPU with a warning.
  - `onnxruntime-gpu` conflicts with `onnxruntime`.
  - Older `onnxruntime-gpu` releases can crash MIGraphX.
  - Source: [Ultralytics AMD docs](https://docs.ultralytics.com/integrations/amd)

**CPU (Zen 5, 16 cores)**
- [COMMUNITY] I found no YOLO11/YOLO26 ONNX-CPU latency measured on the Ryzen AI Max+ 395.
  - OpenBenchmarking has ONNX Runtime 1.22 CPU results (ResNet50, etc.) for this chip, but not YOLO. — [OpenBenchmarking Framework Desktop](https://openbenchmarking.org/result/2508031-NE-FRAMEWORK25&sgm=1&asm=1&ppw=1&sor)
  - For scale, yolo11n batch-1 on a Xeon Gold 6326 measured PyTorch 33 ms and ORT 26 ms. — [nipunbatra blog, Jul 2026](https://nipunbatra.github.io/blog/posts/2026-07-11-yolo-inference-speed-tensorrt.html)
- [COMMUNITY] One gfx1151 Windows feature request logged "ort_cpu avg: 336.90 ms" on a Ryzen AI Max+ 395 laptop for an unspecified model. It is not comparable. — [ROCm/ROCm#6294](https://github.com/ROCm/ROCm/issues/6294)

**NPU (XDNA2)**
- [OFFICIAL] Ryzen AI Software Linux docs (version 1.9):
  - Linux support is for "newer consumer APUs, beginning with Strix Point".
  - Requirements: Ubuntu 24.04, kernel ≥ 6.10, Python 3.12, XRT 2.26 drivers from download.amd.com.
  - Supports CNNs in INT8/BF16 and includes a YOLOv8m detection example (RyzenAI-SW repo).
  - On Linux only the NPU flow is supported, not the iGPU EP.
  - The NPU-detect helper only recognizes PCI ID 1022:17f0 (STX/KRK).
  - Strix Halo is not mentioned.
  - Source: [Ryzen AI Linux install](https://ryzenai.docs.amd.com/en/latest/linux.md)
- [OFFICIAL] Ryzen AI SW 1.6.1 first added Linux support. Its YOLO-World NPU tutorial is Windows-only. — [Ryzen AI 1.6.1 Linux](https://ryzenai.docs.amd.com/en/1.6.1/linux.html); [Ryzen AI 1.6 announcement](https://www.amd.com/en/developer/resources/technical-articles/2025/ryzen-ai-software-1-6-now-available.html)
- [COMMUNITY] A ZimaOS test on Ryzen AI Max+ 395 concluded the XDNA2 NPU inference stack on Linux "has not passed the engineering-validation threshold". NPU firmware was missing and no device node was created. — [ZimaOS docs](https://www.zimaspace.com/docs/hardware/amd-ryzen-ai-npu-on-zimaos)
- [OFFICIAL – AMD, 2026] AMD published an end-to-end object-detection-on-NPU article. A secondary report cites about 22 ms edge latency. I could not fetch the primary page (timeout), so hardware and OS are unverified. — [AMD article](https://www.amd.com/en/developer/resources/technical-articles/2026/deploying-object-detection-model-on-amd-ai-pc.html); [adwaitx secondary](https://www.adwaitx.com/amd-yolo-object-detection-npu-deployment/)
- [OFFICIAL – Ultralytics] Ryzen AI NPUs are not supported by Ultralytics; work is "underway". — [Ultralytics AMD docs](https://docs.ultralytics.com/integrations/amd); [Ultralytics blog](https://www.ultralytics.com/blog/ultralytics-yolo-amd-embedded-ai-dublin)

**Vulkan**
- [COMMUNITY] Vulkan is common for LLMs (llama.cpp) on Strix Halo. No sources found for Vulkan-based vision detection (for example ncnn) benchmarks on this chip. — [Soothill blog llama.cpp Vulkan vs ROCm](https://www.soothill.io/blog/2026/08/03/llamacpp-vulkan-vs-rocm-strix-halo/)

### Inferences
- Recommended fallback order: PyTorch-ROCm (dev) → ONNX + MIGraphX EP (deploy, fastest per Ultralytics) → ORT CPU EP.
  - The NPU is not a practical target for Strix Halo on Linux today.
  - OpenVINO is not applicable to AMD.
- From generic scaling, ORT CPU on 16 Zen 5 cores for YOLO-n at 640 is plausibly around 10–30 ms, and s/m proportionally more (roughly 2.5× and 7× FLOPs). This is unverified; benchmark locally.

### Gaps
- No measured Zen 5 / AI Max+ 395 CPU latency for YOLO-s/m.
- No confirmation that Ryzen AI SW 1.9 Linux supports the Strix Halo NPU (PCI ID differs from 1022:17f0 is likely but unverified).
- The exact ORT release that dropped the ROCm EP was not confirmed.

## 4. Ultralytics official support for AMD ROCm

### Takeaway
Yes, Ultralytics officially supports AMD ROCm on Linux x86_64:
- PyTorch-ROCm handles train/val/predict.
- ONNX + MIGraphX EP handles export/predict/val.
- It was added in Ultralytics 8.4.171 (PR #24137).
- The docs use Strix Halo (Radeon 8060S) as their benchmark machine and give a gfx-arch-specific pip install.
- They defer device support to whatever the installed PyTorch-ROCm build exposes.

### Cited Findings
- [OFFICIAL – Ultralytics] Install and usage:
  - Detect the arch from `/sys/class/kfd/kfd/topology/nodes`, then run `pip install "torch[<arch>]" "torchvision[<arch>]" --index-url https://stable.repo.amd.com/rocm/whl-next/` and `pip install ultralytics`.
  - Use `device=0`, because ROCm reuses the `torch.cuda` API.
  - Verify with `torch.version.hip`.
  - Native Windows is not supported, WSL2 is not validated, and NPUs are not supported.
  - Source: [Ultralytics AMD docs](https://docs.ultralytics.com/integrations/amd)
- [OFFICIAL – Ultralytics] ONNX export options:
  - `quantize=16` gives FP16; `dynamic=False` and `simplify=True` are the defaults; opset 18.
  - `nms=True` is not supported by the MIGraphX EP.
  - There is no native MIGraphX export format.
  - YOLO26 supports all seven tasks.
  - Source: [Ultralytics AMD docs](https://docs.ultralytics.com/integrations/amd)
- [OFFICIAL] The release note for Ultralytics 8.4.171 credits AMD ROCm and MIGraphX support (PR #24137). — [newreleases.io ultralytics 8.4.171](https://newreleases.io/project/pypi/ultralytics/release/8.4.171)

### Inferences
- Ultralytics' docs and AMD's own PyTorch install page converge on the same `stable.repo.amd.com/rocm/whl-next/` `torch[device-gfx1151]` wheels. That is the lowest-risk stack for YOLO / YOLO-World / YOLOE on this machine.
- Open-vocabulary models in Ultralytics (YOLO-World, YOLOE) run on the PyTorch-ROCm path. CLIP text encoding happens once per vocabulary.
  - ONNX/MIGraphX export of these would fix the vocabulary at export time.
  - This is an inference based on how Ultralytics exports YOLO-World; it was not checked on AMD.

### Gaps
- No Ultralytics-published numbers for YOLO-World/YOLOE on AMD.
- The minimum ROCm/PyTorch version Ultralytics tested on gfx1151 was not stated on the page.
