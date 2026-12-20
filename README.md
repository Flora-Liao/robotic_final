# Group 13 — Semantic / Affordance-guided Navigation (Scout Mini)

Say what you need in plain Chinese or English, for example 「好累喔我想休息一下」 or 「我想裝水」. The robot works out
which kind of object helps (bed / sofa / chair…, water dispenser…), finds the nearest one, parks facing it, and tells
you it has arrived.

**Hardware:** AgileX Scout Mini (CAN), Hokuyo URG-04LX 2D lidar, Orbbec Gemini 2 RGB-D, HP Z2 Mini G1a
(Ryzen AI Max+ 395, Radeon 8060S iGPU / ROCm). **Software:** Ubuntu 24.04, ROS 2 Jazzy.

## Pipeline
| Layer | What | Where |
|---|---|---|
| Geometry | slam_toolbox (mapping + localization), Nav2 (RPP, collision monitor), explore_lite auto-exploration | `ros2_ws/src/g13_bringup/launch`, `config/` |
| Perception | YOLOE-26l-seg open-vocabulary detection + aligned depth → 3D objects; footprint / appearance / size association | `scripts/semantic_detector.py`, `scripts/semantic_map.py` |
| Language | Qwen3.5-4B (local, GPU) → intent JSON: candidate classes + reply sentence | `llm/intent_parser.py`, `scripts/intent_llm_node.py` |
| Behaviour | go_to: known objects first, otherwise search; verify from 1.6 m, park within 0.5 m, face the object; "換一個", "去 17 號" | `scripts/go_to.py` |
| Speech | Edge-TTS (zh-TW), Piper offline fallback | `scripts/tts_node.py` |
| Demo video | detection view + go_to log + subtitles → MP4 | `scripts/detection_recorder.py` |

LLM choice (`llm/bench_intent.py`, 30 queries × zh/en): Qwen3.5-4B scored 57/60, about 2 s per query, 8.7 GB.
Qwen3.5-9B scored 59/60 but takes about 4 s and 18 GB. Full table: `llm/results_summary.txt`.

## Setup
```bash
bash setup/01_install_ros_jazzy.sh          # ROS 2 Jazzy
bash setup/03_device_permissions.sh         # dialout + /dev/hokuyo udev rule
bash setup/04_sensor_deps.sh
bash setup/05_dds_buffers.sh
cd ros2_ws && vcs import src < thirdparty.repos && bash ../patches/apply.sh
source ../ros_env.sh && colcon build --symlink-install
```
Detector and LLM venv: `~/robotic_final/venv_det` (system-site-packages; torch ROCm wheels for gfx1151,
ultralytics, transformers, edge-tts, piper-tts, imageio-ffmpeg). Put the weights in `models/`: `yoloe-26l-seg.pt` and
`mobileclip2_b.ts`.

## Run
```bash
source ros_env.sh
bash setup/02_can_up.sh                                         # after every boot / CAN replug
# mapping (auto-explore; q = go home + save)
ros2 launch g13_bringup auto_map.launch.py camera:=true         # slam:=rtabmap / record:=true also available
./explore.sh
# demo (robot at the map origin)
ros2 launch g13_bringup demo.launch.py map:=$HOME/robotic_final/maps/auto_20261210_181559
ros2 run g13_bringup go_to.py          # > 我好累想休息 | 換一個 | 去 17 號 | list | home | quit
```
See `NEXT_TEST.md` for the full checklist, including the slam_toolbox vs RTAB-Map comparison.

## Layout
`ros2_ws/src/g13_bringup` our ROS package · `setup/` install scripts · `patches/` fixes to third-party packages ·
`llm/` intent parser + benchmark · `tools/` utilities (memory watchdog, map comparison, lidar viewers) ·
`maps/` demo maps · `reports/` model-selection report
