# 下次測試：從建圖到 demo

每個新終端機都要先執行 `source ~/robotic_final/ros_env.sh`（提示字元不應該再出現 `(base)`）。

## 0. 開機準備（只做一次）
```bash
bash ~/robotic_final/setup/02_can_up.sh            # 每次開機或重插 CAN 後都要跑
bash ~/robotic_final/setup/06_install_rtabmap.sh   # 第一次才需要（sudo）；只用 slam_toolbox 可以跳過
```
檢查：
- 相機接在 **Genesys 轉接器或主機本身的 USB 孔**，不要接 Realtek hub，鏡頭前不要有東西擋住。
- 車上電腦有接喇叭。
- Mac 上的 VS Code 已轉發 port 8765，用 Foxglove 連 `ws://localhost:8765`。

## 1. 建圖（自動探索，按 q 結束）
**車子放在之後 demo 要出發的位置**，這裡就是地圖原點。
```bash
# 終端 A：slam_toolbox 建圖，同時錄 bag（之後離線比較 RTAB-Map 用）
ros2 launch g13_bringup auto_map.launch.py slam:=toolbox camera:=true record:=true
# 終端 B：自動探索（q = 回原點並存圖，p = 暫停，s = 立即存圖；超過 5 分鐘會自動回原點）
~/robotic_final/explore.sh
```
看到 `DONE`、`saved .../maps/auto_<時間>` 之後，**終端 B 按 q 或 Ctrl+C，再到終端 A 按 Ctrl+C**。
地圖會存成 `~/robotic_final/maps/auto_<時間>.{pgm,yaml,posegraph,data}`，bag 存在 `~/robotic_final/bags/explore_<時間>_toolbox/`。

（想直接用 RTAB-Map 實車建圖：終端 A 改成 `auto_map.launch.py slam:=rtabmap`；地圖資料庫是 `maps/rtab_<時間>.db`，終端 A 按 Ctrl+C 時才會寫入。）

## 2. Demo（LLM + 語音）
**車子放回剛才建圖的出發點，車頭朝同一個方向。**
```bash
# 終端 A：等到出現 "intent LLM ready"（約 40 秒）
ros2 launch g13_bringup demo.launch.py map:=~/robotic_final/maps/auto_<時間>
# 終端 B
ros2 run g13_bringup go_to.py
> 好累喔我想休息一下      # 找 bed > sofa > chair > bench，到了會說話
> 我想裝水                # 找 water_dispenser > kettle > bottle > cup
> 帶我去廁所              # 會拒絕
> list                    # 列出已標記的物件
> home                    # 回原點
> quit                    # （Ctrl+C = 立刻停車）
```
- 使用 RTAB-Map 地圖（車子可以放在地圖內任何位置）：`demo.launch.py slam:=rtabmap map:=~/robotic_final/maps/rtab_<時間>.db`
- 在 Foxglove 看偵測畫面：`/semantic/debug_image/compressed`
- 如果 Foxglove 上車子的位置不對，用 "2D Pose Estimate" 點一下車子的實際位置。

## 3. SLAM 比較（不需要車子，可以回家做）
```bash
B=~/robotic_final/bags/explore_<時間>_toolbox
ros2 launch g13_bringup slam_replay.launch.py bag:=$B slam:=toolbox    # 結束後自動存圖
ros2 launch g13_bringup slam_replay.launch.py bag:=$B slam:=rtabmap
cd ~/robotic_final/maps
/usr/bin/python3 ~/robotic_final/tools/compare_maps.py replay_toolbox_explore_<時間>_toolbox.yaml replay_rtabmap_explore_<時間>_toolbox.yaml
```
