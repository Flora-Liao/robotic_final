#!/usr/bin/env bash
# Larger UDP socket buffers so ROS 2 (Fast DDS) can deliver ~1 MB camera images / point clouds
# without dropping fragments (default rmem_max 208 KB -> best-effort cloud only ~1.7 Hz). Persistent.
set -e
sudo tee /etc/sysctl.d/60-ros2-dds-buffers.conf >/dev/null <<'CONF'
net.core.rmem_max=67108864
net.core.wmem_max=67108864
net.core.rmem_default=8388608
net.core.wmem_default=8388608
net.ipv4.ipfrag_time=3
net.ipv4.ipfrag_high_thresh=134217728
CONF
sudo sysctl --system >/dev/null
sysctl net.core.rmem_max net.core.rmem_default net.ipv4.ipfrag_high_thresh
echo "=== done. Restart ROS launches so new sockets use the bigger buffers. ==="
