#!/usr/bin/env bash
# Bring up can0 for Scout Mini (500 kbps). Re-run after every reboot / replug.
set -e
sudo modprobe gs_usb
sudo ip link set can0 down 2>/dev/null || true
sudo ip link set can0 up type can bitrate 500000
ip -details link show can0 | head -3
