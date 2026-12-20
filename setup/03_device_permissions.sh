#!/usr/bin/env bash
# Permanent device permissions: Hokuyo serial access + stable /dev/hokuyo symlink.
set -e
sudo usermod -aG dialout "$USER"
echo 'SUBSYSTEM=="tty", ATTRS{idVendor}=="15d1", ATTRS{idProduct}=="0000", MODE="0666", GROUP="dialout", SYMLINK+="hokuyo"' \
  | sudo tee /etc/udev/rules.d/99-hokuyo.rules >/dev/null
sudo udevadm control --reload-rules && sudo udevadm trigger
ls -l /dev/hokuyo /dev/ttyACM0
echo "OK. dialout group takes effect after logout/login; the udev rule (0666) works immediately."
