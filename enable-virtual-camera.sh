#!/bin/bash
# Create the camera Zoom and Meet can select.
# Run this once on the PC. It asks for your password.
set -u
if ! modinfo v4l2loopback >/dev/null 2>&1; then
  echo "The v4l2loopback kernel module is not installed."
  exit 1
fi
sudo modprobe v4l2loopback \
  devices=1 \
  video_nr=10 \
  card_label="Deep-Live-Cam" \
  exclusive_caps=1 \
  max_buffers=2
if [ -e /dev/video10 ]; then
  echo "Camera ready: /dev/video10 (Deep-Live-Cam)"
  echo "Press Live, then choose Deep-Live-Cam in Zoom or Meet."
else
  echo "The camera device was not created."
  exit 1
fi
