#!/bin/bash
# Create the camera Brave, Zoom, and Meet can select.
# Run this once on the PC. It asks for your password.
set -u
cd "$(dirname "$0")"
if ! modinfo v4l2loopback >/dev/null 2>&1; then
  echo "The v4l2loopback kernel module is not installed."
  exit 1
fi
# Drop the camera service first so the old device can be removed.
systemctl --user stop wireplumber 2>/dev/null || true
if ! sudo modprobe -r v4l2loopback; then
  systemctl --user start wireplumber 2>/dev/null || true
  echo "The old camera device is still in use. Close Deep-Live-Cam, then run this again."
  exit 1
fi
# Brave hides a device that is both a camera and an output. This mode
# announces a camera only while Deep-Live-Cam is sending a picture.
sudo modprobe v4l2loopback \
  devices=1 \
  video_nr=10 \
  card_label="Deep-Live-Cam" \
  exclusive_caps=1 \
  max_buffers=2 \
  max_openers=40
if [ ! -e /dev/video10 ]; then
  systemctl --user start wireplumber 2>/dev/null || true
  echo "The camera device was not created."
  exit 1
fi

if ! pgrep -f "venv/bin/python run.py --execution-provider cuda" >/dev/null 2>&1; then
  export DISPLAY="${DISPLAY:-:1}"
  if [ -z "${XAUTHORITY:-}" ] && [ -f "/run/user/$(id -u)/gdm/Xauthority" ]; then
    export XAUTHORITY="/run/user/$(id -u)/gdm/Xauthority"
  fi
  nohup ./run-cuda.sh >/tmp/deep-live-cam.log 2>&1 &
fi

echo "Waiting for Deep-Live-Cam to open the camera..."
ready=0
for _ in $(seq 1 40); do
  if fuser /dev/video10 >/dev/null 2>&1; then
    ready=1
    break
  fi
  sleep 0.5
done
# Look at the device only after the app is sending, so Meet sees a camera.
systemctl --user start wireplumber 2>/dev/null || true
sleep 1
if [ "$ready" -eq 1 ]; then
  echo "Camera ready: /dev/video10 (Deep-Live-Cam)"
  echo "Reload the Meet tab, then choose Deep-Live-Cam."
else
  echo "Deep-Live-Cam has not opened the camera yet."
  echo "Leave this window open, press Live, then reload the Meet tab."
fi
