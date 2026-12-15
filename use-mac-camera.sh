#!/bin/bash
# Point Deep-Live-Cam at the low-latency laptop stream.
# Run this on the PC if "Mac laptop" is missing from the camera list:
#   ./use-mac-camera.sh
set -eu
cd "$(dirname "$0")"
printf '%s\n' 'udp://0.0.0.0:8899?fifo_size=480&overrun_nonfatal=1&buffer_size=262144&pkt_size=1316&reuse=1' > mac-camera.url
echo "This PC listens on UDP port 8899."
echo "On the Mac, stop mac-camera.sh and start the updated copy."
echo "Then in Deep-Live-Cam click refresh and choose \"Mac laptop\"."
