#!/bin/bash
# Stream this Mac's camera to Deep-Live-Cam on the PC over the same Wi-Fi.
#
# On the Mac, once:
#   brew install ffmpeg
# Then run:
#   ./mac-camera.sh
# macOS will ask for Camera access. Allow it for Terminal.
#
# On the PC, open Deep-Live-Cam, click the camera refresh button,
# choose "Mac laptop", pick a face, and press Live.
#
#   ./mac-camera.sh --list          show camera numbers
#   ./mac-camera.sh 1               use camera 1 instead of the built-in camera
#   ./mac-camera.sh --pc 192.168.100.191
#                                   also tell that PC directly, if the Wi-Fi
#                                   blocks broadcast between devices

set -u

PORT=8899
BEACON_PORT=47821
# Try 1920x1080 first. This Mac's camera only offers 1280x720, 640x480
# and 320x240, so a rejected size drops to 720p and keeps the hardware
# encoder. One frame is still 1/30 s.
WIDTH=1920
HEIGHT=1080
FPS=30
# 14 Mbps on the high profile. The rate buffer below is one frame, so the
# extra detail does not sit in a longer queue. 720p used 8 Mbps.
BITRATE=14000k
BUFSIZE=480k
CAMERA=0
PC_IP=""
LIST=0

while [ $# -gt 0 ]; do
  case "$1" in
    --list)
      LIST=1
      shift
      ;;
    --pc)
      PC_IP="${2:-}"
      shift 2
      ;;
    --camera)
      CAMERA="${2:-0}"
      shift 2
      ;;
    [0-9]*)
      CAMERA="$1"
      shift
      ;;
    *)
      echo "Unknown option: $1"
      echo "Usage: ./mac-camera.sh [--list] [--camera N] [--pc PC_IP]"
      exit 1
      ;;
  esac
done

if ! command -v ffmpeg >/dev/null 2>&1; then
  echo "ffmpeg is not installed. On the Mac, run:"
  echo "  brew install ffmpeg"
  exit 1
fi

if [ "$LIST" -eq 1 ]; then
  echo "Cameras on this Mac (use the number with ./mac-camera.sh NUMBER):"
  ffmpeg -hide_banner -f avfoundation -list_devices true -i "" 2>&1 || true
  exit 0
fi

wifi_ip() {
  local iface ip
  iface=$(networksetup -listallhardwareports 2>/dev/null | awk '
    $0 ~ /Wi-Fi|AirPort/ { found=1 }
    found && /Device:/ { print $2; exit }
  ')
  if [ -n "${iface:-}" ]; then
    ip=$(ipconfig getifaddr "$iface" 2>/dev/null || true)
    if [ -n "$ip" ]; then
      echo "$ip"
      return
    fi
  fi
  for iface in en0 en1 en2; do
    ip=$(ipconfig getifaddr "$iface" 2>/dev/null || true)
    if [ -n "$ip" ]; then
      echo "$ip"
      return
    fi
  done
}

IP=$(wifi_ip || true)
if [ -z "${IP:-}" ]; then
  echo "This Mac has no Wi-Fi address. Join the same Wi-Fi as the PC and try again."
  exit 1
fi

# Hardware encode stays on time. Software x264 with a large buffer falls
# behind and the picture on the PC lags by a noticeable fraction of a second.
USE_HW=0
if ffmpeg -hide_banner -encoders 2>/dev/null | grep -q h264_videotoolbox; then
  USE_HW=1
fi

echo "Mac camera:  index ${CAMERA}, trying ${WIDTH}x${HEIGHT} then 1280x720 @ ${FPS}fps"
if [ "$USE_HW" -eq 1 ]; then
  echo "Encoder:     Mac hardware (lowest delay)"
else
  echo "Encoder:     software, one-frame buffer"
fi
echo "This Mac:    ${IP}"
echo "The PC should be on the same Wi-Fi (this PC was 192.168.100.191)."
echo
echo "Leave this window open. On the PC:"
echo "  1. Start Deep-Live-Cam  (./run-cuda.sh)"
echo "  2. Click the camera refresh button"
echo "  3. Choose \"Mac laptop\""
echo "  4. Select a face, then press Live"
echo
echo "This script sends the camera to the PC over UDP."
echo "If the picture does not appear, stop this and run:"
echo "  ./mac-camera.sh --pc 192.168.100.191"
echo
echo "Press Ctrl+C to stop."
echo

BEACON_PID=""
cleanup() {
  if [ -n "$BEACON_PID" ]; then
    kill "$BEACON_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

# The PC tells us its address (DLC-PC-CAM). --pc skips the wait.
find_pc() {
  if [ -n "$PC_IP" ]; then
    echo "$PC_IP"
    return
  fi
  perl -MSocket -e '
    socket(my $s, PF_INET, SOCK_DGRAM, getprotobyname("udp")) or die $!;
    setsockopt($s, SOL_SOCKET, SO_REUSEADDR, 1) or die $!;
    bind($s, sockaddr_in(47821, INADDR_ANY)) or die $!;
    local $SIG{ALRM} = sub { exit 0 };
    alarm 3;
    while (1) {
      recv($s, my $buf, 512, 0) or next;
      if ($buf =~ /^DLC-PC-CAM\s+(\d+\.\d+\.\d+\.\d+)\s+(\d+)/) {
        print "$1\n";
        exit 0;
      }
    }
  ' || true
}

# Tell the PC a laptop is here. The picture itself is pushed by UDP below,
# so a lost Wi-Fi packet is dropped instead of delaying every frame after it.
perl -MSocket -e '
  my ($ip, $port, $beacon, $pc) = @ARGV;
  socket(my $s, PF_INET, SOCK_DGRAM, getprotobyname("udp")) or die $!;
  setsockopt($s, SOL_SOCKET, SO_BROADCAST, 1) or die $!;
  my $msg = "DLC-MAC-CAM $ip $port\n";
  my $bcast = sockaddr_in($beacon, inet_aton("255.255.255.255"));
  my $direct = $pc ? sockaddr_in($beacon, inet_aton($pc)) : undef;
  while (1) {
    send($s, $msg, 0, $bcast);
    send($s, $msg, 0, $direct) if $direct;
    select(undef, undef, undef, 0.4);
  }
' "$IP" "$PORT" "$BEACON_PORT" "$PC_IP" &
BEACON_PID=$!

# 0 = 1920x1080, 1 = 1280x720, 2 = whatever the camera opens at.
SIZE_STEP=0
while true; do
  DEST=$(find_pc || true)
  if [ -z "${DEST:-}" ]; then
    DEST="${PC_IP:-192.168.100.191}"
    echo "The PC did not answer. Sending to ${DEST} anyway."
    echo "If Live stays blank, stop this and run: ./mac-camera.sh --pc PC_IP"
  fi
  if [ "$SIZE_STEP" -eq 0 ]; then
    SIZE_ARGS="-video_size 1920x1080"
    echo "Sending Full HD to ${DEST}:${PORT} (UDP, low-delay encoder)"
  elif [ "$SIZE_STEP" -eq 1 ]; then
    SIZE_ARGS="-video_size 1280x720"
    echo "Sending 1280x720 to ${DEST}:${PORT} (UDP, low-delay encoder)"
  else
    SIZE_ARGS=""
    echo "Sending the camera's own size to ${DEST}:${PORT} (UDP, low-delay encoder)"
  fi
  started=$(date +%s)
  if [ "$USE_HW" -eq 1 ]; then
    # One-frame rate buffer at the higher bitrate. No B-frames, no lookahead.
    ENCODE="-c:v h264_videotoolbox -realtime 1 -allow_sw 1 -flags low_delay -bf 0 -profile:v high -b:v ${BITRATE} -maxrate ${BITRATE} -bufsize ${BUFSIZE} -g 15 -pix_fmt yuv420p"
  else
    ENCODE="-c:v libx264 -preset ultrafast -tune zerolatency -profile:v high -pix_fmt yuv420p -g 15 -bf 0 -b:v ${BITRATE} -maxrate ${BITRATE} -bufsize ${BUFSIZE} -x264-params nal-hrd=none:rc-lookahead=0:sync-lookahead=0:sliced-threads=1:force-cfr=1"
  fi
  # shellcheck disable=SC2086
  ffmpeg -hide_banner -loglevel warning \
    -fflags nobuffer -flags low_delay -probesize 32 -analyzeduration 0 \
    -f avfoundation \
    -framerate "$FPS" \
    -pixel_format uyvy422 \
    $SIZE_ARGS \
    -i "${CAMERA}:none" \
    -an \
    -r "$FPS" \
    $ENCODE \
    -flush_packets 1 \
    -muxdelay 0 \
    -muxpreload 0 \
    -max_delay 0 \
    -f mpegts \
    -omit_video_pes_length 0 \
    "udp://${DEST}:${PORT}?pkt_size=1316&buffer_size=262144" \
    && status=0 || status=$?
  if [ "$status" -eq 255 ] || [ "$status" -eq 130 ]; then
    exit 0
  fi
  # A crash in the first few seconds is a size the camera refused.
  # Drop the size and keep the hardware encoder. Only the last size
  # failing quickly means the encoder itself did not start.
  if [ $(( $(date +%s) - started )) -lt 3 ]; then
    if [ "$SIZE_STEP" -lt 2 ]; then
      SIZE_STEP=$((SIZE_STEP + 1))
      if [ "$SIZE_STEP" -eq 1 ]; then
        echo "This camera cannot do 1920x1080. Trying 1280x720."
      else
        echo "This camera rejected 1280x720. Using its own size."
      fi
    elif [ "$USE_HW" -eq 1 ]; then
      echo "Hardware encoder did not start. Using a low-latency software encoder."
      USE_HW=0
    fi
  fi
  echo "Stream stopped (camera busy, or the PC disconnected). Waiting to retry..."
  sleep 1
done
