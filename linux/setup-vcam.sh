#!/bin/sh
# Load a v4l2loopback device named "Avatar Cam".
set -eu
if [ ! -e /sys/module/v4l2loopback ]; then
  modprobe v4l2loopback devices=1 exclusive_caps=1 card_label="Avatar Cam"
fi
echo "Avatar Cam virtual camera is ready. Pick it in your call app."
