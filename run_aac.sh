#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
[ -f .venv/bin/activate ] && source .venv/bin/activate

if command -v pactl >/dev/null 2>&1; then
  BT_SINK=$(pactl list short sinks 2>/dev/null | awk '/bluez_output/{print $2; exit}')
  [ -n "$BT_SINK" ] && pactl set-default-sink "$BT_SINK" && pactl set-sink-mute @DEFAULT_SINK@ 0 && pactl set-sink-volume @DEFAULT_SINK@ 85%
  USB_SRC=$(pactl list short sources 2>/dev/null | awk '/alsa_input\.usb/{print $2; exit}')
  [ -n "$USB_SRC" ] && pactl set-default-source "$USB_SRC" && pactl set-source-mute @DEFAULT_SOURCE@ 0
fi

OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 nextronic_aac_live.py --speaker pipewire "$@"
