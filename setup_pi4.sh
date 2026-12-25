#!/usr/bin/env bash
set -e
echo "[1/3] Installing system packages (espeak-ng + I2C tools)..."
sudo apt-get update -y
sudo apt-get install -y espeak-ng i2c-tools 2>/dev/null || true

echo "[2/3] Fixing PipeWire Bluetooth audio for SSH sessions..."
sudo systemctl stop bluealsa bluealsa-aplay 2>/dev/null || true
sudo systemctl disable bluealsa bluealsa-aplay 2>/dev/null || true
sudo usermod -aG bluetooth,i2c,video "$USER" 2>/dev/null || true
mkdir -p ~/.config/wireplumber/wireplumber.conf.d
cat << 'WP' > ~/.config/wireplumber/wireplumber.conf.d/51-enable-bt.conf
wireplumber.profiles = {
  main = {
    hardware.bluetooth = required
    monitor.bluez = required
    monitor.bluez.seat-monitoring = disabled
  }
}
WP

echo "[3/3] Done! Reboot once ('sudo reboot'), then run: bash run_aac.sh"
