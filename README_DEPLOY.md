# NEXTRONIC — Cerebral Palsy Eye-Gaze AAC & Biometric Safety Platform (Pi 4 8GB)

## Drop-In Installation (Same Folder on Raspberry Pi 4)
Copy the contents of `nextronic-cp-aac/` directly into your existing `~/NEXTRONIC/face_mesh_onnx` folder (or unzip next to it — `config.py` auto-detects `~/NEXTRONIC/face_mesh_onnx/weights/`!).

```bash
unzip nextronic-cp-aac-v4-complete.zip -d ~/NEXTRONIC/
cd ~/NEXTRONIC/nextronic-cp-aac
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 1) Generate BOTH AI datasets & train BOTH Random Forest models (>80% accuracy + 9 Charts)
python3 generate_datasets.py
python3 train_models.py

# 2) Optional: Add Telegram BotFather Token & Chat ID in config.py (lines 12-13) or via Web UI

# 3) Run headless on Pi 4 (NO Pygame / NO VNC needed!)
bash run_aac.sh
```
Open on your Laptop/Tablet browser: `http://<PI4_IP>:8080/`
