"""NEXTRONIC Cerebral Palsy Eye-Gaze AAC & Biometric Safety Platform — Configuration.

QUICK TELEGRAM SETUP (@BotFather):
  1. Open @BotFather on Telegram -> /newbot -> copy the Bot Token below.
  2. Get your Chat ID from @userinfobot (or group chat ID) -> paste below.
  3. You can also edit & test them live from the Web Dashboard -> Settings tab!
"""
import json
import os
from pathlib import Path

# ============================================================================
# TELEGRAM CAREGIVER ALERTS (@BotFather) — PUT YOUR TOKEN & CHAT ID HERE!
# ============================================================================
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")   # <-- Paste BotFather Token here
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")       # <-- Paste Your Chat ID here
TELEGRAM_SEND_ALL_MESSAGES = False  # False = Emergencies & Pain + Sensor Alerts | True = Every spoken card
# ============================================================================

# --- Paths (Works inside ~/NEXTRONIC/face_mesh_onnx OR standalone folder) ---
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
LOGS_DIR = BASE_DIR / "logs"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"

# Auto-detect existing face_mesh_onnx ONNX weights & assets on Raspberry Pi 4
_CANDIDATE_REPOS = [
    BASE_DIR,
    BASE_DIR / "face_mesh_onnx",
    Path.home() / "NEXTRONIC" / "face_mesh_onnx",
    Path("/home/admin/NEXTRONIC/face_mesh_onnx"),
]
FACE_MESH_REPO = next((p for p in _CANDIDATE_REPOS if (p / "weights").exists()), _CANDIDATE_REPOS[0])
DET_MODEL_PATH = FACE_MESH_REPO / "weights" / "face_detection_short_range.onnx"
MESH_MODEL_PATH = FACE_MESH_REPO / "weights" / "face_landmarker_Nx3x256x256.onnx"
ASSETS_DIR = next((p for p in (BASE_DIR / "assets", Path.home() / "NEXTRONIC" / "assets") if p.exists()), BASE_DIR / "assets")

CALIBRATION_JSON_PATH = DATA_DIR / "gaze_calibration.json"
CONFIG_JSON_PATH = DATA_DIR / "runtime_config.json"
SENSOR_DATASET_CSV = DATA_DIR / "sensor_safety_dataset.csv"
GAZE_DATASET_CSV = DATA_DIR / "gaze_blink_dataset.csv"
SENSOR_META_PATH = DATA_DIR / "sensor_states_metadata.json"
GAZE_META_PATH = DATA_DIR / "gaze_states_metadata.json"
SENSOR_MODEL_PATH = MODELS_DIR / "sensor_safety_model.joblib"
GAZE_MODEL_PATH = MODELS_DIR / "gaze_blink_model.joblib"
FAST_FOREST_SENSORS_PY = MODELS_DIR / "fast_forest_sensors.py"
FAST_FOREST_GAZE_PY = MODELS_DIR / "fast_forest_gaze.py"
MEMORY_DB_PATH = DATA_DIR / "nextronic_aac_memory.sqlite3"
RUNTIME_LOG_CSV = LOGS_DIR / "runtime_telemetry.csv"
ENV_FILE = BASE_DIR / ".env"

for _d in (DATA_DIR, LOGS_DIR, MODELS_DIR, REPORTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# --- Brand Identity ---
BRAND_NAME = "NEXTRONIC"
APP_TITLE = "NEXTRONIC Eye-Gaze AAC & Biometric Safety Platform"
BRAND_BADGE = "NX"

# --- Camera & Vision Performance Tuning (Raspberry Pi 4 8GB) ---
CAMERA_INDEX = int(os.getenv("CAMERA_INDEX", "0"))
CAM_WIDTH = 640
CAM_HEIGHT = 480
STREAM_JPEG_QUALITY = 70
STREAM_FPS = 18
FAST_EYE_POINTS_ONLY = True  # Default True: draws only 14 eye/iris points for max FPS & low latency!

# --- Gaze Grid & User-Adjustable Blink / Dwell Timing Defaults ---
GRID_X = [0.17, 0.50, 0.83]
GRID_Y = [0.18, 0.50, 0.82]
DEFAULT_INTERACTION_MODE = "gaze"  # "gaze" | "blink"
DEFAULT_UI_LANG = "en"             # "en" | "ar"
DEFAULT_DWELL_SECONDS = 0.6        # Gaze hold time to highlight (adjustable 0.2s - 5.0s on Web!)
DEFAULT_DOUBLE_BLINK_WINDOW = 2.0  # Double blink confirmation window (adjustable 0.8s - 5.0s on Web!)
DEFAULT_BLINK_MIN_S = 0.055
DEFAULT_BLINK_MAX_S = 0.55
DEFAULT_EAR_RATIO_MULT = 0.68
AUTO_RETURN_DELAY_S = 2.0

# --- Hardware Sensors (I2C Bus 1 — MPU6050/6500 + Optional MAX30100/MAX30102) ---
I2C_BUS = 1
MPU_ADDR = 0x68
MAX_ADDR = 0x57
DEFAULT_HAS_MAX_SENSOR = True      # Toggleable live on the website for 2-project setups!
SENSOR_SAMPLE_HZ = 50.0
SENSOR_PERIOD = 1.0 / SENSOR_SAMPLE_HZ
MAX30100_IR_THRESH = 26255
MAX30100_RED_THRESH = 8492
MAX30102_IR_THRESH = 25000
MAX30102_RED_THRESH = 15000

# --- Audio, TTS & Collaborative Gemini Live Voice Assistant ---
AUDIO_IN_RATE = 16000
AUDIO_OUT_RATE = 24000
AUDIO_CHUNK_MS = 80
ECHO_COOLDOWN_S = 0.55
WAKE_WORDS = ["nextronic", "assistant", "help", "coach", "hello", "يا نيكست ترونيك"]
GEMINI_LIVE_MODELS = [
    os.getenv("GEMINI_LIVE_MODEL", "gemini-2.5-flash-native-audio-preview-12-2025"),
    "gemini-2.5-flash-native-audio-preview-09-2025",
    "gemini-3.8-live",
]
GEMINI_VOICE_NAME = os.getenv("GEMINI_VOICE_NAME", "Puck")
GOOGLE_GENAI_API_VERSION = os.getenv("GOOGLE_GENAI_API_VERSION", "v1beta")

# --- Network ---
HTTP_PORT = int(os.getenv("HTTP_PORT", "8080"))
WS_PORT = int(os.getenv("WS_PORT", "8765"))


def load_saved_config() -> dict:
    if CONFIG_JSON_PATH.exists():
        try:
            return json.loads(CONFIG_JSON_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {}


def save_runtime_config(patch: dict) -> dict:
    cur = load_saved_config()
    cur.update(patch)
    CONFIG_JSON_PATH.write_text(json.dumps(cur, ensure_ascii=False, indent=2), encoding="utf-8")
    return cur


def load_secret(name: str, fallback: str = "") -> str:
    saved = load_saved_config()
    v = str(saved.get(name.lower()) or saved.get(name) or "").strip()
    if v:
        return v
    env_v = os.getenv(name, "").strip()
    if env_v:
        return env_v
    if ENV_FILE.exists():
        for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, val = line.split("=", 1)
            if k.strip() == name:
                cleaned = val.strip().strip('"').strip("'")
                if cleaned:
                    return cleaned
    return fallback


def load_api_key() -> str:
    return load_secret("GEMINI_API_KEY") or load_secret("GOOGLE_API_KEY")


def load_telegram_credentials() -> tuple[str, str]:
    token = load_secret("TELEGRAM_BOT_TOKEN", TELEGRAM_BOT_TOKEN)
    chat_id = load_secret("TELEGRAM_CHAT_ID", TELEGRAM_CHAT_ID)
    return token, chat_id
