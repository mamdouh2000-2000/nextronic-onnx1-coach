import ast
import configparser
import json
import math
import threading
import time
import urllib.request
from pathlib import Path

import numpy as np
from smbus2 import SMBus, i2c_msg

SOURCE = Path("nex_gaze_system.py")
TELEGRAM_CONFIG = Path.home() / ".config/nextronic/telegram.ini"

class TestVoice:
    def submit(self, text, kind="sensor"):
        print("[TEST] Voice playback skipped.")
        return True

namespace = {
    "np": np,
    "math": math,
    "time": time,
    "threading": threading,
    "SMBus": SMBus,
    "i2c_msg": i2c_msg,
    "configparser": configparser,
    "json": json,
    "urllib": urllib,
    "Path": Path,
    "TELEGRAM_CONFIG": TELEGRAM_CONFIG,
    "speaking": False,
    "message_text": "",
    "return_deadline": None,
    "first_blink_time": None,
    "voice_engine": TestVoice(),
}

tree = ast.parse(SOURCE.read_text(encoding="utf-8"))

wanted = {
    "SensorMonitor",
    "_telegram_send_worker",
    "send_telegram_notification",
    "on_sensor_alert",
}

nodes = [
    node for node in tree.body
    if isinstance(node, (ast.ClassDef, ast.FunctionDef))
    and node.name in wanted
]

found = {node.name for node in nodes}
if found != wanted:
    raise RuntimeError(f"Missing functions/classes: {wanted - found}")

module = ast.Module(body=nodes, type_ignores=[])
exec(compile(module, str(SOURCE), "exec"), namespace)

SensorMonitor = namespace["SensorMonitor"]

# Temporary test settings. The original source file is not modified.
SensorMonitor.TILT_THRESHOLD_DEG = 45.0
SensorMonitor.TILT_HOLD_SECONDS = 2.0

monitor = SensorMonitor(namespace["on_sensor_alert"])

print("\nNEXTRONIC MPU + TELEGRAM ISOLATED TEST")
print("1. Hold the device still during startup calibration.")
print("2. After calibration, tilt it around 60-90 degrees.")
print("3. Keep that tilt for approximately 8 seconds.")
print("4. Check Telegram for the movement alert.")
print("5. Return it to the original position and hold it still for 3 seconds.")
print("\nPress Ctrl+C to stop.\n")

monitor.start()

try:
    last_status = None
    while monitor.thread and monitor.thread.is_alive():
        status = monitor.get_status()
        if status != last_status:
            print("[MPU STATUS]", status)
            last_status = status
        time.sleep(0.5)

except KeyboardInterrupt:
    print("\nStopping isolated test...")

finally:
    monitor.stop()
    print("Test stopped.")
