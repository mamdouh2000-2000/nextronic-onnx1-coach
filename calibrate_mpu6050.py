import csv
import json
import math
import os
import time
import numpy as np

from mpu6050 import MPU6050, KEYS

N = 1000
EXPECTED = {
    "ax": 0.0, "ay": 0.0, "az":- 1.0,
    "gx": 0.0, "gy": 0.0, "gz": 0.0
}

os.makedirs("data", exist_ok=True)

def collect(sensor, n):
    rows = {k: [] for k in KEYS}
    for _ in range(n):
        r = sensor.read_uncalibrated()
        for k in KEYS:
            rows[k].append(r[k])
        time.sleep(0.01)
    return {k: np.array(v) for k, v in rows.items()}

sensor = MPU6050()

try:
    input("Place sensor FLAT, Z UP, still. Press Enter...")
    before = collect(sensor, N)

    offsets = {
        k: float(before[k].mean() - EXPECTED[k])
        for k in KEYS
    }

    sensor.offsets.update(offsets)

    with open("data/mpu6050_offsets.json", "w") as f:
        json.dump({"offsets": offsets}, f, indent=2)

    input("Keep sensor still. Press Enter for AFTER...")
    after = collect(sensor, N)

    with open("data/mpu6050_before_after.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["axis", "expected", "before_mean",
                    "before_std", "offset", "after_mean", "after_std"])

        for k in KEYS:
            w.writerow([
                k, EXPECTED[k],
                round(before[k].mean(), 5),
                round(before[k].std(), 5),
                round(offsets[k], 5),
                round(after[k].mean() - offsets[k], 5),
                round(after[k].std(), 5)
            ])

    print("\nCalibration completed!")
    print("Offsets:", offsets)
    print("Results saved in data/")

finally:
    sensor.close()

