"""Generate BOTH Edge-AI Datasets for NEXTRONIC Cerebral Palsy AAC Platform:
  1) Biometric & Motion Safety Dataset (MPU6050/6500 + MAX30100/102, 6 Classes)
  2) Eye-Gaze Zone & Blink Point Classifier Dataset (Iris + EAR + Blink Dynamics, 12 Classes)
"""
import argparse
import csv
import json
import math
import random
from datetime import datetime, timedelta

import config as cfg

# ============================================================================
# DATASET A: BIOMETRIC & MOTION SAFETY (MPU6050 + MAX30100/102 — 6 CLASSES)
# ============================================================================
SENSOR_HEADERS = [
    "timestamp", "state_id", "state_name", "binary_alert", "alert_level",
    "gyro_rms_dps", "gyro_hp_rms_dps", "dyn_accel_rms_g",
    "dominant_freq_hz", "tremor_band_ratio", "bpm", "spo2_pct",
]

SENSOR_STATES = [
    (
        0, "CALM_REST", 0, 0, "Calm & Steady Rest",
        (0.15, 4.5), (0.08, 2.0), (0.003, 0.035), (0.2, 2.8), (0.05, 0.30), (62.0, 92.0), (96.0, 99.8),
        "Patient posture and resting vitals are calm and stable.",
    ),
    (
        1, "NORMAL_HEAD_MOVE", 0, 0, "Normal Voluntary Movement",
        (12.0, 48.0), (1.8, 7.5), (0.06, 0.24), (0.4, 2.4), (0.06, 0.32), (65.0, 98.0), (95.5, 99.6),
        "Smooth intentional head/body adjustment (low frequency 0.4-2.4 Hz).",
    ),
    (
        2, "SPASTIC_TREMOR_MILD", 1, 1, "Mild Spastic Tremor",
        (14.0, 44.0), (9.5, 28.0), (0.08, 0.28), (3.5, 9.5), (0.48, 0.85), (84.0, 118.0), (94.5, 99.2),
        "Repetitive 3.5-9.5 Hz tremor oscillation detected. Monitor comfort and switch to Blink Mode if needed.",
    ),
    (
        3, "SUDDEN_JERK_FALL", 1, 2, "Sudden Jerk / Fall Impact",
        (95.0, 240.0), (55.0, 160.0), (0.45, 1.45), (1.5, 11.0), (0.30, 0.78), (92.0, 138.0), (93.0, 99.0),
        "ALERT: High angular velocity & dynamic acceleration spike (>0.45 g). Check patient immediately!",
    ),
    (
        4, "ELEVATED_HEART_RATE", 1, 1, "Elevated Pulse (MAX)",
        (0.3, 12.0), (0.2, 4.5), (0.005, 0.08), (0.3, 3.2), (0.08, 0.35), (112.0, 152.0), (93.0, 98.8),
        "Experimental optical pulse estimate elevated (>112 BPM) while motion is calm. Check comfort/hydration.",
    ),
    (
        5, "CRITICAL_DISTRESS", 1, 2, "Critical Spasm + High Pulse",
        (65.0, 185.0), (42.0, 125.0), (0.38, 1.15), (4.2, 12.0), (0.60, 0.96), (126.0, 174.0), (88.5, 96.5),
        "CRITICAL ALERT: Severe rapid oscillation combined with elevated pulse. Trigger caregiver Telegram SOS!",
    ),
]

# ============================================================================
# DATASET B: EYE-GAZE ZONE & BLINK POINT CLASSIFIER (12 CLASSES)
# Features match exact BlazeFace/FaceMesh normalized eye landmarks + EAR
# ============================================================================
GAZE_HEADERS = [
    "timestamp", "state_id", "state_name", "is_blink_event",
    "eye1_h", "eye1_v", "eye2_h", "eye2_v",
    "ear_avg", "ear_ratio_to_base", "blink_duration_s", "gaze_velocity", "iris_stability",
]

# 9 Gaze Card Zones (3x3 grid centers in iris feature space) + 3 Blink/Rest states
ZONE_CENTERS = [
    (0, "ZONE_0_TOP_LEFT",      0.28, 0.30),
    (1, "ZONE_1_TOP_CENTER",    0.50, 0.30),
    (2, "ZONE_2_TOP_RIGHT",     0.72, 0.30),
    (3, "ZONE_3_MID_LEFT",      0.28, 0.50),
    (4, "ZONE_4_MID_CENTER",    0.50, 0.50),
    (5, "ZONE_5_MID_RIGHT",     0.72, 0.50),
    (6, "ZONE_6_BOT_LEFT",      0.28, 0.70),
    (7, "ZONE_7_BOT_CENTER",    0.50, 0.70),
    (8, "ZONE_8_BOT_RIGHT",     0.72, 0.70),
]

BLINK_STATES = [
    (9,  "SINGLE_BLINK_NAV",   1),
    (10, "DOUBLE_BLINK_OK",    1),
    (11, "EYES_CLOSED_REST",   1),
]


def clamp(v, lo, hi):
    return lo if v < lo else (hi if v > hi else v)


def draw(rng, lo, hi, abs_lo, abs_hi):
    if rng.random() < 0.85:
        v = rng.uniform(lo, hi)
    else:
        v = rng.gauss(0.5 * (lo + hi), max(0.01, 0.36 * (hi - lo)))
    return clamp(v, abs_lo, abs_hi)


def build_sensor_dataset(per_class: int, rng: random.Random):
    meta = {}
    for s in SENSOR_STATES:
        meta[str(s[0])] = {
            "state_id": s[0],
            "state_name": s[1],
            "binary_alert": s[2],
            "alert_level": s[3],
            "display_name": s[4],
            "gyro_range": list(s[5]),
            "hp_range": list(s[6]),
            "accel_range": list(s[7]),
            "freq_range": list(s[8]),
            "tremor_range": list(s[9]),
            "bpm_range": list(s[10]),
            "spo2_range": list(s[11]),
            "advice": s[12],
        }
    cfg.SENSOR_META_PATH.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    t0 = datetime(2026, 12, 23, 0, 0, 0)
    tick = 0
    with cfg.SENSOR_DATASET_CSV.open("w", encoding="utf-8", newline="", buffering=1024 * 1024) as f:
        w = csv.writer(f)
        w.writerow(SENSOR_HEADERS)
        for s in SENSOR_STATES:
            sid, sname, balert, alvl, _, gr, hpr, ar, fr, tr, br, sr, _ = s
            for _ in range(per_class):
                g = round(draw(rng, gr[0], gr[1], 0.05, 280.0), 3)
                hp = round(draw(rng, hpr[0], hpr[1], 0.03, 200.0), 3)
                if hp > g:
                    hp = round(g * rng.uniform(0.55, 0.92), 3)
                a = round(draw(rng, ar[0], ar[1], 0.001, 2.0), 4)
                fq = round(draw(rng, fr[0], fr[1], 0.1, 15.0), 2)
                tr_v = round(draw(rng, tr[0], tr[1], 0.0, 0.99), 3)
                bpm = round(draw(rng, br[0], br[1], 48.0, 185.0), 1)
                spo2 = round(draw(rng, sr[0], sr[1], 86.0, 100.0), 1)
                ts = (t0 + timedelta(milliseconds=tick * 200)).isoformat(timespec="milliseconds")
                tick += 1
                w.writerow([ts, sid, sname, balert, alvl, g, hp, a, fq, tr_v, bpm, spo2])
    print(f"[OK] Sensor Dataset: {cfg.SENSOR_DATASET_CSV} ({tick:,} rows, {len(SENSOR_STATES)} classes)")


def build_gaze_dataset(per_class: int, rng: random.Random):
    meta = {}
    for zid, zname, hx, hy in ZONE_CENTERS:
        meta[str(zid)] = {
            "state_id": zid, "state_name": zname, "is_blink_event": 0,
            "grid_row": zid // 3, "grid_col": zid % 3,
            "center_h": hx, "center_v": hy,
        }
    for bid, bname, isb in BLINK_STATES:
        meta[str(bid)] = {"state_id": bid, "state_name": bname, "is_blink_event": isb}
    cfg.GAZE_META_PATH.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    t0 = datetime(2026, 12, 23, 0, 0, 0)
    tick = 0
    with cfg.GAZE_DATASET_CSV.open("w", encoding="utf-8", newline="", buffering=1024 * 1024) as f:
        w = csv.writer(f)
        w.writerow(GAZE_HEADERS)

        # 9 Gaze fixation zones (realistic binocular correlation + mild involuntary tremor noise)
        for zid, zname, ch, cv in ZONE_CENTERS:
            for _ in range(per_class):
                h_shift = rng.gauss(0.0, 0.048)
                v_shift = rng.gauss(0.0, 0.050)
                e1h = round(clamp(ch + h_shift + rng.gauss(0.0, 0.015), 0.05, 0.95), 4)
                e1v = round(clamp(cv + v_shift + rng.gauss(0.0, 0.015), 0.05, 0.95), 4)
                e2h = round(clamp(ch + h_shift + rng.gauss(0.0, 0.015), 0.05, 0.95), 4)
                e2v = round(clamp(cv + v_shift + rng.gauss(0.0, 0.015), 0.05, 0.95), 4)
                ear = round(clamp(rng.gauss(0.285, 0.028), 0.21, 0.39), 4)
                ear_rat = round(clamp(ear / 0.29 + rng.gauss(0.0, 0.03), 0.76, 1.18), 4)
                b_dur = round(clamp(abs(rng.gauss(0.0, 0.012)), 0.0, 0.04), 4)
                vel = round(clamp(abs(rng.gauss(0.035, 0.025)), 0.002, 0.22), 4)
                stab = round(clamp(rng.gauss(0.90, 0.06), 0.62, 1.0), 4)
                ts = (t0 + timedelta(milliseconds=tick * 100)).isoformat(timespec="milliseconds")
                tick += 1
                w.writerow([ts, zid, zname, 0, e1h, e1v, e2h, e2v, ear, ear_rat, b_dur, vel, stab])

        # 3 Blink & Rest states (distinguished by EAR drop, blink duration & inter-blink cadence)
        for bid, bname, isb in BLINK_STATES:
            for _ in range(per_class):
                ch = rng.uniform(0.22, 0.78)
                cv = rng.uniform(0.25, 0.75)
                e1h = round(clamp(ch + rng.gauss(0.0, 0.03), 0.05, 0.95), 4)
                e1v = round(clamp(cv + rng.gauss(0.0, 0.04), 0.05, 0.95), 4)
                e2h = round(clamp(ch + rng.gauss(0.0, 0.03), 0.05, 0.95), 4)
                e2v = round(clamp(cv + rng.gauss(0.0, 0.04), 0.05, 0.95), 4)
                if bid == 9:  # SINGLE_BLINK_NAV
                    ear = round(clamp(rng.gauss(0.135, 0.024), 0.06, 0.20), 4)
                    ear_rat = round(clamp(rng.gauss(0.47, 0.08), 0.22, 0.67), 4)
                    b_dur = round(clamp(rng.uniform(0.08, 0.34) + rng.gauss(0.0, 0.02), 0.055, 0.42), 4)
                    vel = round(clamp(rng.gauss(0.16, 0.05), 0.05, 0.40), 4)
                    stab = round(clamp(rng.gauss(0.66, 0.09), 0.35, 0.88), 4)
                elif bid == 10:  # DOUBLE_BLINK_OK
                    ear = round(clamp(rng.gauss(0.125, 0.022), 0.05, 0.19), 4)
                    ear_rat = round(clamp(rng.gauss(0.43, 0.08), 0.20, 0.65), 4)
                    b_dur = round(clamp(rng.uniform(0.36, 0.72) + rng.gauss(0.0, 0.03), 0.28, 0.85), 4)
                    vel = round(clamp(rng.gauss(0.34, 0.07), 0.16, 0.62), 4)
                    stab = round(clamp(rng.gauss(0.48, 0.10), 0.18, 0.75), 4)
                else:  # EYES_CLOSED_REST (prolonged eye closure > 0.9s)
                    ear = round(clamp(rng.gauss(0.095, 0.022), 0.04, 0.16), 4)
                    ear_rat = round(clamp(rng.gauss(0.33, 0.07), 0.14, 0.54), 4)
                    b_dur = round(clamp(rng.uniform(0.95, 3.20), 0.80, 4.00), 4)
                    vel = round(clamp(rng.gauss(0.04, 0.025), 0.005, 0.16), 4)
                    stab = round(clamp(rng.gauss(0.84, 0.08), 0.55, 0.99), 4)
                ts = (t0 + timedelta(milliseconds=tick * 100)).isoformat(timespec="milliseconds")
                tick += 1
                w.writerow([ts, bid, bname, isb, e1h, e1v, e2h, e2v, ear, ear_rat, b_dur, vel, stab])

    print(f"[OK] Gaze/Blink Dataset: {cfg.GAZE_DATASET_CSV} ({tick:,} rows, {len(ZONE_CENTERS)+len(BLINK_STATES)} classes)")


def main():
    ap = argparse.ArgumentParser(description="NEXTRONIC Dual AI Dataset Generator (Sensors + Eye-Gaze/Blink)")
    ap.add_argument("--sensor-per-class", type=int, default=12000, help="Rows per biometric state (12000 x 6 = 72,000)")
    ap.add_argument("--gaze-per-class", type=int, default=6000, help="Rows per gaze/blink state (6000 x 12 = 72,000)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    build_sensor_dataset(args.sensor_per_class, rng)
    build_gaze_dataset(args.gaze_per_class, rng)


if __name__ == "__main__":
    main()
