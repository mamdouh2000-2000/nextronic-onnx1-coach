"""Background I2C MPU6050/6500 + Optional MAX30100/102 Biometric Safety Engine (with Dynamic MAX Toggle)."""
from __future__ import annotations

import json
import math
import random
import threading
import time
from collections import deque
from datetime import datetime
from typing import Any

import joblib
import numpy as np

import config as cfg

try:
    from smbus2 import SMBus
except Exception:
    SMBus = None


def _ppg_sample(phase: float) -> float:
    p = phase % 1.0
    sys_w = 1.00 * math.exp(-((p - 0.18) / 0.055) ** 2)
    dia_w = 0.36 * math.exp(-((p - 0.44) / 0.095) ** 2)
    dip = -0.10 * math.exp(-((p - 0.08) / 0.030) ** 2)
    return round((sys_w + dia_w + dip - 0.18) * 32.0, 2)


class SensorSafetyEngine:
    """Monitors MPU6050 motion + optional MAX30100/102 pulse with live web toggle (`has_max_sensor`)."""

    def __init__(self, enable_sensors: bool = True):
        self.enable_sensors = enable_sensors
        self.lock = threading.RLock()
        self.running = False
        self._thread = None
        self._i2c_thread = None

        saved = cfg.load_saved_config()
        self.has_max_sensor = bool(saved.get("has_max_sensor", cfg.DEFAULT_HAS_MAX_SENSOR))

        # ML Model
        self.model = None
        self.fast_fn = None
        self.meta = {}
        self.last_inference_ms = 0.0

        # Hardware Presence
        self.mpu_online = False
        self.max_online = False
        self.max_chip = "AUTO"
        self.finger_present = False
        self.mpu_win = deque(maxlen=150)
        self.ppg_wave = deque(maxlen=120)
        self.live_ir = 0
        self.live_red = 0
        self.live_bpm = None
        self.live_spo2 = None
        self.cal_requested = threading.Event()

        # Simulation & Manual Lab
        self.current_state_id = 0
        self.sim_state_id = None
        self.sim_until = 0.0
        self.manual_override = None
        self.sim_rng = random.Random()
        self.latest_snapshot: dict[str, Any] = {}
        self.on_safety_alert = None  # (snap, source)

    def load_artifacts(self):
        if cfg.SENSOR_META_PATH.exists():
            self.meta = json.loads(cfg.SENSOR_META_PATH.read_text(encoding="utf-8"))
        else:
            raise FileNotFoundError(f"Missing {cfg.SENSOR_META_PATH}. Run: python3 generate_datasets.py")
        if cfg.SENSOR_MODEL_PATH.exists():
            bundle = joblib.load(cfg.SENSOR_MODEL_PATH)
            self.model = bundle["model"]
            if cfg.FAST_FOREST_SENSORS_PY.is_file():
                try:
                    ns = {}
                    exec(compile(cfg.FAST_FOREST_SENSORS_PY.read_text(encoding="utf-8"), str(cfg.FAST_FOREST_SENSORS_PY), "exec"), ns)
                    self.fast_fn = ns["fast_predict_proba"]
                    print(f"[OK] Loaded Compiled Sensor Fast-Forest ({cfg.FAST_FOREST_SENSORS_PY.name})", flush=True)
                except Exception as exc:
                    print(f"[WARN] Sensor Fast-Forest skipped: {exc}", flush=True)
        else:
            raise FileNotFoundError(f"Missing {cfg.SENSOR_MODEL_PATH}. Run: python3 train_models.py")

    def set_has_max_sensor(self, enabled: bool) -> dict[str, Any]:
        with self.lock:
            self.has_max_sensor = bool(enabled)
            cfg.save_runtime_config({"has_max_sensor": self.has_max_sensor})
            if not self.has_max_sensor and self.sim_state_id == 4:
                self.sim_state_id = None
        snap = self.step_once()
        return {"ok": True, "has_max_sensor": self.has_max_sensor, "snapshot": snap}

    def _predict_probs(self, x_vals: tuple[float, ...]) -> tuple[list[float], float]:
        t0 = time.perf_counter()
        if self.fast_fn is not None:
            probs = list(self.fast_fn(x_vals))
        else:
            probs = [float(p) for p in self.model.predict_proba(np.array([x_vals], dtype=np.float32))[0]]
        lat_ms = round((time.perf_counter() - t0) * 1000.0, 4)
        self.last_inference_ms = lat_ms
        return probs, lat_ms

    @staticmethod
    def _s16(hi: int, lo: int) -> int:
        v = (hi << 8) | lo
        return v - 65536 if v >= 32768 else v

    def _i2c_loop(self):
        if SMBus is None or not self.enable_sensors:
            return
        bus = None; last_probe = 0.0; bias = np.zeros(3)
        ppg_base = None; ppg_sm = 0.0; ppg_env = 0.0
        p2 = p1 = 0.0; ppg_idx = 0; last_pk = None
        rr_ms = deque(maxlen=8); ir_buf = deque(maxlen=150); red_buf = deque(maxlen=150)

        def probe_mpu():
            try:
                who = bus.read_byte_data(cfg.MPU_ADDR, 0x75)
                if who not in (0x68, 0x69, 0x70, 0x71, 0x73):
                    return False
                bus.write_byte_data(cfg.MPU_ADDR, 0x6B, 0x01); time.sleep(0.02)
                bus.write_byte_data(cfg.MPU_ADDR, 0x1A, 0x03)
                bus.write_byte_data(cfg.MPU_ADDR, 0x19, 0x13)
                bus.write_byte_data(cfg.MPU_ADDR, 0x1B, 0x00)
                bus.write_byte_data(cfg.MPU_ADDR, 0x1C, 0x00)
                return True
            except Exception:
                return False

        def probe_max():
            try:
                pid = bus.read_byte_data(cfg.MAX_ADDR, 0xFF)
                if pid == 0x11:
                    bus.write_byte_data(cfg.MAX_ADDR, 0x06, 0x40); time.sleep(0.06)
                    for r in (0x01, 0x02, 0x03, 0x04): bus.write_byte_data(cfg.MAX_ADDR, r, 0)
                    bus.write_byte_data(cfg.MAX_ADDR, 0x07, 0x43)
                    bus.write_byte_data(cfg.MAX_ADDR, 0x09, 0x24)
                    bus.write_byte_data(cfg.MAX_ADDR, 0x06, 0x03)
                    self.max_chip = "MAX30100"; return True
                if pid == 0x15:
                    bus.write_byte_data(cfg.MAX_ADDR, 0x09, 0x40); time.sleep(0.06)
                    for r in (0x04, 0x05, 0x06): bus.write_byte_data(cfg.MAX_ADDR, r, 0)
                    bus.write_byte_data(cfg.MAX_ADDR, 0x08, 0x4F)
                    bus.write_byte_data(cfg.MAX_ADDR, 0x0A, 0x27)
                    bus.write_byte_data(cfg.MAX_ADDR, 0x0C, 0x24)
                    bus.write_byte_data(cfg.MAX_ADDR, 0x0D, 0x24)
                    bus.write_byte_data(cfg.MAX_ADDR, 0x09, 0x03)
                    self.max_chip = "MAX30102"; return True
            except Exception:
                pass
            return False

        def read_mpu(b):
            raw = bus.read_i2c_block_data(cfg.MPU_ADDR, 0x3B, 14)
            vals = [self._s16(raw[i], raw[i + 1]) for i in (0, 2, 4, 6, 8, 10, 12)]
            return np.array([v / 16384.0 for v in vals[:3]], dtype=np.float64), np.array([v / 131.0 for v in vals[4:7]], dtype=np.float64) - b

        def cal_mpu():
            nonlocal bias
            gs = []
            for _ in range(80):
                try: _, g = read_mpu(np.zeros(3)); gs.append(g)
                except OSError: break
                time.sleep(0.015)
            if len(gs) >= 30:
                bias = np.mean(np.vstack(gs), axis=0)

        while self.running:
            try:
                if bus is None:
                    bus = SMBus(cfg.I2C_BUS); last_probe = 0.0
                now = time.monotonic()
                if self.cal_requested.is_set():
                    self.cal_requested.clear()
                    if self.mpu_online: cal_mpu()
                if now - last_probe >= 3.0:
                    last_probe = now
                    if not self.mpu_online:
                        self.mpu_online = probe_mpu()
                        if self.mpu_online: cal_mpu()
                    if self.has_max_sensor and not self.max_online:
                        self.max_online = probe_max()
                if self.mpu_online:
                    try:
                        a, g = read_mpu(bias)
                        with self.lock: self.mpu_win.append((now, a, g))
                    except OSError:
                        self.mpu_online = False
                if self.has_max_sensor and self.max_online:
                    try:
                        samples = []
                        if self.max_chip == "MAX30100":
                            wr = bus.read_byte_data(cfg.MAX_ADDR, 0x02) & 0x0F
                            rd = bus.read_byte_data(cfg.MAX_ADDR, 0x04) & 0x0F
                            n = (wr - rd) & 0x0F
                            for _ in range(min(n, 6)):
                                d = bus.read_i2c_block_data(cfg.MAX_ADDR, 0x05, 4)
                                samples.append((((d[2] << 8) | d[3]), ((d[0] << 8) | d[1]), 50.0))
                        else:
                            wr = bus.read_byte_data(cfg.MAX_ADDR, 0x04) & 0x1F
                            rd = bus.read_byte_data(cfg.MAX_ADDR, 0x06) & 0x1F
                            n = (wr - rd) & 0x1F
                            for _ in range(min(n, 8)):
                                d = bus.read_i2c_block_data(cfg.MAX_ADDR, 0x07, 6)
                                red = ((d[0] & 0x03) << 16) | (d[1] << 8) | d[2]
                                ir = ((d[3] & 0x03) << 16) | (d[4] << 8) | d[5]
                                samples.append((red, ir, 100.0))
                        for red, ir, fs_p in samples:
                            self.live_red, self.live_ir = int(red), int(ir)
                            ir_buf.append(ir); red_buf.append(red); ppg_idx += 1
                            if ppg_base is None: ppg_base = float(ir); continue
                            ppg_base += 0.02 * (ir - ppg_base)
                            ppg_sm = 0.25 * (ir - ppg_base) + 0.75 * ppg_sm
                            ppg_env += 0.04 * (abs(ppg_sm) - ppg_env)
                            self.ppg_wave.append(round(max(-34.0, min(34.0, ppg_sm / max(12.0, ppg_env) * 24.0)), 2))
                            ok = (ir > cfg.MAX30100_IR_THRESH) if self.max_chip == "MAX30100" else (ir > cfg.MAX30102_IR_THRESH and red > cfg.MAX30102_RED_THRESH)
                            self.finger_present = bool(ok)
                            if not ok: self.live_bpm = None; self.live_spo2 = None; continue
                            if ppg_idx > 40 and p2 < p1 and p1 >= ppg_sm and p1 > max(6.0, ppg_env * 0.50):
                                if last_pk is None or (ppg_idx - last_pk) >= int(fs_p * 0.34):
                                    if last_pk is not None:
                                        dt_s = (ppg_idx - last_pk) / fs_p
                                        if 42.0 <= 60.0 / dt_s <= 190.0: rr_ms.append(dt_s * 1000.0)
                                    last_pk = ppg_idx
                            p2, p1 = p1, ppg_sm
                            if len(rr_ms) >= 3:
                                bpms = 60000.0 / np.array(rr_ms, dtype=np.float64)
                                if float(np.std(bpms) / (np.mean(bpms) + 1e-6)) <= 0.28:
                                    self.live_bpm = round(float(np.median(bpms)), 1)
                            if len(ir_buf) >= 50:
                                ia, ra = np.array(list(ir_buf)[-100:], dtype=np.float64), np.array(list(red_buf)[-100:], dtype=np.float64)
                                iac, rac = float(np.std(ia)), float(np.std(ra))
                                if iac > 1.0 and rac > 0.5:
                                    rv = (rac / (float(np.mean(ra)) + 1e-6)) / (iac / (float(np.mean(ia)) + 1e-6))
                                    self.live_spo2 = round(float(max(88.0, min(100.0, 108.0 - 18.0 * rv))), 1)
                    except OSError:
                        self.max_online = False; self.finger_present = False
                time.sleep(cfg.SENSOR_PERIOD)
            except OSError:
                if bus is not None:
                    try: bus.close()
                    except Exception: pass
                    bus = None
                time.sleep(2.5)
            except Exception:
                time.sleep(0.5)

    def _compute_mpu_feats(self):
        if len(self.mpu_win) < 25:
            return 0.6, 0.3, 0.012, 0.8, 0.14
        t = np.array([r[0] for r in self.mpu_win], dtype=np.float64)
        a = np.vstack([r[1] for r in self.mpu_win])
        g = np.vstack([r[2] for r in self.mpu_win])
        fs = max(10.0, len(t) / max(0.2, float(t[-1] - t[0])))
        dyn_a = a - np.mean(a, axis=0, keepdims=True)
        alpha = math.exp(-2.0 * math.pi * 2.0 / fs)
        lp = np.zeros_like(g); lp[0] = g[0]
        for i in range(1, len(g)):
            lp[i] = alpha * lp[i - 1] + (1.0 - alpha) * g[i]
        hp = g - lp
        gm = np.linalg.norm(g, axis=1); dm = np.linalg.norm(dyn_a, axis=1); hm = np.linalg.norm(hp, axis=1)
        ax = int(np.argmax(np.var(g, axis=0)))
        sig = g[:, ax] - float(np.mean(g[:, ax]))
        spec = np.abs(np.fft.rfft(sig * np.hanning(len(sig)))) ** 2
        freqs = np.fft.rfftfreq(len(sig), d=1.0 / fs)
        tp = float(np.sum(spec[1:])) + 1e-9
        tm = (freqs >= 3.0) & (freqs <= 12.0)
        t_rat = float(min(1.0, max(0.0, np.sum(spec[tm]) / tp)))
        dom_f = float(freqs[tm][int(np.argmax(spec[tm]))]) if (np.any(tm) and t_rat > 0.25) else (float(freqs[1:][int(np.argmax(spec[1:]))]) if len(freqs) > 1 else 0.0)
        return round(float(np.sqrt(np.mean(gm ** 2))), 2), round(float(np.sqrt(np.mean(hm ** 2))), 2), round(float(np.sqrt(np.mean(dm ** 2))), 4), round(dom_f, 2), round(t_rat, 3)

    def _draw_sim(self, sid: int):
        info = self.meta[str(sid)]
        def mid(pair, dec=2):
            lo, hi = pair; sp = hi - lo
            return round(self.sim_rng.uniform(lo + 0.24 * sp, hi - 0.24 * sp), dec)
        g = mid(info["gyro_range"], 2)
        hp = min(g * 0.9, mid(info["hp_range"], 2))
        a = mid(info["accel_range"], 4)
        f = mid(info["freq_range"], 2)
        tr = mid(info["tremor_range"], 3)
        bpm = mid(info["bpm_range"], 1) if self.has_max_sensor else 75.0
        spo2 = mid(info["spo2_range"], 1) if self.has_max_sensor else 98.0
        return g, hp, a, f, tr, bpm, spo2

    def list_states(self):
        return [
            {
                "state_id": int(k), "state_name": v["state_name"], "display_name": v["display_name"],
                "alert_level": v["alert_level"], "advice": v["advice"],
                "requires_max": int(k) == 4,
            }
            for k, v in sorted(self.meta.items(), key=lambda kv: int(kv[0]))
        ]

    def evaluate_manual(self, p: dict) -> dict:
        bpm = float(p.get("bpm", 75.0)) if self.has_max_sensor else 75.0
        spo2 = float(p.get("spo2_pct", 98.0)) if self.has_max_sensor else 98.0
        x = (
            float(p.get("gyro_rms_dps", 1.0)), float(p.get("gyro_hp_rms_dps", 0.4)),
            float(p.get("dyn_accel_rms_g", 0.015)), float(p.get("dominant_freq_hz", 1.0)),
            float(p.get("tremor_band_ratio", 0.15)), bpm, spo2,
        )
        probs, ms = self._predict_probs(x)
        sid = int(np.argmax(probs))
        info = self.meta[str(sid)]
        return {
            "ok": True, "state_id": sid, "state_name": info["state_name"],
            "display_name": info["display_name"], "confidence": round(float(probs[sid]), 4),
            "inference_ms": ms, "alert_level": info["alert_level"], "advice": info["advice"],
            "class_probabilities": {self.meta[str(i)]["state_name"]: round(float(probs[i]) * 100.0, 1) for i in range(len(probs))},
        }

    def start_simulation(self, sid: int, duration_s: int = 45) -> dict:
        sid = int(sid)
        if str(sid) not in self.meta:
            return {"ok": False, "error": "Invalid state ID"}
        with self.lock:
            self.manual_override = None
            self.sim_state_id = sid
            self.sim_until = time.monotonic() + max(10, min(180, int(duration_s)))
        snap = self.step_once(force_emit=True)
        return {"ok": True, "snapshot": snap}

    def stop_simulation(self) -> dict:
        with self.lock:
            self.sim_state_id = None; self.sim_until = 0.0; self.manual_override = None
        return {"ok": True, "snapshot": self.step_once()}

    def inject_manual(self, p: dict, duration_s: int = 45) -> dict:
        with self.lock:
            self.sim_state_id = None
            self.manual_override = {
                "gyro_rms_dps": float(p.get("gyro_rms_dps", 1.0)),
                "gyro_hp_rms_dps": float(p.get("gyro_hp_rms_dps", 0.4)),
                "dyn_accel_rms_g": float(p.get("dyn_accel_rms_g", 0.015)),
                "dominant_freq_hz": float(p.get("dominant_freq_hz", 1.0)),
                "tremor_band_ratio": float(p.get("tremor_band_ratio", 0.15)),
                "bpm": float(p.get("bpm", 75.0)) if self.has_max_sensor else 75.0,
                "spo2_pct": float(p.get("spo2_pct", 98.0)) if self.has_max_sensor else 98.0,
                "until": time.monotonic() + max(10, min(180, int(duration_s))),
            }
        return {"ok": True, "snapshot": self.step_once(force_emit=True)}

    def step_once(self, force_emit: bool = False) -> dict:
        now = time.monotonic()
        alert_snap = None; src = "LIVE"
        with self.lock:
            if self.sim_state_id is not None and now >= self.sim_until:
                self.sim_state_id = None
            if self.manual_override is not None and now >= self.manual_override["until"]:
                self.manual_override = None

            override = self.sim_state_id is not None or self.manual_override is not None
            if self.manual_override is not None:
                m = self.manual_override; src = "MANUAL"
                x = (m["gyro_rms_dps"], m["gyro_hp_rms_dps"], m["dyn_accel_rms_g"], m["dominant_freq_hz"], m["tremor_band_ratio"], m["bpm"], m["spo2_pct"])
            elif self.sim_state_id is not None:
                src = "SIMULATION"; x = self._draw_sim(self.sim_state_id)
            else:
                g, hp, a, f, tr = self._compute_mpu_feats()
                bpm = float(self.live_bpm) if (self.has_max_sensor and self.finger_present and self.live_bpm) else 75.0
                spo2 = float(self.live_spo2) if (self.has_max_sensor and self.finger_present and self.live_spo2) else 98.0
                x = (g, hp, a, f, tr, bpm, spo2)

            probs, ms = self._predict_probs(x)
            # If MAX is disabled, zero-out MAX-only state 4 cleanly
            if not self.has_max_sensor:
                probs[4] = 0.0
                s_p = sum(probs) or 1.0
                probs = [v / s_p for v in probs]
            prev = self.current_state_id
            sid = int(np.argmax(probs))
            self.current_state_id = sid
            info = self.meta[str(sid)]

            # Hospital PPG trace ONLY populated when has_max_sensor is True
            if self.has_max_sensor:
                if (not override) and self.max_online and self.finger_present and len(self.ppg_wave) >= 12:
                    ppg_trace = list(self.ppg_wave)[-25:]; ppg_mode = "LIVE_OPTICAL"
                elif override:
                    f_hz = max(0.65, min(3.2, x[5] / 60.0))
                    ppg_trace = [_ppg_sample((now - (24 - i) * 0.02) * f_hz) for i in range(25)]; ppg_mode = "SIMULATED"
                elif self.max_online and not self.finger_present:
                    ppg_trace = [round(random.uniform(-0.8, 0.8), 2) for _ in range(25)]; ppg_mode = "NO_FINGER"
                else:
                    f_hz = max(0.65, min(3.2, x[5] / 60.0))
                    ppg_trace = [_ppg_sample((now - (24 - i) * 0.02) * f_hz) for i in range(25)]; ppg_mode = "BASELINE"
            else:
                ppg_trace = []; ppg_mode = "DISABLED"

            snap = {
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "has_max_sensor": self.has_max_sensor,
                "mpu_online": self.mpu_online,
                "max_online": self.max_online if self.has_max_sensor else False,
                "max_chip": self.max_chip if self.has_max_sensor else "DISABLED",
                "finger_present": self.finger_present if self.has_max_sensor else False,
                "state_id": sid, "state_name": info["state_name"], "display_name": info["display_name"],
                "alert_level": info["alert_level"], "is_alert": info["alert_level"] >= 1,
                "confidence": round(float(probs[sid]), 4), "inference_ms": ms, "advice": info["advice"],
                "class_probabilities": {self.meta[str(i)]["state_name"]: round(float(probs[i]) * 100.0, 1) for i in range(len(probs))},
                "gyro_rms_dps": round(x[0], 2), "gyro_hp_rms_dps": round(x[1], 2),
                "dyn_accel_rms_g": round(x[2], 4), "dominant_freq_hz": round(x[3], 2),
                "tremor_band_ratio": round(x[4], 3),
                "bpm": round(x[5], 1) if self.has_max_sensor else None,
                "spo2_pct": round(x[6], 1) if self.has_max_sensor else None,
                "ir_raw": int(self.live_ir) if self.has_max_sensor else 0,
                "red_raw": int(self.live_red) if self.has_max_sensor else 0,
                "ppg_trace": ppg_trace, "ppg_mode": ppg_mode,
                "simulation_active": self.sim_state_id is not None,
                "manual_active": self.manual_override is not None,
            }
            self.latest_snapshot = snap
            if (force_emit or sid != prev) and info["alert_level"] >= 1:
                alert_snap = dict(snap)

        if alert_snap and callable(self.on_safety_alert):
            try: self.on_safety_alert(alert_snap, src)
            except Exception: pass
        return snap

    def get_snapshot(self) -> dict:
        with self.lock:
            return dict(self.latest_snapshot)

    def _loop(self):
        while self.running:
            t0 = time.monotonic()
            self.step_once()
            time.sleep(max(0.08, 0.5 - (time.monotonic() - t0)))

    def start(self):
        self.load_artifacts()
        self.running = True
        if self.enable_sensors and SMBus is not None:
            self._i2c_thread = threading.Thread(target=self._i2c_loop, name="SensorI2C", daemon=True)
            self._i2c_thread.start()
        self.step_once()
        self._thread = threading.Thread(target=self._loop, name="SensorSafetyLoop", daemon=True)
        self._thread.start()

    def stop(self):
        self.running = False
        for th in (self._thread, self._i2c_thread):
            if th and th.is_alive():
                th.join(timeout=2.0)
