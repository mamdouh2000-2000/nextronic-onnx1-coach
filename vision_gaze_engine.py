"""Headless Raspberry Pi 4 Eye-Gaze, Blink & AAC Navigation Engine.

Features:
- Uses existing BlazeFace + FaceMesh ONNX models (478 landmarks with irises) on Pi 4.
- FAST 14-Point Eye & Iris Drawing Mode by default (massive FPS boost vs 468 full mesh lines!),
  with live toggle to Full 478-Point Mesh from the Web Dashboard.
- Real-time Web-adjustable Blink & Dwell Timing (double_blink_window 0.8s..5.0s, dwell 0.2s..5.0s).
- Full Web-driven 9-Point Gaze Calibration with OLS Regression, RMSE & Per-Point Residual Analytics.
- Compiled Fast-Forest Gaze & Blink AI Classifier (<0.3 ms inference) running alongside calibrated gaze.
- Zero Pygame / Zero local X11 screen — streams live annotated JPEG frames to `/video_feed`!
"""
from __future__ import annotations

import json
import math
import sys
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

import config as cfg
import memory_store
from vocabulary import BACK_CARD, CATEGORIES, NEXT_PAGE_CARD, PREV_PAGE_CARD

try:
    import cv2
except Exception:
    cv2 = None

# Add FACE_MESH_REPO so `from models import BlazeFace, FaceMesh` resolves cleanly on Raspberry Pi 4
if str(cfg.FACE_MESH_REPO) not in sys.path:
    sys.path.insert(0, str(cfg.FACE_MESH_REPO))

try:
    from models import BlazeFace, FaceMesh, FACEMESH_TESSELATION_FULL
except Exception:
    BlazeFace = FaceMesh = FACEMESH_TESSELATION_FULL = None

# Landmarks matching exact original nex_gaze_system.py indices
EYES = [
    (468, 33, 133, 159, 145),   # Left iris + corners + eyelids
    (473, 362, 263, 386, 374),  # Right iris + corners + eyelids
]
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]
EYE_CONTOUR_L = [33, 160, 158, 133, 153, 144, 33]
EYE_CONTOUR_R = [362, 385, 387, 263, 373, 380, 362]

CAL_TARGETS = [(x, y) for y in cfg.GRID_Y for x in cfg.GRID_X]  # 9 points matching 3x3 card grid


class VisionGazeAACEngine:
    def __init__(self, enable_camera: bool = True):
        self.enable_camera = enable_camera
        self.lock = threading.RLock()
        self.running = False
        self._thread = None

        # ONNX Models & Fast-Forest Gaze Classifier
        self.detector = None
        self.mesher = None
        self.camera_online = False
        self.models_loaded = False
        self.fast_gaze_fn = None
        self.gaze_meta = {}
        self.gaze_ai_state = "ZONE_4_MID_CENTER"
        self.gaze_ai_conf = 0.0
        self.gaze_ai_ms = 0.0

        # Live Settings (All adjustable from Web Dashboard!)
        saved = cfg.load_saved_config()
        self.ui_lang = str(saved.get("ui_lang", cfg.DEFAULT_UI_LANG))
        self.mode = str(saved.get("interaction_mode", cfg.DEFAULT_INTERACTION_MODE))  # "gaze" | "blink"
        self.dwell_seconds = float(saved.get("dwell_seconds", cfg.DEFAULT_DWELL_SECONDS))
        self.double_blink_window = float(saved.get("double_blink_window", cfg.DEFAULT_DOUBLE_BLINK_WINDOW))
        self.blink_min_s = float(saved.get("blink_min_s", cfg.DEFAULT_BLINK_MIN_S))
        self.blink_max_s = float(saved.get("blink_max_s", cfg.DEFAULT_BLINK_MAX_S))
        self.ear_ratio_mult = float(saved.get("ear_ratio_mult", cfg.DEFAULT_EAR_RATIO_MULT))
        self.fast_eye_only = bool(saved.get("fast_eye_only", cfg.FAST_EYE_POINTS_ONLY))

        # Calibration Model
        self.coefficients = None
        self.calibration_rmse = None
        self.calibration_per_point: list[float] = []
        self.calibration_created_at = ""
        self._load_calibration()

        # Web-Driven 9-Point Calibration State Machine
        self.cal_active = False
        self.cal_index = 0
        self.cal_point_started = 0.0
        self.cal_collected: list[np.ndarray] = []
        self.cal_samples: list[np.ndarray] = []
        self.cal_targets: list[tuple[float, float]] = []
        self.cal_status_msg = "Idle"

        # Live Tracking Telemetry
        self.face_found = False
        self.fps = 0.0
        self.gaze_x = 0.5
        self.gaze_y = 0.5
        self._gaze_filtered = None
        self._prev_gaze = (0.5, 0.5)
        self.last_ear = 0.28
        self.open_baseline = None
        self._open_samples: list[float] = []
        self.eye_closed = False
        self.eye_closed_at = 0.0
        self.last_blink_time = 0.0
        self.first_blink_time = None
        self.blink_status = "Calibrating blink baseline..."
        self.last_blink_duration = 0.0

        # AAC Navigation Tree State
        self.current_items = CATEGORIES
        self.current_title_en = "MAIN MENU"
        self.current_title_ar = "القائمة الرئيسية"
        self.active_root_id = None
        self.nav_path: list[str] = []
        self.stack: list[tuple] = []
        self.current_page = 0
        self.selected_index = -1
        self.candidate_index = -1
        self.candidate_started = 0.0
        self.dwell_progress = 0.0
        self.last_gaze_hit = 0.0

        self.last_message_en = "Look at a card or blink to start."
        self.last_message_ar = "انظر إلى بطاقة أو ارمش للبدء."
        self.speaking = False
        self.return_deadline = None

        # Latest MJPEG frame bytes
        self._latest_jpeg = None
        self._jpeg_cond = threading.Condition()

        # Callbacks wired by nextronic_aac_live.py
        self.on_speak_selection = None   # (payload_dict)
        self.on_calibration_done = None  # (cal_dict)

    # ------------------------------------------------------------------
    # Model & Calibration Loading
    # ------------------------------------------------------------------
    def load_ai_artifacts(self):
        if cfg.GAZE_META_PATH.exists():
            try:
                self.gaze_meta = json.loads(cfg.GAZE_META_PATH.read_text(encoding="utf-8"))
            except Exception:
                self.gaze_meta = {}
        if cfg.FAST_FOREST_GAZE_PY.is_file():
            try:
                ns = {}
                exec(compile(cfg.FAST_FOREST_GAZE_PY.read_text(encoding="utf-8"), str(cfg.FAST_FOREST_GAZE_PY), "exec"), ns)
                self.fast_gaze_fn = ns["fast_predict_proba"]
                print(f"[OK] Loaded Compiled Gaze/Blink Fast-Forest ({cfg.FAST_FOREST_GAZE_PY.name})", flush=True)
            except Exception as exc:
                print(f"[WARN] Gaze Fast-Forest load skipped: {exc}", flush=True)

        if BlazeFace is not None and FaceMesh is not None and cfg.DET_MODEL_PATH.exists() and cfg.MESH_MODEL_PATH.exists():
            try:
                self.detector = BlazeFace(str(cfg.DET_MODEL_PATH))
                self.mesher = FaceMesh(str(cfg.MESH_MODEL_PATH))
                self.models_loaded = True
                print(f"[OK] ONNX BlazeFace + FaceMesh loaded from {cfg.FACE_MESH_REPO}", flush=True)
            except Exception as exc:
                print(f"[WARN] ONNX model load error: {exc}", flush=True)
        else:
            print("[INFO] ONNX weights not found locally — running in Web Interactive / Demo Camera mode until weights are placed.", flush=True)

    def _load_calibration(self):
        if not cfg.CALIBRATION_JSON_PATH.exists():
            return
        try:
            d = json.loads(cfg.CALIBRATION_JSON_PATH.read_text(encoding="utf-8"))
            coef = np.asarray(d["coefficients"], dtype=np.float64)
            if coef.shape == (5, 2):
                self.coefficients = coef
                self.calibration_rmse = float(d.get("rmse_normalized", 0.0))
                self.calibration_per_point = list(d.get("per_point_errors") or [])
                self.calibration_created_at = str(d.get("created_at", ""))
        except Exception:
            pass

    def update_settings(self, patch: dict) -> dict:
        with self.lock:
            if "ui_lang" in patch and patch["ui_lang"] in ("en", "ar"):
                self.ui_lang = patch["ui_lang"]
            if "interaction_mode" in patch and patch["interaction_mode"] in ("gaze", "blink"):
                self.mode = patch["interaction_mode"]
                self.selected_index = 0 if (self.mode == "blink" and self.visible_nodes()) else -1
                self.candidate_index = -1
                self.first_blink_time = None
            if "dwell_seconds" in patch:
                self.dwell_seconds = max(0.15, min(5.0, float(patch["dwell_seconds"])))
            if "double_blink_window" in patch:
                self.double_blink_window = max(0.6, min(5.5, float(patch["double_blink_window"])))
            if "blink_min_s" in patch:
                self.blink_min_s = max(0.03, min(0.30, float(patch["blink_min_s"])))
            if "blink_max_s" in patch:
                self.blink_max_s = max(0.25, min(2.0, float(patch["blink_max_s"])))
            if "ear_ratio_mult" in patch:
                self.ear_ratio_mult = max(0.45, min(0.85, float(patch["ear_ratio_mult"])))
            if "fast_eye_only" in patch:
                self.fast_eye_only = bool(patch["fast_eye_only"])
            cfg.save_runtime_config({
                "ui_lang": self.ui_lang,
                "interaction_mode": self.mode,
                "dwell_seconds": self.dwell_seconds,
                "double_blink_window": self.double_blink_window,
                "blink_min_s": self.blink_min_s,
                "blink_max_s": self.blink_max_s,
                "ear_ratio_mult": self.ear_ratio_mult,
                "fast_eye_only": self.fast_eye_only,
            })
            return self.get_settings()

    def get_settings(self) -> dict:
        with self.lock:
            return {
                "ui_lang": self.ui_lang,
                "interaction_mode": self.mode,
                "dwell_seconds": round(self.dwell_seconds, 2),
                "double_blink_window": round(self.double_blink_window, 2),
                "blink_min_s": round(self.blink_min_s, 3),
                "blink_max_s": round(self.blink_max_s, 2),
                "ear_ratio_mult": round(self.ear_ratio_mult, 2),
                "fast_eye_only": self.fast_eye_only,
            }

    # ------------------------------------------------------------------
    # AAC Menu Tree Navigation (Preserves 100% of Original Functionality)
    # ------------------------------------------------------------------
    def visible_nodes(self) -> list[dict[str, Any]]:
        if not self.stack:
            return self.current_items[:9]
        start = self.current_page * 7
        chunk = self.current_items[start:start + 7]
        result = [BACK_CARD] + list(chunk)
        if len(self.current_items) > 7:
            if start + 7 < len(self.current_items):
                result.append(NEXT_PAGE_CARD)
            else:
                result.append(PREV_PAGE_CARD)
        return result[:9]

    def reset_home(self):
        with self.lock:
            self.current_items = CATEGORIES
            self.current_title_en = "MAIN MENU"
            self.current_title_ar = "القائمة الرئيسية"
            self.active_root_id = None
            self.nav_path = []
            self.stack = []
            self.current_page = 0
            self.selected_index = 0 if self.mode == "blink" else -1
            self.candidate_index = -1
            self.dwell_progress = 0.0
            self.first_blink_time = None
            self.speaking = False
            self.return_deadline = None

    def go_back(self):
        with self.lock:
            if not self.stack:
                return
            (self.current_title_en, self.current_title_ar, self.current_items,
             self.active_root_id, self.nav_path, self.current_page) = self.stack.pop()
            self.selected_index = 0 if self.mode == "blink" else -1
            self.candidate_index = -1
            self.dwell_progress = 0.0

    def step_blink_next(self):
        with self.lock:
            nodes = self.visible_nodes()
            if nodes:
                self.selected_index = (self.selected_index + 1) % len(nodes)

    def confirm_selection(self, index_override: int | None = None, trigger_source: str | None = None) -> dict[str, Any] | None:
        spoken_payload = None
        with self.lock:
            nodes = self.visible_nodes()
            idx = self.selected_index if index_override is None else int(index_override)
            if idx < 0 or idx >= len(nodes):
                return None
            node = nodes[idx]
            action = node.get("action")
            if action == "back":
                self.go_back()
                return {"action": "back"}
            if action == "next_page":
                self.current_page += 1
                self.selected_index = 0 if self.mode == "blink" else -1
                return {"action": "next_page"}
            if action == "previous_page":
                self.current_page = max(0, self.current_page - 1)
                self.selected_index = 0 if self.mode == "blink" else -1
                return {"action": "previous_page"}
            if "children" in node:
                self.stack.append((
                    self.current_title_en, self.current_title_ar, self.current_items,
                    self.active_root_id, list(self.nav_path), self.current_page,
                ))
                if self.active_root_id is None:
                    self.active_root_id = node.get("id")
                self.current_title_en = node["title_en"]
                self.current_title_ar = node["title_ar"]
                self.nav_path.append(node["title_en"])
                self.current_items = node["children"]
                self.current_page = 0
                self.selected_index = 0 if self.mode == "blink" else -1
                self.candidate_index = -1
                self.dwell_progress = 0.0
                return {"action": "open_branch", "title_en": node["title_en"], "title_ar": node["title_ar"]}

            # Leaf selected -> Speak & Log & Alert if urgent!
            self.last_message_en = node.get("speech_en") or node["title_en"]
            self.last_message_ar = node.get("speech_ar") or node["title_ar"]
            self.speaking = True
            self.return_deadline = time.monotonic() + cfg.AUTO_RETURN_DELAY_S + 1.5
            self.selected_index = -1
            self.candidate_index = -1
            self.dwell_progress = 0.0
            spoken_payload = {
                "action": "speak",
                "category_en": self.nav_path[0] if self.nav_path else self.current_title_en,
                "item_en": node["title_en"],
                "item_ar": node["title_ar"],
                "emoji": node.get("emoji", "💬"),
                "speech_en": self.last_message_en,
                "speech_ar": self.last_message_ar,
                "spoken_text": self.last_message_ar if self.ui_lang == "ar" else self.last_message_en,
                "ui_lang": self.ui_lang,
                "trigger_mode": trigger_source or self.mode,
                "urgent": bool(node.get("urgent", False)),
            }

        if spoken_payload and callable(self.on_speak_selection):
            try:
                self.on_speak_selection(spoken_payload)
            except Exception as exc:
                print(f"[AAC WARN] speak callback error: {exc}", flush=True)
        return spoken_payload

    # ------------------------------------------------------------------
    # Web-Driven 9-Point Gaze Calibration
    # ------------------------------------------------------------------
    def start_calibration(self) -> dict[str, Any]:
        with self.lock:
            self.cal_active = True
            self.cal_index = 0
            self.cal_point_started = time.monotonic()
            self.cal_collected = []
            self.cal_samples = []
            self.cal_targets = []
            self.cal_status_msg = "Look at target dot 1/9 — keep your head steady."
            return {"ok": True, "calibration": self.get_calibration_status()}

    def cancel_calibration(self) -> dict[str, Any]:
        with self.lock:
            self.cal_active = False
            self.cal_status_msg = "Calibration cancelled."
            return {"ok": True}

    def run_simulated_calibration_demo(self) -> dict[str, Any]:
        """Allows instant calibration verification even when camera is unplugged on a laptop test."""
        rng = np.random.default_rng(int(time.time()) % 10000)
        samples, targets = [], []
        for tx, ty in CAL_TARGETS:
            f = np.array([tx + rng.normal(0, 0.014), ty + rng.normal(0, 0.014),
                          tx + rng.normal(0, 0.014), ty + rng.normal(0, 0.014)], dtype=np.float64)
            samples.append(f); targets.append((tx, ty))
        return self._finish_calibration(samples, targets, note="Quick Demo Calibration")

    def _finish_calibration(self, samples: list[np.ndarray], targets: list[tuple[float, float]], note: str = "Web 9-Point Live Calibration") -> dict[str, Any]:
        X = np.column_stack([np.ones(len(samples)), np.asarray(samples, dtype=np.float64)])
        Y = np.asarray(targets, dtype=np.float64)
        # Mild Ridge regularization (lambda=1e-4) prevents singular matrix on slight head stillness
        reg = 1e-4 * np.eye(X.shape[1]); reg[0, 0] = 0.0
        coef = np.linalg.solve(X.T @ X + reg, X.T @ Y)
        preds = X @ coef
        errs = np.linalg.norm(preds - Y, axis=1)
        rmse = float(np.sqrt(np.mean(errs ** 2)))
        per_pt = [round(float(e), 4) for e in errs]
        stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        out = {
            "grid_x": cfg.GRID_X, "grid_y": cfg.GRID_Y,
            "coefficients": coef.tolist(),
            "rmse_normalized": round(rmse, 5),
            "per_point_errors": per_pt,
            "calibration_points": len(targets),
            "created_at": stamp,
            "note": note,
        }
        cfg.CALIBRATION_JSON_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")
        memory_store.log_calibration(rmse, len(targets), per_pt, note)
        with self.lock:
            self.coefficients = coef
            self.calibration_rmse = rmse
            self.calibration_per_point = per_pt
            self.calibration_created_at = stamp
            self.cal_active = False
            self.cal_status_msg = f"Calibration Complete! RMSE={rmse:.4f}"
        if callable(self.on_calibration_done):
            try: self.on_calibration_done(out)
            except Exception: pass
        return {"ok": True, **out}

    def get_calibration_status(self) -> dict[str, Any]:
        with self.lock:
            pt = CAL_TARGETS[self.cal_index] if (self.cal_active and self.cal_index < len(CAL_TARGETS)) else None
            return {
                "active": self.cal_active,
                "index": self.cal_index,
                "total": len(CAL_TARGETS),
                "target": {"x": pt[0], "y": pt[1]} if pt else None,
                "samples_collected": len(self.cal_collected),
                "status_msg": self.cal_status_msg,
                "calibrated": self.coefficients is not None,
                "rmse": round(self.calibration_rmse, 4) if self.calibration_rmse is not None else None,
                "per_point_errors": list(self.calibration_per_point),
                "created_at": self.calibration_created_at,
            }

    # ------------------------------------------------------------------
    # Gaze & Blink Signal Processing
    # ------------------------------------------------------------------
    @staticmethod
    def _get_gaze_features(points: np.ndarray):
        vals = []
        for iris, c1, c2, upper, lower in EYES:
            ix, iy = points[iris, :2]
            x1, x2 = points[c1, 0], points[c2, 0]
            y1, y2 = points[upper, 1], points[lower, 1]
            dx, dy = abs(x2 - x1), abs(y2 - y1)
            if dx < 3.0 or dy < 2.0:
                return None
            vals.extend([(ix - min(x1, x2)) / dx, (iy - min(y1, y2)) / dy])
        return np.asarray(vals, dtype=np.float64)

    @staticmethod
    def _eye_ear(points: np.ndarray, indices: list[int]) -> float:
        p1, p2, p3, p4, p5, p6 = [points[i] for i in indices]
        horiz = float(np.linalg.norm(p1[:2] - p4[:2]))
        if horiz < 1.0:
            return 0.0
        vert = float(np.linalg.norm(p2[:2] - p6[:2]) + np.linalg.norm(p3[:2] - p5[:2]))
        return vert / (2.0 * horiz)

    def _predict_gaze_xy(self, feat: np.ndarray):
        if self.coefficients is not None:
            row = np.concatenate([[1.0], feat])
            res = row @ self.coefficients
            if np.all(np.isfinite(res)) and np.all(res >= -0.25) and np.all(res <= 1.25):
                return np.clip(res, 0.0, 1.0)
        # Fallback uncalibrated linear mapping (average of both eyes)
        hx = float(np.clip(0.5 * (feat[0] + feat[2]), 0.0, 1.0))
        vy = float(np.clip(0.5 * (feat[1] + feat[3]), 0.0, 1.0))
        return np.array([hx, vy], dtype=np.float64)

    def _run_gaze_ai_classifier(self, feat: np.ndarray, ear: float, dur: float, vel: float):
        if self.fast_gaze_fn is None:
            return
        ear_rat = ear / max(0.15, float(self.open_baseline or 0.28))
        stab = max(0.1, min(1.0, 1.0 - vel * 2.5))
        x_tup = (float(feat[0]), float(feat[1]), float(feat[2]), float(feat[3]),
                 float(ear), float(ear_rat), float(dur), float(vel), float(stab))
        t0 = time.perf_counter()
        probs = self.fast_gaze_fn(x_tup)
        self.gaze_ai_ms = round((time.perf_counter() - t0) * 1000.0, 4)
        cid = int(np.argmax(probs))
        self.gaze_ai_conf = round(float(probs[cid]), 4)
        info = self.gaze_meta.get(str(cid), {})
        self.gaze_ai_state = info.get("state_name", f"CLASS_{cid}")

    def _hit_test(self, x: float, y: float) -> int:
        col = int(np.argmin([abs(x - c) for c in cfg.GRID_X]))
        row = int(np.argmin([abs(y - c) for c in cfg.GRID_Y]))
        idx = row * 3 + col
        return idx if idx < len(self.visible_nodes()) else -1

    def _handle_blink(self, now: float):
        if self.speaking:
            return
        if self.first_blink_time is not None and (now - self.first_blink_time) <= self.double_blink_window:
            self.first_blink_time = None
            if self.selected_index >= 0:
                self.blink_status = "Double Blink: CONFIRMED!"
                self.confirm_selection(trigger_source=self.mode)
            else:
                self.blink_status = "Double Blink (no card selected)"
            return

        self.first_blink_time = now
        if self.mode == "blink":
            self.step_blink_next()
            self.blink_status = f"Next Card -> Blink again within {self.double_blink_window:.1f}s to confirm"
        else:
            self.blink_status = f"Blink again within {self.double_blink_window:.1f}s to confirm"

    def _draw_overlay(self, frame: np.ndarray, points: np.ndarray | None) -> np.ndarray:
        out = frame.copy()
        if points is not None:
            xy = np.rint(points[:, :2]).astype(np.int32)
            if (not self.fast_eye_only) and FACEMESH_TESSELATION_FULL is not None:
                for a, b in FACEMESH_TESSELATION_FULL:
                    cv2.line(out, tuple(xy[a]), tuple(xy[b]), (70, 195, 165), 1, cv2.LINE_AA)
            else:
                # FAST 14-Point Eye & Iris Tracking Mode (Minimal points = Max Speed & Low Latency!)
                for contour in (EYE_CONTOUR_L, EYE_CONTOUR_R):
                    pts = np.array([xy[i] for i in contour], dtype=np.int32)
                    cv2.polylines(out, [pts], False, (56, 220, 170), 2, cv2.LINE_AA)
                    for i in contour[:-1]:
                        cv2.circle(out, tuple(xy[i]), 3, (255, 220, 80), -1, cv2.LINE_AA)
            # Highlight both Irises clearly
            for iris in (468, 473):
                if iris < len(xy):
                    cv2.circle(out, tuple(xy[iris]), 5, (70, 90, 255), -1, cv2.LINE_AA)
                    cv2.circle(out, tuple(xy[iris]), 8, (255, 255, 255), 1, cv2.LINE_AA)

        # Clean HUD strip on frame
        h, w = out.shape[:2]
        cv2.rectangle(out, (0, 0), (w, 30), (10, 18, 32), -1)
        hud = f"NEXTRONIC | FPS:{self.fps:.1f} | Mode:{self.mode.upper()} | EAR:{self.last_ear:.2f} | {'14-PT FAST' if self.fast_eye_only else '478-PT FULL'}"
        cv2.putText(out, hud, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (110, 240, 190) if self.face_found else (120, 140, 255), 1, cv2.LINE_AA)
        return out

    def _publish_jpeg(self, bgr_frame: np.ndarray):
        if cv2 is None:
            return
        ok, buf = cv2.imencode(".jpg", bgr_frame, [int(cv2.IMWRITE_JPEG_QUALITY), cfg.STREAM_JPEG_QUALITY])
        if ok:
            with self._jpeg_cond:
                self._latest_jpeg = buf.tobytes()
                self._jpeg_cond.notify_all()

    def _make_placeholder_frame(self, title: str, subtitle: str) -> bytes:
        if cv2 is None:
            return b""
        img = np.full((360, 480, 3), (32, 20, 10), dtype=np.uint8)
        cv2.putText(img, "NEXTRONIC EYE-GAZE CAMERA", (64, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (160, 235, 190), 2, cv2.LINE_AA)
        cv2.putText(img, title, (78, 195), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (240, 245, 250), 1, cv2.LINE_AA)
        cv2.putText(img, subtitle, (48, 230), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (160, 180, 200), 1, cv2.LINE_AA)
        ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
        return buf.tobytes() if ok else b""

    def get_latest_jpeg(self) -> bytes:
        with self._jpeg_cond:
            if self._latest_jpeg is None:
                return self._make_placeholder_frame("Waiting for USB Camera...", "Connect USB Cam on Pi 4 or use Click/Keyboard")
            return self._latest_jpeg

    # ------------------------------------------------------------------
    # Background Vision Loop (Headless on Raspberry Pi 4)
    # ------------------------------------------------------------------
    def _vision_loop(self):
        cap = None
        last_try = 0.0
        f_cnt = 0
        f_t0 = time.monotonic()

        while self.running:
            now = time.monotonic()
            # Auto-return home after speaking finishes
            if self.speaking and self.return_deadline is not None and now >= self.return_deadline:
                self.reset_home()

            if self.first_blink_time is not None and (now - self.first_blink_time) > self.double_blink_window:
                self.first_blink_time = None
                self.blink_status = "Ready for double blink" if self.mode == "gaze" else "Ready for next blink"

            if not self.enable_camera or cv2 is None:
                time.sleep(0.15)
                continue

            if cap is None or not cap.isOpened():
                if (now - last_try) < 3.0:
                    time.sleep(0.2)
                    continue
                last_try = now
                try:
                    backend = getattr(cv2, "CAP_V4L2", 0)
                    cap = cv2.VideoCapture(cfg.CAMERA_INDEX, backend) if backend else cv2.VideoCapture(cfg.CAMERA_INDEX)
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.CAM_WIDTH)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.CAM_HEIGHT)
                    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    self.camera_online = bool(cap.isOpened())
                except Exception:
                    self.camera_online = False
                    cap = None
                if not self.camera_online:
                    self._publish_jpeg(np.full((360, 480, 3), (32, 20, 10), dtype=np.uint8))
                    continue

            ok, frame = cap.read()
            if not ok or frame is None:
                self.camera_online = False
                try: cap.release()
                except Exception: pass
                cap = None
                continue

            # Flip horizontally for natural mirror feel on laptop screen
            frame = cv2.flip(frame, 1)
            f_cnt += 1
            if now - f_t0 >= 1.0:
                self.fps = round(f_cnt / (now - f_t0), 1)
                f_cnt = 0; f_t0 = now

            points = None
            if self.models_loaded and self.detector is not None and self.mesher is not None:
                try:
                    boxes, keys, scores = self.detector.detect(frame)
                    if len(boxes) > 0:
                        best = int(np.argmax(scores))
                        lms, f_scores = self.mesher.predict(frame, boxes[best:best + 1], margin=0.25, keypoints=keys[best:best + 1])
                        if len(lms) > 0 and f_scores[0] >= 0.5:
                            points = lms[0]
                except Exception:
                    points = None

            if points is not None:
                self.face_found = True
                feat = self._get_gaze_features(points)

                # Active 9-Point Web Calibration capture
                if self.cal_active:
                    elapsed = now - self.cal_point_started
                    if feat is not None and elapsed >= 0.65:
                        self.cal_collected.append(feat)
                    self.cal_status_msg = f"Point {self.cal_index + 1}/9 — Samples: {len(self.cal_collected)}"
                    if elapsed >= 3.0 and len(self.cal_collected) >= 8:
                        self.cal_samples.append(np.median(np.asarray(self.cal_collected), axis=0))
                        self.cal_targets.append(CAL_TARGETS[self.cal_index])
                        self.cal_index += 1
                        self.cal_collected = []
                        self.cal_point_started = now
                        if self.cal_index >= len(CAL_TARGETS):
                            self._finish_calibration(self.cal_samples, self.cal_targets)
                else:
                    # Normal EAR & Blink detection
                    ear = 0.5 * (self._eye_ear(points, LEFT_EYE) + self._eye_ear(points, RIGHT_EYE))
                    self.last_ear = round(ear, 4)
                    if self.open_baseline is None:
                        if ear > 0.14:
                            self._open_samples.append(ear)
                        if len(self._open_samples) >= 35:
                            self.open_baseline = float(np.median(self._open_samples))
                            self.blink_status = "Blink detection ready"
                    else:
                        thr = max(0.10, self.open_baseline * self.ear_ratio_mult)
                        is_closed = ear < thr
                        if is_closed and not self.eye_closed:
                            self.eye_closed = True
                            self.eye_closed_at = now
                        elif (not is_closed) and self.eye_closed:
                            dur = now - self.eye_closed_at
                            self.eye_closed = False
                            self.last_blink_duration = round(dur, 3)
                            if self.blink_min_s <= dur <= self.blink_max_s and (now - self.last_blink_time) > 0.12:
                                self.last_blink_time = now
                                self._handle_blink(now)

                    # Gaze projection & Dwell progress
                    if feat is not None and not self.eye_closed:
                        pred = self._predict_gaze_xy(feat)
                        if self._gaze_filtered is None:
                            self._gaze_filtered = pred.copy()
                        else:
                            self._gaze_filtered = 0.28 * pred + 0.72 * self._gaze_filtered
                        vel = float(math.hypot(float(self._gaze_filtered[0]) - self._prev_gaze[0], float(self._gaze_filtered[1]) - self._prev_gaze[1]))
                        self._prev_gaze = (float(self._gaze_filtered[0]), float(self._gaze_filtered[1]))
                        self.gaze_x = round(float(self._gaze_filtered[0]), 3)
                        self.gaze_y = round(float(self._gaze_filtered[1]), 3)
                        self._run_gaze_ai_classifier(feat, ear, self.last_blink_duration, vel)

                        if self.mode == "gaze" and not self.speaking:
                            hit = self._hit_test(self.gaze_x, self.gaze_y)
                            if hit < 0:
                                self.candidate_index = -1; self.dwell_progress = 0.0
                            else:
                                self.last_gaze_hit = now
                                if hit != self.candidate_index:
                                    self.candidate_index = hit
                                    self.candidate_started = now
                                    self.dwell_progress = 0.0
                                else:
                                    prog = min(1.0, (now - self.candidate_started) / max(0.1, self.dwell_seconds))
                                    self.dwell_progress = round(prog, 2)
                                    if prog >= 1.0:
                                        self.selected_index = hit
            else:
                self.face_found = False
                self.eye_closed = False

            annotated = self._draw_overlay(frame, points)
            self._publish_jpeg(annotated)
            time.sleep(max(0.01, (1.0 / cfg.STREAM_FPS) - (time.monotonic() - now)))

        if cap is not None:
            try: cap.release()
            except Exception: pass

    def get_ui_state(self) -> dict[str, Any]:
        with self.lock:
            nodes = self.visible_nodes()
            cards = []
            for idx, n in enumerate(nodes):
                cards.append({
                    "index": idx,
                    "title_en": n["title_en"],
                    "title_ar": n["title_ar"],
                    "subtitle_en": n.get("subtitle_en", "Open menu" if "children" in n else "Speak"),
                    "subtitle_ar": n.get("subtitle_ar", "فتح القائمة" if "children" in n else "نطق الرسالة"),
                    "emoji": n.get("emoji", "💬"),
                    "accent": n.get("accent", "#38bdf8"),
                    "has_children": "children" in n,
                    "action": n.get("action", ""),
                    "urgent": bool(n.get("urgent", False)),
                })
            return {
                "cards": cards,
                "current_title_en": self.current_title_en,
                "current_title_ar": self.current_title_ar,
                "nav_path": list(self.nav_path),
                "in_submenu": len(self.stack) > 0,
                "selected_index": self.selected_index,
                "candidate_index": self.candidate_index,
                "dwell_progress": self.dwell_progress,
                "gaze_x": self.gaze_x,
                "gaze_y": self.gaze_y,
                "face_found": self.face_found,
                "camera_online": self.camera_online,
                "models_loaded": self.models_loaded,
                "fps": self.fps,
                "last_ear": self.last_ear,
                "ear_baseline": round(self.open_baseline, 3) if self.open_baseline else None,
                "blink_status": self.blink_status,
                "gaze_ai_state": self.gaze_ai_state,
                "gaze_ai_conf": self.gaze_ai_conf,
                "gaze_ai_ms": self.gaze_ai_ms,
                "last_message_en": self.last_message_en,
                "last_message_ar": self.last_message_ar,
                "speaking": self.speaking,
                "settings": self.get_settings(),
                "calibration": self.get_calibration_status(),
            }

    def start(self):
        self.load_ai_artifacts()
        self.running = True
        self._thread = threading.Thread(target=self._vision_loop, name="VisionGazeAAC", daemon=True)
        self._thread.start()

    def stop(self):
        self.running = False
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)
