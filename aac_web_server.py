"""HTTP Dashboard, Live MJPEG Face Stream, WebSocket Telemetry, Telegram API, Excel & PDF Exporter."""
from __future__ import annotations
import os

import asyncio
import csv
import io
import json
import math
import mimetypes
import shutil
import socket
import struct
import subprocess
import threading
import time
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import config as cfg
import memory_store

try:
    import websockets
except ImportError:
    websockets = None

try:
    import openpyxl
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
except ImportError:
    openpyxl = None

try:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
    HAS_REPORTLAB = True
except ImportError:
    HAS_REPORTLAB = False


def get_lan_ip() -> str:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "raspberrypi.local"


def list_audio_devices_pactl() -> dict[str, Any]:
    sinks, sources = [], []
    def_sink = def_src = ""
    if shutil.which("pactl"):
        try:
            def_sink = subprocess.run(["pactl", "get-default-sink"], capture_output=True, text=True, timeout=2).stdout.strip()
            def_src = subprocess.run(["pactl", "get-default-source"], capture_output=True, text=True, timeout=2).stdout.strip()
            for ln in subprocess.run(["pactl", "list", "short", "sinks"], capture_output=True, text=True, timeout=2).stdout.splitlines():
                p = ln.split("\t")
                if len(p) >= 2 and p[1].strip(): sinks.append(p[1].strip())
            for ln in subprocess.run(["pactl", "list", "short", "sources"], capture_output=True, text=True, timeout=2).stdout.splitlines():
                p = ln.split("\t")
                if len(p) >= 2 and p[1].strip() and ".monitor" not in p[1]: sources.append(p[1].strip())
        except Exception:
            pass
    return {"pactl_available": bool(shutil.which("pactl")), "default_sink": def_sink, "default_source": def_src, "sinks": sinks, "sources": sources}


def apply_default_audio_pactl(sink: str = "", source: str = "", play_test: bool = True) -> dict[str, Any]:
    if not shutil.which("pactl"):
        return {"ok": False, "error": "pactl not found"}
    try:
        if sink:
            subprocess.run(["pactl", "set-default-sink", sink], check=True, timeout=3)
            subprocess.run(["pactl", "set-sink-mute", "@DEFAULT_SINK@", "0"], timeout=2)
            subprocess.run(["pactl", "set-sink-volume", "@DEFAULT_SINK@", "85%"], timeout=2)
        if source:
            subprocess.run(["pactl", "set-default-source", source], check=True, timeout=3)
            subprocess.run(["pactl", "set-source-mute", "@DEFAULT_SOURCE@", "0"], timeout=2)
        if play_test and sink and shutil.which("paplay"):
            rate = 24000
            buf = b"".join(struct.pack("<h", int(6500 * math.sin(2.0 * math.pi * 660.0 * i / rate))) for i in range(int(rate * 0.25)))
            subprocess.run(["paplay", "--raw", "--format=s16le", "--channels=1", f"--rate={rate}"], input=buf, timeout=4, check=False)
        return {"ok": True, **list_audio_devices_pactl()}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


def _read_csv_matrix(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"headers": [], "rows": []}
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.reader(f))
    return {"headers": rows[0], "rows": rows[1:]} if rows else {"headers": [], "rows": []}


def load_ai_reports_payload() -> dict[str, Any]:
    cfg.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    sp = cfg.REPORTS_DIR / "metrics_summary.json"
    summary = json.loads(sp.read_text(encoding="utf-8")) if sp.exists() else {}
    images, files = [], []
    for p in sorted(cfg.REPORTS_DIR.iterdir()):
        if not p.is_file() or p.suffix == ".zip":
            continue
        info = {"name": p.name, "size_kb": round(p.stat().st_size / 1024.0, 1), "url": f"/reports/{p.name}", "download_url": f"/reports/{p.name}?download=1"}
        files.append(info)
        if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"):
            images.append({**info, "title": p.stem.split("_", 1)[-1].replace("_", " ").title()})
    return {
        "summary": summary,
        "cm_sensors": _read_csv_matrix(cfg.REPORTS_DIR / "confusion_matrix_sensors.csv"),
        "cm_gaze": _read_csv_matrix(cfg.REPORTS_DIR / "confusion_matrix_gaze_blink.csv"),
        "cr_sensors": _read_csv_matrix(cfg.REPORTS_DIR / "classification_report_sensors.csv"),
        "cr_gaze": _read_csv_matrix(cfg.REPORTS_DIR / "classification_report_gaze_blink.csv"),
        "images": images,
        "files": files,
    }


def build_excel_bytes(app) -> tuple[str, bytes]:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    hist = memory_store.get_full_history_state()
    rep = load_ai_reports_payload()
    s_m = (rep.get("summary") or {}).get("sensor_model") or {}
    g_m = (rep.get("summary") or {}).get("gaze_model") or {}

    if openpyxl is None:
        buf = io.StringIO(); w = csv.writer(buf)
        w.writerow(["Timestamp", "Category", "Item EN", "Item AR", "Spoken Text", "Mode", "Urgent"])
        for c in hist["communications"]:
            w.writerow([c["created_at"], c["category_en"], c["item_en"], c["item_ar"], c["spoken_text"], c["trigger_mode"], c["urgent"]])
        return f"NEXTRONIC_AAC_Report_{stamp}.csv", buf.getvalue().encode("utf-8-sig")

    wb = openpyxl.Workbook()
    hdr_fill = PatternFill(start_color="0F172A", end_color="0F172A", fill_type="solid")
    hdr_font = Font(color="FFFFFF", bold=True, size=11)
    ok_fill = PatternFill(start_color="DCFCE7", end_color="DCFCE7", fill_type="solid")
    warn_fill = PatternFill(start_color="FEE2E2", end_color="FEE2E2", fill_type="solid")
    thin = Border(left=Side(style="thin", color="CBD5E1"), right=Side(style="thin", color="CBD5E1"), top=Side(style="thin", color="CBD5E1"), bottom=Side(style="thin", color="CBD5E1"))

    def style_hdr(ws, ri, cols):
        for ci, h in enumerate(cols, 1):
            c = ws.cell(row=ri, column=ci, value=h)
            c.fill = hdr_fill; c.font = hdr_font; c.border = thin; c.alignment = Alignment(horizontal="center")

    def fit(ws):
        for col in ws.columns:
            ml = max((len(str(c.value or "")) for c in col), default=10)
            ws.column_dimensions[col[0].column_letter].width = min(max(ml + 4, 12), 48)

    # Sheet 1: Executive Summary
    ws1 = wb.active; ws1.title = "Executive_Summary"
    ws1["A1"] = "NEXTRONIC Cerebral Palsy Eye-Gaze AAC & Biometric Safety Report"
    ws1["A1"].font = Font(color="0F172A", bold=True, size=14)
    ws1["A2"] = f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | MAX Sensor: {'ENABLED' if app.sensors.has_max_sensor else 'DISABLED'}"
    style_hdr(ws1, 4, ["Metric", "Value", "Verification / Details"])
    for ri, row in enumerate([
        ("Total AAC Selections", hist["stats"]["communications"], f"Emergencies/Urgent: {hist['stats']['emergencies']}"),
        ("Gaze Calibrations Logged", hist["stats"]["calibrations"], f"Latest RMSE: {app.gaze.calibration_rmse or 'Uncalibrated'}"),
        ("Model 1 (Biometric Safety) Acc", f"{float(s_m.get('accuracy', 0))*100:.2f}%" if s_m else "N/A", f"Macro F1={s_m.get('macro_f1', 'N/A')} | Latency={s_m.get('fast_ms', 'N/A')} ms"),
        ("Model 2 (Gaze & Blink) Acc", f"{float(g_m.get('accuracy', 0))*100:.2f}%" if g_m else "N/A", f"Macro F1={g_m.get('macro_f1', 'N/A')} | Latency={g_m.get('fast_ms', 'N/A')} ms"),
        ("Telegram Alerts Delivered", hist["stats"]["telegram_sent"], "BotFather integration log"),
    ], 5):
        for ci, v in enumerate(row, 1):
            ws1.cell(row=ri, column=ci, value=v).border = thin
    fit(ws1)

    # Sheet 2: Patient AAC Communication Log
    ws2 = wb.create_sheet("Patient_Selections")
    style_hdr(ws2, 1, ["Timestamp", "Category", "Item (EN)", "Item (AR)", "Spoken Sentence", "Mode", "Urgent", "Telegram"])
    for ri, c in enumerate(hist["communications"], 2):
        for ci, v in enumerate([c["created_at"], c["category_en"], c["item_en"], c["item_ar"], c["spoken_text"], c["trigger_mode"], "YES" if c["urgent"] else "No", "Sent" if c["telegram_sent"] else "-"], 1):
            cell = ws2.cell(row=ri, column=ci, value=v); cell.border = thin
            if c["urgent"]: cell.fill = warn_fill
    fit(ws2)

    # Sheet 3: Biometric & Motion Alerts
    ws3 = wb.create_sheet("Biometric_Alerts")
    style_hdr(ws3, 1, ["Timestamp", "State", "Conf%", "Latency ms", "Gyro dps", "Accel g", "Freq Hz", "MAX Enabled", "BPM", "SpO2%", "Source"])
    for ri, s in enumerate(hist["sensor_events"], 2):
        vals = [s["created_at"], s["state_name"], round(s["confidence"] * 100, 1), s["inference_ms"], s["gyro_rms_dps"], s["dyn_accel_rms_g"], s["dominant_freq_hz"], "Yes" if s["has_max"] else "No", s["bpm"], s["spo2"], s["source"]]
        for ci, v in enumerate(vals, 1):
            ws3.cell(row=ri, column=ci, value=v).border = thin
    fit(ws3)

    # Sheet 4: Calibration History
    ws4 = wb.create_sheet("Calibration_Analytics")
    style_hdr(ws4, 1, ["Timestamp", "RMSE (Normalized)", "Max Point Error", "Points", "Per-Point Errors", "Notes"])
    for ri, cl in enumerate(hist["calibrations"], 2):
        for ci, v in enumerate([cl["created_at"], cl["rmse_normalized"], cl["max_point_error"], cl["points_count"], cl["per_point_errors_json"], cl["notes"]], 1):
            ws4.cell(row=ri, column=ci, value=v).border = thin
    fit(ws4)

    # Sheets 5 & 6: Confusion Matrices
    for title, mat in (("CM_Sensor_AI", rep.get("cm_sensors")), ("CM_Gaze_Blink_AI", rep.get("cm_gaze"))):
        ws = wb.create_sheet(title)
        if mat and mat.get("headers"):
            style_hdr(ws, 1, mat["headers"])
            for ri, row in enumerate(mat["rows"], 2):
                for ci, v in enumerate(row, 1):
                    val = int(v) if ci > 1 and str(v).isdigit() else v
                    c = ws.cell(row=ri, column=ci, value=val); c.border = thin
                    if ci > 1 and (ci - 1) == (ri - 1): c.fill = ok_fill
        fit(ws)

    buf = io.BytesIO(); wb.save(buf)
    return f"NEXTRONIC_AAC_FullReport_{stamp}.xlsx", buf.getvalue()


def _minimal_pdf(lines: list[str]) -> bytes:
    def esc(s):
        return "".join(ch if 32 <= ord(ch) <= 126 else " " for ch in s).replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    pages = [lines[i:i + 44] for i in range(0, max(1, len(lines)), 44)]
    objs = []
    def add(b): objs.append(b); return len(objs)
    fid = add(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    pid_parent = add(b"")
    pids = []
    for pl in pages:
        st = b"\n".join([b"BT", b"/F1 10 Tf", b"40 795 Td", b"16 TL"] + [f"({esc(ln[:96])}) Tj T*".encode("latin-1") for ln in pl] + [b"ET"])
        cid = add(f"<< /Length {len(st)} >>\nstream\n".encode("latin-1") + st + b"\nendstream")
        pids.append(add(f"<< /Type /Page /Parent {pid_parent} 0 R /MediaBox [0 0 595 842] /Resources << /Font << /F1 {fid} 0 R >> >> /Contents {cid} 0 R >>".encode("latin-1")))
    objs[pid_parent - 1] = f"<< /Type /Pages /Kids [{' '.join(f'{p} 0 R' for p in pids)}] /Count {len(pids)} >>".encode("latin-1")
    cat = add(f"<< /Type /Catalog /Pages {pid_parent} 0 R >>".encode("latin-1"))
    out = bytearray(b"%PDF-1.4\n"); offs = [0]
    for i, b in enumerate(objs, 1):
        offs.append(len(out)); out.extend(f"{i} 0 obj\n".encode("latin-1") + b + b"\nendobj\n")
    xr = len(out); out.extend(f"xref\n0 {len(objs)+1}\n0000000000 65535 f \n".encode("latin-1"))
    for o in offs[1:]: out.extend(f"{o:010d} 00000 n \n".encode("latin-1"))
    out.extend(f"trailer\n<< /Size {len(objs)+1} /Root {cat} 0 R >>\nstartxref\n{xr}\n%%EOF\n".encode("latin-1"))
    return bytes(out)


def build_pdf_bytes(app) -> tuple[str, bytes]:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    fname = f"NEXTRONIC_AAC_Report_{stamp}.pdf"
    hist = memory_store.get_full_history_state()
    rep = load_ai_reports_payload()
    s_m = (rep.get("summary") or {}).get("sensor_model") or {}
    g_m = (rep.get("summary") or {}).get("gaze_model") or {}

    if HAS_REPORTLAB:
        buf = io.BytesIO()
        doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=36, rightMargin=36, topMargin=36, bottomMargin=36)
        st = getSampleStyleSheet()
        h1 = ParagraphStyle("H1", parent=st["Heading1"], textColor=colors.HexColor("#0F172A"), fontSize=15)
        h2 = ParagraphStyle("H2", parent=st["Heading2"], textColor=colors.HexColor("#0284C7"), fontSize=11, spaceBefore=10)
        b_st = ParagraphStyle("B", parent=st["Normal"], fontSize=8.8, leading=13)
        story = [
            Paragraph("NEXTRONIC Cerebral Palsy Eye-Gaze AAC &amp; Biometric AI Report", h1),
            Paragraph(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | MAX Sensor: {'ON' if app.sensors.has_max_sensor else 'OFF'} | Gaze RMSE: {app.gaze.calibration_rmse or 'N/A'}", b_st),
            Spacer(1, 8),
        ]
        t_data = [
            ["Component", "Accuracy / Result", "Edge Speed & Notes"],
            ["Model 1: Biometric Safety RF", f"{float(s_m.get('accuracy', 0))*100:.2f}%" if s_m else "N/A", f"Fast-Forest: {s_m.get('fast_ms', 'N/A')} ms | F1={s_m.get('macro_f1', 'N/A')}"],
            ["Model 2: Gaze & Blink RF", f"{float(g_m.get('accuracy', 0))*100:.2f}%" if g_m else "N/A", f"Fast-Forest: {g_m.get('fast_ms', 'N/A')} ms | F1={g_m.get('macro_f1', 'N/A')}"],
            ["Patient AAC Selections", str(hist["stats"]["communications"]), f"Urgent/SOS: {hist['stats']['emergencies']} | Telegram Sent: {hist['stats']['telegram_sent']}"],
        ]
        t = Table(t_data, colWidths=[165, 115, 240])
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F172A")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 8.5),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
        ]))
        story.extend([t, Spacer(1, 10), Paragraph("Recent Patient AAC Selections", h2)])
        for c in hist["communications"][:15]:
            story.append(Paragraph(f"[{c['created_at']}] <b>{c['item_en']}</b> ({c['trigger_mode']}) — {c['spoken_text']}", b_st))
        story.append(Paragraph("Recent Biometric Safety Events", h2))
        for s in hist["sensor_events"][:10]:
            story.append(Paragraph(f"[{s['created_at']}] <b>{s['state_name']}</b> | Gyro={s['gyro_rms_dps']} dps | Accel={s['dyn_accel_rms_g']} g | BPM={s['bpm']}", b_st))
        doc.build(story)
        return fname, buf.getvalue()

    lines = [
        "NEXTRONIC CEREBRAL PALSY EYE-GAZE AAC & BIOMETRIC SAFETY REPORT",
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | MAX Sensor: {'ON' if app.sensors.has_max_sensor else 'OFF'}",
        "-" * 76,
        f"Model 1 (Biometric Safety): Acc={float(s_m.get('accuracy', 0))*100:.2f}% | Latency={s_m.get('fast_ms', 'N/A')} ms",
        f"Model 2 (Gaze & Blink AI) : Acc={float(g_m.get('accuracy', 0))*100:.2f}% | Latency={g_m.get('fast_ms', 'N/A')} ms",
        "", "RECENT PATIENT AAC SELECTIONS:",
    ] + [f"  [{c['created_at']}] {c['item_en']} -> {c['spoken_text']}" for c in hist["communications"][:15]]
    return fname, _minimal_pdf(lines)


class AACWebServer:
    def __init__(self, app, http_port: int = cfg.HTTP_PORT, ws_port: int = cfg.WS_PORT):
        self.app = app
        self.http_port = int(http_port)
        self.ws_port = int(ws_port)
        self.httpd: ThreadingHTTPServer | None = None
        self.ws_clients: set[Any] = set()

    def broadcast_threadsafe(self, payload: dict[str, Any]) -> None:
        if self.app.loop and self.ws_clients:
            asyncio.run_coroutine_threadsafe(self.broadcast(payload), self.app.loop)

    async def broadcast(self, payload: dict[str, Any]) -> None:
        if not self.ws_clients:
            return
        raw = json.dumps(payload, ensure_ascii=False)
        await asyncio.gather(*(c.send(raw) for c in list(self.ws_clients)), return_exceptions=True)

    def get_full_state(self) -> dict[str, Any]:
        return {
            "brand": {"name": cfg.BRAND_NAME, "title": cfg.APP_TITLE, "badge": cfg.BRAND_BADGE},
            "aac": self.app.gaze.get_ui_state(),
            "sensors": self.app.sensors.get_snapshot(),
            "sensor_states": self.app.sensors.list_states(),
            "voice": self.app.voice.get_status(),
            "telegram": self.app.telegram.get_status(),
            "audio_devices": list_audio_devices_pactl(),
            "history": memory_store.get_full_history_state(),
            "reports": load_ai_reports_payload(),
            "network": {"ip": get_lan_ip(), "http_port": self.http_port, "ws_port": self.ws_port},
        }

    def execute_command(self, body: dict[str, Any]) -> dict[str, Any]:
        act = str(body.get("action") or "").lower()
        if act == "select_card":
            res = self.app.gaze.confirm_selection(index_override=body.get("index"), trigger_source="web_click")
            return {"ok": True, "result": res, "aac": self.app.gaze.get_ui_state()}
        if act == "go_back":
            self.app.gaze.go_back(); return {"ok": True, "aac": self.app.gaze.get_ui_state()}
        if act == "reset_home":
            self.app.gaze.reset_home(); return {"ok": True, "aac": self.app.gaze.get_ui_state()}
        if act == "blink_next":
            self.app.gaze.step_blink_next(); return {"ok": True, "aac": self.app.gaze.get_ui_state()}
        if act == "blink_confirm":
            res = self.app.gaze.confirm_selection(trigger_source="blink_button")
            return {"ok": True, "result": res, "aac": self.app.gaze.get_ui_state()}
        if act == "start_calibration":
            return self.app.gaze.start_calibration()
        if act == "cancel_calibration":
            return self.app.gaze.cancel_calibration()
        if act == "demo_calibration":
            res = self.app.gaze.run_simulated_calibration_demo()
            self.broadcast_threadsafe({"type": "history_update", "history": memory_store.get_full_history_state()})
            return res
        if act == "set_max_sensor":
            res = self.app.sensors.set_has_max_sensor(bool(body.get("enabled", True)))
            self.broadcast_threadsafe({"type": "toast", "message": "MAX30100/102 " + ("ENABLED" if res["has_max_sensor"] else "HIDDEN (MPU-Only Mode)")})
            return res
        if act == "sim_sensor":
            return self.app.sensors.start_simulation(int(body.get("state", 0)), int(body.get("duration", 45)))
        if act == "stop_sensor_sim":
            return self.app.sensors.stop_simulation()
        if act == "manual_sensor_eval":
            return self.app.sensors.evaluate_manual(body)
        if act == "manual_sensor_inject":
            return self.app.sensors.inject_manual(body, int(body.get("duration", 45)))
        if act == "calibrate_mpu":
            self.app.sensors.cal_requested.set()
            return {"ok": True, "message": "MPU6050 bias calibration started."}
        if act == "wake_voice":
            self.app.voice.wake(); return {"ok": True, "message": "Voice Companion LIVE"}
        if act == "sleep_voice":
            self.app.voice.sleep(); return {"ok": True, "message": "Voice Companion Standby"}
        if act == "toggle_mute":
            m = self.app.voice.toggle_mute(); return {"ok": True, "mic_muted": m}
        if act == "ask_voice":
            txt = str(body.get("text") or "").strip()
            if txt: self.app.voice.send_text(txt)
            return {"ok": True}
        if act == "speak_custom":
            txt = str(body.get("text") or "").strip()
            if txt:
                self.app.tts.say(txt, lang=self.app.gaze.ui_lang, priority=2)
                memory_store.log_communication(self.app.session_id, "Custom", txt, txt, txt, self.app.gaze.ui_lang, "typed", False, False)
                self.broadcast_threadsafe({"type": "history_update", "history": memory_store.get_full_history_state()})
            return {"ok": True}
        return {"ok": False, "error": f"Unknown action '{act}'"}

    def start_http(self) -> None:
        srv = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args): pass

            def _cors(self):
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
                self.send_header("Access-Control-Allow-Headers", "Content-Type")

            def _send_json(self, obj: Any, code: int = 200):
                body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
                self.send_response(code); self._cors()
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers(); self.wfile.write(body)

            def do_OPTIONS(self):
                self.send_response(204); self._cors(); self.end_headers()

            def do_GET(self):
                parsed = urlparse(self.path)
                path = parsed.path
                qs = parse_qs(parsed.query)

                if path in ("/", "/index.html"):
                    idx = cfg.BASE_DIR / "index.html"
                    data = idx.read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers(); self.wfile.write(data)
                    return

                if path == "/video_feed":
                    self.send_response(200)
                    self.send_header("Cache-Control", "no-cache, private")
                    self.send_header("Pragma", "no-cache")
                    self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                    self.end_headers()
                    try:
                        while srv.app.gaze.running:
                            jpg = srv.app.gaze.get_latest_jpeg()
                            if jpg:
                                self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
                                self.wfile.flush()
                            time.sleep(1.0 / max(5, cfg.STREAM_FPS))
                    except Exception:
                        pass
                    return

                if path == "/api/state": self._send_json(srv.get_full_state()); return
                if path == "/api/reports": self._send_json(load_ai_reports_payload()); return
                if path == "/api/history": self._send_json(memory_store.get_full_history_state()); return
                if path == "/api/audio/devices": self._send_json(list_audio_devices_pactl()); return
                if path == "/api/export/excel":
                    fname, data = build_excel_bytes(srv.app)
                    mime = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet" if fname.endswith(".xlsx") else "text/csv"
                    self.send_response(200); self._cors()
                    self.send_header("Content-Type", mime)
                    self.send_header("Content-Disposition", f'attachment; filename="{fname}"')
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers(); self.wfile.write(data); return
                if path == "/api/export/pdf":
                    fname, data = build_pdf_bytes(srv.app)
                    self.send_response(200); self._cors()
                    self.send_header("Content-Type", "application/pdf")
                    self.send_header("Content-Disposition", f'attachment; filename="{fname}"')
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers(); self.wfile.write(data); return
                if path.startswith("/reports/"):
                    fname = Path(path.split("/reports/", 1)[1]).name
                    fp = (cfg.REPORTS_DIR / fname).resolve()
                    if not fp.exists() or fp.parent != cfg.REPORTS_DIR.resolve():
                        self._send_json({"error": "Not found"}, 404); return
                    data = fp.read_bytes()
                    mime = mimetypes.guess_type(fp.name)[0] or "application/octet-stream"
                    self.send_response(200); self._cors(); self.send_header("Content-Type", mime)
                    if qs.get("download") == ["1"]:
                        self.send_header("Content-Disposition", f'attachment; filename="{fp.name}"')
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers(); self.wfile.write(data); return
                self._send_json({"error": "Not found"}, 404)

            def do_POST(self):
                parsed = urlparse(self.path)
                ln = int(self.headers.get("Content-Length", "0") or 0)
                try:
                    raw = self.rfile.read(min(ln, 10 * 1024 * 1024)) if ln > 0 else b"{}"
                    body = json.loads(raw.decode("utf-8"))
                except Exception as exc:
                    self._send_json({"ok": False, "error": str(exc)}, 400); return

                if parsed.path == "/api/command":
                    self._send_json(srv.execute_command(body)); return
                if parsed.path == "/api/test_voice":
                    import threading, asyncio, subprocess, config as _cfg_t
                    from google import genai as _genai
                    _data = body if isinstance(body, dict) else {}
                    _v = str(_data.get("voice_name") or _cfg_t.GEMINI_VOICE_NAME).strip()
                    _samples = {
                        "Puck": "أهلاً بيك! أنا صوت باك، صوتي حيوي وسريع وحماسي، وجاهز أساعدك في أي وقت.",
                        "Charon": "مرحباً بك. أنا صوت شارون، صوتي عميق وهادي وواضح، مثالي للتنبيهات والشرح الموثوق.",
                        "Kore": "أهلاً، أنا صوت كوري، نبرتي واضحة وحازمة ومرتبة عشان كل كلمة توصلك بسهولة.",
                        "Fenrir": "يا هلا! أنا صوت فنرير، صوتي قوي وجريء ومليان طاقة، مستعد نبدأ حالاً!",
                        "Aoede": "أهلاً بك، أنا صوت أيودي، صوتي دافي ولطيف ومريح للأذن في الكلام اليومي.",
                        "Zephyr": "أهلاً وسهلاً! أنا صوت زيفير، صوتي مشرق وودود وبسيط، مبسوط إني بتكلم معاك.",
                        "Leda": "مرحباً، أنا صوت ليدا، صوتي هادي وشبابي وناعم، بيديك إحساس بالراحة والتركيز.",
                        "Orus": "أهلاً، أنا صوت أوروس، صوتي ثابت ومتزن ورسمي شوية، ممتاز للمتابعة والتوجيه.",
                        "Sulafat": "أهلاً بيك يا صديقي، أنا صوت سولافات، صوتي دافي ومعبّر وقريب من القلب."
                    }
                    _sentence = _samples.get(_v, f"أهلاً بيك، أنا صوت {_v} وجاهز أساعدك.")
                    def _play_preview(_voice=_v, _txt=_sentence):
                        async def _run():
                            _key = getattr(_cfg_t, "GEMINI_API_KEY", "") or os.getenv("GEMINI_API_KEY", "")
                            _model = getattr(_cfg_t, "GEMINI_LIVE_MODEL", "gemini-2.5-flash-native-audio-preview-12-2025")
                            _client = _genai.Client(api_key=_key, http_options={"api_version": "v1alpha"})
                            _lcfg = {
                                "response_modalities": ["AUDIO"],
                                "speech_config": {"voice_config": {"prebuilt_voice_config": {"voice_name": _voice}}},
                                "system_instruction": "Read the user's Arabic sentence out loud verbatim with natural emotion. Do not add any extra words."
                            }
                            _pcm = bytearray()
                            async with _client.aio.live.connect(model=_model, config=_lcfg) as _sess:
                                await _sess.send(input=_txt, end_of_turn=True)
                                async for _resp in _sess.receive():
                                    _sc = getattr(_resp, "server_content", None)
                                    if _sc and getattr(_sc, "model_turn", None):
                                        for _part in _sc.model_turn.parts:
                                            if getattr(_part, "inline_data", None) and _part.inline_data.data:
                                                _pcm.extend(_part.inline_data.data)
                                    if _sc and getattr(_sc, "turn_complete", False):
                                        break
                            if _pcm:
                                subprocess.run(["paplay", "--raw", "--format=s16le", "--channels=1", "--rate=24000"], input=bytes(_pcm), check=False)
                        try:
                            asyncio.run(_run())
                        except Exception as _e:
                            print(f"[VOICE TEST ERR] {_e}")
                    threading.Thread(target=_play_preview, daemon=True).start()
                    self._send_json({"ok": True, "voice": _v, "sentence": _sentence})
                    return
                if parsed.path == "/api/settings":
                    if body.get("voice_name"):
                        import config as _cfg_v
                        _cfg_v.GEMINI_VOICE_NAME = str(body["voice_name"]).strip()
                        os.environ["GEMINI_VOICE_NAME"] = _cfg_v.GEMINI_VOICE_NAME
                        try:
                            if hasattr(self.server, "voice") and self.server.voice:
                                self.server.voice.reconnect()
                        except Exception:
                            pass
                    if "api_key" in body and str(body["api_key"]).strip():
                        cfg.save_runtime_config({"gemini_api_key": str(body["api_key"]).strip()})
                    updated = srv.app.gaze.update_settings(body)
                    srv.broadcast_threadsafe({"type": "aac_state", "aac": srv.app.gaze.get_ui_state()})
                    self._send_json({"ok": True, "settings": updated}); return
                if parsed.path == "/api/telegram/config":
                    patch = {}
                    if "bot_token" in body and str(body["bot_token"]).strip():
                        patch["telegram_bot_token"] = str(body["bot_token"]).strip()
                    if "chat_id" in body and str(body["chat_id"]).strip():
                        patch["telegram_chat_id"] = str(body["chat_id"]).strip()
                    if "send_all_messages" in body:
                        patch["telegram_send_all"] = bool(body["send_all_messages"])
                    cfg.save_runtime_config(patch)
                    self._send_json({"ok": True, "telegram": srv.app.telegram.get_status()}); return
                if parsed.path == "/api/telegram/test":
                    res = srv.app.telegram.send_message_sync("✅ <b>NEXTRONIC AAC Connected!</b>\nYour Raspberry Pi 4 Cerebral Palsy Eye-Gaze &amp; Safety system is linked to Telegram.", "test")
                    srv.broadcast_threadsafe({"type": "history_update", "history": memory_store.get_full_history_state()})
                    self._send_json(res); return
                if parsed.path == "/api/telegram/send_report":
                    fmt = str(body.get("format") or "pdf").lower()
                    fname, data = build_excel_bytes(srv.app) if fmt == "excel" else build_pdf_bytes(srv.app)
                    res = srv.app.telegram.send_document_sync(fname, data, caption="NEXTRONIC Patient AAC & Biometric Safety Report")
                    srv.broadcast_threadsafe({"type": "history_update", "history": memory_store.get_full_history_state()})
                    self._send_json(res); return
                if parsed.path == "/api/audio/default":
                    res = apply_default_audio_pactl(str(body.get("sink") or "").strip(), str(body.get("source") or "").strip(), bool(body.get("test_beep", True)))
                    self._send_json(res); return
                self._send_json({"error": "Not found"}, 404)

        self.httpd = ThreadingHTTPServer(("0.0.0.0", self.http_port), Handler)
        threading.Thread(target=self.httpd.serve_forever, name="AACWebHTTP", daemon=True).start()
        print(f"[WEB] NEXTRONIC AAC Dashboard -> http://{get_lan_ip()}:{self.http_port}/ (and http://localhost:{self.http_port}/)", flush=True)

    async def _ws_handler(self, websocket) -> None:
        self.ws_clients.add(websocket)
        try:
            await websocket.send(json.dumps({"type": "init", "payload": self.get_full_state()}, ensure_ascii=False))
            async for raw in websocket:
                try: cmd = json.loads(raw)
                except Exception: continue
                res = self.execute_command(cmd)
                await websocket.send(json.dumps({"type": "command_result", "result": res}, ensure_ascii=False))
        except Exception:
            pass
        finally:
            self.ws_clients.discard(websocket)

    async def run_ws_and_broadcaster(self, stop_event: asyncio.Event) -> None:
        async def broadcaster():
            tick = 0
            while not stop_event.is_set():
                await asyncio.sleep(0.14)  # ~7 Hz smooth gaze cursor & card highlight updates
                tick += 1
                if not self.ws_clients:
                    continue
                payload = {"type": "tick", "aac": self.app.gaze.get_ui_state()}
                if tick % 3 == 0:
                    payload["sensors"] = self.app.sensors.get_snapshot()
                    payload["voice"] = self.app.voice.get_status()
                await self.broadcast(payload)

        bc = asyncio.create_task(broadcaster())
        try:
            if websockets is not None:
                print(f"[WS] Live WebSocket listening on ws://0.0.0.0:{self.ws_port}", flush=True)
                async with websockets.serve(self._ws_handler, "0.0.0.0", self.ws_port, ping_interval=20, ping_timeout=20):
                    await stop_event.wait()
            else:
                await stop_event.wait()
        finally:
            bc.cancel(); await asyncio.gather(bc, return_exceptions=True)

    def stop_http(self) -> None:
        if self.httpd:
            try: self.httpd.shutdown(); self.httpd.server_close()
            except Exception: pass
