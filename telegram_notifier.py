"""Telegram Caregiver Alert & Report Dispatcher (uses @BotFather token & Chat ID)."""
from __future__ import annotations

import json
import threading
import urllib.error
import urllib.parse
import urllib.request
import uuid
from typing import Any

import config as cfg
import memory_store


class TelegramNotifier:
    """Sends instant caregiver alerts, emergency calls, and PDF/Excel reports via Telegram Bot API."""

    def get_status(self) -> dict[str, Any]:
        token, chat_id = cfg.load_telegram_credentials()
        saved = cfg.load_saved_config()
        return {
            "configured": bool(token and chat_id),
            "has_token": bool(token),
            "chat_id": chat_id,
            "send_all_messages": bool(saved.get("telegram_send_all", cfg.TELEGRAM_SEND_ALL_MESSAGES)),
        }

    def send_message_sync(self, text: str, event_type: str = "alert") -> dict[str, Any]:
        token, chat_id = cfg.load_telegram_credentials()
        if not token or not chat_id:
            return {"ok": False, "error": "Telegram Bot Token or Chat ID not set yet."}
        url = f"https://api.telegram.org/bot{token}/sendMessage"
        payload = urllib.parse.urlencode({
            "chat_id": chat_id,
            "text": text,
            "parse_mode": "HTML",
        }).encode("utf-8")
        try:
            req = urllib.request.Request(url, data=payload, method="POST")
            with urllib.request.urlopen(req, timeout=8) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                ok = bool(data.get("ok"))
                memory_store.log_telegram(event_type, text, ok, "Sent" if ok else str(data))
                return {"ok": ok, "response": data}
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", errors="ignore")[:240]
            memory_store.log_telegram(event_type, text, False, f"HTTP {e.code}: {detail}")
            return {"ok": False, "error": f"Telegram HTTP {e.code}: {detail}"}
        except Exception as exc:
            memory_store.log_telegram(event_type, text, False, str(exc))
            return {"ok": False, "error": str(exc)}

    def send_message_async(self, text: str, event_type: str = "alert") -> None:
        threading.Thread(
            target=self.send_message_sync,
            args=(text, event_type),
            daemon=True,
            name="TelegramSend",
        ).start()

    def send_document_sync(self, filename: str, file_bytes: bytes, caption: str = "") -> dict[str, Any]:
        token, chat_id = cfg.load_telegram_credentials()
        if not token or not chat_id:
            return {"ok": False, "error": "Telegram Bot Token or Chat ID not set yet."}
        boundary = f"----NextronicBoundary{uuid.uuid4().hex}"
        parts = []
        for field_name, val in (("chat_id", chat_id), ("caption", caption)):
            parts.append(
                f"--{boundary}\r\nContent-Disposition: form-data; name=\"{field_name}\"\r\n\r\n{val}\r\n".encode("utf-8")
            )
        parts.append(
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"document\"; filename=\"{filename}\"\r\nContent-Type: application/octet-stream\r\n\r\n".encode("utf-8")
            + file_bytes
            + b"\r\n"
        )
        parts.append(f"--{boundary}--\r\n".encode("utf-8"))
        body = b"".join(parts)
        url = f"https://api.telegram.org/bot{token}/sendDocument"
        try:
            req = urllib.request.Request(
                url,
                data=body,
                headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=20) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                ok = bool(data.get("ok"))
                memory_store.log_telegram("report_upload", f"Uploaded {filename}", ok, "Sent" if ok else str(data))
                return {"ok": ok, "filename": filename}
        except Exception as exc:
            memory_store.log_telegram("report_upload", f"Uploaded {filename}", False, str(exc))
            return {"ok": False, "error": str(exc)}
