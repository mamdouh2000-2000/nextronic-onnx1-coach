"""Dual Voice System: Instant Local Bilingual TTS (espeak-ng -> paplay) + Collaborative Gemini Live Assistant."""
from __future__ import annotations

import asyncio
import base64
import queue
import shutil
import subprocess
import threading
import time
from datetime import datetime

import numpy as np

import config as cfg
import memory_store

try:
    import sounddevice as sd
except Exception:
    sd = None

try:
    from google import genai
    from google.genai import types
except Exception:
    genai = types = None


class LocalSpeechQueue:
    """Offline low-latency TTS queue routing to default PipeWire/Bluetooth speaker (`espeak-ng | paplay`)."""

    def __init__(self, speed: int = 145, volume: int = 175):
        self.speed = speed
        self.volume = volume
        self.jobs: queue.PriorityQueue = queue.PriorityQueue()
        self.seq = 0
        self.lock = threading.Lock()
        self.closed = False
        self.worker = threading.Thread(target=self._run, name="NextronicTTS", daemon=True)
        self.worker.start()

    def say(self, text: str, lang: str = "en", priority: int = 10):
        text = " ".join(str(text or "").split()).strip()
        if not text or self.closed:
            return
        with self.lock:
            self.seq += 1
            self.jobs.put((priority, self.seq, text, "ar" if lang == "ar" else "en-us"))

    def _play(self, text: str, voice: str):
        espeak = shutil.which("espeak-ng") or shutil.which("espeak")
        if not espeak:
            return
        paplay = shutil.which("paplay")
        if paplay:
            gen = subprocess.Popen([espeak, "--stdout", "-v", voice, "-s", str(self.speed), "-a", str(self.volume), text], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
            ply = subprocess.Popen([paplay], stdin=gen.stdout, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            gen.stdout.close()
            ply.wait(); gen.wait()
        else:
            subprocess.run([espeak, "-v", voice, "-s", str(self.speed), "-a", str(self.volume), text], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def _run(self):
        while not self.closed:
            try:
                _, _, text, voice = self.jobs.get(timeout=0.5)
            except queue.Empty:
                continue
            try:
                if text:
                    self._play(text, voice)
            except Exception:
                pass
            finally:
                self.jobs.task_done()

    def stop(self):
        self.closed = True


def _resample_pcm16(pcm_bytes: bytes, old_rate: int, new_rate: int) -> bytes:
    if not pcm_bytes or old_rate == new_rate:
        return pcm_bytes
    src = np.frombuffer(pcm_bytes, dtype="<i2")
    if src.size == 0:
        return pcm_bytes
    n = max(1, round(src.size * new_rate / old_rate))
    out = np.interp(np.linspace(0, src.size - 1, n, dtype=np.float32), np.arange(src.size, dtype=np.float32), src.astype(np.float32))
    np.clip(out, -32768, 32767, out=out)
    return out.astype("<i2").tobytes()


def choose_device(kind: str, requested=None):
    if sd is None:
        return None, None
    devs = sd.query_devices()
    if requested is not None:
        idx = int(requested) if str(requested).isdigit() else requested
        return idx, sd.query_devices(idx, kind=kind)
    chan_key = "max_input_channels" if kind == "input" else "max_output_channels"
    prefs = ("usb", "jieli", "pipewire", "pulse") if kind == "input" else ("pipewire", "pulse")
    for p in prefs:
        for idx, d in enumerate(devs):
            if int(d[chan_key]) > 0 and p in d["name"].lower():
                return idx, d
    try:
        idx = sd.default.device[0 if kind == "input" else 1]
        if idx is not None and int(idx) >= 0:
            info = sd.query_devices(int(idx))
            if int(info[chan_key]) > 0:
                return int(idx), info
    except Exception:
        pass
    return None, None


class CollaborativeVoiceAssistant:
    """Gemini Live real-time conversational partner + caregiver assistant (with Standby mode)."""

    def __init__(self, app):
        self.app = app
        self.status = "STANDBY"
        self.mic_muted = True
        self.sleep_requested = True
        self.prompt_queue: asyncio.Queue | None = None
        self.wake_event: asyncio.Event | None = None
        self.done_evt: asyncio.Event | None = None

    def get_status(self) -> dict:
        return {
            "status": self.status,
            "mic_muted": self.mic_muted,
            "has_api_key": bool(cfg.load_api_key()),
            "mode": self.app.args.voice_mode,
        }

    def wake(self):
        self.sleep_requested = False
        self.mic_muted = False
        if self.app.loop and self.wake_event:
            self.app.loop.call_soon_threadsafe(self.wake_event.set)
        self.app.broadcast_voice()

    def sleep(self):
        self.sleep_requested = True
        self.mic_muted = True
        if self.app.loop and self.done_evt:
            self.app.loop.call_soon_threadsafe(self.done_evt.set)
        self.app.broadcast_voice()

    def toggle_mute(self) -> bool:
        self.mic_muted = not self.mic_muted
        if not self.mic_muted:
            self.sleep_requested = False
            if self.app.loop and self.wake_event:
                self.app.loop.call_soon_threadsafe(self.wake_event.set)
        self.app.broadcast_voice()
        return self.mic_muted

    def send_text(self, text: str):
        memory_store.log_voice_message(self.app.session_id, "user", text)
        if self.app.web:
            self.app.web.broadcast_threadsafe({"type": "transcript", "role": "user", "text": text, "timestamp": datetime.now().strftime("%H:%M:%S")})
        if self.app.loop and self.prompt_queue:
            self.app.loop.call_soon_threadsafe(self.prompt_queue.put_nowait, text)
            self.sleep_requested = False
            if self.wake_event:
                self.app.loop.call_soon_threadsafe(self.wake_event.set)

    async def run_loop(self, stop_event: asyncio.Event):
        self.prompt_queue = asyncio.Queue()
        self.wake_event = asyncio.Event()
        if self.app.args.voice_mode == "off":
            self.status = "OFF"; return
        if self.app.args.voice_mode == "live":
            self.sleep_requested = False; self.mic_muted = False

        while not stop_event.is_set():
            api_key = cfg.load_api_key()
            if not api_key or genai is None:
                self.status = "WAITING_API_KEY"
                self.app.broadcast_voice()
                await asyncio.sleep(3.5)
                continue
            if self.sleep_requested:
                self.status = "STANDBY"
                self.app.broadcast_voice()
                self.wake_event.clear()
                await self.wake_event.wait()
                if stop_event.is_set():
                    break
            await self._run_session(api_key)
            if not self.sleep_requested and not stop_event.is_set():
                await asyncio.sleep(3.0)

    async def _run_session(self, api_key: str):
        in_id, in_info = choose_device("input", self.app.args.mic)
        out_id, out_info = choose_device("output", self.app.args.speaker)
        in_rate = int(in_info["default_samplerate"]) if in_info else cfg.AUDIO_IN_RATE

        client = genai.Client(api_key=api_key, http_options={"api_version": cfg.GOOGLE_GENAI_API_VERSION})
        sys_prompt = (
            "You are NEXTRONIC Assistive Voice Companion for a person with Cerebral Palsy and their caregiver. "
            "Be warm, empathetic, concise, and collaborative in Arabic or English matching the user. "
            "Use tools to check live eye-gaze AAC status, biometric safety sensors (MPU6050/MAX30102), "
            "or notify the caregiver on Telegram immediately if help is requested. Never diagnose medical conditions.\n\n"
            + memory_store.build_voice_context()
        )
        tools = [
            types.Tool(function_declarations=[
                types.FunctionDeclaration(name="get_patient_status", description="Get live eye-gaze AAC state, recent spoken message, and biometric MPU/MAX sensor safety.", parameters=types.Schema(type="OBJECT", properties={})),
                types.FunctionDeclaration(name="notify_caregiver_telegram", description="Send an immediate message to the caregiver on Telegram.", parameters=types.Schema(type="OBJECT", properties={"message": types.Schema(type="STRING")}, required=["message"])),
                types.FunctionDeclaration(name="switch_aac_mode", description="Switch between gaze mode and blink mode.", parameters=types.Schema(type="OBJECT", properties={"mode": types.Schema(type="STRING")}, required=["mode"])),
                types.FunctionDeclaration(name="enter_standby", description="Put the voice assistant into standby mode.", parameters=types.Schema(type="OBJECT", properties={})),
            ])
        ]
        live_cfg = {
            "response_modalities": ["AUDIO"],
            "input_audio_transcription": {},
            "output_audio_transcription": {},
            "speech_config": {"voice_config": {"prebuilt_voice_config": {"voice_name": cfg.GEMINI_VOICE_NAME}}},
            "system_instruction": sys_prompt,
            "tools": tools,
        }

        for model_name in cfg.GEMINI_LIVE_MODELS:
            try:
                self.status = "CONNECTING"; self.app.broadcast_voice()
                async with client.aio.live.connect(model=model_name, config=live_cfg) as session:
                    self.status = "LIVE"; self.app.broadcast_voice()
                    done_evt = asyncio.Event(); self.done_evt = done_evt
                    mic_q: asyncio.Queue = asyncio.Queue(maxsize=120)
                    spk_q: queue.Queue = queue.Queue(maxsize=260)
                    flush_spk = threading.Event()
                    spk_state = {"audio": None, "pos": 0, "last_play": 0.0}

                    def mic_cb(indata, frames, ti, st):
                        if self.mic_muted or self.app.loop is None or self.app.loop.is_closed():
                            return
                        raw = indata[:, 0].copy().astype("<i2", copy=False).tobytes()
                        def _push():
                            if mic_q.full():
                                try: mic_q.get_nowait()
                                except Exception: pass
                            try: mic_q.put_nowait(raw)
                            except Exception: pass
                        try: self.app.loop.call_soon_threadsafe(_push)
                        except Exception: pass

                    def spk_cb(outdata, frames, ti, st):
                        outdata.fill(0); out = outdata[:, 0]; wr = 0
                        if flush_spk.is_set():
                            spk_state["audio"] = None; spk_state["pos"] = 0
                            while not spk_q.empty():
                                try: spk_q.get_nowait()
                                except queue.Empty: break
                            flush_spk.clear()
                        while wr < frames:
                            cur = spk_state["audio"]; pos = spk_state["pos"]
                            if cur is None or pos >= len(cur):
                                try: cur = spk_q.get_nowait()
                                except queue.Empty: break
                                spk_state["audio"] = cur; spk_state["pos"] = 0; pos = 0
                            c = min(frames - wr, len(cur) - pos)
                            out[wr:wr + c] = cur[pos:pos + c]; wr += c; spk_state["pos"] += c
                            spk_state["last_play"] = time.monotonic()

                    async def send_mic():
                        while not done_evt.is_set():
                            try: raw = await asyncio.wait_for(mic_q.get(), timeout=0.25)
                            except asyncio.TimeoutError: continue
                            pcm = _resample_pcm16(raw, in_rate, cfg.AUDIO_IN_RATE)
                            try: await session.send_realtime_input(audio=types.Blob(data=pcm, mime_type="audio/pcm;rate=16000"))
                            except Exception: done_evt.set(); break

                    async def send_prompts():
                        while not done_evt.is_set():
                            try: txt = await asyncio.wait_for(self.prompt_queue.get(), timeout=0.35)
                            except asyncio.TimeoutError: continue
                            try: await session.send_realtime_input(text=txt)
                            except Exception: done_evt.set(); break

                    async def recv_loop():
                        try:
                            while not done_evt.is_set():
                                u_buf, a_buf = [], []
                                async for resp in session.receive():
                                    sc = getattr(resp, "server_content", None)
                                    if sc:
                                        if getattr(sc, "interrupted", False): flush_spk.set()
                                        it = getattr(sc, "input_transcription", None)
                                        if it and getattr(it, "text", None):
                                            u_buf.append(it.text.strip())
                                            if self.app.web:
                                                await self.app.web.broadcast({"type": "transcript", "role": "user", "text": it.text.strip(), "timestamp": datetime.now().strftime("%H:%M:%S")})
                                        ot = getattr(sc, "output_transcription", None)
                                        if ot and getattr(ot, "text", None):
                                            a_buf.append(ot.text.strip())
                                            if self.app.web:
                                                await self.app.web.broadcast({"type": "transcript", "role": "assistant", "text": ot.text.strip(), "timestamp": datetime.now().strftime("%H:%M:%S")})
                                        mt = getattr(sc, "model_turn", None)
                                        if mt:
                                            for pt in mt.parts:
                                                inl = getattr(pt, "inline_data", None)
                                                if inl and getattr(inl, "data", None):
                                                    ab = base64.b64decode(inl.data) if isinstance(inl.data, str) else inl.data
                                                    ab = ab[:len(ab) - (len(ab) % 2)]
                                                    if ab:
                                                        try: spk_q.put_nowait(np.frombuffer(ab, dtype="<i2").copy())
                                                        except queue.Full: pass
                                        if getattr(sc, "turn_complete", False):
                                            if u_buf: memory_store.log_voice_message(self.app.session_id, "user", " ".join(u_buf))
                                            if a_buf: memory_store.log_voice_message(self.app.session_id, "assistant", " ".join(a_buf))
                                            break
                                    tc = getattr(resp, "tool_call", None)
                                    if tc and getattr(tc, "function_calls", None):
                                        rlist = []
                                        for fc in tc.function_calls:
                                            fa = fc.args or {}
                                            if fc.name == "get_patient_status":
                                                rd = {"aac": self.app.gaze.get_ui_state(), "sensors": self.app.sensors.get_snapshot()}
                                            elif fc.name == "notify_caregiver_telegram":
                                                rd = self.app.telegram.send_message_sync(f"🤖 <b>Voice Assistant Alert:</b>\n{fa.get('message', 'Patient needs attention')}", "voice_alert")
                                            elif fc.name == "switch_aac_mode":
                                                rd = self.app.gaze.update_settings({"interaction_mode": fa.get("mode", "gaze")})
                                            elif fc.name == "enter_standby":
                                                self.sleep_requested = True; self.mic_muted = True; done_evt.set(); rd = {"ok": True}
                                            else:
                                                rd = {"ok": False}
                                            rlist.append(types.FunctionResponse(id=fc.id, name=fc.name, response=rd))
                                        await session.send_tool_response(function_responses=rlist)
                        except asyncio.CancelledError:
                            raise
                        except Exception:
                            done_evt.set()

                    in_s = out_s = None
                    tasks = [asyncio.create_task(send_prompts()), asyncio.create_task(recv_loop())]
                    try:
                        if sd is not None and out_id is not None:
                            out_s = sd.OutputStream(device=out_id, samplerate=cfg.AUDIO_OUT_RATE, channels=1, dtype="int16", blocksize=960, callback=spk_cb)
                            out_s.start()
                        if sd is not None and in_id is not None:
                            in_s = sd.InputStream(device=in_id, samplerate=in_rate, channels=1, dtype="int16", blocksize=max(1, round(in_rate * (cfg.AUDIO_CHUNK_MS / 1000.0))), callback=mic_cb)
                            in_s.start(); tasks.append(asyncio.create_task(send_mic()))
                        done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                        done_evt.set()
                        for t in done:
                            try: t.result()
                            except Exception: pass
                        for t in pending: t.cancel()
                        await asyncio.gather(*pending, return_exceptions=True)
                    finally:
                        for s in (in_s, out_s):
                            if s:
                                try: s.stop(); s.close()
                                except Exception: pass
                    self.done_evt = None
                    try: client.close()
                    except Exception: pass
                    return
            except Exception as exc:
                print(f"[VOICE WARN] {model_name}: {exc}", flush=True)
        try: client.close()
        except Exception: pass
