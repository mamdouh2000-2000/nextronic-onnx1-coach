import math
import queue
import shutil
import subprocess
import threading
import time
from typing import Optional


# Load the existing NEXTRONIC eye-gaze application.
try:
    import nex_gaze_system as eye_app
except Exception as exc:
    raise SystemExit(
        "Cannot load nex_gaze_system.py. Keep this launcher "
        "in the same folder as that file.\n"
        f"Details: {exc}"
    )


# ============================================================
# AUDIO SYSTEM
# Uses the operating system's DEFAULT audio output.
# If Bluetooth is the default output, speech goes to Bluetooth.
# ============================================================

class SpeechQueue:

    def __init__(self, voice="en-us", speed=145, volume=170):
        self.voice = voice
        self.speed = speed
        self.volume = volume

        self.jobs = queue.PriorityQueue()
        self.sequence = 0
        self.lock = threading.Lock()
        self.closed = False

        self.worker = threading.Thread(
            target=self._run,
            daemon=True,
            name="NEXTRONIC-Audio"
        )
        self.worker.start()

    @staticmethod
    def available():
        return shutil.which("espeak-ng") is not None

    @staticmethod
    def show_default_output():
        if not shutil.which("pactl"):
            print("[AUDIO] Default system output will be used.")
            return

        try:
            result = subprocess.run(
                ["pactl", "get-default-sink"],
                capture_output=True,
                text=True,
                timeout=3
            )

            if result.returncode == 0:
                print("[AUDIO] Default output:", result.stdout.strip())
            else:
                print("[AUDIO] Could not read default output.")

        except Exception as exc:
            print("[AUDIO] Output information error:", exc)

    def say(self, text, priority=10):
        finished = threading.Event()

        text = " ".join(str(text).split()).strip()

        if not text or self.closed:
            finished.set()
            return finished

        with self.lock:
            self.sequence += 1
            self.jobs.put(
                (priority, self.sequence, text, finished)
            )

        return finished

    def _play(self, text):
        espeak = shutil.which("espeak-ng")

        if not espeak:
            raise RuntimeError("espeak-ng is not installed")

        paplay = shutil.which("paplay")

        # Preferred route:
        # eSpeak generates WAV -> paplay -> default Bluetooth/PipeWire sink.
        if paplay:

            generator = subprocess.Popen(
                [
                    espeak,
                    "--stdout",
                    "-v", self.voice,
                    "-s", str(self.speed),
                    "-a", str(self.volume),
                    text
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL
            )

            player = subprocess.Popen(
                [paplay],
                stdin=generator.stdout,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL
            )

            generator.stdout.close()

            player_code = player.wait()
            generator_code = generator.wait()

            if player_code == 0 and generator_code == 0:
                return

            print("[AUDIO] Bluetooth/default audio playback failed.")

        # Fallback to eSpeak's configured default audio device.
        subprocess.run(
            [
                espeak,
                "-v", self.voice,
                "-s", str(self.speed),
                "-a", str(self.volume),
                text
            ],
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL
        )

    def _run(self):

        while True:
            priority, number, text, finished = self.jobs.get()

            try:
                if text is None:
                    return

                self._play(text)

            except Exception as exc:
                print("[AUDIO] Speech error:", exc)

            finally:
                if finished is not None:
                    finished.set()

                self.jobs.task_done()

    def stop(self):

        if self.closed:
            return

        self.closed = True

        self.jobs.join()

        self.jobs.put(
            (10**9, 10**9, None, None)
        )

        self.worker.join(timeout=3)


# ============================================================
# MPU6050 MOTION SAFETY
# Calibrates every time the application starts.
# Detects sudden movement and announces it.
# ============================================================

class MPU6050Safety:

    ADDRESS = 0x68

    PWR_MGMT_1 = 0x6B
    GYRO_CONFIG = 0x1B
    ACCEL_CONFIG = 0x1C
    DATA_START = 0x3B

    SAMPLE_RATE = 50
    CALIBRATION_SAMPLES = 120

    # Initial detection thresholds.
    GYRO_SHAKE_DPS = 155.0
    DYNAMIC_ACCEL_G = 0.55

    QUIET_GYRO_DPS = 45.0
    QUIET_DYNAMIC_G = 0.16

    QUIET_REARM_SECONDS = 1.8

    def __init__(self, on_shake):
        self.on_shake = on_shake

        self.bus = None
        self.thread = None
        self.stop_event = threading.Event()

        self.gyro_bias = (0.0, 0.0, 0.0)
        self.gravity = (0.0, 0.0, 1.0)

        self.started = False

    @staticmethod
    def signed16(high, low):
        value = (high << 8) | low

        if value >= 32768:
            value -= 65536

        return value

    def read_sensor(self):

        data = self.bus.read_i2c_block_data(
            self.ADDRESS,
            self.DATA_START,
            14
        )

        ax = self.signed16(data[0], data[1]) / 16384.0
        ay = self.signed16(data[2], data[3]) / 16384.0
        az = self.signed16(data[4], data[5]) / 16384.0

        gx = self.signed16(data[8], data[9]) / 131.0
        gy = self.signed16(data[10], data[11]) / 131.0
        gz = self.signed16(data[12], data[13]) / 131.0

        return (ax, ay, az), (gx, gy, gz)

    def start(self):

        if self.started:
            return True

        try:
            from smbus2 import SMBus

            self.bus = SMBus(1)

            # Wake the MPU6050.
            self.bus.write_byte_data(
                self.ADDRESS,
                self.PWR_MGMT_1,
                0x00
            )

            # Gyroscope range: +/-250 degrees/second.
            self.bus.write_byte_data(
                self.ADDRESS,
                self.GYRO_CONFIG,
                0x00
            )

            # Accelerometer range: +/-2g.
            self.bus.write_byte_data(
                self.ADDRESS,
                self.ACCEL_CONFIG,
                0x00
            )

            time.sleep(0.15)

            print("[SAFETY] Keep the device completely still.")
            print("[SAFETY] Starting gyroscope calibration...")

            calibrated = False

            # Retry calibration up to three times.
            for attempt in range(1, 4):

                accel_samples = []
                gyro_samples = []

                for _ in range(self.CALIBRATION_SAMPLES):

                    accel, gyro = self.read_sensor()

                    accel_samples.append(accel)
                    gyro_samples.append(gyro)

                    time.sleep(1.0 / self.SAMPLE_RATE)

                gyro_mean = tuple(
                    sum(sample[i] for sample in gyro_samples)
                    / len(gyro_samples)
                    for i in range(3)
                )

                accel_mean = tuple(
                    sum(sample[i] for sample in accel_samples)
                    / len(accel_samples)
                    for i in range(3)
                )

                gyro_rms = math.sqrt(
                    sum(
                        (sample[i] - gyro_mean[i]) ** 2
                        for sample in gyro_samples
                        for i in range(3)
                    )
                    / (len(gyro_samples) * 3)
                )

                accel_rms = math.sqrt(
                    sum(
                        (sample[i] - accel_mean[i]) ** 2
                        for sample in accel_samples
                        for i in range(3)
                    )
                    / (len(accel_samples) * 3)
                )

                if gyro_rms <= 8.0 and accel_rms <= 0.10:

                    self.gyro_bias = gyro_mean
                    self.gravity = accel_mean

                    calibrated = True
                    break

                print(
                    f"[SAFETY] Movement detected during calibration. "
                    f"Attempt {attempt}/3. Keep still."
                )

                time.sleep(0.4)

            if not calibrated:
                raise RuntimeError(
                    "Calibration failed because the device was moving."
                )

            self.stop_event.clear()

            self.thread = threading.Thread(
                target=self.monitor,
                daemon=True,
                name="MPU6050-Monitor"
            )

            self.thread.start()

            self.started = True

            print("[SAFETY] Gyroscope calibration completed.")
            print("[SAFETY] Motion monitoring is now active.")

            return True

        except Exception as exc:

            print("[SAFETY] Startup error:", exc)

            self.stop()
            return False

    def monitor(self):

        period = 1.0 / self.SAMPLE_RATE

        gravity = list(self.gravity)

        alert_active = False
        quiet_since = None
        trigger_count = 0

        while not self.stop_event.is_set():

            start_time = time.monotonic()

            try:
                accel, gyro_raw = self.read_sensor()

            except Exception as exc:
                print("[SAFETY] I2C read error:", exc)
                self.stop_event.wait(0.25)
                continue

            # Remove gyroscope calibration bias.
            gyro = tuple(
                gyro_raw[i] - self.gyro_bias[i]
                for i in range(3)
            )

            gyro_speed = math.sqrt(
                sum(value * value for value in gyro)
            )

            # Slowly estimate gravity to separate it from sudden movement.
            alpha = 0.035

            for i in range(3):
                gravity[i] = (
                    (1.0 - alpha) * gravity[i]
                    + alpha * accel[i]
                )

            dynamic_accel = math.sqrt(
                sum(
                    (accel[i] - gravity[i]) ** 2
                    for i in range(3)
                )
            )

            strong_motion = (
                gyro_speed >= self.GYRO_SHAKE_DPS
                or dynamic_accel >= self.DYNAMIC_ACCEL_G
            )

            if not alert_active:

                if strong_motion:
                    trigger_count += 1
                else:
                    trigger_count = 0

                # Two consecutive samples avoid single-sample spikes.
                if trigger_count >= 2:

                    alert_active = True
                    quiet_since = None
                    trigger_count = 0

                    try:
                        self.on_shake()
                    except Exception as exc:
                        print("[SAFETY] Alert error:", exc)

            else:

                quiet = (
                    gyro_speed <= self.QUIET_GYRO_DPS
                    and dynamic_accel <= self.QUIET_DYNAMIC_G
                )

                if quiet:

                    if quiet_since is None:
                        quiet_since = start_time

                    elif (
                        start_time - quiet_since
                        >= self.QUIET_REARM_SECONDS
                    ):
                        alert_active = False
                        quiet_since = None

                else:
                    quiet_since = None

            elapsed = time.monotonic() - start_time

            self.stop_event.wait(
                max(0.0, period - elapsed)
            )

    def stop(self):

        self.stop_event.set()

        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=1.5)

        self.thread = None

        if self.bus is not None:

            try:
                self.bus.close()
            except Exception:
                pass

            self.bus = None

        self.started = False


# ============================================================
# MAIN APPLICATION
# ============================================================

def main():

    speech = SpeechQueue(
        voice="en-us",
        speed=145,
        volume=170
    )

    safety = None

    def announce_shake():

        # Do not interrupt the AAC phrase already being spoken.
        def delayed_alert():

            deadline = time.monotonic() + 20.0

            while time.monotonic() < deadline:

                if not bool(
                    getattr(eye_app, "speaking", False)
                ):
                    break

                time.sleep(0.12)

            speech.say(
                "Warning. The device has been shaken.",
                priority=0
            )

        threading.Thread(
            target=delayed_alert,
            daemon=True,
            name="Shake-Voice-Alert"
        ).start()

    try:

        print("\n====================================")
        print("       NEXTRONIC STARTING")
        print("====================================\n")

        SpeechQueue.show_default_output()

        if not speech.available():

            print("[AUDIO] eSpeak NG is missing.")
            print("Run: sudo apt install espeak-ng")

        else:

            if not shutil.which("paplay"):
                print("[AUDIO] Install pulseaudio-utils for default-output playback.")

            speech.say(
                "Please keep the device still while motion safety calibrates.",
                priority=0
            ).wait(timeout=8)

        # Calibrate the MPU6050 on every application launch.
        safety = MPU6050Safety(
            on_shake=announce_shake
        )

        if safety.start():

            speech.say(
                "Motion safety is active.",
                priority=5
            )

        else:

            speech.say(
                "Motion sensor calibration failed. "
                "Communication remains available.",
                priority=1
            )

        # Start the existing gaze AAC system.
        app_main = getattr(eye_app, "main", None)

        if not callable(app_main):
            raise RuntimeError(
                "nex_gaze_system.py does not contain main()."
            )

        print("[NEXTRONIC] Starting eye-gaze communication...")
        app_main()

        return 0

    except KeyboardInterrupt:

        print("\n[NEXTRONIC] Stopped by user.")
        return 0

    finally:

        if safety is not None:
            safety.stop()

        speech.stop()


if __name__ == "__main__":
    raise SystemExit(main())

