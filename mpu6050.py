
import struct
import time
from smbus2 import SMBus

ADDR = 0x68
KEYS = ["ax", "ay", "az", "gx", "gy", "gz"]

class MPU6050:
    def __init__(self, bus=1, addr=ADDR):
        self.bus = SMBus(bus)
        self.addr = addr
        self.offsets = {k: 0.0 for k in KEYS}

        # Wake up sensor
        self.bus.write_byte_data(addr, 0x6B, 0x01)
        time.sleep(0.1)

        # Accelerometer: ±2g
        self.bus.write_byte_data(addr, 0x1C, 0x00)

        # Gyroscope: ±250 degrees/second
        self.bus.write_byte_data(addr, 0x1B, 0x00)
        time.sleep(0.1)

    def read_uncalibrated(self):
        d = self.bus.read_i2c_block_data(self.addr, 0x3B, 14)
        ax, ay, az, _, gx, gy, gz = struct.unpack(">hhhhhhh", bytes(d))

        return {
            "ax": ax / 16384.0,
            "ay": ay / 16384.0,
            "az": az / 16384.0,
            "gx": gx / 131.0,
            "gy": gy / 131.0,
            "gz": gz / 131.0
        }

    def close(self):
        self.bus.close()

