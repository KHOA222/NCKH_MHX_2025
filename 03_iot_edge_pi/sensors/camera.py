import numpy as np
import time

try:
    from picam2 import Picamera2
except ImportError:
    Picamera2 = None

class PiCameraDriver:
    def __init__(self, width=1920, height=1080):
        self.width=width,
        self.height=height,
        self.cam = None

        if Picamera2:
            print("Đang khởi động Picamera2...")
            self.cam = Picamera2()
            config = self.cam.create_configuration(main={"size": (self.widht, self.height), "format": "RGB888"})
            self.cam.configure(config)
            self.cam.start()
            time.sleep(2)
            print(f"Camera sẵn sàng: {self.width}x{self.height}")
        else:
            print("Camera không thể thiết lập")

    def capture(self):
        if self.cam:
            return self.cam.capture_array()
        else:
            return np.random.randint(0, 255, (self.height, self.width, 3), dtype=np.unit8)

    def close(self):
        if self.cam:
            self.cam.stop()
            self.cam.close()