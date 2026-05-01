import os
from dotenv import load_dotenv

load_dotenv()

class Settings:
    SERVER_URL = os.getenv()
    DEVICE_ID = os.getenv()

    #AI config
    CONF_THRESH = float(os.getenv("CONFIDENCE_THRESHOLD", 0.5))
    IOU_THRESH = float(os.getenv("IOU_THRESHOLD", 0.45))
    AI_INPUT_SIZE = 640

    #CAMERA config
    CAM_WIDTH = 1920
    CAM_HEIGHT = 1080

    #SCHEDULE config
    BATCH_INTERVAL = int(os.getenv("BATCH_INTERVAL_MINUTES", 10))
    BURST_COUNT = int(os.getenv("BURST_COUNT", 10))
    BURST_DELAY = int(os.getenv("BURST_DELAY_SECONDS", 5))

config = Settings()