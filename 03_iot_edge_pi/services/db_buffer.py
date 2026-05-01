import os
import sqlite3
from datetime import datetime

DB_PATH = "services/local_buffer.db"

def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS buffer
                    (id INTEGER PRIMARY KEY, device_id TEXT, label TEXT,
                    score REAL, image_path TEXT, timestamp DATETIME)''')
    conn.commit()
    conn.close()

# lưu dữ liệu vào ổ đĩa nếu mat mang
def save_to_buffer(device_id, label, score, image_numpy):
    os.makedirs("statics/temp_captures", exist_ok=True)
    filename = f"static/temp_captures/offline_{int(datetime.now().timestamp())}.jpg"

    import cv2
    cv2.imwrite(filename, cv2.cvtColor(image_numpy, cv2.RGB2BGR))

    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("INSERT INTO buffer (device_id, label, score, image_path) VALUES (?, ?, ?, ?)",
              (device_id, label, score, filename))
    conn.commit()
    conn.close()
    print(f"Đã lưu vào buffer: {filename}")