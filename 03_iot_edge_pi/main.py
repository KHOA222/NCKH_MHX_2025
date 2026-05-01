import time
import cv2
from configs.settings import config
from google.protobuf.proto import serialize_length_prefixed
from sqlalchemy.ext.orderinglist import count_from_n_factory

from sensors.camera import PiCameraDriver
from services import api_client, db_buffer
from ai_inferences.predictor import YoloPoseONNX

def main():
    db_buffer.init_db()
    camera = PiCameraDriver(width=config.CAM_WIDTH, height=config.CAM_HEIGHT)

    # Chưa có model
    model_path = "ai_inferences/models/yolo11n-pose.onnx"

    ai_engine = YoloPoseONNX(model_path, input_size=config.AI_INPUT_SIZE)

    print("Hệ thống bắt đầu hoạt động...")
    print(f"Chu kỳ: {config.BATCH_INTERVAL / 60} phút | Chụp: {config.BURST_COUNT} ảnh")

    try:
        while True:
            print(f"\n--- BẮT ĐẦU CHU KỲ CHỤP ---")

            for i in range(config.BURST_COUNT):
                start_time = time.time()

                frame_hd = camera.capture()

                label, score, kpts = ai_engine.infer(frame_hd)

                print(f"Ảnh {i+1}/{config.BURST_COUNT}: {label} ({score: .2f})")

                if score >= config.CONF_THRESH:
                    frame_bgr = cv2.cvtColor(frame_hd, cv2.COLOR_RGB2BGR)

                    sent = api_client.optimize_and_send(
                        frame_bgr,
                        config.SERVER_URL,
                        config.DEVICE_ID,
                        label,
                        score
                    )

                    if not sent:
                        print("Mat mang -> Luu buffer")
                        db_buffer.save_to_buffer(config.DEVICE_ID, label, score, frame_hd)
                else:
                    print("Skipped (Low confidence)")

                process_time = time.time() - start_time
                sleep_time = max(0, config.BURST_DELAY - process_time)
                time.sleep(sleep_time)

            print(f"Chờ {config.BATCH_INTERVAL/60} phút ...")
            time.sleep(config.BATCH_INTERVAL)

    except KeyboardInterrupt:
        print("Dừng chương trình")
        camera.close()

if __name__ == "__main__":
    main()