import cv2
import requests
import io

def optimize_and_send(image_numpy, api_url, device_id, label, score):
    h, w = image_numpy.shape[:2]
    max_dim = 1280
    if max(h, w) > max_dim:
        scale = max_dim / max(h, w)
        image_numpy = cv2.resize(image_numpy, (int(w * scale)), (int(h * scale)))

    success, encoded_img = cv2.imencode(".jpg", image_numpy, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    if not success:
        return False

    virtual_file = io.BytesIO(encoded_img.tobytes())

    files = {"file": ("capture.jpg", virtual_file, "image/jpeg")}
    data = {"device_id": device_id, "label": label, "score": score}

    try:
        res = requests.post(api_url, data=data, files=files, timeout=10)
        return res.status_code == 200
    except Exception as e:
        print(f"Gửi lỗi: {e}")
        return False