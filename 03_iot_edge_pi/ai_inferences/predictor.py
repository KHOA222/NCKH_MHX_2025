import onnxruntime as ort
import numpy as np
import cv2
from . import utils


class YoloPoseONNX:
    def __init__(self, model_path, input_size=640):
        print(f"Loading AI Model: {model_path}")
        self.session = ort.InferenceSession(model_path, providers=['CPUExecutionProvider'])
        self.input_size = input_size

        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

    def preprocess(self, image):
        self.orig_h, self.orig_w = image.shape[:2]

        img_resized = cv2.resize(image, (self.input_size, self.input_size))

        blob = cv2.dnn.blobFromImage(img_resized, scalefactor=1 / 255.0, size=(self.input_size, self.input_size),
                                     swapRB=False, crop=False)
        return blob

    def infer(self, image_rgb):
        input_tensor = self.preprocess(image_rgb)

        outputs = self.session.run([self.output_name], {self.input_name: input_tensor})

        raw_output = outputs[0][0]  # Bỏ batch dim -> [56, 8400]

        scores = raw_output[4, :]
        best_idx = np.argmax(scores)
        best_score = scores[best_idx]

        label = "person" if best_score > 0.5 else "unknown"

        keypoints = []

        return label, float(best_score), keypoints

    def draw_on_original(self, image_high_res, keypoints):
        return utils.draw_keypoints(image_high_res, keypoints)