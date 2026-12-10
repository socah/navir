# import akida_models
# from cnn2snn import set_akida_version, AkidaVersion
import hashlib
import numpy as np
import cv2
# import cnn2snn
import os
import time
import urllib.request
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import mediapipe as mp
from utils.lip_keypoints import ALL_80, BASIC_20

# from PIL import Image

FACE_LANDMARKER_FILENAME = 'face_landmarker_v2_with_blendshapes.task'
FACE_LANDMARKER_URL = (
    'https://storage.googleapis.com/mediapipe-models/face_landmarker/'
    'face_landmarker/float16/1/face_landmarker.task'
)
FACE_LANDMARKER_SHA256 = '64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff'


def _file_sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as source:
        for block in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def ensure_face_landmarker_model(model_folder):
    os.makedirs(model_folder, exist_ok=True)
    model_path = os.path.join(model_folder, FACE_LANDMARKER_FILENAME)
    if (
        not os.path.exists(model_path)
        or _file_sha256(model_path) != FACE_LANDMARKER_SHA256
    ):
        download_path = model_path + '.download'
        try:
            urllib.request.urlretrieve(FACE_LANDMARKER_URL, download_path)
            downloaded_sha256 = _file_sha256(download_path)
            if downloaded_sha256 != FACE_LANDMARKER_SHA256:
                raise RuntimeError(
                    f'Unexpected MediaPipe model checksum: {downloaded_sha256}'
                )
            os.replace(download_path, model_path)
        finally:
            if os.path.exists(download_path):
                os.remove(download_path)
    return model_path


class LipDetectionModelInterface():
    def __init__(
        self,
        model_folder,
        resize_height=32,
        resize_width=64,
        kalman_enabled=True,
        kalman_process_noise=1e-2,
        kalman_measurement_noise=1e-1,
        video_mode=False,
    ):
        face_landmarker_bundle_path = ensure_face_landmarker_model(model_folder)

        self.video_mode = bool(video_mode)
        self._last_timestamp_ms = -1
        base_options = python.BaseOptions(model_asset_path=face_landmarker_bundle_path)
        if self.video_mode:
            options = vision.FaceLandmarkerOptions(
                base_options=base_options,
                running_mode=vision.RunningMode.VIDEO,
                output_face_blendshapes=False,
                output_facial_transformation_matrixes=False,
                num_faces=1,
            )
        else:
            options = vision.FaceLandmarkerOptions(
                base_options=base_options,
                output_face_blendshapes=True,
                output_facial_transformation_matrixes=True,
                num_faces=1,
            )
        self.detector = vision.FaceLandmarker.create_from_options(options)
        self.resize_height = int(resize_height)
        self.resize_width = int(resize_width)
        self.kalman_enabled = bool(kalman_enabled)
        self.kalman_process_noise = float(kalman_process_noise)
        self.kalman_measurement_noise = float(kalman_measurement_noise)
        self._kalman_filter = self._create_bbox_kalman_filter()
        self._kalman_initialized = False

    def _prepare_image(self, frame, bgr_to_rgb=True):
        if bgr_to_rgb:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        else:
            frame_rgb = frame

        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        return frame_rgb, image

    def image_to_lips(self, frame, bgr_to_rgb=True, return_landmarks=False, return_bbox=False):
        frame_rgb, image = self._prepare_image(frame, bgr_to_rgb=bgr_to_rgb)

        if self.video_mode:
            ts_ms = max(self._last_timestamp_ms + 1, int(time.monotonic() * 1000))
            self._last_timestamp_ms = ts_ms
            detection_result = self.detector.detect_for_video(image, ts_ms)
        else:
            detection_result = self.detector.detect(image)

        # Process the detection result. In this case, visualize it.
        # annotated_image = draw_landmarks_on_image(image.numpy_view(), detection_result)

        # Extract lip landmarks from detection result.
        if not detection_result.face_landmarks:
            if return_bbox:
                return (None, None, None, None) if return_landmarks else (None, None)
            return None
        face_landmarks = detection_result.face_landmarks[0]
        raw_bbox = LipDetectionModelInterface.extract_lip_bbox(face_landmarks, frame_rgb.shape)
        smoothed_bbox = self._smooth_bbox(raw_bbox, frame_rgb.shape)
        lip_crop = LipDetectionModelInterface.crop_from_bbox(frame_rgb, smoothed_bbox)
        if lip_crop is None:
            if return_bbox:
                return (None, None, None, None) if return_landmarks else (None, None)
            return None
        lip_crop_resized = cv2.resize(
            lip_crop,
            (self.resize_width, self.resize_height),
            interpolation=cv2.INTER_LINEAR,
        )
        if return_landmarks:
            basic_landmarks = LipDetectionModelInterface.extract_landmark_coordinates(face_landmarks, BASIC_20)
            full_landmarks = LipDetectionModelInterface.extract_landmark_coordinates(face_landmarks, ALL_80)
            if return_bbox:
                return lip_crop_resized, smoothed_bbox, basic_landmarks, full_landmarks
            return lip_crop_resized, basic_landmarks, full_landmarks
        if return_bbox:
            return lip_crop_resized, smoothed_bbox
        return lip_crop_resized

    def crop_image(self, frame, bgr_to_rgb=True):
        return self.image_to_lips(frame, bgr_to_rgb=bgr_to_rgb)

    # MediaPipe face mesh lip indices
    # Upper lip: 61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291
    # Lower lip: 146, 91, 181, 84, 17, 314, 405, 321, 375, 291
    # Outer lip contour indices
    @staticmethod
    def extract_landmark_coordinates(face_landmarks, landmark_indices):
        lip_points = []
        for idx in landmark_indices:
            landmark = face_landmarks[idx]
            lip_points.append((landmark.x, landmark.y))
        return np.asarray(lip_points, dtype=np.float32)

    @staticmethod
    def extract_lip_region(face_landmarks, img):
        """
        Extract and crop the lip region from an image given face landmarks.
        
        Args:
            face_landmarks: MediaPipe face landmarks object
            img: Input image (numpy array)
        
        Returns:
            lip_crop: Cropped image containing the lip region
        """
        bbox = LipDetectionModelInterface.extract_lip_bbox(face_landmarks, img.shape)
        return LipDetectionModelInterface.crop_from_bbox(img, bbox)

    @staticmethod
    def extract_lip_bbox(face_landmarks, img_shape, padding_ratio=0.2):
        img_height, img_width = img_shape[:2]

        lip_points = LipDetectionModelInterface.extract_landmark_coordinates(face_landmarks, BASIC_20)
        lip_points = np.stack(
            [
                np.clip(np.rint(lip_points[:, 0] * img_width), 0, img_width - 1),
                np.clip(np.rint(lip_points[:, 1] * img_height), 0, img_height - 1),
            ],
            axis=-1,
        ).astype(np.float32)

        x_min, y_min = lip_points.min(axis=0)
        x_max, y_max = lip_points.max(axis=0)

        padding_x = float((x_max - x_min) * padding_ratio)
        padding_y = float((y_max - y_min) * padding_ratio)

        x_min -= padding_x
        y_min -= padding_y
        x_max += padding_x
        y_max += padding_y

        return np.asarray([x_min, y_min, x_max, y_max], dtype=np.float32)

    @staticmethod
    def crop_from_bbox(img, bbox):
        img_height, img_width = img.shape[:2]
        x_min, y_min, x_max, y_max = LipDetectionModelInterface._clip_bbox(bbox, img_width, img_height)

        if x_max <= x_min or y_max <= y_min:
            return None

        return img[y_min:y_max, x_min:x_max]

    @staticmethod
    def _clip_bbox(bbox, img_width, img_height):
        x_min, y_min, x_max, y_max = bbox
        x_min = int(np.clip(np.rint(x_min), 0, img_width - 1))
        y_min = int(np.clip(np.rint(y_min), 0, img_height - 1))
        x_max = int(np.clip(np.rint(x_max), x_min + 1, img_width))
        y_max = int(np.clip(np.rint(y_max), y_min + 1, img_height))
        return x_min, y_min, x_max, y_max

    def reset_tracking(self):
        self._kalman_filter = self._create_bbox_kalman_filter()
        self._kalman_initialized = False

    def _create_bbox_kalman_filter(self):
        # State: [cx, cy, w, h, vx, vy, vw, vh], measurement: [cx, cy, w, h]
        kalman = cv2.KalmanFilter(8, 4)
        dt = 1.0
        kalman.transitionMatrix = np.array(
            [
                [1, 0, 0, 0, dt, 0, 0, 0],
                [0, 1, 0, 0, 0, dt, 0, 0],
                [0, 0, 1, 0, 0, 0, dt, 0],
                [0, 0, 0, 1, 0, 0, 0, dt],
                [0, 0, 0, 0, 1, 0, 0, 0],
                [0, 0, 0, 0, 0, 1, 0, 0],
                [0, 0, 0, 0, 0, 0, 1, 0],
                [0, 0, 0, 0, 0, 0, 0, 1],
            ],
            dtype=np.float32,
        )
        kalman.measurementMatrix = np.array(
            [
                [1, 0, 0, 0, 0, 0, 0, 0],
                [0, 1, 0, 0, 0, 0, 0, 0],
                [0, 0, 1, 0, 0, 0, 0, 0],
                [0, 0, 0, 1, 0, 0, 0, 0],
            ],
            dtype=np.float32,
        )
        kalman.processNoiseCov = np.eye(8, dtype=np.float32) * self.kalman_process_noise
        kalman.measurementNoiseCov = np.eye(4, dtype=np.float32) * self.kalman_measurement_noise
        kalman.errorCovPost = np.eye(8, dtype=np.float32)
        kalman.statePost = np.zeros((8, 1), dtype=np.float32)
        return kalman

    @staticmethod
    def _bbox_to_measurement(bbox):
        x_min, y_min, x_max, y_max = bbox
        width = max(1e-3, x_max - x_min)
        height = max(1e-3, y_max - y_min)
        center_x = x_min + width / 2.0
        center_y = y_min + height / 2.0
        return np.asarray([[center_x], [center_y], [width], [height]], dtype=np.float32)

    @staticmethod
    def _measurement_to_bbox(measurement):
        center_x, center_y, width, height = measurement.reshape(-1)
        half_w = max(1e-3, width) / 2.0
        half_h = max(1e-3, height) / 2.0
        return np.asarray(
            [center_x - half_w, center_y - half_h, center_x + half_w, center_y + half_h],
            dtype=np.float32,
        )

    def _smooth_bbox(self, raw_bbox, img_shape):
        if not self.kalman_enabled:
            return raw_bbox

        measurement = self._bbox_to_measurement(raw_bbox)

        if not self._kalman_initialized:
            self._kalman_filter.statePost[:4] = measurement
            self._kalman_filter.statePost[4:] = 0.0
            self._kalman_initialized = True
            smoothed_bbox = raw_bbox
        else:
            self._kalman_filter.predict()
            estimated = self._kalman_filter.correct(measurement)
            smoothed_bbox = self._measurement_to_bbox(estimated[:4])

        img_height, img_width = img_shape[:2]
        x_min, y_min, x_max, y_max = self._clip_bbox(smoothed_bbox, img_width, img_height)
        return np.asarray([x_min, y_min, x_max, y_max], dtype=np.float32)
    
    # @staticmethod
    # def square_bottom_crop_and_resize(img, size=112):
    #     h, w, _ = img.shape
    #     crop_size = min(w, h)
    #     # Crop square from the bottom center
    #     y_start = h - crop_size
    #     x_start = (w - crop_size) // 2
    #     cropped = img[y_start:y_start+crop_size, x_start:x_start+crop_size]
    #     resized = cv2.resize(cropped, (size, size), interpolation=cv2.INTER_AREA)
    #     # resized = np.array(Image.fromarray(cropped).resize((size, size), Image.BICUBIC))
    #     return resized
