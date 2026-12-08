"""Image preprocessing. The SAME functions are used for training and for the webcam
demo, so the model always sees images prepared in the same way."""
import cv2
import numpy as np

IMG_SIZE = (64, 64)  # (width, height)


def equalize(img):
    """Histogram equalization for a float image in [0, 1]. Reduces lighting effects."""
    u8 = np.clip(img * 255.0, 0, 255).round().astype(np.uint8)
    return cv2.equalizeHist(u8).astype(np.float32) / 255.0


def preprocess_images(images, equalize_hist=True):
    """(n, 64, 64) float images -> (n, 4096) feature matrix."""
    if equalize_hist:
        images = np.stack([equalize(im) for im in images])
    return images.reshape(len(images), -1).astype(np.float32)


def preprocess_face_bgr(face_bgr, equalize_hist=True):
    """One face crop from the webcam (BGR or gray) -> (4096,) vector."""
    gray = face_bgr
    if face_bgr.ndim == 3:
        gray = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, IMG_SIZE, interpolation=cv2.INTER_AREA)
    gray = gray.astype(np.float32) / 255.0
    if equalize_hist:
        gray = equalize(gray)
    return gray.reshape(-1)
