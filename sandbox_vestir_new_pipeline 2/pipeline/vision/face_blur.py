import cv2
import numpy as np


def blur_faces(img: np.ndarray, blur_kernel: int = 31) -> np.ndarray:
    """Blur detected faces in an image (BGR, OpenCV)."""
    if blur_kernel % 2 == 0:
        blur_kernel += 1
    if blur_kernel < 3:
        blur_kernel = 3

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    face_cascade = cv2.CascadeClassifier(cascade_path)
    if face_cascade.empty():
        return img

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(30, 30),
        flags=cv2.CASCADE_SCALE_IMAGE,
    )

    for (x, y, w, h) in faces:
        face_roi = img[y : y + h, x : x + w]
        blurred_roi = cv2.GaussianBlur(face_roi, (blur_kernel, blur_kernel), 0)
        img[y : y + h, x : x + w] = blurred_roi

    return img
