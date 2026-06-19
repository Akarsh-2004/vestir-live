import cv2
import numpy as np

def blur_faces(img: np.ndarray, blur_kernel: int = 31) -> np.ndarray:
    """Blur detected faces in an image.

    Args:
        img: Input image as a NumPy array (BGR format as used by OpenCV).
        blur_kernel: Size of the Gaussian blur kernel. Must be an odd integer.
                     Larger values increase blur strength.
    Returns:
        The image with any detected faces blurred. If no faces are found, the
        original image is returned unchanged.
    """
    # Ensure kernel size is odd and at least 3
    if blur_kernel % 2 == 0:
        blur_kernel += 1
    if blur_kernel < 3:
        blur_kernel = 3

    # Convert to grayscale for face detection
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # Load OpenCV's built‑in Haar cascade for frontal faces
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    face_cascade = cv2.CascadeClassifier(cascade_path)
    if face_cascade.empty():
        raise RuntimeError(f"Failed to load Haar cascade from {cascade_path}")

    # Detect faces
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(30, 30),
        flags=cv2.CASCADE_SCALE_IMAGE,
    )

    # Apply Gaussian blur to each face region
    for (x, y, w, h) in faces:
        face_roi = img[y : y + h, x : x + w]
        blurred_roi = cv2.GaussianBlur(face_roi, (blur_kernel, blur_kernel), 0)
        img[y : y + h, x : x + w] = blurred_roi

    return img
