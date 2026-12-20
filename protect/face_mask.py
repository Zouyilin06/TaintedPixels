import os
import warnings

import cv2
import numpy as np


_FACE_CASCADE = None
_YUNET_DETECTOR = None
_SKIN_FALLBACK_WARNED = False


def _get_yunet_detector(width, height):
    """Load and cache OpenCV YuNet ONNX face detector when TP_YUNET_MODEL is set."""
    global _YUNET_DETECTOR
    model_path = os.environ.get("TP_YUNET_MODEL", "").strip()
    if not model_path or not os.path.isfile(model_path) or not hasattr(cv2, "FaceDetectorYN"):
        return None
    if _YUNET_DETECTOR is None:
        _YUNET_DETECTOR = cv2.FaceDetectorYN.create(
            model_path, "", (int(width), int(height)), score_threshold=0.6
        )
    else:
        _YUNET_DETECTOR.setInputSize((int(width), int(height)))
    return _YUNET_DETECTOR


def _get_face_cascade():
    """Load and cache the OpenCV Haar frontal face detector when available."""
    global _FACE_CASCADE
    if not (hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data")):
        return None
    if _FACE_CASCADE is None:
        xml_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        detector = cv2.CascadeClassifier(xml_path)
        if detector.empty():
            return None
        _FACE_CASCADE = detector
    return _FACE_CASCADE


def _detect_face_skin_fallback(image_u8):
    """Zero-dependency YCrCb skin-chroma connected-component portrait detector.

    Used automatically on OpenCV 5.x builds where CascadeClassifier was removed
    and no YuNet ONNX model path is configured.
    """
    global _SKIN_FALLBACK_WARNED
    if not _SKIN_FALLBACK_WARNED:
        warnings.warn(
            "OpenCV Haar CascadeClassifier is unavailable (e.g. OpenCV 5.x) and "
            "TP_YUNET_MODEL is unset; falling back to YCrCb skin-blob face detection.",
            RuntimeWarning,
            stacklevel=2,
        )
        _SKIN_FALLBACK_WARNED = True

    height, width = image_u8.shape[:2]
    ycrcb = cv2.cvtColor(image_u8, cv2.COLOR_RGB2YCrCb)
    skin = cv2.inRange(ycrcb, (30, 133, 77), (255, 173, 127))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    skin = cv2.morphologyEx(skin, cv2.MORPH_OPEN, kernel)
    skin = cv2.morphologyEx(skin, cv2.MORPH_CLOSE, kernel)

    num_labels, _labels, stats, centroids = cv2.connectedComponentsWithStats(skin)
    best_box = None
    best_score = -1.0

    for idx in range(1, num_labels):
        x, y, w, h, area = stats[idx]
        if w < 32 or h < 32 or area < 800:
            continue
        cx, cy = centroids[idx]
        dist = float(
            np.hypot(
                (cx - width / 2.0) / max(width / 2.0, 1.0),
                (cy - height * 0.45) / max(height / 2.0, 1.0),
            )
        )
        aspect_ratio = min(w / float(h), h / float(w))
        score = float(area) * aspect_ratio / (1.0 + 2.0 * dist)
        if score > best_score:
            best_score = score
            # Trim tall neck/torso regions to a compact face box.
            box_h = min(int(h), int(w * 1.25))
            best_box = (int(x), int(y), int(w), int(box_h))

    return best_box


def detect_face(frame):
    """Detect the largest face in an RGB float [0, 1] or uint8 frame.

    Priority:
      1. YuNet ONNX via ``TP_YUNET_MODEL`` (if set and OpenCV supports FaceDetectorYN).
      2. OpenCV Haar ``CascadeClassifier`` (OpenCV 4.x).
      3. YCrCb skin-chroma connected-component fallback (OpenCV 5.x compatible).
    """
    if frame.dtype == np.uint8:
        image = frame
    else:
        image = np.clip(frame * 255.0, 0, 255).astype(np.uint8)

    height, width = image.shape[:2]

    yunet = _get_yunet_detector(width, height)
    if yunet is not None:
        bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        _ok, faces = yunet.detect(bgr)
        if faces is not None and len(faces) > 0:
            best = max(faces, key=lambda f: float(f[2]) * float(f[3]))
            x, y, w, h = best[:4]
            return (
                max(0, int(round(x))),
                max(0, int(round(y))),
                max(1, int(round(w))),
                max(1, int(round(h))),
            )
        return None

    detector = _get_face_cascade()
    if detector is not None:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        faces = detector.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(40, 40)
        )
        if len(faces) == 0:
            return None
        return tuple(int(v) for v in max(faces, key=lambda f: f[2] * f[3]))

    return _detect_face_skin_fallback(image)


def detect_face_box(frame, fallback_box=None):
    """Detect largest face box, optionally reusing fallback_box if missed."""
    box = detect_face(frame)
    if box is not None:
        return box
    return fallback_box


def generate_face_mask(frame, sigma=6.0, face_box=None):
    """Generate a smooth facial region mask."""

    height, width = frame.shape[:2]

    mask = np.zeros((height, width), dtype=np.float32)

    face = face_box if face_box is not None else detect_face(frame)

    if face is None:
        return mask

    x, y, w, h = map(int, face)

    center = (x + w // 2, y + h // 2)
    axes = (max(1, w // 2), max(1, h // 2))

    cv2.ellipse(
        mask, center, axes,
        0, 0, 360, 1.0, -1
    )

    mask = cv2.GaussianBlur(
        mask, (0, 0), sigmaX=sigma
    )

    return np.clip(mask, 0.0, 1.0)


def spatial_weight_map(mask, s_in=12.0, s_out=0.8):
    """Compute continuous face-aware weighting map."""

    if not np.isfinite(mask).all():
        raise ValueError("Invalid mask values.")

    clipped = np.clip(mask, 0.0, 1.0).astype(np.float32)
    return (s_out + (s_in - s_out) * clipped).astype(np.float32)


def allocate_perturbation(prior, mask,
                          s_in=12.0, s_out=0.8,
                          alpha=3.5):
    """Apply face-aware weighting to the structured prior."""

    if prior.shape != mask.shape:
        raise ValueError("Prior and mask shapes must match.")

    if not np.isfinite(prior).all():
        raise ValueError("Invalid prior values.")

    if not np.isfinite(mask).all():
        raise ValueError("Invalid mask values.")

    # Equation 2: face-aware spatial weighting
    weights = spatial_weight_map(mask, s_in=s_in, s_out=s_out)

    # Apply amplitude and spatial weighting
    allocated = alpha * prior * weights

    return allocated.astype(np.float32)
