import cv2
import numpy as np


_FACE_CASCADE = None


def _get_face_cascade():
    """Load and cache the OpenCV Haar frontal face detector."""
    global _FACE_CASCADE
    if _FACE_CASCADE is None:
        detector = cv2.CascadeClassifier(
            cv2.data.haarcascades
            + "haarcascade_frontalface_default.xml"
        )
        if detector.empty():
            raise RuntimeError("Cannot load face detector.")
        _FACE_CASCADE = detector
    return _FACE_CASCADE


def detect_face(frame):
    """Detect the largest face in an RGB frame."""

    image = np.clip(frame * 255, 0, 255).astype(np.uint8)
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

    detector = _get_face_cascade()

    faces = detector.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(40, 40)
    )

    if len(faces) == 0:
        return None

    return tuple(int(v) for v in max(faces, key=lambda f: f[2] * f[3]))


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
