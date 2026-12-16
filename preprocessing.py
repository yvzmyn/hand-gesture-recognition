"""
preprocessing.py - Shared image-processing pipeline (Steps 1-7).

Webcam -> ROI -> grayscale + Gaussian blur -> absdiff with background
-> binary threshold -> opening + closing -> largest contour -> 64x64 silhouette

IMPORTANT: collect_data.py and app.py MUST both use these functions so that
training images and live images are produced in exactly the same way.

Run `python preprocessing.py` for a standalone demo showing every step.
"""
import os
import time

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Parameters (freeze them BEFORE collecting the dataset)
# ---------------------------------------------------------------------------
FRAME_WIDTH, FRAME_HEIGHT = 640, 480
ROI_SIZE = 300
ROI_X1, ROI_Y1 = 320, 90                      # top-left corner of the ROI
ROI_X2, ROI_Y2 = ROI_X1 + ROI_SIZE, ROI_Y1 + ROI_SIZE

FLIP_FRAME = True        # mirror the webcam image (more natural for the user)
GAUSSIAN_KSIZE = 5       # test 3 and 5
THRESHOLD = 30           # test 15, 30 and 50
MORPH_KSIZE = 5          # test 3 and 5
MIN_HAND_AREA = 3000     # in pixels, choose experimentally
IMG_SIZE = 64            # normalized silhouette size

GESTURES = ["fist", "one_finger", "two_fingers", "open_hand", "thumbs_up"]


# ---------------------------------------------------------------------------
# Step 1 - Webcam
# ---------------------------------------------------------------------------
def open_camera(index=0):
    """Open the webcam and set the 640x480 resolution."""
    cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera {index}")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    return cap


def read_frame(cap):
    """Read one frame. Returns None if the acquisition failed."""
    ok, frame = cap.read()
    if not ok or frame is None:
        return None
    frame = cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT))
    if FLIP_FRAME:
        frame = cv2.flip(frame, 1)
    return frame


# ---------------------------------------------------------------------------
# Step 2 - Region of interest
# ---------------------------------------------------------------------------
def get_roi(frame):
    """Extract the ROI by NumPy slicing (call BEFORE drawing annotations)."""
    return frame[ROI_Y1:ROI_Y2, ROI_X1:ROI_X2].copy()


def draw_roi(frame, color=(0, 255, 0)):
    cv2.rectangle(frame, (ROI_X1, ROI_Y1), (ROI_X2, ROI_Y2), color, 2)


# ---------------------------------------------------------------------------
# Steps 3 & 4 - Preprocessing and segmentation
# ---------------------------------------------------------------------------
def preprocess(roi, ksize=GAUSSIAN_KSIZE):
    """Grayscale + Gaussian blur. Used for BOTH the background and each frame."""
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    return cv2.GaussianBlur(gray, (ksize, ksize), 0)


def segment(gray, background, T=THRESHOLD):
    """Absolute difference with the background, then binary threshold.
    Returns (difference, mask)."""
    difference = cv2.absdiff(gray, background)
    _, mask = cv2.threshold(difference, T, 255, cv2.THRESH_BINARY)
    return difference, mask


# ---------------------------------------------------------------------------
# Step 5 - Morphology
# ---------------------------------------------------------------------------
def clean_mask(mask, k=MORPH_KSIZE):
    """Opening (remove small noise) then closing (fill small holes)."""
    kernel = np.ones((k, k), np.uint8)
    opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel)
    return closed


# ---------------------------------------------------------------------------
# Step 6 - Hand extraction
# ---------------------------------------------------------------------------
def extract_hand(mask, min_area=MIN_HAND_AREA):
    """Keep only the largest external contour.
    Returns (silhouette, contour, bbox) or None if no hand is present."""
    contours = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                cv2.CHAIN_APPROX_SIMPLE)[-2]
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(contour) < min_area:
        return None

    # Draw ONLY the selected contour -> other regions are excluded
    hand_mask = np.zeros_like(mask)
    cv2.drawContours(hand_mask, [contour], -1, 255, thickness=cv2.FILLED)

    x, y, w, h = cv2.boundingRect(contour)
    silhouette = hand_mask[y:y + h, x:x + w]
    return silhouette, contour, (x, y, w, h)


# ---------------------------------------------------------------------------
# Step 7 - Normalization
# ---------------------------------------------------------------------------
def normalize(silhouette, size=IMG_SIZE):
    """Resize keeping the aspect ratio, then center on a black size x size image.
    Example: 120x200 -> 38x64, with 13 black pixels on each side."""
    h, w = silhouette.shape[:2]
    scale = size / max(h, w)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = cv2.resize(silhouette, (new_w, new_h),
                         interpolation=cv2.INTER_NEAREST)

    top = (size - new_h) // 2
    bottom = size - new_h - top
    left = (size - new_w) // 2
    right = size - new_w - left
    return cv2.copyMakeBorder(resized, top, bottom, left, right,
                              cv2.BORDER_CONSTANT, value=0)


# ---------------------------------------------------------------------------
# Full pipeline
# ---------------------------------------------------------------------------
def process_roi(roi, background, ksize=GAUSSIAN_KSIZE, T=THRESHOLD,
                morph_k=MORPH_KSIZE, min_area=MIN_HAND_AREA):
    """Run steps 4-7 on one ROI. Returns a dict with every intermediate image.
    result["normalized"] is None when no hand is detected."""
    gray = preprocess(roi, ksize)
    difference, mask_raw = segment(gray, background, T)
    mask_clean = clean_mask(mask_raw, morph_k)
    hand = extract_hand(mask_clean, min_area)

    result = {"roi": roi, "gray": gray, "difference": difference,
              "mask_raw": mask_raw, "mask_clean": mask_clean,
              "contour": None, "bbox": None, "silhouette": None,
              "normalized": None}
    if hand is not None:
        silhouette, contour, bbox = hand
        result.update(contour=contour, bbox=bbox, silhouette=silhouette,
                      normalized=normalize(silhouette))
    return result


def make_debug_view(result, tile=200):
    """Tile all processing steps into one image (useful for report screenshots):
    ROI | difference | mask before morphology
    mask after morphology | selected contour | normalized silhouette"""
    def to_bgr(img):
        if img is None:
            img = np.zeros((tile, tile), np.uint8)
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        return cv2.resize(img, (tile, tile), interpolation=cv2.INTER_NEAREST)

    contour_img = result["roi"].copy()
    if result["contour"] is not None:
        cv2.drawContours(contour_img, [result["contour"]], -1, (0, 255, 0), 2)
        x, y, w, h = result["bbox"]
        cv2.rectangle(contour_img, (x, y), (x + w, y + h), (255, 0, 0), 2)

    tiles = [("ROI", result["roi"]), ("Difference", result["difference"]),
             ("Mask (raw)", result["mask_raw"]),
             ("Mask (morphology)", result["mask_clean"]),
             ("Contour", contour_img), ("Normalized 64x64", result["normalized"])]
    imgs = []
    for title, img in tiles:
        t = to_bgr(img)
        cv2.putText(t, title, (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (0, 0, 255), 1, cv2.LINE_AA)
        imgs.append(t)
    return np.vstack([np.hstack(imgs[:3]), np.hstack(imgs[3:])])


def save_screenshot(img, name, folder="screenshots"):
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, f"{name}_{time.strftime('%Y%m%d_%H%M%S')}.png")
    cv2.imwrite(path, img)
    print(f"[saved] {path}")
    return path


# ---------------------------------------------------------------------------
# Standalone demo: python preprocessing.py
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("Keys: b = capture background | s = screenshot | q = quit")
    cap = open_camera()
    background = None
    while True:
        frame = read_frame(cap)
        if frame is None:
            print("Frame acquisition failed")
            break
        roi = get_roi(frame)           # extract BEFORE drawing

        display = frame.copy()
        draw_roi(display)
        if background is None:
            cv2.putText(display, "Remove your hand and press 'b'", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        else:
            result = process_roi(roi, background)
            steps = make_debug_view(result)
            status = "Hand detected" if result["normalized"] is not None \
                else "Aucune main"
            cv2.putText(display, status, (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.imshow("Processing steps", steps)

        cv2.imshow("Webcam", display)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("b"):
            background = preprocess(roi)
            print("Background captured")
        if key == ord("s") and background is not None:
            save_screenshot(steps, "steps")
            save_screenshot(display, "webcam")

    cap.release()
    cv2.destroyAllWindows()
