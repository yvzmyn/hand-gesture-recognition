"""
app.py - Real-time gesture recognition + meme viewer (Steps 16-18).

    python app.py

Keys:  b = capture background | s = screenshot | q = quit

Each confirmed NEW gesture triggers its command ONCE: a random meme from
memes/<gesture>/ is shown. Holding the same gesture does not re-trigger.
Removing the hand re-arms the commands.
"""
import argparse
import glob
import os
import random
import time
from collections import Counter, deque

import cv2
import joblib
import numpy as np

import preprocessing as pp
from features import extract_features

HISTORY_SIZE = 5     # keep the 5 last predictions
MIN_VOTES = 3        # majority needs at least 3 identical predictions

# Gesture -> command (adapt freely)
COMMANDS = {
    "fist": "pause",
    "one_finger": "select",
    "two_fingers": "next",
    "open_hand": "play",
    "thumbs_up": "validate",
}


class MemeViewer:
    """Shows a random image from memes/<gesture>/ when a command fires."""

    def __init__(self, folder="memes", size=400):
        self.size = size
        self.memes = {}
        for g in pp.GESTURES:
            files = []
            for ext in ("*.png", "*.jpg", "*.jpeg"):
                files += glob.glob(os.path.join(folder, g, ext))
            self.memes[g] = files
        self.current = self._placeholder("Show a gesture!")
        self.trigger_count = 0

    def _placeholder(self, text):
        img = np.full((self.size, self.size, 3), 40, np.uint8)
        cv2.putText(img, text, (20, self.size // 2), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (255, 255, 255), 2, cv2.LINE_AA)
        return img

    def trigger(self, gesture):
        self.trigger_count += 1
        files = self.memes.get(gesture, [])
        img = cv2.imread(random.choice(files)) if files else None
        if img is None:
            img = self._placeholder(f"{gesture} -> {COMMANDS[gesture]}")
        h, w = img.shape[:2]
        s = self.size / max(h, w)
        self.current = cv2.resize(img, (int(w * s), int(h * s)))
        print(f"[command #{self.trigger_count}] {gesture} -> "
              f"{COMMANDS[gesture]}")

    def show(self):
        img = self.current.copy()
        cv2.putText(img, f"commands fired: {self.trigger_count}", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.imshow("Meme viewer", img)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/final_model.joblib")
    ap.add_argument("--memes", default="memes")
    args = ap.parse_args()

    bundle = joblib.load(args.model)
    model, kind = bundle["model"], bundle["feature_kind"]
    prep = bundle["preprocessing"]
    print(f"Loaded {bundle['name']} ({bundle['description']})")

    cap = pp.open_camera()
    viewer = MemeViewer(args.memes)
    background = None
    history = deque(maxlen=HISTORY_SIZE)
    last_fired = None        # last gesture whose command was triggered
    fps, frames, t_start = 0.0, 0, time.time()
    prev = time.time()

    while True:
        frame = pp.read_frame(cap)
        if frame is None:
            print("Frame acquisition failed")
            break
        roi = pp.get_roi(frame)              # BEFORE drawing annotations
        display = frame.copy()
        pp.draw_roi(display)
        mask = np.zeros((pp.ROI_SIZE, pp.ROI_SIZE), np.uint8)
        text, color = "Press 'b' (no hand in the box)", (0, 0, 255)

        if background is not None:
            r = pp.process_roi(roi, background, prep["gaussian_ksize"],
                               prep["threshold"], prep["morph_ksize"],
                               prep["min_area"])
            mask = r["mask_clean"]

            if r["normalized"] is None:
                # No hand: no classifier call, reset history, re-arm commands
                history.clear()
                last_fired = None
                text, color = "Aucune main", (0, 0, 255)
            else:
                f = extract_features(r["normalized"], kind, bundle["hog_params"])
                prediction = model.predict(f.reshape(1, -1))[0]
                history.append(prediction)

                # Draw the contour (shifted into frame coordinates)
                cv2.drawContours(display[pp.ROI_Y1:pp.ROI_Y2,
                                         pp.ROI_X1:pp.ROI_X2],
                                 [r["contour"]], -1, (255, 0, 255), 2)

                stable = None
                if len(history) == HISTORY_SIZE:
                    label, votes = Counter(history).most_common(1)[0]
                    if votes >= MIN_VOTES:
                        stable = label

                if stable is None:
                    text, color = f"... ({prediction})", (0, 255, 255)
                else:
                    text, color = f"{stable} -> {COMMANDS[stable]}", (0, 255, 0)
                    if stable != last_fired:       # new gesture -> fire once
                        viewer.trigger(stable)
                        last_fired = stable

        # FPS (smoothed) + average FPS
        now = time.time()
        fps = 0.9 * fps + 0.1 * (1.0 / max(now - prev, 1e-6))
        prev = now
        frames += 1

        cv2.putText(display, text, (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                    color, 2)
        cv2.putText(display, f"FPS: {fps:.1f}", (10, 470),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        cv2.imshow("Gesture recognition", display)
        cv2.imshow("Mask", mask)
        viewer.show()

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("b"):
            background = pp.preprocess(roi, prep["gaussian_ksize"])
            history.clear()
            last_fired = None
            print("Background captured")
        elif key == ord("s"):
            pp.save_screenshot(display, "app")
            pp.save_screenshot(mask, "app_mask")

    total = time.time() - t_start
    print(f"Average FPS: {frames / total:.1f}")
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
