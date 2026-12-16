"""
collect_data.py - Dataset collection (Steps 8-9).

Usage:
    python collect_data.py --participant 1 --session 1

Keys:
    b       capture / recalibrate the background (remove your hand first!)
    1..5    choose the gesture (1=fist 2=one_finger 3=two_fingers
            4=open_hand 5=thumbs_up)
    SPACE   start / stop recording
    s       screenshot of the processing steps (for the report)
    q       quit

Only correctly segmented hands are saved, as 64x64 PNG silhouettes, in
dataset/participant_XX/<gesture>/pXX_sY_<gesture>_NNNN.png
"""
import argparse
import glob
import os
import re
import time

import cv2
import numpy as np

import preprocessing as pp


def next_index(folder):
    """Continue numbering after the files that already exist."""
    nums = [int(m.group(1)) for f in glob.glob(os.path.join(folder, "*.png"))
            if (m := re.search(r"_(\d+)\.png$", f))]
    return max(nums, default=0) + 1


def count_images(root, participant):
    return {g: len(glob.glob(os.path.join(root, participant, g, "*.png")))
            for g in pp.GESTURES}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--participant", type=int, required=True)
    ap.add_argument("--session", type=int, required=True)
    ap.add_argument("--root", default="dataset")
    ap.add_argument("--interval", type=float, default=0.3,
                    help="minimum seconds between two saved images")
    ap.add_argument("--min-change", type=float, default=0.03,
                    help="min fraction of different pixels vs last saved image")
    args = ap.parse_args()

    participant = f"participant_{args.participant:02d}"
    prefix = f"p{args.participant:02d}_s{args.session}"
    for g in pp.GESTURES:
        os.makedirs(os.path.join(args.root, participant, g), exist_ok=True)

    cap = pp.open_camera()
    background = None
    gesture = pp.GESTURES[0]
    recording = False
    last_save_time = 0.0
    last_saved = None
    counts = count_images(args.root, participant)

    print(__doc__)
    while True:
        frame = pp.read_frame(cap)
        if frame is None:
            print("Frame acquisition failed")
            break
        roi = pp.get_roi(frame)
        display = frame.copy()
        pp.draw_roi(display, (0, 0, 255) if recording else (0, 255, 0))

        result = None
        if background is None:
            cv2.putText(display, "Remove hand, press 'b'", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        else:
            result = pp.process_roi(roi, background)
            img = result["normalized"]
            cv2.imshow("Processing steps", pp.make_debug_view(result))

            # Save only correctly segmented hands, not too often,
            # and not when nearly identical to the previous image
            now = time.time()
            if recording and img is not None and \
                    now - last_save_time >= args.interval:
                changed = 1.0 if last_saved is None else \
                    np.mean(img != last_saved)
                if changed >= args.min_change:
                    folder = os.path.join(args.root, participant, gesture)
                    idx = next_index(folder)
                    name = f"{prefix}_{gesture}_{idx:04d}.png"
                    cv2.imwrite(os.path.join(folder, name), img)
                    counts[gesture] += 1
                    last_save_time, last_saved = now, img.copy()

        # Overlay
        cv2.putText(display, f"{participant}  session {args.session}",
                    (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        cv2.putText(display, f"Gesture: {gesture}"
                    f"  {'REC' if recording else 'paused'}", (10, 85),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (0, 0, 255) if recording else (255, 255, 0), 2)
        for i, g in enumerate(pp.GESTURES):
            cv2.putText(display, f"{i + 1}. {g}: {counts[g]}", (10, 120 + 22 * i),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.imshow("Collect data", display)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("b"):
            background = pp.preprocess(roi)
            recording = False
            print("Background captured")
        elif ord("1") <= key <= ord("5"):
            gesture = pp.GESTURES[key - ord("1")]
            recording = False
            last_saved = None
            print(f"Gesture -> {gesture}")
        elif key == ord(" ") and background is not None:
            recording = not recording
            print("Recording" if recording else "Paused")
        elif key == ord("s") and result is not None:
            pp.save_screenshot(pp.make_debug_view(result), f"steps_{gesture}")

    cap.release()
    cv2.destroyAllWindows()
    print("Images per gesture:", count_images(args.root, participant))


if __name__ == "__main__":
    main()
