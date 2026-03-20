import cv2 as cv
import numpy as np
from collections import deque
import time

def get_kernel(k=3):
    return np.ones((k, k), np.uint8)

def build_color_mask(hsv, color="green"):
    # Tune these ranges if your lighting differs.
    if color == "green":
        lower1 = np.array([35,  80,  40])   # H,S,V
        upper1 = np.array([85, 255, 255])
        mask = cv.inRange(hsv, lower1, upper1)
    elif color == "blue":
        lower1 = np.array([90,  80,  40])
        upper1 = np.array([130, 255, 255])
        mask = cv.inRange(hsv, lower1, upper1)
    elif color == "red":
        # Red wraps the hue wheel → two ranges
        lower1 = np.array([0,   120, 50])
        upper1 = np.array([10,  255, 255])
        lower2 = np.array([170, 120, 50])
        upper2 = np.array([180, 255, 255])
        mask = cv.inRange(hsv, lower1, upper1) | cv.inRange(hsv, lower2, upper2)
    else:
        raise ValueError("Unsupported color")

    # Morphological cleanup
    mask = cv.morphologyEx(mask, cv.MORPH_OPEN, get_kernel(3), iterations=2)   # remove noise
    mask = cv.morphologyEx(mask, cv.MORPH_DILATE, get_kernel(3), iterations=1) # fill small gaps
    return mask

def capture_background(cap, num_frames=60):
    """Capture clean background with countdown."""
    print("Background capture will start in 3 seconds... Please move out of frame!")
    for i in range(3, 0, -1):
        ret, frame = cap.read()
        if ret:
            frame = cv.flip(frame, 1)
            cv.putText(frame, f"Capturing in {i}", (50, 50),
                       cv.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3, cv.LINE_AA)
            cv.imshow("Background Setup", frame)
            cv.waitKey(1000)  # wait 1 second

    print("Capturing background now...")
    bg_frames = deque(maxlen=num_frames)
    for _ in range(num_frames):
        ret, frame = cap.read()
        if not ret:
            continue
        frame = cv.flip(frame, 1)
        bg_frames.append(frame)
        cv.imshow("Background Setup", frame)
        cv.waitKey(1)

    cv.destroyWindow("Background Setup")
    background = np.median(np.stack(bg_frames, axis=0), axis=0).astype(np.uint8)
    return background

def main():
    cap = cv.VideoCapture(0)
    if not cap.isOpened():
        print("Could not open camera")
        return

    # Capture background with countdown
    background = capture_background(cap)

    CLOAK_COLOR = "blue"  # change to "green" or "red" if needed

    print("Ready! Press 'q' to quit.")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv.flip(frame, 1)

        hsv = cv.cvtColor(frame, cv.COLOR_BGR2HSV)
        mask = build_color_mask(hsv, color=CLOAK_COLOR)

        # Invert mask → non-cloak region
        mask_inv = cv.bitwise_not(mask)

        # Keep only non-cloak from current frame
        person_part = cv.bitwise_and(frame, frame, mask=mask_inv)
        # Keep only cloak area from the background
        cloak_part = cv.bitwise_and(background, background, mask=mask)

        final = cv.addWeighted(person_part, 1, cloak_part, 1, 0)

        cv.imshow("Invisibility Cloak", final)

        key = cv.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('r'):  # recapture background if lighting changes
            background = capture_background(cap)

    cap.release()
    cv.destroyAllWindows()

if __name__ == "__main__":
    main()