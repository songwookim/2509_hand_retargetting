import argparse
from collections import deque
import time

import cv2
import numpy as np


def get_hsv_range(color: str):
    """Return HSV lower/upper bounds for a named color.
    Colors: green (default), blue, red. Values are general heuristics; adjust as needed.
    """
    color = color.lower()
    if color == "green":
        # Common tennis ball green-ish
        return [(np.array([29, 86, 6]), np.array([85, 255, 255]))]
    if color == "blue":
        return [(np.array([100, 120, 50]), np.array([140, 255, 255]))]
    if color == "red":
        # Red wraps around hue: combine two ranges
        return [
            (np.array([0, 120, 70]), np.array([10, 255, 255])),
            (np.array([170, 120, 70]), np.array([180, 255, 255])),
        ]
    raise ValueError(f"Unsupported color: {color}")


def build_mask(hsv, ranges):
    """Build color mask from one or more HSV ranges."""
    mask_total = None
    for lower, upper in ranges:
        mask = cv2.inRange(hsv, lower, upper)
        mask_total = mask if mask_total is None else cv2.bitwise_or(mask_total, mask)
    # Morphological operations to remove noise (explicit kernel for type safety)
    if mask_total is None:
        return np.zeros(hsv.shape[:2], dtype=np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask_total = cv2.erode(mask_total, kernel, iterations=2)
    mask_total = cv2.dilate(mask_total, kernel, iterations=2)
    return mask_total


def draw_trail(frame, pts, color=(0, 255, 255)):
    for i in range(1, len(pts)):
        if pts[i - 1] is None or pts[i] is None:
            continue
        thickness = int(np.sqrt(len(pts) / float(i + 1)) * 2.0)
        cv2.line(frame, pts[i - 1], pts[i], color, thickness)


def main():
    ap = argparse.ArgumentParser(description="Color ball tracking with OpenCV (HSV mask + contour)")
    ap.add_argument("--video", type=str, default=None, help="path to input video file; if omitted, webcam is used")
    ap.add_argument("--camera", type=int, default=0, help="webcam index (default: 0)")
    ap.add_argument("--color", type=str, default="green", choices=["green", "blue", "red"], help="ball color to track")
    ap.add_argument("--buffer", type=int, default=64, help="max points to store for trail")
    ap.add_argument("--min-radius", type=float, default=10.0, help="ignore detections smaller than this radius (px)")
    ap.add_argument("--show-mask", action="store_true", help="show HSV mask window")
    ap.add_argument("--width", type=int, default=640, help="capture width")
    ap.add_argument("--height", type=int, default=480, help="capture height")
    args = ap.parse_args()

    hsv_ranges = get_hsv_range(args.color)
    pts = deque(maxlen=args.buffer)

    # Video source
    if args.video:
        cap = cv2.VideoCapture(args.video)
    else:
        cap = cv2.VideoCapture(args.camera)
        # Try setting resolution
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
        cap.set(cv2.CAP_PROP_FPS, 30)

    if not cap.isOpened():
        print("Error: cannot open video source")
        return

    fps_t0 = time.time()
    fps_n = 0
    show_mask = args.show_mask

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        # Blur and HSV
        blurred = cv2.GaussianBlur(frame, (11, 11), 0)
        hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)

        # Mask
        mask = build_mask(hsv, hsv_ranges)

        # Contours
        cnts, _ = cv2.findContours(mask.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        center = None
        radius = 0.0

        if len(cnts) > 0:
            c = max(cnts, key=cv2.contourArea)
            ((x, y), radius) = cv2.minEnclosingCircle(c)
            M = cv2.moments(c)
            if M["m00"] > 0:
                center = (int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"]))

            if radius >= args.min_radius:
                cv2.circle(frame, (int(x), int(y)), int(radius), (0, 255, 255), 2)
                if center is not None:
                    cv2.circle(frame, center, 5, (0, 0, 255), -1)
        pts.appendleft(center)

        # Draw trail
        draw_trail(frame, list(pts), color=(0, 255, 255))

        # FPS
        fps_n += 1
        t = time.time()
        if t - fps_t0 >= 1.0:
            fps = fps_n / (t - fps_t0)
            fps_t0, fps_n = t, 0
        else:
            fps = None

        # Overlays
        h, w = frame.shape[:2]
        info = [
            f"color={args.color}",
            f"radius={radius:.1f}px",
            f"center={center}" if center else "center=None",
        ]
        if fps is not None:
            info.append(f"FPS={fps:.1f}")
        y = 20
        for txt in info:
            cv2.putText(frame, txt, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (50, 220, 50), 2, cv2.LINE_AA)
            y += 22

        cv2.imshow("Ball Tracking", frame)
        if show_mask:
            cv2.imshow("Mask", mask)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        if key == ord('m'):
            show_mask = not show_mask

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
