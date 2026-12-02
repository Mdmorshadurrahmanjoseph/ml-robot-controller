"""Synthetic overhead-camera perception for the 2D pick-and-place project.

The simulator uses a calibrated overhead view at 1 pixel per centimeter.
OpenCV identifies an orange object in HSV color space, without reading its
true world coordinates. Those coordinates are used only to render the scene.

Dependencies: numpy, opencv-python
"""

from __future__ import annotations

import cv2
import numpy as np


# OpenCV images start at the TOP-left; simulator world y increases upward.
def world_to_pixel(x: float, y: float, height: int) -> tuple[int, int]:
    return (int(round(x)), height - 1 - int(round(y)))


def pixel_to_world(col: float, row: float, height: int) -> tuple[float, float]:
    return (float(col), float(height - 1 - row))


def render_camera(
    *,
    robot_pos: tuple[float, float],
    object_pos: tuple[float, float],
    obstacles: list[tuple[int, int, int]],
    drop_zone: tuple[int, int],
    width: int = 600,
    height: int = 400,
    noise_std: float = 0.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Draw a synthetic top-down BGR camera image.

    ``object_pos`` is ground truth used ONLY to render pixels, not to plan.
    Image noise is applied after rendering, to simulate imperfect imaging.
    """
    image = np.full((height, width, 3), (38, 42, 48), dtype=np.uint8)
    cv2.rectangle(image, (1, 1), (width - 2, height - 2), (125, 125, 125), 2)

    for cx, cy, radius in obstacles:
        cv2.circle(image, world_to_pixel(cx, cy, height), radius, (106, 106, 106), -1)
        cv2.circle(image, world_to_pixel(cx, cy, height), radius, (153, 153, 153), 2)

    zx, zy = world_to_pixel(*drop_zone, height)
    cv2.rectangle(image, (zx - 18, zy - 18), (zx + 18, zy + 18), (55, 170, 75), 2)

    rx, ry = world_to_pixel(*robot_pos, height)
    cv2.circle(image, (rx, ry), 12, (230, 107, 60), -1)  # blue robot in BGR

    ox, oy = world_to_pixel(*object_pos, height)
    cv2.circle(image, (ox, oy), 8, (0, 145, 255), -1)   # orange target in BGR

    if noise_std > 0:
        rng = rng if rng is not None else np.random.default_rng()
        noise = rng.normal(0.0, noise_std, image.shape)
        image = np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    return image


def detect_object(frame: np.ndarray) -> dict | None:
    """Detect the largest orange blob using HSV thresholding and contours.

    Returns world and pixel coordinates derived solely from camera pixels.
    Returns None if no sufficiently large orange object is detected.
    """
    # Reduce random image noise before color detection
    smoothed = cv2.GaussianBlur(frame, (5, 5), 0)

    # Convert the smoothed image to HSV
    hsv = cv2.cvtColor(smoothed, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (5, 135, 120), (25, 255, 255))
    kernel = np.ones((3, 3), dtype=np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    largest = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(largest))
    if area < 35.0:
        return None

    moments = cv2.moments(largest)
    if moments["m00"] <= 0:
        return None
    col = moments["m10"] / moments["m00"]
    row = moments["m01"] / moments["m00"]
    x, y = pixel_to_world(col, row, frame.shape[0])
    bx, by, bw, bh = cv2.boundingRect(largest)
    return {
        "world_x": x, "world_y": y,
        "pixel_x": col, "pixel_y": row,
        "area_px2": area, "bbox": (bx, by, bw, bh),
    }


def annotate_detection(frame: np.ndarray, detection: dict | None) -> np.ndarray:
    image = frame.copy()
    if detection is None:
        cv2.putText(image, "OBJECT NOT DETECTED", (15, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        return image

    bx, by, bw, bh = detection["bbox"]
    cx, cy = int(round(detection["pixel_x"])), int(round(detection["pixel_y"]))
    cv2.rectangle(image, (bx - 4, by - 4), (bx + bw + 4, by + bh + 4),
                  (0, 255, 255), 2)
    cv2.drawMarker(image, (cx, cy), (0, 255, 255), cv2.MARKER_CROSS, 15, 2)
    text = f"Target: ({detection['world_x']:.0f}, {detection['world_y']:.0f}) cm"
    cv2.putText(image, text, (12, 24), cv2.FONT_HERSHEY_SIMPLEX,
                0.65, (245, 245, 245), 2, cv2.LINE_AA)
    return image
