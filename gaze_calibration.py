import cv2
import pygame
import numpy as np
import time
import json

from pathlib import Path
from models import BlazeFace, FaceMesh

BASE = Path.home() / "NEXTRONIC"
REPO = BASE / "face_mesh_onnx"

detector = BlazeFace(
    str(REPO / "weights/face_detection_short_range.onnx")
)
mesher = FaceMesh(
    str(REPO / "weights/face_landmarker_Nx3x256x256.onnx")
)

pygame.init()
pygame.display.init()
pygame.font.init()

screen = pygame.display.set_mode(
    (0, 0), pygame.FULLSCREEN
)

W, H = screen.get_size()
clock = pygame.time.Clock()

BG = (12, 23, 39)
WHITE = (245, 248, 252)
GREEN = (46, 220, 153)
MUTED = (160, 180, 200)
YELLOW = (255, 205, 90)

font_big = pygame.font.SysFont("dejavusans", 32, bold=True)
font_small = pygame.font.SysFont("dejavusans", 21)

TARGETS = [
    (0.13, 0.24), (0.36, 0.24), (0.59, 0.24),
    (0.13, 0.44), (0.36, 0.44), (0.59, 0.44),
    (0.13, 0.64), (0.36, 0.64), (0.59, 0.64)
]

# Landmark groups:
# Iris center, eye corners, upper lid, lower lid
EYES = [
    (468, 33, 133, 159, 145),
    (473, 362, 263, 386, 374)
]

camera = cv2.VideoCapture(0, cv2.CAP_V4L2)
camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)

if not camera.isOpened():
    raise RuntimeError("USB camera not available")

def get_features(points):

    features = []

    for iris, c1, c2, upper, lower in EYES:

        iris_x, iris_y = points[iris, :2]

        x1 = points[c1, 0]
        x2 = points[c2, 0]

        y1 = points[upper, 1]
        y2 = points[lower, 1]

        dx = abs(x2 - x1)
        dy = abs(y2 - y1)

        if dx < 3 or dy < 2:
            return None

        horizontal = (
            iris_x - min(x1, x2)
        ) / dx

        vertical = (
            iris_y - min(y1, y2)
        ) / dy

        features.extend([horizontal, vertical])

    return np.array(features, dtype=np.float64)

def show_text(value, y, color=WHITE):

    rendered = font_small.render(
        value, True, color
    )

    rect = rendered.get_rect(
        center=(W // 2, y)
    )

    screen.blit(rendered, rect)

def draw_target(position, number):

    screen.fill(BG)

    x = int(position[0] * W)
    y = int(position[1] * H)

    pygame.draw.circle(
        screen, (30, 90, 75),
        (x, y), 35
    )

    pygame.draw.circle(
        screen, GREEN,
        (x, y), 23
    )

    pygame.draw.circle(
        screen, WHITE,
        (x, y), 5
    )

    show_text(
        f"LOOK AT THE GREEN DOT - {number}/9",
        55
    )

    show_text(
        "Keep your head steady and move only your eyes.",
        H - 55, MUTED
    )

    pygame.display.flip()

def fit_calibration(samples, targets):

    X = np.column_stack([
        np.ones(len(samples)),
        np.array(samples)
    ])

    Y = np.array(targets)

    coefficients, _, rank, _ = np.linalg.lstsq(
        X, Y, rcond=None
    )

    predictions = X @ coefficients

    errors = np.linalg.norm(
        predictions - Y, axis=1
    )

    rmse = float(
        np.sqrt(np.mean(errors ** 2))
    )

    return coefficients, rmse, rank

def save_calibration(coefficients, rmse):

    path = BASE / "data" / "gaze_calibration.json"
    path.parent.mkdir(parents=True, exist_ok=True)

    data = {
        "screen_width": W,
        "screen_height": H,
        "features": [
            "eye1_horizontal",
            "eye1_vertical",
            "eye2_horizontal",
            "eye2_vertical"
        ],
        "coefficients": coefficients.tolist(),
        "rmse_normalized": rmse,
        "calibration_points": 9,
        "created_at": time.strftime(
            "%Y-%m-%d %H:%M:%S"
        )
    }

    path.write_text(
        json.dumps(data, indent=2),
        encoding="utf-8"
    )

    return path

samples = []
targets = []

running = True
started = False
target_index = 0
target_started = 0
collected = []

face_ok = False
last_frame_time = 0

print("NEXTRONIC GAZE CALIBRATION")
print("Press SPACE to begin calibration.")

try:

    while running:

        now = time.monotonic()

        for event in pygame.event.get():

            if event.type == pygame.QUIT:
                running = False

            elif event.type == pygame.KEYDOWN:

                if event.key == pygame.K_ESCAPE:
                    running = False

                elif event.key == pygame.K_SPACE and not started:
                    started = True
                    target_started = now

        ok, frame = camera.read()

        features = None
        face_ok = False

        if ok:

            boxes, keys, scores = detector.detect(frame)

            if len(boxes) > 0:

                best = int(np.argmax(scores))

                landmarks, face_scores = mesher.predict(
                    frame,
                    boxes[best:best+1],
                    margin=0.25,
                    keypoints=keys[best:best+1]
                )

                if len(landmarks) > 0 and face_scores[0] >= 0.5:

                    features = get_features(
                        landmarks[0]
                    )

                    face_ok = features is not None

        if not started:

            screen.fill(BG)

            title = font_big.render(
                "NEXTRONIC GAZE CALIBRATION",
                True, WHITE
            )

            screen.blit(
                title,
                title.get_rect(
                    center=(W//2, H//2 - 100)
                )
            )

            show_text(
                "You will see 9 green dots.",
                H//2
            )

            show_text(
                "Look at each dot without moving your head.",
                H//2 + 45, MUTED
            )

            show_text(
                "Press SPACE to start. ESC to exit.",
                H//2 + 110, GREEN
            )

            pygame.display.flip()
            clock.tick(15)
            continue

        if target_index < len(TARGETS):

            position = TARGETS[target_index]

            draw_target(
                position,
                target_index + 1
            )

            elapsed = now - target_started

            if face_ok and elapsed >= 0.6:
                if features is not None:
                    collected.append(features)

            if elapsed >= 3.3:

                if len(collected) >= 4:

                    samples.append(
                        np.median(
                            np.array(collected),
                            axis=0
                        ).tolist()
                    )

                    targets.append(
                        list(position)
                    )

                    print(
                        f"Point {target_index+1}/9 captured:",
                        len(collected),
                        "samples"
                    )

                    target_index += 1
                    collected = []
                    target_started = now

                else:

                    collected = []
                    target_started = now

            show_text(
                "FACE DETECTED" if face_ok else
                "FACE NOT DETECTED - CENTER YOUR FACE",
                105,
                GREEN if face_ok else YELLOW
            )

            pygame.display.flip()

        else:

            screen.fill(BG)

            coefficients, rmse, rank = fit_calibration(
                samples,
                targets
            )

            if rank >= 4:

                path = save_calibration(
                    coefficients,
                    rmse
                )

                show_text(
                    "CALIBRATION SAVED",
                    H//2 - 50,
                    GREEN
                )

                show_text(
                    f"Calibration error: {rmse:.3f}",
                    H//2
                )

                show_text(
                    str(path),
                    H//2 + 50,
                    MUTED
                )

                print("Calibration coefficients:")
                print(coefficients)
                print("RMSE:", rmse)

            else:

                show_text(
                    "CALIBRATION FAILED - REPEAT",
                    H//2,
                    YELLOW
                )

                print("Calibration rank too low:", rank)

            show_text(
                "Press ESC to exit.",
                H - 60,
                WHITE
            )

            pygame.display.flip()

            waiting = True

            while waiting:

                for event in pygame.event.get():
                    if event.type in (
                        pygame.QUIT,
                        pygame.KEYDOWN
                    ):
                        waiting = False
                        running = False

                clock.tick(10)

finally:

    camera.release()
    pygame.quit()

    print("Calibration closed.")
