import cv2
import numpy as np
import time

from models import BlazeFace, FaceMesh

# NEXTRONIC - Iris Tracking Probe

BASE = "/home/admin/NEXTRONIC/face_mesh_onnx"
DETECTOR_MODEL = BASE + "/weights/face_detection_short_range.onnx"
LANDMARKER_MODEL = BASE + "/weights/face_landmarker_Nx3x256x256.onnx"

detector = BlazeFace(DETECTOR_MODEL)
mesher = FaceMesh(LANDMARKER_MODEL)

# Iris center, eye corners, upper eyelid, lower eyelid
EYES = [
    ("Eye 1", 468, 33, 133, 159, 145),
    ("Eye 2", 473, 362, 263, 386, 374),
]

def normalized_position(value, point_a, point_b):
    low = min(point_a, point_b)
    high = max(point_a, point_b)

    if high - low < 1.0:
        return None

    return float((value - low) / (high - low))


camera = cv2.VideoCapture(0, cv2.CAP_V4L2)
camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

if not camera.isOpened():
    raise RuntimeError("Cannot open USB camera")

smooth_h = None
smooth_v = None
alpha = 0.30

fps_start = time.monotonic()
frame_count = 0
fps = 0

print("NEXTRONIC IRIS TRACKING")
print("Press Q to exit")

try:
    while True:

        ok, frame = camera.read()

        if not ok:
            print("Camera read failed")
            break

        bboxes, keypoints, detection_scores = detector.detect(frame)

        if len(bboxes) > 0:

            best = int(np.argmax(detection_scores))

            boxes = bboxes[best:best + 1]
            keys = keypoints[best:best + 1]

            landmarks, face_scores = mesher.predict(
                frame,
                boxes,
                margin=0.25,
                keypoints=keys
            )

            if len(landmarks) > 0 and face_scores[0] >= 0.5:

                points = landmarks[0]

                h_values = []
                v_values = []

                for name, iris, c1, c2, upper, lower in EYES:

                    iris_x, iris_y = points[iris, :2]

                    # Horizontal iris position
                    h = normalized_position(
                        iris_x,
                        points[c1, 0],
                        points[c2, 0]
                    )

                    # Vertical iris position
                    v = normalized_position(
                        iris_y,
                        points[upper, 1],
                        points[lower, 1]
                    )

                    if h is not None and v is not None:

                        h_values.append(h)
                        v_values.append(v)

                    # Highlight iris center
                    center = (
                        int(iris_x),
                        int(iris_y)
                    )

                    cv2.circle(
                        frame,
                        center,
                        5,
                        (0, 255, 255),
                        -1
                    )

                    cv2.putText(
                        frame,
                        name,
                        (center[0] - 35, center[1] - 12),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.4,
                        (0, 255, 255),
                        1
                    )

                if h_values and v_values:

                    current_h = float(np.mean(h_values))
                    current_v = float(np.mean(v_values))

                    if smooth_h is None:
                        smooth_h = current_h
                        smooth_v = current_v

                    else:
                        smooth_h = (
                            alpha * current_h
                            + (1 - alpha) * smooth_h
                        )

                        smooth_v = (
                            alpha * current_v
                            + (1 - alpha) * smooth_v
                        )

                    cv2.putText(
                        frame,
                        f"HORIZONTAL: {smooth_h:.3f}",
                        (15, 35),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.65,
                        (0, 255, 0),
                        2
                    )

                    cv2.putText(
                        frame,
                        f"VERTICAL: {smooth_v:.3f}",
                        (15, 65),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.65,
                        (0, 255, 0),
                        2
                    )

                    cv2.putText(
                        frame,
                        f"EYE TRACKING: ACTIVE",
                        (15, 95),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (0, 255, 0),
                        2
                    )

                frame_count += 1

            else:
                cv2.putText(
                    frame,
                    "FACE LANDMARKS NOT READY",
                    (15, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 0, 255),
                    2
                )

        else:
            cv2.putText(
                frame,
                "NO FACE DETECTED",
                (15, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255),
                2
            )

        elapsed = time.monotonic() - fps_start

        if elapsed >= 1.0:
            fps = frame_count / elapsed
            frame_count = 0
            fps_start = time.monotonic()

        cv2.putText(
            frame,
            f"FPS: {fps:.1f}",
            (15, 130),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )

        cv2.imshow(
            "NEXTRONIC - Iris Tracking",
            frame
        )

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q") or key == 27:
            break

finally:
    camera.release()
    cv2.destroyAllWindows()
    print("Iris tracking stopped.")
