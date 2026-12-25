import os
os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"

import cv2
import pygame
import numpy as np
import math
import time
import arabic_reshaper
from bidi.algorithm import get_display

from models import BlazeFace, FaceMesh

# ==========================================
# NEXTRONIC - Communication Screen Preview
# Raspberry Pi 4 | ONNX | Pygame
# ==========================================

BASE = "/home/admin/NEXTRONIC/face_mesh_onnx"
DET_MODEL = BASE + "/weights/face_detection_short_range.onnx"
FACE_MODEL = BASE + "/weights/face_landmarker_Nx3x256x256.onnx"

W, H = 1280, 720

# Color palette
BG = (10, 20, 35)
PANEL = (19, 35, 54)
CARD = (25, 44, 65)
CARD_HOVER = (31, 55, 77)
WHITE = (245, 248, 252)
MUTED = (151, 172, 194)
GREEN = (53, 220, 160)
YELLOW = (255, 204, 92)
RED = (255, 100, 105)
BORDER = (47, 68, 88)

ACCENTS = [
    (255, 177, 91),
    (89, 190, 235),
    (255, 112, 130),
    (255, 102, 102),
    (144, 164, 255),
    (99, 207, 194),
    (204, 156, 255),
    (255, 151, 183),
    (255, 195, 103),
    (112, 208, 156),
    (255, 210, 110),
    (165, 180, 200),
]

CATEGORIES = [
    ("الطعام", "الأكلات والوجبات", "ط"),
    ("المشروبات", "المياه والعصائر", "ش"),
    ("الصحة والألم", "كيف أشعر الآن؟", "ص"),
    ("المساعدة والطوارئ", "أحتاج إلى المساعدة", "!"),
    ("الراحة ووضعية الجسم", "الراحة والحركة", "ر"),
    ("الحمام والعناية", "العناية الشخصية", "ع"),
    ("العائلة والأشخاص", "من أريد التواصل معه؟", "أ"),
    ("المشاعر", "عبّر عن مشاعرك", "م"),
    ("الترفيه", "الموسيقى والقصص", "ت"),
    ("الكلام السريع", "نعم، لا، شكرًا...", "ك"),
    ("المفضلة", "اختياراتك المفضلة", "★"),
    ("الإعدادات", "تخصيص الجهاز", "⚙"),
]

# ---------- Arabic fonts ----------

FONT_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_BOLD_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"

pygame.display.init()
pygame.font.init()

screen = pygame.display.set_mode((W, H))
pygame.display.set_caption("NEXTRONIC - Smart Communication")

clock = pygame.time.Clock()

def font(size, bold=False):
    path = FONT_BOLD_PATH if bold else FONT_PATH
    return pygame.font.Font(path, size)

def arabic(value):
    return get_display(arabic_reshaper.reshape(str(value)))

def draw_text(surface, value, size, color, x, y,
              align="left", bold=False, rtl=False):

    f = font(size, bold)
    content = arabic(value) if rtl else str(value)
    rendered = f.render(content, True, color)
    rect = rendered.get_rect()

    if align == "right":
        rect.topright = (x, y)
    elif align == "center":
        rect.midtop = (x, y)
    else:
        rect.topleft = (x, y)

    surface.blit(rendered, rect)

def rounded_rect(surface, color, rect, radius=18,
                 width=0, border_color=None):

    pygame.draw.rect(
        surface, color, rect,
        border_radius=radius
    )

    if border_color:
        pygame.draw.rect(
            surface, border_color, rect,
            width=max(width, 1),
            border_radius=radius
        )

# ---------- ONNX models and camera ----------

print("Loading NEXTRONIC ONNX models...")

detector = BlazeFace(DET_MODEL)
mesher = FaceMesh(FACE_MODEL)

camera = cv2.VideoCapture(0, cv2.CAP_V4L2)
camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)

if not camera.isOpened():
    raise RuntimeError("Cannot open USB camera")

print("ONNX models loaded.")
print("Camera ready.")

# Only the eye contours and irises are drawn.
# No full-face mesh.

EYE_CONTOURS = [
    [33, 160, 158, 133, 153, 144, 33],
    [362, 385, 387, 263, 373, 380, 362]
]

IRISES = [
    [468, 469, 470, 471, 472],
    [473, 474, 475, 476, 477]
]

last_landmarks = None
face_found = False

def draw_eye_tracking(frame, points):

    if points is None or len(points) < 478:
        return

    # Draw eye outlines only
    for contour in EYE_CONTOURS:

        polygon = np.array(
            [points[i, :2] for i in contour],
            dtype=np.int32
        )

        cv2.polylines(
            frame, [polygon], False,
            (75, 235, 180), 2, cv2.LINE_AA
        )

    # Draw two small iris networks
    for iris in IRISES:

        iris_points = [
            tuple(np.rint(points[i, :2]).astype(int))
            for i in iris
        ]

        center = iris_points[0]

        cv2.circle(
            frame, center, 7,
            (0, 255, 255), 2, cv2.LINE_AA
        )

        for point in iris_points[1:]:
            cv2.line(
                frame, center, point,
                (0, 220, 180), 1, cv2.LINE_AA
            )
            cv2.circle(
                frame, point, 2,
                (0, 255, 255), -1
            )

def camera_surface(frame, rect):

    if frame is None:
        return

    x, y, w, h = rect

    resized = cv2.resize(frame, (w, h))
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)

    surface = pygame.surfarray.make_surface(
        np.transpose(rgb, (1, 0, 2))
    )

    screen.blit(surface, (x, y))

# ---------- Selection state ----------

selected_index = 0
confirmed_text = "لم يتم اختيار أي فئة بعد"
emergency_active = False

MAIN_X = 30
MAIN_Y = 140
MAIN_W = 865
GAP_X = 13
GAP_Y = 13
COLS = 3
ROWS = 4

CARD_W = (MAIN_W - GAP_X * 2) // COLS
CARD_H = 94

def card_rect(index):

    row = index // COLS
    col = index % COLS

    return pygame.Rect(
        MAIN_X + col * (CARD_W + GAP_X),
        MAIN_Y + row * (CARD_H + GAP_Y),
        CARD_W,
        CARD_H
    )

def draw_header(now):

    # Logo
    pygame.draw.circle(
        screen, GREEN, (55, 55), 23
    )

    pygame.draw.circle(
        screen, BG, (55, 55), 13, 3
    )

    pygame.draw.circle(
        screen, GREEN, (55, 55), 5
    )

    draw_text(
        screen, "NEXTRONIC", 29,
        WHITE, 91, 32, bold=True
    )

    draw_text(
        screen, "كل عين تستحق صوتًا", 15,
        MUTED, 93, 69, rtl=True
    )

    # System ready badge
    badge = pygame.Rect(1010, 35, 240, 43)

    rounded_rect(
        screen, PANEL, badge, 19,
        border_color=BORDER
    )

    pygame.draw.circle(
        screen, GREEN, (1030, 56), 6
    )

    draw_text(
        screen, "النظام جاهز", 16,
        GREEN, 1228, 46,
        align="right", rtl=True
    )

    pygame.draw.line(
        screen, BORDER, (30, 105), (1250, 105), 1
    )

def draw_category_cards(now):

    for i, (title, subtitle, glyph) in enumerate(CATEGORIES):

        rect = card_rect(i)
        active = i == selected_index

        pulse = (math.sin(now * 3.2) + 1) / 2

        bg = CARD_HOVER if active else CARD

        rounded_rect(
            screen, bg, rect, 19,
            border_color=GREEN if active else BORDER,
            width=2 if active else 1
        )

        # Animated selection indicator
        if active:
            pygame.draw.circle(
                screen,
                (int(53 + pulse * 20),
                 int(180 + pulse * 40),
                 int(130 + pulse * 30)),
                (rect.right - 15, rect.y + 15),
                4
            )

        accent = ACCENTS[i]

        icon_center = (
            rect.x + 48,
            rect.y + CARD_H // 2
        )

        radius = 24 + (2 if active else 0)

        pygame.draw.circle(
            screen, accent, icon_center, radius
        )

        # Icon / Arabic initial
        draw_text(
            screen, glyph, 22, BG,
            icon_center[0], icon_center[1] - 15,
            align="center", bold=True, rtl=True
        )

        # Title and description
        draw_text(
            screen, title, 20,
            WHITE, rect.right - 16,
            rect.y + 19,
            align="right", bold=True, rtl=True
        )

        draw_text(
            screen, subtitle, 12,
            MUTED, rect.right - 16,
            rect.y + 55,
            align="right", rtl=True
        )

def draw_camera_panel(frame, now):

    x, y, w, h = 925, 125, 325, 225

    rounded_rect(
        screen, PANEL,
        pygame.Rect(x, y, w, h),
        20, border_color=BORDER
    )

    draw_text(
        screen, "متابعة العين", 18,
        WHITE, x + w - 18, y + 13,
        align="right", bold=True, rtl=True
    )

    # Live camera area
    preview_rect = (x + 13, y + 48, w - 26, 142)

    rounded_rect(
        screen, BG,
        pygame.Rect(*preview_rect),
        12
    )

    camera_surface(frame, preview_rect)

    # Camera status
    status = "تم اكتشاف الوجه والعينين" if face_found else "جاري البحث عن الوجه"

    status_color = GREEN if face_found else YELLOW

    pygame.draw.circle(
        screen, status_color,
        (x + 25, y + 205), 5
    )

    draw_text(
        screen, status, 12,
        status_color, x + w - 15, y + 196,
        align="right", rtl=True
    )

def draw_message_panel(now):

    x, y, w, h = 925, 365, 325, 150

    rounded_rect(
        screen, PANEL,
        pygame.Rect(x, y, w, h),
        20, border_color=BORDER
    )

    draw_text(
        screen, "اختيار المستخدم", 18,
        WHITE, x + w - 18, y + 15,
        align="right", bold=True, rtl=True
    )

    pygame.draw.line(
        screen, BORDER,
        (x + 15, y + 49),
        (x + w - 15, y + 49), 1
    )

    # Selection preview
    if confirmed_text == "لم يتم اختيار أي فئة بعد":
        message = confirmed_text
        color = MUTED
    else:
        message = confirmed_text
        color = GREEN

    draw_text(
        screen, message, 18,
        color, x + w - 18, y + 69,
        align="right", bold=True, rtl=True
    )

    draw_text(
        screen, "اختر فئة لعرض اختياراتها لاحقًا", 11,
        MUTED, x + w - 18, y + 110,
        align="right", rtl=True
    )

def draw_emergency_button(now):

    rect = pygame.Rect(925, 535, 325, 65)

    pulse = (math.sin(now * 3) + 1) / 2

    color = (
        125 + int(pulse * 25),
        39,
        58
    )

    rounded_rect(
        screen, color, rect, 18,
        border_color=RED
    )

    draw_text(
        screen, "طلب مساعدة عاجلة", 20,
        WHITE, rect.centerx, rect.y + 18,
        align="center", bold=True, rtl=True
    )

def draw_footer():

    draw_text(
        screen,
        "الأسهم للتنقل  •  ENTER للاختيار  •  اضغط على البطاقة بالماوس أو اللمس",
        13, MUTED, W // 2, 650,
        align="center", rtl=True
    )

    draw_text(
        screen, "NEXTRONIC  |  SMART COMMUNICATION",
        10, (100, 122, 145),
        W // 2, 686, align="center"
    )

# ---------- Main loop ----------

running = True
frame = None
frame_counter = 0
inference_interval = 3

fps = 0
fps_counter = 0
fps_timer = time.monotonic()

print("NEXTRONIC screen started.")
print("Use arrows, Enter, mouse or touchscreen.")
print("Press Q or ESC to exit.")

try:

    while running:

        now = time.monotonic()

        # Read camera
        ok, new_frame = camera.read()

        if ok:

            frame = new_frame.copy()
            frame_counter += 1

            # Run the eye model every few frames
            if frame_counter % inference_interval == 0:

                boxes, keypoints, detection_scores = detector.detect(frame)

                if len(boxes) > 0:

                    best = int(np.argmax(detection_scores))

                    face_boxes = boxes[best:best + 1]
                    face_keys = keypoints[best:best + 1]

                    landmarks, scores = mesher.predict(
                        frame,
                        face_boxes,
                        margin=0.25,
                        keypoints=face_keys
                    )

                    if len(landmarks) > 0 and scores[0] >= 0.5:
                        last_landmarks = landmarks[0]
                        face_found = True
                    else:
                        last_landmarks = None
                        face_found = False

                else:
                    last_landmarks = None
                    face_found = False

            # Draw only the eye area
            draw_eye_tracking(frame, last_landmarks)

            # FPS measurement
            fps_counter += 1
            elapsed = now - fps_timer

            if elapsed >= 1:
                fps = fps_counter / elapsed
                fps_counter = 0
                fps_timer = now

        # Event handling
        for event in pygame.event.get():

            if event.type == pygame.QUIT:
                running = False

            elif event.type == pygame.KEYDOWN:

                if event.key in (pygame.K_ESCAPE, pygame.K_q):
                    running = False

                elif event.key == pygame.K_RIGHT:
                    selected_index = (selected_index + 1) % len(CATEGORIES)

                elif event.key == pygame.K_LEFT:
                    selected_index = (selected_index - 1) % len(CATEGORIES)

                elif event.key == pygame.K_DOWN:
                    selected_index = min(
                        selected_index + COLS,
                        len(CATEGORIES) - 1
                    )

                elif event.key == pygame.K_UP:
                    selected_index = max(
                        selected_index - COLS, 0
                    )

                elif event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                    confirmed_text = "تم اختيار: " + CATEGORIES[selected_index][0]

                elif event.key == pygame.K_h:
                    emergency_active = True
                    confirmed_text = "طلب المستخدم المساعدة العاجلة"

                elif event.key == pygame.K_BACKSPACE:
                    confirmed_text = "لم يتم اختيار أي فئة بعد"

            elif event.type == pygame.MOUSEMOTION:

                mx, my = event.pos

                for i in range(len(CATEGORIES)):
                    if card_rect(i).collidepoint(mx, my):
                        selected_index = i

            elif event.type == pygame.MOUSEBUTTONDOWN:

                mx, my = event.pos

                if pygame.Rect(925, 535, 325, 65).collidepoint(mx, my):
                    emergency_active = True
                    confirmed_text = "طلب المستخدم المساعدة العاجلة"

                else:

                    for i in range(len(CATEGORIES)):
                        if card_rect(i).collidepoint(mx, my):
                            selected_index = i
                            confirmed_text = "تم اختيار: " + CATEGORIES[i][0]

        # Draw interface
        screen.fill(BG)

        draw_header(now)
        draw_category_cards(now)
        draw_camera_panel(frame, now)
        draw_message_panel(now)
        draw_emergency_button(now)
        draw_footer()

        # Small performance indicator
        draw_text(
            screen, f"{fps:.1f} FPS", 11,
            MUTED, 35, 685
        )

        pygame.display.flip()
        clock.tick(30)

finally:

    camera.release()
    pygame.quit()

    print("NEXTRONIC screen closed.")
