from telegram_alert import send_alert 
import cv2
import pygame
import numpy as np
import time
import subprocess
import math
from pathlib import Path

from models import (
    BlazeFace,
    FaceMesh,
    FACEMESH_TESSELATION_FULL
)

# =====================================================
# NEXTRONIC - AAC COMMUNICATION SYSTEM
# Raspberry Pi 4 | ONNX 478 Face Landmarks
# =====================================================

BASE = Path.home() / "NEXTRONIC"
REPO = BASE / "face_mesh_onnx"
ASSETS = BASE / "assets"

DETECTOR_PATH = REPO / "weights/face_detection_short_range.onnx"
MESH_PATH = REPO / "weights/face_landmarker_Nx3x256x256.onnx"

W, H = 1280, 720

BG = (12, 23, 39)
PANEL = (22, 38, 56)
CARD = (28, 46, 66)
WHITE = (245, 248, 252)
MUTED = (163, 179, 198)
GREEN = (46, 213, 153)
BORDER = (54, 76, 99)
RED = (220, 75, 84)
YELLOW = (248, 194, 85)

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"

# ---------------- VOCABULARY ----------------

def leaf(title, keys=None, speech=None):
    return {
        "title": title,
        "keys": keys or [title.lower()],
        "speech": speech
    }

def branch(title, items, keys=None):
    return {
        "title": title,
        "keys": keys or [title.lower()],
        "items": items
    }

CATEGORIES = [

    branch("Food & Drinks", [
        branch("Food", [
            leaf("Rice", ["rice"]),
            branch("Pasta", [
                leaf("Macaroni"),
                leaf("Spaghetti"),
                leaf("Penne"),
                leaf("Lasagna"),
                leaf("Bechamel Pasta"),
                leaf("Tomato Pasta"),
                leaf("Baked Pasta"),
                leaf("Noodles")
            ], ["pasta", "macaroni"]),
            leaf("Chicken", ["chicken"]),
            leaf("Meat", ["meat"]),
            leaf("Fish", ["fish"]),
            leaf("Eggs", ["egg"]),
            leaf("Foul / Beans", ["beans", "foul"]),
            leaf("Vegetables", ["vegetable"]),
            leaf("Fruit", ["fruit", "apple", "banana"])
        ], ["eat", "food", "hungry"]),

        branch("Drinks", [
            leaf("Water", ["water"], "I would like water."),
            leaf("Juice", ["juice"]),
            leaf("Mango Juice", ["mango"]),
            leaf("Orange Juice", ["orange"]),
            leaf("Milk", ["milk"]),
            leaf("Tea", ["tea"]),
            leaf("Coffee", ["coffee"])
        ], ["drink", "water", "juice"])
    ], ["eat", "drink", "water"]),

    branch("Health & Pain", [
        leaf("Head Pain", ["headache", "head"]),
        leaf("Stomach Pain", ["stomach"]),
        leaf("Back Pain", ["back"]),
        leaf("Chest Pain", ["chest"]),
        leaf("Neck Pain", ["neck"]),
        leaf("Dizziness", ["dizzy"]),
        leaf("Tired", ["tired"]),
        leaf("Nausea", ["nausea"]),
        leaf("Breathing Difficulty", ["breath"])
    ], ["pain", "health", "headache"]),

    branch("Help & Emergency", [
        leaf("I Need Help", ["help"], "I need help, please."),
        leaf("Call My Mother", ["mother"], "Please call my mother."),
        leaf("Call My Father", ["father"], "Please call my father."),
        leaf("Call My Doctor", ["doctor"], "Please call my doctor."),
        leaf("Call My Nurse", ["nurse"], "Please call my nurse."),
        leaf("Emergency", ["emergency"], "This is an emergency. I need help.")
    ], ["help", "emergency", "assist"]),

    branch("Comfort & Position", [
        leaf("Change Position", ["position"]),
        leaf("Pillow", ["pillow"]),
        leaf("Blanket", ["blanket"]),
        leaf("Sit Up", ["sit"]),
        leaf("Lie Down", ["lie", "rest"]),
        leaf("Rest", ["rest"]),
        leaf("Sleep", ["sleep"]),
        leaf("Too Hot", ["hot"]),
        leaf("Too Cold", ["cold"])
    ], ["rest", "sleep", "comfort"]),

    branch("Daily Care", [
        leaf("Toilet", ["toilet", "bathroom"]),
        leaf("Wash Face", ["face", "wash"]),
        leaf("Take a Shower", ["shower"]),
        leaf("Brush Teeth", ["tooth", "teeth"]),
        leaf("Wash Hands", ["handwashing"]),
        leaf("Change Clothes", ["clothes"]),
        leaf("Comb Hair", ["hair"]),
        leaf("Personal Care", ["hygiene"]),
        leaf("Clean Up", ["clean"])
    ], ["toilet", "bathroom", "wash"]),

    branch("Family & People", [
        leaf("Mother", ["mother"]),
        leaf("Father", ["father"]),
        leaf("Brother", ["brother"]),
        leaf("Sister", ["sister"]),
        leaf("My Family", ["family"]),
        leaf("Caregiver", ["caregiver"]),
        leaf("Doctor", ["doctor"]),
        leaf("Nurse", ["nurse"]),
        leaf("Friend", ["friend"])
    ], ["family", "mother", "people"]),

    branch("Feelings", [
        leaf("Happy", ["happy"]),
        leaf("Sad", ["sad"]),
        leaf("Afraid", ["afraid", "scared"]),
        leaf("Worried", ["worried"]),
        leaf("Angry", ["angry"]),
        leaf("Lonely", ["lonely"]),
        leaf("Bored", ["bored"]),
        leaf("Comfortable", ["comfortable"]),
        leaf("Uncomfortable", ["uncomfortable"])
    ], ["happy", "sad", "feeling"]),

    branch("Entertainment", [
        leaf("Music", ["music"]),
        leaf("Songs", ["song"]),
        leaf("Television", ["television", "tv"]),
        leaf("Movies", ["movie", "film"]),
        leaf("Stories", ["story"]),
        leaf("Games", ["game", "play"]),
        leaf("Sports", ["sport"]),
        leaf("Drawing", ["drawing"]),
        leaf("Books", ["book"])
    ], ["music", "game", "play"]),

    branch("Quick Communication", [
        leaf("Yes", ["yes"], "Yes."),
        leaf("No", ["no"], "No."),
        leaf("Please", ["please"], "Please."),
        leaf("Thank You", ["thank"], "Thank you."),
        leaf("Stop", ["stop"], "Please stop."),
        leaf("Wait", ["wait"], "Please wait."),
        leaf("Again", ["again"], "Please repeat that."),
        leaf("Finished", ["finished"], "I am finished."),
        leaf("I Want To Say Something", ["talk"], "I want to say something.")
    ], ["yes", "no", "please", "thank"])
]

ROOT_IDS = [
    "food_drinks",
    "health_pain",
    "help_emergency",
    "comfort_position",
    "daily_care",
    "family_people",
    "feelings",
    "entertainment",
    "quick_communication"
]

# ---------------- PYGAME ----------------

pygame.init()
pygame.font.init()

screen = pygame.display.set_mode((W, H), pygame.RESIZABLE)
pygame.display.set_caption("NEXTRONIC - Communication")

clock = pygame.time.Clock()

def font(size, bold=False):
    return pygame.font.Font(BOLD if bold else FONT, size)

def text(value, size, color, x, y, align="left", bold=False):
    rendered = font(size, bold).render(str(value), True, color)
    rect = rendered.get_rect()

    if align == "right":
        rect.topright = (x, y)
    elif align == "center":
        rect.midtop = (x, y)
    else:
        rect.topleft = (x, y)

    screen.blit(rendered, rect)

def panel(rect, color=PANEL, radius=18, border=None, width=1):
    pygame.draw.rect(screen, color, rect, border_radius=radius)

    if border:
        pygame.draw.rect(
            screen, border, rect,
            width, border_radius=radius
        )

# ---------------- ASSET LOADING ----------------

image_paths = {}
image_surfaces = {}

def find_image(root_id, keys):

    folder = ASSETS / root_id

    if not folder.exists():
        return None

    cache_key = (root_id, tuple(keys))

    if cache_key in image_paths:
        return image_paths[cache_key]

    files = sorted(folder.glob("*.png"))

    for key in keys:

        matches = [
            p for p in files
            if key.lower() in p.stem.lower()
        ]

        if matches:

            def priority(path):
                name = path.name.lower()

                if "tawasol" in name:
                    return 0
                if "mulberry" in name:
                    return 1
                if "anan_classic" in name:
                    return 2

                return 3

            matches.sort(key=priority)

            image_paths[cache_key] = matches[0]
            return matches[0]

    image_paths[cache_key] = None
    return None

def get_image(path):

    if path is None:
        return None

    key = str(path)

    if key not in image_surfaces:
        try:
            image_surfaces[key] = pygame.image.load(
                key
            ).convert_alpha()
        except Exception:
            image_surfaces[key] = None

    return image_surfaces[key]

def draw_card_image(path, rect, color):

    icon = get_image(path)

    if icon is not None:

        iw, ih = icon.get_size()

        scale = min(104 / iw, 104 / ih)

        size = (
            max(1, int(iw * scale)),
            max(1, int(ih * scale))
        )

        icon = pygame.transform.smoothscale(icon, size)

        screen.blit(
            icon,
            (
                rect.x + 14,
                rect.centery - size[1] // 2
            )
        )

    else:

        center = (rect.x + 64, rect.centery)

        pygame.draw.circle(screen, color, center, 35)

        first_letter = rect.title[0] if hasattr(rect, "title") else "•"

# ---------------- MENU STATE ----------------

current_items = CATEGORIES
current_title = "Choose a Category"
active_root = None

stack = []
selected_index = -1

sentence = "Your selected message will appear here."

pending_blink = False
pending_time = 0

voice_process = None

def compose_phrase(node):

    if node.get("speech"):
        return node["speech"]

    name = node["title"].lower()

    prefixes = {
        "food_drinks": "I would like",
        "health_pain": "I have",
        "help_emergency": "I need",
        "comfort_position": "I need",
        "daily_care": "I need help with",
        "family_people": "I want to see",
        "feelings": "I feel",
        "entertainment": "I want"
    }

    prefix = prefixes.get(active_root, "")

    if prefix:
        return prefix + " " + name + "."

    return name + "."

def go_back():

    global current_items, current_title
    global active_root, selected_index, pending_blink

    if not stack:
        return

    (
        current_title,
        current_items,
        active_root,
        previous_index
    ) = stack.pop()

    selected_index = previous_index
    pending_blink = False

def confirm_selection():

    global current_items, current_title
    global active_root, selected_index
    global sentence, pending_blink

    if selected_index < 0 or selected_index >= len(current_items):
        return

    node = current_items[selected_index]

    if "items" in node:

        if not stack:
            active_root = node["id"]

        stack.append((
            current_title,
            current_items,
            active_root,
            selected_index
        ))

        current_title = node["title"]
        current_items = node["items"]
        selected_index = -1
        pending_blink = False

    else:

        sentence = compose_phrase(node)
        pending_blink = False

        print("MESSAGE:", sentence)

def on_blink(now):

    global selected_index, pending_blink, pending_time

    if pending_blink and now - pending_time <= 2.0:

        pending_blink = False
        confirm_selection()

    else:

        if selected_index < 0:
            selected_index = 0
        else:
            selected_index = (
                selected_index + 1
            ) % len(current_items)

        pending_blink = True
        pending_time = now

# ---------------- BLINK DETECTION ----------------

LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

def distance(a, b):
    return float(np.linalg.norm(a[:2] - b[:2]))

def eye_ratio(points, ids):

    p1, p2, p3, p4, p5, p6 = [
        points[i] for i in ids
    ]

    horizontal = distance(p1, p4)

    if horizontal < 1:
        return 0.0

    vertical = distance(p2, p6) + distance(p3, p5)

    return vertical / (2.0 * horizontal)

open_samples = []
open_baseline = None
eye_closed = False
eye_closed_at = 0
last_ear = 0
blink_threshold = 0.17

def process_eyes(points, now):

    global open_baseline, eye_closed
    global eye_closed_at, last_ear
    global blink_threshold, open_samples

    left = eye_ratio(points, LEFT_EYE)
    right = eye_ratio(points, RIGHT_EYE)

    ear = (left + right) / 2.0
    last_ear = ear

    # Personal open-eye calibration
    if open_baseline is None:

        if ear > 0.14:
            open_samples.append(ear)

        if len(open_samples) >= 20:
            open_baseline = float(
                np.median(open_samples)
            )

        return

    blink_threshold = max(
        0.12,
        min(0.22, open_baseline * 0.72)
    )

    # Slowly adapt to changes while eyes remain open
    if ear > blink_threshold * 1.4:
        open_baseline = (
            0.995 * open_baseline
            + 0.005 * ear
        )

    closed_now = ear < blink_threshold

    if closed_now and not eye_closed:

        eye_closed = True
        eye_closed_at = now

    elif not closed_now and eye_closed:

        duration = now - eye_closed_at
        eye_closed = False

        # Ignore extremely short noise and long eye closures
        if 0.08 <= duration <= 0.9:
            print("BLINK DETECTED")
            on_blink(now)

# ---------------- FULL FACE MESH ----------------

def make_face_preview(frame, points):

    annotated = frame.copy()

    xy = np.rint(points[:, :2]).astype(np.int32)

    # Draw complete 468-point facial topology
    for start, end in FACEMESH_TESSELATION_FULL:

        cv2.line(
            annotated,
            tuple(xy[start]),
            tuple(xy[end]),
            (75, 225, 190),
            1,
            cv2.LINE_AA
        )

    # Draw all ten iris landmarks
    for index in range(468, 478):

        cv2.circle(
            annotated,
            tuple(xy[index]),
            2,
            (0, 255, 255),
            -1,
            cv2.LINE_AA
        )

    # Crop around the whole face to make the mesh visible
    face_points = xy[:468]

    x_min = int(face_points[:, 0].min())
    x_max = int(face_points[:, 0].max())
    y_min = int(face_points[:, 1].min())
    y_max = int(face_points[:, 1].max())

    pad_x = max(15, int((x_max - x_min) * 0.16))
    pad_y = max(15, int((y_max - y_min) * 0.16))

    h, w = frame.shape[:2]

    x1 = max(0, x_min - pad_x)
    x2 = min(w, x_max + pad_x)
    y1 = max(0, y_min - pad_y)
    y2 = min(h, y_max + pad_y)

    if x2 <= x1 or y2 <= y1:
        return annotated

    return annotated[y1:y2, x1:x2]

# ---------------- MODELS AND CAMERA ----------------

print("Loading NEXTRONIC ONNX models...")

detector = BlazeFace(str(DETECTOR_PATH))
mesher = FaceMesh(str(MESH_PATH))

camera = cv2.VideoCapture(0, cv2.CAP_V4L2)
camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)

if not camera.isOpened():
    raise RuntimeError("Cannot open USB camera")

print("Models ready.")
print("Keep your eyes open for the initial calibration.")

face_preview = None
face_found = False
face_score = 0.0

# ---------------- SCREEN LAYOUT ----------------

GRID_X = 27
GRID_Y = 123
GRID_W = 890

GAP = 14
COLS = 3
CARD_W = (GRID_W - GAP * 2) // 3
CARD_H = 168

SIDE_X = 945
SIDE_W = 310

BACK_RECT = pygame.Rect(27, 25, 100, 48)
HELP_RECT = pygame.Rect(SIDE_X, 517, SIDE_W, 59)
SPEAK_RECT = pygame.Rect(SIDE_X, 590, 145, 48)
CLEAR_RECT = pygame.Rect(SIDE_X + 160, 590, 150, 48)

def card_rect(index):

    row = index // COLS
    col = index % COLS

    return pygame.Rect(
        GRID_X + col * (CARD_W + GAP),
        GRID_Y + row * (CARD_H + GAP),
        CARD_W,
        CARD_H
    )

COLORS = [
    (245, 175, 93),
    (95, 176, 226),
    (229, 125, 136),
    (221, 100, 108),
    (147, 157, 236),
    (91, 191, 174),
    (190, 145, 224),
    (230, 161, 186),
    (219, 183, 99)
]

def draw_header():

    text(
        "NEXTRONIC", 29, WHITE,
        155, 27, bold=True
    )

    text(
        "SMART COMMUNICATION SYSTEM",
        11, MUTED, 157, 61
    )

    if stack:

        panel(
            BACK_RECT,
            CARD,
            border=BORDER
        )

        text(
            "< BACK", 16, WHITE,
            BACK_RECT.centerx,
            BACK_RECT.y + 14,
            align="center",
            bold=True
        )

    text(
        current_title.upper(),
        23, GREEN, 925, 38,
        align="right",
        bold=True
    )

    pygame.draw.line(
        screen, BORDER,
        (27, 94), (1255, 94), 1
    )

def draw_card(index, node, root_id, now):

    rect = card_rect(index)
    active = selected_index == index

    color = CARD

    if active:
        color = (34, 65, 74)

    panel(
        rect,
        color,
        19,
        border=GREEN if active else BORDER,
        width=3 if active else 1
    )

    # Find one relevant symbol where available
    asset_root = root_id or node.get("id", "")

    keys = node.get("keys", [node["title"].lower()])

    image_path = find_image(asset_root, keys)

    if image_path is not None:
        draw_card_image(image_path, rect, COLORS[index % 9])

    else:

        center = (rect.x + 63, rect.centery)

        pygame.draw.circle(
            screen,
            COLORS[index % 9],
            center,
            34
        )

        letter = node["title"][0].upper()

        text(
            letter,
            25,
            BG,
            center[0],
            center[1] - 16,
            align="center",
            bold=True
        )

    label_x = rect.x + 122

    label_size = 17 if len(node["title"]) > 18 else 20

    text(
        node["title"],
        label_size,
        WHITE,
        label_x,
        rect.y + 59,
        bold=True
    )

    if "items" in node:

        text(
            "OPEN",
            11,
            GREEN if active else MUTED,
            label_x,
            rect.y + 95
        )

    elif active:

        text(
            "SELECTED",
            11,
            GREEN,
            label_x,
            rect.y + 95
        )

    if active:

        pulse = (math.sin(now * 4) + 1) / 2

        pygame.draw.circle(
            screen,
            GREEN,
            (rect.right - 16, rect.y + 17),
            4 + int(pulse * 2)
        )

def draw_menu(now):

    for index, node in enumerate(current_items):
        draw_card(index, node, active_root, now)

def draw_camera_panel():

    rect = pygame.Rect(SIDE_X, 120, SIDE_W, 215)

    panel(rect, PANEL, 18, BORDER)

    text(
        "FACE TRACKING",
        15,
        WHITE,
        SIDE_X + 15,
        132,
        bold=True
    )

    preview_rect = pygame.Rect(
        SIDE_X + 13,
        160,
        SIDE_W - 26,
        143
    )

    panel(preview_rect, BG, 10)

    if face_preview is not None:

        rgb = cv2.cvtColor(
            face_preview,
            cv2.COLOR_BGR2RGB
        )

        rgb = cv2.resize(rgb, (278, 143))

        surface = pygame.image.frombuffer(
            rgb.tobytes(),
            (278, 143),
            "RGB"
        )

        screen.blit(surface, preview_rect.topleft)

    else:

        text(
            "Searching for face...",
            14, MUTED,
            preview_rect.centerx,
            preview_rect.centery - 8,
            align="center"
        )

    if open_baseline is None:
        status = "Keep eyes open - calibrating"
        status_color = YELLOW
    elif face_found:
        status = f"Face OK | EAR: {last_ear:.2f}"
        status_color = GREEN
    else:
        status = "Face not detected"
        status_color = RED

    text(
        status,
        12,
        status_color,
        SIDE_X + 15,
        309
    )

def draw_message_panel():

    rect = pygame.Rect(
        SIDE_X, 353, SIDE_W, 139
    )

    panel(rect, PANEL, 18, BORDER)

    text(
        "YOUR MESSAGE",
        14, MUTED,
        SIDE_X + 15,
        368,
        bold=True
    )

    # Wrap message into readable lines
    words = sentence.split()
    lines = []
    line = ""

    for word in words:

        test = (line + " " + word).strip()

        if len(test) > 31:
            lines.append(line)
            line = word
        else:
            line = test

    if line:
        lines.append(line)

    for i, value in enumerate(lines[:3]):
        text(
            value,
            17,
            WHITE,
            SIDE_X + 15,
            397 + i * 24,
            bold=True
        )

def draw_buttons():

    panel(HELP_RECT, (105, 39, 51), 16, RED)

    text(
        "HELP / EMERGENCY",
        17, WHITE,
        HELP_RECT.centerx,
        HELP_RECT.y + 18,
        align="center",
        bold=True
    )

    panel(SPEAK_RECT, GREEN, 13)

    text(
        "SPEAK",
        16, BG,
        SPEAK_RECT.centerx,
        SPEAK_RECT.y + 14,
        align="center",
        bold=True
    )

    panel(CLEAR_RECT, CARD, 13, BORDER)

    text(
        "CLEAR",
        15, WHITE,
        CLEAR_RECT.centerx,
        CLEAR_RECT.y + 14,
        align="center",
        bold=True
    )

def speak_message():

    global voice_process

    if not sentence:
        return

    if voice_process is not None:
        if voice_process.poll() is None:
            return

    voice_process = subprocess.Popen([
        "espeak-ng",
        "-v", "en-us",
        sentence
    ])

def emergency():

    global sentence

    sentence = (
        "I need help immediately. "
        "Please contact my caregiver."
    )

    speak_message()

def draw_footer(now):

    pygame.draw.line(
        screen, BORDER,
        (27, 674), (1255, 674), 1
    )

    if pending_blink:

        remaining = max(
            0.0,
            2.0 - (now - pending_time)
        )

        instruction = (
            f"BLINK AGAIN TO SELECT - {remaining:.1f}s"
        )

        color = GREEN

    else:

        instruction = (
            "BLINK ONCE: NEXT ITEM  |  BLINK AGAIN WITHIN 2s: SELECT"
        )

        color = MUTED

    text(
        instruction,
        12, color,
        640, 690,
        align="center",
        bold=True
    )

# ---------------- MAIN LOOP ----------------

running = True
fps = 0
fps_counter = 0
fps_timer = time.monotonic()

print("NEXTRONIC communication system started.")

try:

    while running:

        now = time.monotonic()

        ok, frame = camera.read()

        if ok:

            bboxes, keypoints, detector_scores = detector.detect(frame)

            if len(bboxes) > 0:

                best = int(np.argmax(detector_scores))

                boxes = bboxes[best:best + 1]
                keys = keypoints[best:best + 1]

                landmarks, scores = mesher.predict(
                    frame,
                    boxes,
                    margin=0.25,
                    keypoints=keys
                )

                if len(landmarks) > 0 and scores[0] >= 0.5:

                    points = landmarks[0]

                    face_found = True
                    face_score = float(scores[0])

                    face_preview = make_face_preview(
                        frame,
                        points
                    )

                    process_eyes(points, now)

                else:

                    face_found = False
                    face_preview = None
                    eye_closed = False

            else:

                face_found = False
                face_preview = None
                eye_closed = False

            fps_counter += 1
            elapsed = now - fps_timer

            if elapsed >= 1.0:
                fps = fps_counter / elapsed
                fps_counter = 0
                fps_timer = now

        if pending_blink and now - pending_time > 2.0:
            pending_blink = False

        # Keyboard / mouse / touchscreen events
        for event in pygame.event.get():

            if event.type == pygame.QUIT:
                running = False

            elif event.type == pygame.KEYDOWN:

                if event.key in (pygame.K_ESCAPE, pygame.K_q):
                    running = False

                elif event.key == pygame.K_BACKSPACE:
                    go_back()

                elif event.key == pygame.K_RIGHT:
                    selected_index = (
                        (selected_index + 1)
                        % len(current_items)
                    )
                    pending_blink = False

                elif event.key == pygame.K_LEFT:
                    if selected_index <= 0:
                        selected_index = len(current_items) - 1
                    else:
                        selected_index -= 1

                    pending_blink = False

                elif event.key == pygame.K_DOWN:
                    selected_index = min(
                        selected_index + 3,
                        len(current_items) - 1
                    )
                    pending_blink = False

                elif event.key == pygame.K_UP:
                    selected_index = max(
                        selected_index - 3, 0
                    )
                    pending_blink = False

                elif event.key in (pygame.K_RETURN, pygame.K_SPACE):
                    confirm_selection()

                elif event.key == pygame.K_h:
                    emergency()

                elif event.key == pygame.K_s:
                    speak_message()

            elif event.type == pygame.MOUSEBUTTONDOWN:

                pos = event.pos

                if BACK_RECT.collidepoint(pos):
                    go_back()

                elif HELP_RECT.collidepoint(pos):
                    emergency()
                    send_alert("help")


                elif SPEAK_RECT.collidepoint(pos):
                    speak_message()

                elif CLEAR_RECT.collidepoint(pos):
                    sentence = "Your selected message will appear here."

                else:

                    for index in range(len(current_items)):

                        if card_rect(index).collidepoint(pos):
                            selected_index = index
                            pending_blink = False
                            confirm_selection()
                            break

        # Draw interface
        screen.fill(BG)

        draw_header()
        draw_menu(now)
        draw_camera_panel()
        draw_message_panel()
        draw_buttons()
        draw_footer(now)

        text(
            f"{fps:.1f} FPS",
            11,
            MUTED,
            28,
            695
        )

        pygame.display.flip()
        clock.tick(30)

finally:

    camera.release()

    if voice_process is not None:
        if voice_process.poll() is None:
            voice_process.terminate()

    pygame.quit()

    print("NEXTRONIC closed.")

