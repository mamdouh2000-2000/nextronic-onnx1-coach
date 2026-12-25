import os
import sys
import json
import time
import math
import re
import asyncio
import queue
import base64
import threading
import subprocess
import configparser
import urllib.request
from pathlib import Path

import cv2
import pygame
import numpy as np

try:
    import arabic_reshaper
    from bidi.algorithm import get_display as bidi_get_display
except ImportError as exc:
    raise SystemExit(
        "Arabic UI packages are missing. Install with: "
        "python -m pip install arabic-reshaper python-bidi"
    ) from exc

try:
    import sounddevice as sd
    from google import genai
    from google.genai import types
except ImportError as exc:
    raise SystemExit(
        "Gemini/audio packages are missing. Install with: "
        "python -m pip install sounddevice google-genai"
    ) from exc

try:
    from smbus2 import SMBus, i2c_msg
except ImportError:
    SMBus = None
    i2c_msg = None

BASE = Path.home() / "NEXTRONIC"
REPO = BASE / "face_mesh_onnx"
ASSETS = BASE / "assets"
DATA = BASE / "data"

DET_MODEL = REPO / "weights/face_detection_short_range.onnx"
MESH_MODEL = REPO / "weights/face_landmarker_Nx3x256x256.onnx"
CALIBRATION = DATA / "gaze_calibration.json"

os.chdir(REPO)
sys.path.insert(0, str(REPO))

from models import BlazeFace, FaceMesh, FACEMESH_TESSELATION_FULL

# =========================================================
# NEXTRONIC
# GAZE MODE: Look -> Highlight -> Double Blink -> Confirm
# BLINK MODE: One Blink -> Next -> Double Blink -> Confirm
# =========================================================

# ---------------- CONFIGURATION ----------------

GRID_X = [0.13, 0.36, 0.59]
GRID_Y = [0.24, 0.44, 0.64]

CARD_W_RATIO = 0.207
CARD_H_RATIO = 0.17

DWELL_SECONDS = 0.25
LOST_GAZE_SECONDS = 0.45
DOUBLE_BLINK_WINDOW = 1.0  # second blink must arrive within one full second
MODE_GAZE_INDEX = 9
MODE_BLINK_INDEX = 10

BLINK_MIN_DURATION = 0.055
BLINK_MAX_DURATION = 0.45

AUTO_RETURN_DELAY = 1.8
GEMINI_LIVE_MODEL = os.getenv("NEXTRONIC_GEMINI_MODEL", "gemini-3.8-live")
GEMINI_VOICE = os.getenv("NEXTRONIC_GEMINI_VOICE", "Sulafat")
GEMINI_AUDIO_RATE = 24000

# ---------------- COLORS ----------------

BG = (11, 22, 37)
PANEL = (21, 37, 55)
CARD = (27, 46, 66)
ACTIVE = (32, 70, 67)
WHITE = (244, 247, 251)
MUTED = (153, 173, 193)
GREEN = (48, 218, 157)
BORDER = (55, 77, 99)
RED = (215, 75, 85)
YELLOW = (246, 192, 83)

ACCENTS = [
    (239, 173, 91),
    (91, 178, 225),
    (231, 119, 132),
    (94, 195, 165),
    (169, 147, 230),
    (223, 175, 108),
    (223, 140, 184),
    (112, 171, 225),
    (163, 199, 132)
]

# ---------------- VOCABULARY ----------------
# The nine main categories are Arabic. English keywords are retained only for
# locating the existing symbol assets in ~/NEXTRONIC/assets.

def leaf(title, keys=None, say=None, urgent=False):
    return {
        "title": title,
        "keys": keys or [],
        "say": say or title,
        "urgent": bool(urgent),
    }


def branch(title, items, keys=None, ident=None, icon=None):
    return {
        "title": title,
        "keys": keys or [],
        "children": items,
        "id": ident,
        "icon": icon,
    }


CATEGORIES = [
    # 1. Food and drinks
    branch("الأكل والشرب", [
        branch("الأكل", [
            leaf("رز", ["rice"], "نفسي آكل رز، لو سمحت."),
            branch("المكرونة", [
                leaf("مكرونة قلم", ["penne", "pasta"], "نفسي آكل مكرونة قلم، لو سمحت."),
                leaf("سباجيتي", ["spaghetti", "pasta"], "نفسي آكل سباجيتي، لو سمحت."),
                leaf("مكرونة بشاميل", ["bechamel", "pasta"], "نفسي آكل مكرونة بشاميل، لو سمحت."),
                leaf("لازانيا", ["lasagna", "pasta"], "نفسي آكل لازانيا، لو سمحت."),
                leaf("مكرونة بالصلصة", ["tomato", "pasta"], "نفسي آكل مكرونة بالصلصة، لو سمحت."),
                leaf("مكرونة فرن", ["baked", "pasta"], "نفسي آكل مكرونة في الفرن، لو سمحت."),
                leaf("نودلز", ["noodles", "pasta"], "نفسي آكل نودلز، لو سمحت."),
                leaf("أي نوع مكرونة", ["pasta"], "نفسي آكل مكرونة، واختار لي نوع مناسب.")
            ], ["pasta"], "pasta"),
            leaf("فراخ", ["chicken"], "نفسي آكل فراخ، لو سمحت."),
            leaf("لحمة", ["meat"], "نفسي آكل لحمة، لو سمحت."),
            leaf("سمك", ["fish"], "نفسي آكل سمك، لو سمحت."),
            leaf("بيض", ["egg"], "نفسي آكل بيض، لو سمحت."),
            leaf("فول أو فاصوليا", ["beans"], "نفسي آكل فول أو فاصوليا، لو سمحت."),
            leaf("خضار", ["vegetable"], "نفسي آكل خضار، لو سمحت."),
            leaf("فاكهة", ["fruit", "apple"], "نفسي آكل فاكهة، لو سمحت."),
            leaf("عيش", ["bread"], "ممكن تجيب لي عيش، لو سمحت."),
            leaf("ساندويتش", ["sandwich"], "نفسي آكل ساندويتش، لو سمحت."),
            leaf("بطاطس", ["potato"], "نفسي آكل بطاطس، لو سمحت."),
            leaf("شوربة", ["soup"], "نفسي آكل شوربة، لو سمحت.")
        ], ["food", "eat"], "food"),
        branch("المشروبات", [
            leaf("مياه", ["water"], "ممكن تجيب لي كوباية مياه، لو سمحت."),
            leaf("عصير", ["juice"], "نفسي أشرب عصير، لو سمحت."),
            leaf("عصير مانجو", ["mango", "juice"], "نفسي أشرب عصير مانجو، لو سمحت."),
            leaf("عصير برتقال", ["orange", "juice"], "نفسي أشرب عصير برتقال، لو سمحت."),
            leaf("عصير تفاح", ["apple", "juice"], "نفسي أشرب عصير تفاح، لو سمحت."),
            leaf("لبن", ["milk"], "ممكن تجيب لي كوب لبن، لو سمحت."),
            leaf("شاي", ["tea"], "نفسي أشرب شاي، لو سمحت."),
            leaf("قهوة", ["coffee"], "نفسي أشرب قهوة، لو سمحت."),
            leaf("مشروب دافئ", ["tea", "coffee"], "نفسي أشرب حاجة دافئة، لو سمحت.")
        ], ["drink", "water"], "drinks")
    ], ["food", "eat", "drink"], "food_drinks", "food"),

    # 2. Daily care, including waking and morning/evening routines
    branch("العناية اليومية", [
        branch("بداية اليوم", [
            leaf("صباح الخير", ["morning", "sun"], "صباح الخير، أنا صحيت ومستعد أبدأ يومي بهدوء."),
            leaf("لسه صاحي من النوم", ["wake", "sleep"], "أنا لسه صاحي من النوم ومحتاج أفوق شوية."),
            leaf("ساعدني أقوم من السرير", ["bed", "wake"], "ممكن تساعدني أقوم من السرير بهدوء وبأمان؟"),
            leaf("افتح الستارة", ["window", "sun"], "ممكن تفتح الستارة وتدخل شوية نور للغرفة؟"),
            leaf("عايز أرتاح شوية", ["rest"], "محتاج أرتاح شوية قبل ما أبدأ يومي.")
        ], ["morning", "wake", "bed"], "morning"),
        branch("الحمام والنظافة", [
            leaf("محتاج أدخل الحمام", ["bathroom", "toilet"], "ممكن تساعدني أروح الحمام دلوقتي، لو سمحت؟", True),
            leaf("محتاج أستخدم المرحاض", ["toilet"], "محتاج أستخدم المرحاض، وياريت تساعدني أوصل بأمان.", True),
            leaf("اغسل وشي", ["face", "wash"], "ممكن تساعدني أغسل وشي وأفوق شوية؟"),
            leaf("محتاج أستحمى", ["shower"], "محتاج أستحمى، وياريت تساعدني في التجهيز بأمان."),
            leaf("اغسل إيدي", ["hand", "wash"], "ممكن تساعدني أغسل إيدي، لو سمحت."),
            leaf("فرش أسناني", ["tooth"], "محتاج أفرش أسناني، لو سمحت.")
        ], ["bathroom", "wash", "shower"], "bathroom"),
        branch("الملابس والمظهر", [
            leaf("غيّر هدومي", ["clothes"], "محتاج أغيّر هدومي، ممكن تساعدني؟"),
            leaf("ساعدني ألبس", ["clothes"], "ممكن تساعدني ألبس هدومي بهدوء؟"),
            leaf("ساعدني أخلع الجاكيت", ["clothes"], "ممكن تساعدني أخلع الجاكيت؟"),
            leaf("مشّط شعري", ["hair"], "ممكن تساعدني أمشّط شعري؟"),
            leaf("رتّب هدومي", ["clothes"], "ممكن ترتّب هدومي وتساعدني أختار حاجة مريحة؟")
        ], ["clothes", "hair"], "clothes"),
        branch("نهاية اليوم", [
            leaf("أنا تعبان وعايز أنام", ["sleep"], "أنا تعبان ومحتاج أستعد للنوم وأرتاح."),
            leaf("جهّزني للنوم", ["sleep", "bed"], "ممكن تساعدني أجهّز نفسي للنوم؟"),
            leaf("تصبح على خير", ["sleep"], "تصبح على خير، شكرًا لاهتمامك ومساعدتك النهارده.")
        ], ["sleep", "bed"], "night")
    ], ["bathroom", "wash", "clothes", "sleep"], "daily_care", "sunrise"),

    # 3. Health, pain, symptoms and treatment
    branch("الصحة والألم", [
        branch("مكان الألم", [
            leaf("عندي صداع", ["head", "pain"], "عندي صداع ومحتاج أقول لك إن رأسي بتوجعني."),
            leaf("بطني بتوجعني", ["stomach", "pain"], "بطني بتوجعني ومحتاج مساعدتك."),
            leaf("ضهري بيوجعني", ["back", "pain"], "عندي ألم في ضهري ومحتاج أغيّر وضعي أو أرتاح."),
            leaf("صدري بيوجعني", ["chest", "pain"], "حاسس بألم في صدري. من فضلك اطلب المساعدة الطبية فورًا.", True),
            leaf("رقبتي بتوجعني", ["neck", "pain"], "عندي ألم في رقبتي ومحتاج أكون مرتاح."),
            leaf("إيدي بتوجعني", ["hand", "pain"], "عندي ألم في إيدي."),
            leaf("رجلي بتوجعني", ["leg", "pain"], "عندي ألم في رجلي.")
        ], ["pain", "head", "stomach", "back"], "pain"),
        branch("أعراض تانية", [
            leaf("حاسس بدوخة", ["dizzy"], "حاسس بدوخة ومحتاج أقعد أو أرتاح شوية."),
            leaf("حاسس بإرهاق", ["tired"], "حاسس بإرهاق ومحتاج أرتاح."),
            leaf("حاسس بغثيان", ["nausea"], "حاسس بغثيان ومحتاج مساعدة."),
            leaf("عندي صعوبة في التنفس", ["breath"], "عندي صعوبة في التنفس. من فضلك اطلب المساعدة الطبية فورًا.", True),
            leaf("حاسس إني مش كويس", ["sick"], "أنا مش حاسس إني كويس ومحتاج حد يطمن عليّ."),
            leaf("حاسس بسخونية", ["hot", "temperature"], "حاسس إن حرارتي مرتفعة ومحتاج حد يطمن عليّ.")
        ], ["dizzy", "tired", "nausea", "breath"], "symptoms"),
        branch("العلاج والدواء", [
            leaf("موعد الدواء", ["medicine", "pill"], "ممكن تساعدني أتأكد من ميعاد الدواء؟"),
            leaf("محتاج الدواء الموصوف", ["medicine"], "محتاج الدواء الموصوف لي، من فضلك تأكد من الجرعة والميعاد."),
            leaf("عايز أكلم الدكتور", ["doctor"], "محتاج أتواصل مع الدكتور وأسأله عن اللي حاسس بيه."),
            leaf("محتاج أقيس الحرارة", ["thermometer"], "ممكن تساعدني أقيس درجة حرارتي؟"),
            leaf("محتاج متابعة", ["health"], "محتاج حد يتابع حالتي ويطمن عليّ.")
        ], ["medicine", "doctor", "health"], "treatment")
    ], ["health", "pain", "medicine"], "health_pain", "health"),

    # 4. Help and emergencies
    branch("المساعدة والطوارئ", [
        leaf("محتاج مساعدة", ["help"], "محتاج مساعدتك، لو سمحت تعالى لي."),
        leaf("تعالى هنا من فضلك", ["come"], "ممكن تيجي عندي من فضلك؟ محتاج أتكلم معاك."),
        leaf("اتصل بماما", ["mother"], "ممكن تتصل بماما وتقول لها إني محتاج أكلمها؟"),
        leaf("اتصل ببابا", ["father"], "ممكن تتصل ببابا وتقول له إني محتاج أكلمه؟"),
        leaf("اتصل بالدكتور", ["doctor"], "من فضلك اتصل بالدكتور وخليه يتواصل معايا.", True),
        leaf("اتصل بالممرض", ["nurse"], "محتاج تتصل بالممرض أو مقدم الرعاية، من فضلك."),
        leaf("دي حالة طارئة", ["emergency"], "دي حالة طارئة ومحتاج مساعدة فورية. من فضلك اطلب الطوارئ الآن.", True),
        leaf("مش قادر أستنى", ["emergency", "help"], "أنا محتاج المساعدة حالًا، من فضلك ما تتأخرش.", True),
        leaf("أنا مش بأمان", ["help", "emergency"], "أنا مش حاسس إني في أمان ومحتاج مساعدة فورية.", True)
    ], ["help", "emergency", "doctor"], "help_emergency", "emergency"),

    # 5. Comfort and positioning / balance
    branch("الراحة والوضعية", [
        leaf("غيّر وضعي من فضلك", ["position"], "ممكن تساعدني أغيّر وضعي؟ الوضع الحالي مش مريح."),
        leaf("عدّل وضع رأسي", ["head", "position"], "ممكن تساعدني أعدّل وضع رأسي ورقبتي براحة؟"),
        leaf("محتاج مخدة", ["pillow"], "محتاج مخدة أو تعديل للمخدة عشان أبقى مرتاح."),
        leaf("محتاج بطانية", ["blanket"], "ممكن تجيب لي بطانية، لو سمحت."),
        leaf("ساعدني أقعد", ["sit", "position"], "ممكن تساعدني أقعد بشكل مريح وآمن؟"),
        leaf("ساعدني أستلقي", ["rest", "bed"], "ممكن تساعدني أستلقي وأرتاح؟"),
        leaf("عايز أرتاح", ["rest"], "محتاج أرتاح شوية من فضلك."),
        leaf("حاسس بالحر", ["hot"], "حاسس إن الجو حر ومحتاج تبريد أو تهوية."),
        leaf("حاسس بالبرد", ["cold"], "حاسس بالبرد ومحتاج تدفئة شوية."),
        leaf("محتاج أظبط توازني", ["balance", "position"], "محتاج مساعدة عشان أظبط وضعي وأحافظ على توازني.")
    ], ["comfort", "rest", "position", "pillow"], "comfort_position", "comfort"),

    # 6. Family and people
    branch("العائلة والأشخاص", [
        leaf("ماما", ["mother"], "نفسي أتكلم مع ماما. ممكن تناديها أو تتصل بيها؟"),
        leaf("بابا", ["father"], "نفسي أتكلم مع بابا. ممكن تناديه أو تتصل بيه؟"),
        leaf("أخويا", ["brother"], "نفسي أكلم أخويا، لو سمحت."),
        leaf("أختي", ["sister"], "نفسي أكلم أختي، لو سمحت."),
        leaf("عيلتي", ["family"], "نفسي أقعد مع عيلتي وأتكلم معاهم."),
        leaf("مقدم الرعاية", ["caregiver"], "محتاج أتكلم مع مقدم الرعاية المسؤول عني."),
        leaf("الدكتور", ["doctor"], "محتاج أتكلم مع الدكتور."),
        leaf("الممرض", ["nurse"], "محتاج أتكلم مع الممرض."),
        leaf("صاحبي", ["friend"], "نفسي أكلم صاحبي شوية.")
    ], ["family", "mother", "father", "friend"], "family_people", "family"),

    # 7. Feelings and needs
    branch("المشاعر والاحتياجات", [
        leaf("أنا مبسوط", ["happy"], "أنا مبسوط وحابب أشاركك إحساسي ده."),
        leaf("أنا زعلان", ["sad"], "أنا زعلان شوية ومحتاج حد يسمعني ويكون جنبي."),
        leaf("أنا خايف", ["afraid"], "أنا خايف ومحتاج تطمني وتفضل قريب مني."),
        leaf("أنا قلقان", ["worried"], "أنا قلقان ومحتاج نتكلم بهدوء."),
        leaf("أنا متضايق", ["angry"], "أنا متضايق ومحتاج شوية هدوء ومساحة."),
        leaf("حاسس بالوحدة", ["lonely"], "حاسس بالوحدة ونفسي حد يقعد معايا شوية."),
        leaf("أنا زهقان", ["bored"], "أنا زهقان ومحتاج نعمل حاجة تغيّر الجو."),
        leaf("أنا مرتاح", ["comfortable"], "أنا مرتاح دلوقتي، شكرًا لاهتمامك."),
        leaf("أنا مش مرتاح", ["uncomfortable"], "أنا مش مرتاح ومحتاج نغيّر حاجة في وضعي أو المكان."),
        leaf("محتاج خصوصيتي", ["privacy"], "محتاج شوية خصوصية، وياريت تسيب لي مساحة مع بقائك قريب لو احتجتك."),
        leaf("عايز حد يسمعني", ["talk"], "محتاج حد يسمعني ويديني فرصة أعبّر عن اللي جوايا.")
    ], ["happy", "sad", "worried", "comfortable"], "feelings", "feelings"),

    # 8. Entertainment and activities
    branch("الترفيه والأنشطة", [
        leaf("عايز أسمع موسيقى", ["music"], "نفسي أسمع شوية موسيقى هادية."),
        leaf("شغّل أغاني", ["song", "music"], "ممكن تشغّل لي شوية أغاني بحبها؟"),
        leaf("عايز أتفرج على التلفزيون", ["television", "tv"], "نفسي أتفرج على التلفزيون شوية."),
        leaf("عايز فيلم", ["movie"], "ممكن نختار فيلم حلو نتفرج عليه؟"),
        leaf("احكي لي قصة", ["story"], "نفسي أسمع قصة لطيفة وممتعة."),
        leaf("عايز ألعب", ["game"], "نفسي ألعب لعبة أو أشارك في نشاط ممتع."),
        leaf("عايز أتابع الرياضة", ["sport"], "نفسي أتابع ماتش أو برنامج رياضي."),
        leaf("اقرأ لي كتاب", ["book"], "ممكن تقرأ لي شوية من كتاب؟"),
        leaf("عايز أرسم", ["drawing"], "نفسي أشارك في نشاط رسم أو تلوين.")
    ], ["music", "song", "movie", "story", "game"], "entertainment", "entertainment"),

    # 9. Quick communication
    branch("التواصل السريع", [
        leaf("أيوه", ["yes"], "أيوه، موافق."),
        leaf("لأ", ["no"], "لأ، مش موافق."),
        leaf("من فضلك", ["please"], "من فضلك، ممكن تساعدني؟"),
        leaf("شكرًا", ["thank"], "شكرًا جدًا ليك على مساعدتك واهتمامك."),
        leaf("وقف من فضلك", ["stop"], "من فضلك وقف دلوقتي."),
        leaf("استنى شوية", ["wait"], "استنى شوية من فضلك، محتاج وقت."),
        leaf("كرر كلامك", ["again"], "ممكن تعيد كلامك تاني وبهدوء؟"),
        leaf("خلصت", ["finished"], "أنا خلصت، شكرًا ليك."),
        leaf("عايز أقول حاجة", ["talk"], "محتاج أقول لك حاجة، من فضلك اسمعني."),
        leaf("مش فاهم", ["question"], "أنا مش فاهم، ممكن توضح لي تاني؟")
    ], ["yes", "no", "please", "thank", "stop"], "quick_communication", "communication")
]

# ---------------- PYGAME ----------------

pygame.init()
pygame.font.init()

screen = pygame.display.set_mode(
    (0, 0), pygame.FULLSCREEN
)

W, H = screen.get_size()
clock = pygame.time.Clock()

pygame.display.set_caption("NEXTRONIC")

FONT_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
BOLD_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"

_font_cache = {}

def get_font(size, bold=False):

    key = (size, bold)

    if key not in _font_cache:

        path = BOLD_PATH if bold else FONT_PATH

        _font_cache[key] = pygame.font.Font(
            path, size
        )

    return _font_cache[key]

def shape_arabic(value):
    text = str(value)
    if any("\u0600" <= ch <= "\u06ff" for ch in text):
        try:
            return bidi_get_display(arabic_reshaper.reshape(text))
        except Exception:
            return text
    return text


def draw_text(value, size, color, x, y,
              center=False, bold=False, right=False):
    rendered = get_font(size, bold).render(
        shape_arabic(value), True, color
    )
    rect = rendered.get_rect()
    if center:
        rect.center = (int(x), int(y))
    elif right:
        rect.topright = (int(x), int(y))
    else:
        rect.topleft = (int(x), int(y))
    screen.blit(rendered, rect)

def draw_panel(rect, color, border=BORDER, width=1, radius=17):

    pygame.draw.rect(
        screen, color,
        rect,
        border_radius=radius
    )

    if border:
        pygame.draw.rect(
            screen, border,
            rect,
            width,
            border_radius=radius
        )

# ---------------- SCREEN LAYOUT ----------------

CARD_W = int(W * CARD_W_RATIO)
CARD_H = int(H * CARD_H_RATIO)

CARD_RECTS = []

for cy in GRID_Y:

    for cx in GRID_X:

        CARD_RECTS.append(
            pygame.Rect(
                int(cx * W - CARD_W / 2),
                int(cy * H - CARD_H / 2),
                CARD_W,
                CARD_H
            )
        )

SIDE_X = int(W * 0.73)
SIDE_W = int(W * 0.25)

CAM_Y = int(H * 0.105)
CAM_H = int(H * 0.36)

INFO_Y = int(H * 0.49)
INFO_H = int(H * 0.32)

MESSAGE_RECT = pygame.Rect(
    int(W * 0.025),
    int(H * 0.82),
    int(W * 0.95),
    int(H * 0.15)
)

GAZE_BUTTON = pygame.Rect(
    SIDE_X + 12,
    INFO_Y + INFO_H - 36,
    (SIDE_W - 32) // 2,
    28
)

BLINK_BUTTON = pygame.Rect(
    SIDE_X + 20 + (SIDE_W - 32) // 2,
    INFO_Y + INFO_H - 36,
    (SIDE_W - 32) // 2,
    28
)

# The two mode buttons are also gaze-accessible. These two extra points are
# included in calibration so a user can switch modes without a mouse/keyboard.
MODE_GAZE_TARGET = (GAZE_BUTTON.centerx / W, GAZE_BUTTON.centery / H)
MODE_BLINK_TARGET = (BLINK_BUTTON.centerx / W, BLINK_BUTTON.centery / H)
CALIBRATION_TARGETS = (
    [(x, y) for y in GRID_Y for x in GRID_X]
    + [MODE_GAZE_TARGET, MODE_BLINK_TARGET]
)

# ---------------- ASSET IMAGES ----------------

image_cache = {}
path_cache = {}

def find_image(root_id, keys):

    if not root_id or not keys:
        return None

    cache_key = (root_id, tuple(keys))

    if cache_key in path_cache:
        return path_cache[cache_key]

    folder = ASSETS / root_id
    result = None

    if folder.exists():

        files = sorted(folder.glob("*.png"))

        for key in keys:

            matches = [
                item for item in files
                if key.lower() in item.stem.lower()
            ]

            if matches:
                result = matches[0]
                break

    path_cache[cache_key] = result
    return result

def load_icon(path):

    if path is None:
        return None

    key = str(path)

    if key not in image_cache:

        try:
            image_cache[key] = pygame.image.load(
                key
            ).convert_alpha()

        except Exception:
            image_cache[key] = None

    return image_cache[key]

# ---------------- GAZE LANDMARKS ----------------

EYES = [
    (468, 33, 133, 159, 145),
    (473, 362, 263, 386, 374)
]

def get_gaze_features(points):

    values = []

    for iris, c1, c2, upper, lower in EYES:

        ix, iy = points[iris, :2]

        x1 = points[c1, 0]
        x2 = points[c2, 0]

        y1 = points[upper, 1]
        y2 = points[lower, 1]

        dx = abs(x2 - x1)
        dy = abs(y2 - y1)

        if dx < 3 or dy < 2:
            return None

        values.extend([
            (ix - min(x1, x2)) / dx,
            (iy - min(y1, y2)) / dy
        ])

    return np.asarray(values, dtype=np.float64)

def fit_gaze_model(samples, targets):

    x = np.column_stack([
        np.ones(len(samples)),
        np.asarray(samples, dtype=np.float64)
    ])

    y = np.asarray(targets, dtype=np.float64)

    coefficients, _, rank, _ = np.linalg.lstsq(
        x, y, rcond=None
    )

    predicted = x @ coefficients

    errors = np.linalg.norm(
        predicted - y,
        axis=1
    )

    rmse = float(
        np.sqrt(np.mean(errors ** 2))
    )

    return coefficients, rmse, rank

def predict_gaze(features):

    row = np.concatenate([
        [1.0],
        features
    ])

    result = row @ coefficients

    if not np.all(np.isfinite(result)):
        return None

    if np.any(result < -0.2) or np.any(result > 1.2):
        return None

    return np.clip(result, 0.0, 1.0)

# ---------------- MODELS AND CAMERA ----------------

print("Loading ONNX models...")

detector = BlazeFace(str(DET_MODEL))
mesher = FaceMesh(str(MESH_MODEL))

camera = cv2.VideoCapture(
    0, cv2.CAP_V4L2
)

camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)

if not camera.isOpened():
    raise RuntimeError("Cannot open USB camera.")

print("ONNX models loaded.")
print("Camera ready.")

# ---------------- CAMERA INFERENCE ----------------

def analyze_frame(frame):

    boxes, keypoints, scores = detector.detect(frame)

    if len(boxes) == 0:
        return None

    best = int(np.argmax(scores))

    landmarks, face_scores = mesher.predict(
        frame,
        boxes[best:best + 1],
        margin=0.25,
        keypoints=keypoints[best:best + 1]
    )

    if len(landmarks) == 0:
        return None

    if face_scores[0] < 0.5:
        return None

    return landmarks[0]

# ---------------- CALIBRATION ----------------

def run_calibration():
    print("\nNEXTRONIC - معايرة النظر")
    print("اتبع النقطة بعينيك وحافظ على ثبات الرأس قدر الإمكان.")
    print("المعايرة تشمل 9 اختيارات وزري تبديل وضع التحكم.")

    target_positions = CALIBRATION_TARGETS
    samples = []
    targets = []

    for index, position in enumerate(target_positions):
        target_x = int(position[0] * W)
        target_y = int(position[1] * H)
        started = time.monotonic()
        collected = []

        while True:
            now = time.monotonic()
            elapsed = now - started

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    raise KeyboardInterrupt
                if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                    raise KeyboardInterrupt

            ok, frame = camera.read()
            features = None
            if ok:
                points = analyze_frame(frame)
                if points is not None:
                    features = get_gaze_features(points)

            screen.fill(BG)
            draw_text("NEXTRONIC - معايرة النظر", 27, WHITE,
                      W // 2, 42, center=True, bold=True)

            if index < 9:
                label = f"انظر إلى النقطة {index + 1} من 9"
            elif index == 9:
                label = "انظر إلى زر وضع النظر"
            else:
                label = "انظر إلى زر وضع الرمش"
            draw_text(label, 19, MUTED, W // 2, 84, center=True)

            pygame.draw.circle(screen, (25, 95, 75), (target_x, target_y), 38)
            pygame.draw.circle(screen, GREEN, (target_x, target_y), 25)
            pygame.draw.circle(screen, WHITE, (target_x, target_y), 5)

            if features is not None and elapsed >= 0.7:
                collected.append(features)

            status = (f"العينات المجمعة: {len(collected)}"
                      if features is not None else "لم يتم اكتشاف الوجه - ثبّت وجهك أمام الكاميرا")
            draw_text(status, 16,
                      GREEN if features is not None else YELLOW,
                      W // 2, H - 70, center=True)
            draw_text("اضغط ESC لإلغاء المعايرة", 13, MUTED,
                      W // 2, H - 35, center=True)

            pygame.display.flip()
            clock.tick(20)

            if elapsed >= 3.5:
                if len(collected) >= 10:
                    break
                print(f"إعادة النقطة {index + 1}: لم تُجمع عينات كافية.")
                started = time.monotonic()
                collected = []

        samples.append(np.median(np.asarray(collected), axis=0))
        targets.append(position)
        print(f"تم تسجيل النقطة {index + 1}/{len(target_positions)}: {len(collected)} عينة")

    result, rmse, rank = fit_gaze_model(samples, targets)
    if rank < 5:
        raise RuntimeError("فشلت المعايرة: حركة العين غير كافية لبناء النموذج.")

    DATA.mkdir(parents=True, exist_ok=True)
    output = {
        "screen_width": W,
        "screen_height": H,
        "grid_x": GRID_X,
        "grid_y": GRID_Y,
        "mode_gaze_target": MODE_GAZE_TARGET,
        "mode_blink_target": MODE_BLINK_TARGET,
        "coefficients": result.tolist(),
        "rmse_normalized": rmse,
        "calibration_points": len(target_positions),
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    CALIBRATION.write_text(json.dumps(output, indent=2), encoding="utf-8")

    print("تم حفظ المعايرة. RMSE:", round(rmse, 4))
    print("دقة الشاشة:", W, "x", H)

    screen.fill(BG)
    draw_text("اكتملت معايرة النظر", 30, GREEN,
              W // 2, H // 2 - 35, center=True, bold=True)
    draw_text(f"خطأ المعايرة: {rmse:.4f}", 20, WHITE,
              W // 2, H // 2 + 15, center=True)
    pygame.display.flip()
    pygame.time.wait(2500)

# ---------------- LOAD CALIBRATION ----------------

if "--calibrate" in sys.argv:

    try:
        run_calibration()

    finally:
        camera.release()
        pygame.quit()

    sys.exit(0)

if not CALIBRATION.exists():

    camera.release()
    pygame.quit()

    raise FileNotFoundError(
        "Run: python nex_gaze_system.py --calibrate"
    )

cal_data = json.loads(
    CALIBRATION.read_text(encoding="utf-8")
)

if (
    cal_data.get("screen_width") != W
    or cal_data.get("screen_height") != H
):

    camera.release()
    pygame.quit()

    raise RuntimeError(
        "Screen resolution changed. Run calibration again."
    )

coefficients = np.asarray(
    cal_data["coefficients"],
    dtype=np.float64
)

if coefficients.shape != (5, 2):
    raise ValueError("معاملات معايرة النظر غير صالحة.")

if cal_data.get("calibration_points", 0) < len(CALIBRATION_TARGETS):
    camera.release()
    pygame.quit()
    raise RuntimeError(
        "المعايرة القديمة لا تشمل زري تبديل الوضع. "
        "شغّل البرنامج بالأمر: python nex_gaze_system.py --calibrate"
    )

print(
    "Calibration RMSE:",
    cal_data.get("rmse_normalized")
)

# ---------------- MENU NAVIGATION ----------------

def leaf_node(title, keys=None):
    return {"title": title, "keys": keys or []}

def branch_node(title, children, keys=None, ident=None):
    return {
        "title": title,
        "keys": keys or [],
        "children": children,
        "id": ident
    }

# Root items have no pictures.
# Images will be shown only inside submenus.

START_NODE = {
    "title": "ابدأ",
    "action": "start",
    "keys": []
}

current_items = [START_NODE]
current_title = "البداية"
active_root = None
nav_path = []

stack = []
current_page = 0

mode = "blink"  # الوضع الافتراضي: التنقل بالرمش

selected_index = -1
candidate_index = -1
candidate_started = 0
last_gaze_hit = 0

gaze_filtered = None
gaze_x = 0.5
gaze_y = 0.5

message_text = "اختار القسم اللي تحب تعبّر عنه."
speaking = False
return_deadline = None

BACK_NODE = {
    "title": "رجوع",
    "action": "back",
    "keys": []
}

def visible_nodes():

    if not stack:
        return current_items[:9]

    start = current_page * 7

    chunk = current_items[start:start + 7]

    result = [BACK_NODE] + chunk

    if len(current_items) > 7:

        if start + 7 < len(current_items):

            result.append({
                "title": "الصفحة التالية",
                "action": "next_page",
                "keys": []
            })

        else:

            result.append({
                "title": "الصفحة السابقة",
                "action": "previous_page",
                "keys": []
            })

    return result[:9]

def reset_home():

    global current_items, current_title
    global active_root, nav_path, stack
    global current_page, selected_index
    global candidate_index, message_text
    global speaking, return_deadline
    global first_blink_time

    current_items = [START_NODE]
    current_title = "البداية"

    active_root = None
    nav_path = []
    stack = []

    current_page = 0
    selected_index = -1
    candidate_index = -1

    first_blink_time = None

    message_text = "اختار القسم اللي تحب تعبّر عنه."

    speaking = False
    return_deadline = None
    
def go_back():

    global current_title, current_items
    global active_root, nav_path, current_page
    global selected_index, candidate_index

    if not stack:
        return

    (
        current_title,
        current_items,
        active_root,
        nav_path,
        current_page
    ) = stack.pop()

    selected_index = -1
    candidate_index = -1

def create_message(node):
    # Every leaf stores an Arabic first-person message. Gemini may make it more
    # natural, but it is instructed not to invent facts or change the request.
    return node.get("say") or node.get("title", "محتاج أقول لك حاجة.")


SYSTEM_INSTRUCTION = """
أنت الصوت العربي الطبيعي لنظام NEXTRONIC المخصص لمساعدة شخص يتواصل باختيارات العين.
تحدث باللهجة المصرية المهذبة والواضحة، بصوت دافئ وهادئ وسرعة مريحة.
المستخدم لا يتحدث هنا؛ هو اختار رسالة محددة من واجهة التواصل.
مهمتك تحويل المعنى الذي اختاره إلى جملة عربية كاملة وطبيعية وسهلة الفهم، بصيغة المتكلم كأن المستخدم هو الذي يتحدث.
حافظ على المقصود بدقة. لا تخترع أعراضًا أو مشاعر أو معلومات أو موافقات أو طلبات لم يخترها المستخدم.
حوّل الرسالة القصيرة إلى جملة أو جملتين طبيعيتين ومتكاملتين، مع إضافة لطف واحترام عند الحاجة، من دون إطالة زائدة.
إذا كانت الرسالة طارئة أو تتعلق بصعوبة التنفس أو ألم الصدر أو الخطر، اجعلها مباشرة وقصيرة وواضحة ولا تؤخر طلب المساعدة بكلام طويل.
انطق بالعربية المصرية، ولا تترجم إلى الإنجليزية إلا إذا كانت الرسالة المدخلة إنجليزية؛ عندها انقل معناها إلى العربية المصرية.
أنت هنا تصوغ رسالة المستخدم بصيغة المتكلم، ولست الطرف الذي يرد على المستخدم.
لا تشرح للمستخدم ما فعلته ولا تبدأ بمقدمة مثل بالتأكيد أو بالطبع. انطق الرسالة نفسها فقط.
""".strip()


speech_events = queue.Queue()
current_message_urgent = False


def load_api_key():
    key = os.getenv("GEMINI_API_KEY", "").strip()
    if key:
        return key
    env_file = Path.home() / ".config" / "nextronic" / "api.env"
    if env_file.exists():
        try:
            import shlex
            for line in env_file.read_text(encoding="utf-8").splitlines():
                if line.strip().startswith("export GEMINI_API_KEY="):
                    value = line.split("=", 1)[1].strip()
                    parts = shlex.split(value)
                    if parts:
                        os.environ["GEMINI_API_KEY"] = parts[0]
                        return parts[0]
        except Exception as exc:
            print("تعذر قراءة ملف مفتاح Gemini:", exc)
    return ""


async def gemini_live_audio(text, kind):
    api_key = load_api_key()
    if not api_key:
        raise RuntimeError("مفتاح GEMINI_API_KEY غير موجود في البيئة.")

    client = genai.Client(api_key=api_key, http_options={"api_version": "v1beta"})
    prompt = (
        "حوّل الرسالة التالية إلى كلام عربي مصري طبيعي وانطقها كما لو أن المستخدم هو المتحدث.\n"
        "استخدم جملة أو جملتين طبيعيتين وواضحتين. لا تضف أي معلومة غير موجودة في الرسالة.\n"
        f"نوع الرسالة: {'تنبيه حركة الجهاز' if kind == 'sensor' else ('طلب عاجل اختاره المستخدم' if kind == 'urgent' else 'رسالة اختارها المستخدم بعينه')}.\n"
        f"تعليمات الأولوية: {'انطق الطلب فورًا وباختصار ووضوح، من غير تمهيد أو إطالة.' if kind == 'urgent' else 'استخدم نبرة طبيعية وودودة من غير مبالغة.'}\n"
        f"الرسالة الأصلية: {text}"
    )
    config = {
        "response_modalities": ["AUDIO"],
        "output_audio_transcription": {},
        "speech_config": {
            "voice_config": {
                "prebuilt_voice_config": {"voice_name": GEMINI_VOICE}
            }
        },
        "system_instruction": SYSTEM_INSTRUCTION,
    }

    audio_chunks = []
    transcript_parts = []
    audio_rate = GEMINI_AUDIO_RATE

    try:
        async with client.aio.live.connect(
            model=GEMINI_LIVE_MODEL,
            config=config,
        ) as session:
            await session.send_client_content(
                turns=types.Content(
                    role="user",
                    parts=[types.Part(text=prompt)],
                ),
                turn_complete=True,
            )

            async for response in session.receive():
                server = response.server_content
                if server is None:
                    continue

                transcription = getattr(server, "output_transcription", None)
                if transcription and getattr(transcription, "text", None):
                    transcript_parts.append(transcription.text)

                if server.model_turn:
                    for part in server.model_turn.parts:
                        inline = getattr(part, "inline_data", None)
                        if inline is None or not inline.data:
                            continue
                        data = inline.data
                        if isinstance(data, str):
                            data = base64.b64decode(data)
                        mime = (getattr(inline, "mime_type", "") or "").lower()
                        rate_match = re.search(r"rate=(\d+)", mime)
                        if rate_match:
                            audio_rate = int(rate_match.group(1))
                        # Live native audio normally returns mono signed 16-bit PCM.
                        data = data[:len(data) - (len(data) % 2)]
                        if data:
                            audio_chunks.append(data)

                if getattr(server, "turn_complete", False):
                    break

        if not audio_chunks:
            raise RuntimeError("Gemini Live لم يُرجع بيانات صوتية.")

        return b"".join(audio_chunks), audio_rate, " ".join(transcript_parts).strip()
    finally:
        try:
            client.close()
        except Exception:
            pass


class GeminiVoice:
    """Serial Gemini Live worker with automatic system audio playback via paplay."""

    def __init__(self):
        self.jobs = queue.PriorityQueue()
        self.counter = 0
        self.lock = threading.Lock()
        self.pending = 0
        self.closed = False

        print(
            "[Gemini Audio] Output: system default speaker via PipeWire/paplay",
            flush=True
        )

        self.worker = threading.Thread(
            target=self._run,
            daemon=True,
            name="NEXTRONIC-Gemini-Voice"
        )
        self.worker.start()

    def submit(self, text, kind="message"):
        if self.closed:
            return False

        with self.lock:
            self.counter += 1
            self.pending += 1
            sequence = self.counter

        priority = 0 if kind in ("sensor", "urgent") else 10
        self.jobs.put((priority, sequence, str(text), kind))
        return True

    def _play(self, pcm_bytes, sample_rate):
        """Convert Gemini PCM to 48 kHz stereo and play through system default."""

        raw = bytes(pcm_bytes)
        raw = raw[:len(raw) - (len(raw) % 2)]

        samples = np.frombuffer(raw, dtype="<i2")

        if samples.size == 0:
            raise RuntimeError("Gemini returned empty audio.")

        input_rate = int(sample_rate or GEMINI_AUDIO_RATE)
        output_rate = 48000

        if input_rate <= 0:
            raise RuntimeError("Invalid Gemini audio sample rate.")

        # Resample Gemini audio to 48 kHz.
        if input_rate != output_rate and samples.size > 1:
            new_length = max(
                1,
                int(round(samples.size * output_rate / input_rate))
            )

            old_positions = np.arange(samples.size, dtype=np.float64)
            new_positions = (
                np.arange(new_length, dtype=np.float64)
                * input_rate / output_rate
            )

            converted = np.interp(
                new_positions,
                old_positions,
                samples.astype(np.float64)
            )

            samples = np.clip(
                np.rint(converted), -32768, 32767
            ).astype(np.int16)
        else:
            samples = samples.astype(np.int16, copy=False)

        # Gemini audio is mono; duplicate it to left and right channels.
        stereo = np.empty((samples.size, 2), dtype="<i2")
        stereo[:, 0] = samples
        stereo[:, 1] = samples

        print(
            f"[Gemini Audio] Playing through system output "
            f"(48000 Hz, stereo), source rate: {input_rate} Hz",
            flush=True
        )

        # No device selection: PipeWire uses the normal system output.
        subprocess.run(
            [
                "paplay",
                "--raw",
                "--format=s16le",
                "--rate=48000",
                "--channels=2"
            ],
            input=stereo.tobytes(),
            check=True
        )

    def _run(self):
        while True:
            priority, sequence, text, kind = self.jobs.get()

            try:
                if text is None:
                    return

                # Gemini Live generation remains unchanged.
                pcm, rate, transcript = asyncio.run(
                    gemini_live_audio(text, kind)
                )

                # Only the playback method has changed.
                self._play(pcm, rate)

                with self.lock:
                    self.pending = max(0, self.pending - 1)
                    remaining = self.pending

                speech_events.put(
                    ("done", kind, transcript or text, remaining, "")
                )

            except Exception as exc:
                with self.lock:
                    self.pending = max(0, self.pending - 1)
                    remaining = self.pending

                print(
                    "[Gemini Audio] Playback error:",
                    repr(exc),
                    flush=True
                )

                speech_events.put(
                    ("error", kind, text, remaining, str(exc))
                )

            finally:
                self.jobs.task_done()

    def stop(self):
        if self.closed:
            return

        self.closed = True

        self.jobs.put(
            (-10**9, 10**9, None, "stop")
        )

        self.worker.join(timeout=3)


voice_engine = GeminiVoice()


def speak_automatically():
    global speaking, return_deadline, current_message_urgent
    speaking = True
    return_deadline = None
    print("FINAL MESSAGE:", message_text)
    speech_kind = "urgent" if current_message_urgent else "message"
    if not voice_engine.submit(message_text, speech_kind):
        speaking = False
        print("تعذر إرسال الرسالة إلى محرك الصوت.")


# ---------------- TELEGRAM NOTIFICATIONS ----------------
# Uses the user's EXISTING Telegram bot. Credentials stay outside this source file.
TELEGRAM_CONFIG = Path.home() / ".config" / "nextronic" / "telegram.ini"


def _telegram_send_worker(notification_text):
    try:
        config = configparser.ConfigParser()
        if not TELEGRAM_CONFIG.is_file():
            print("[Telegram] ملف الإعدادات غير موجود:", TELEGRAM_CONFIG)
            return

        config.read(TELEGRAM_CONFIG, encoding="utf-8")
        token = config.get("telegram", "bot_token", fallback="").strip()
        chat_id = config.get("telegram", "chat_id", fallback="").strip()

        if not token or not chat_id or token == "PASTE_YOUR_BOT_TOKEN_HERE":
            print("[Telegram] أضيفي Bot Token وChat ID في ملف telegram.ini.")
            return

        endpoint = f"https://api.telegram.org/bot{token}/sendMessage"
        payload = json.dumps({
            "chat_id": chat_id,
            "text": notification_text,
        }).encode("utf-8")
        request = urllib.request.Request(
            endpoint,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        with urllib.request.urlopen(request, timeout=8) as response:
            result = json.loads(response.read().decode("utf-8"))

        if result.get("ok"):
            print("[Telegram] Notification sent.")
        else:
            print("[Telegram] API rejected the notification.")
    except Exception as exc:
        # Telegram errors must never interrupt the gaze UI or Gemini speech.
        print("[Telegram] Notification failed:", str(exc))


def send_telegram_notification(selected_title, message, urgent=False):
    if urgent:
        header = "🚨 طلب عاجل من NEXTRONIC"
    else:
        header = "🔔 طلب جديد من NEXTRONIC"

    notification = f"{header}\\nالاختيار: {selected_title}\\nالرسالة: {message}"
    threading.Thread(
        target=_telegram_send_worker,
        args=(notification,),
        daemon=True,
        name="NEXTRONIC-Telegram",
    ).start()


def confirm_selection(notify_telegram=False):

    global current_items, current_title
    global active_root, nav_path, current_page
    global selected_index, candidate_index
    global message_text, speaking, current_message_urgent

    if selected_index == MODE_GAZE_INDEX:
        set_mode("gaze")
        return
    if selected_index == MODE_BLINK_INDEX:
        set_mode("blink")
        return

    nodes = visible_nodes()
    if selected_index < 0 or selected_index >= len(nodes):
        return

    node = nodes[selected_index]
    action = node.get("action")

    if action == "back":
        go_back()
        return

    if action == "next_page":
        current_page += 1
        selected_index = -1
        candidate_index = -1
        return

    if action == "previous_page":
        current_page = max(0, current_page - 1)
        selected_index = -1
        candidate_index = -1
        return

    if action == "start":
        stack.append((
            current_title,
            current_items,
            active_root,
            list(nav_path),
            current_page
        ))
        current_items = CATEGORIES
        current_title = "القائمة الرئيسية"
        active_root = None
        nav_path = []
        current_page = 0
        selected_index = -1
        candidate_index = -1
        return

    if "children" in node:

        stack.append((
            current_title,
            current_items,
            active_root,
            list(nav_path),
            current_page
        ))

        if active_root is None:
            active_root = node["id"]

        current_title = node["title"]
        nav_path.append(node["title"])

        current_items = node["children"]

        current_page = 0
        selected_index = -1
        candidate_index = -1

        return

    message_text = create_message(node)
    current_message_urgent = bool(node.get("urgent", False))

    selected_index = -1
    candidate_index = -1

    # Notify the family only when this leaf was confirmed by a double blink.
    # Keyboard and mouse testing continue to speak without sending a Telegram alert.
    if notify_telegram:
        send_telegram_notification(
            node.get("title", "اختيار جديد"),
            message_text,
            current_message_urgent,
        )

    speak_automatically()

# ---------------- GAZE SELECTION ----------------

def hit_test(x, y):
    # Dedicated gaze-accessible mode buttons (calibrated as points 10 and 11).
    for index, target in ((MODE_GAZE_INDEX, MODE_GAZE_TARGET),
                          (MODE_BLINK_INDEX, MODE_BLINK_TARGET)):
        if abs(x - target[0]) <= 0.085 and abs(y - target[1]) <= 0.075:
            return index

    # Menu area only. Never map ordinary selection gaze over the camera panel.
    if x < 0.015 or x > 0.72 or y < 0.09 or y > 0.78:
        return -1

    col = int(np.argmin([abs(x - center) for center in GRID_X]))
    row = int(np.argmin([abs(y - center) for center in GRID_Y]))
    if abs(x - GRID_X[col]) > 0.135 or abs(y - GRID_Y[row]) > 0.125:
        return -1

    index = row * 3 + col
    if index >= len(visible_nodes()):
        return -1
    return index

def update_gaze(x, y, now):
    global selected_index, candidate_index
    global candidate_started, last_gaze_hit

    hit = hit_test(x, y)

    # In blink mode, gaze is used only to point at one of the two mode buttons.
    # The nine communication cards remain controlled exclusively by blinks.
    if mode == "blink" and hit not in (MODE_GAZE_INDEX, MODE_BLINK_INDEX):
        candidate_index = -1
        if (selected_index in (MODE_GAZE_INDEX, MODE_BLINK_INDEX)
                and now - last_gaze_hit > LOST_GAZE_SECONDS):
            selected_index = -1
        return

    if hit < 0:
        candidate_index = -1
        if now - last_gaze_hit > LOST_GAZE_SECONDS:
            if selected_index in (MODE_GAZE_INDEX, MODE_BLINK_INDEX):
                selected_index = -1
            elif mode == "gaze":
                selected_index = -1
        return

    last_gaze_hit = now
    if hit != candidate_index:
        candidate_index = hit
        candidate_started = now
        selected_index = -1
    elif now - candidate_started >= DWELL_SECONDS:
        selected_index = hit

# ---------------- BLINK DETECTION ----------------

LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

def distance(a, b):
    return float(np.linalg.norm(a[:2] - b[:2]))

def eye_ratio(points, indices):

    p1, p2, p3, p4, p5, p6 = [
        points[i] for i in indices
    ]

    horizontal = distance(p1, p4)

    if horizontal < 1:
        return 0.0

    vertical = (
        distance(p2, p6) +
        distance(p3, p5)
    )

    return vertical / (2.0 * horizontal)

open_samples = []
open_baseline = None

eye_closed = False
eye_closed_at = 0
last_blink_time = 0

first_blink_time = None
blink_status = "جاري ضبط اكتشاف الرمش..."
last_ear = 0

def handle_blink(now):

    global first_blink_time
    global selected_index, blink_status

    if speaking:
        return

    # Second blink: confirm the current highlighted/selected card.
    if (
        first_blink_time is not None
        and now - first_blink_time <= DOUBLE_BLINK_WINDOW
    ):

        first_blink_time = None

        if selected_index >= 0:

            print("DOUBLE BLINK: CONFIRMED")
            previous_mode = mode
            confirm_selection(notify_telegram=True)
            # Preserve the mode-switch status set by set_mode().
            if mode == previous_mode and not speaking:
                blink_status = "تم تأكيد الاختيار"

        else:

            blink_status = "مفيش اختيار محدد"

        return

    # First blink.
    first_blink_time = now

    if mode == "blink":
        # If gaze is currently highlighting a mode button, the blink pair confirms it.
        # Otherwise the first blink advances through the communication cards.
        if selected_index not in (MODE_GAZE_INDEX, MODE_BLINK_INDEX):
            nodes = visible_nodes()
            if nodes:
                selected_index = (selected_index + 1) % len(nodes)
        blink_status = "رمش مرة تانية خلال ثانية للتأكيد"
    else:
        blink_status = "ارمش مرة تانية خلال ثانية للتأكيد"

def detect_blink(points, now):

    global open_samples, open_baseline
    global eye_closed, eye_closed_at
    global last_blink_time, last_ear
    global blink_status

    left = eye_ratio(points, LEFT_EYE)
    right = eye_ratio(points, RIGHT_EYE)

    value = (left + right) / 2.0
    last_ear = value

    if open_baseline is None:

        if value > 0.14:
            open_samples.append(value)

        if len(open_samples) >= 45:

            open_baseline = float(
                np.median(open_samples)
            )

            blink_status = "اكتشاف الرمش جاهز"

            print("Blink baseline:", open_baseline)

        return

    threshold = max(
        0.10,
        open_baseline * 0.68
    )

    is_closed = value < threshold

    if is_closed and not eye_closed:

        eye_closed = True
        eye_closed_at = now

    elif not is_closed and eye_closed:

        duration = now - eye_closed_at
        eye_closed = False

        if (
            BLINK_MIN_DURATION <= duration <= BLINK_MAX_DURATION
            and now - last_blink_time > 0.12
        ):

            last_blink_time = now
            print(f"[Blink Debug] EAR={value:.3f} | Duration={duration:.3f}s")
            handle_blink(now)

# ---------------- FULL FACE MESH ----------------

def draw_full_face(frame, points):

    result = frame.copy()
    xy = np.rint(points[:, :2]).astype(np.int32)

    # Full facial mesh, not only the eye region.
    for a, b in FACEMESH_TESSELATION_FULL:

        cv2.line(
            result,
            tuple(xy[a]),
            tuple(xy[b]),
            (80, 220, 188),
            1,
            cv2.LINE_AA
        )

    # All ten iris landmarks.
    for i in range(468, 478):

        cv2.circle(
            result,
            tuple(xy[i]),
            3,
            (0, 255, 255),
            -1,
            cv2.LINE_AA
        )

    face_points = xy[:468]

    x1 = max(0, int(face_points[:, 0].min()) - 18)
    x2 = min(result.shape[1], int(face_points[:, 0].max()) + 18)

    y1 = max(0, int(face_points[:, 1].min()) - 18)
    y2 = min(result.shape[0], int(face_points[:, 1].max()) + 18)

    if x2 <= x1 or y2 <= y1:
        return result

    return result[y1:y2, x1:x2]

face_preview = None
face_found = False
sensor_status_text = "جاري تهيئة الحساسات..."
sensor_status_color = YELLOW
sensor_monitor = None

# ---------------- NAVIGATION MODE ----------------

def set_mode(new_mode):

    global mode, selected_index, candidate_index
    global first_blink_time, blink_status

    if new_mode not in ("gaze", "blink"):
        return

    mode = new_mode

    selected_index = -1
    candidate_index = -1
    first_blink_time = None

    blink_status = "جاهز"
    print("وضع التحكم:", "النظر" if mode == "gaze" else "الرمش")

# ---------------- DRAW CARDS ----------------


def draw_category_icon(index, center, color):
    """Simple vector pictograms for the nine main categories (no photos)."""
    x, y = center
    dark = BG
    width = 4
    if index == 0:  # plate, spoon and fork
        pygame.draw.circle(screen, color, (x, y), 20, width)
        pygame.draw.circle(screen, color, (x, y), 12, 2)
        pygame.draw.line(screen, color, (x - 31, y - 14), (x - 31, y + 17), width)
        for dx in (-5, 0, 5):
            pygame.draw.line(screen, color, (x - 31 + dx, y - 25), (x - 31 + dx, y - 12), 2)
        pygame.draw.line(screen, color, (x + 30, y - 23), (x + 30, y + 23), width)
    elif index == 1:  # sunrise and rays
        pygame.draw.arc(screen, color, (x - 22, y - 17, 44, 44), 0, math.pi, width)
        pygame.draw.line(screen, color, (x - 29, y + 8), (x + 29, y + 8), width)
        for dx, dy in ((0, -30), (-22, -22), (22, -22), (-30, 0), (30, 0)):
            pygame.draw.line(screen, color, (x + dx * 0.72, y + dy * 0.72), (x + dx, y + dy), 3)
    elif index == 2:  # medical cross in shield
        pts = [(x, y - 31), (x + 25, y - 19), (x + 22, y + 12), (x, y + 30), (x - 22, y + 12), (x - 25, y - 19)]
        pygame.draw.polygon(screen, color, pts, width)
        pygame.draw.line(screen, color, (x - 12, y), (x + 12, y), width + 1)
        pygame.draw.line(screen, color, (x, y - 12), (x, y + 12), width + 1)
    elif index == 3:  # alert triangle
        pts = [(x, y - 31), (x + 30, y + 25), (x - 30, y + 25)]
        pygame.draw.polygon(screen, color, pts, width)
        pygame.draw.line(screen, color, (x, y - 12), (x, y + 8), width + 1)
        pygame.draw.circle(screen, color, (x, y + 17), 2)
    elif index == 4:  # bed / pillow
        pygame.draw.line(screen, color, (x - 30, y + 17), (x + 30, y + 17), width)
        pygame.draw.line(screen, color, (x - 27, y - 10), (x - 27, y + 26), width)
        pygame.draw.line(screen, color, (x + 27, y + 6), (x + 27, y + 26), width)
        pygame.draw.rect(screen, color, (x - 22, y - 9, 18, 16), 3, border_radius=4)
        pygame.draw.line(screen, color, (x - 4, y + 7), (x + 25, y + 7), width)
    elif index == 5:  # family heads and shoulders
        for cx, cy, r in ((x, y - 18, 8), (x - 22, y - 7, 7), (x + 22, y - 7, 7)):
            pygame.draw.circle(screen, color, (cx, cy), r, 3)
        pygame.draw.arc(screen, color, (x - 14, y - 5, 28, 34), math.pi, 2 * math.pi, 3)
        pygame.draw.arc(screen, color, (x - 35, y + 2, 25, 25), math.pi, 2 * math.pi, 3)
        pygame.draw.arc(screen, color, (x + 10, y + 2, 25, 25), math.pi, 2 * math.pi, 3)
    elif index == 6:  # smiley / feelings
        pygame.draw.circle(screen, color, (x, y), 27, width)
        pygame.draw.circle(screen, color, (x - 9, y - 8), 2)
        pygame.draw.circle(screen, color, (x + 9, y - 8), 2)
        pygame.draw.arc(screen, color, (x - 13, y - 2, 26, 21), math.pi + 0.2, 2 * math.pi - 0.2, 3)
    elif index == 7:  # music note
        pygame.draw.line(screen, color, (x + 12, y - 25), (x + 12, y + 12), width + 1)
        pygame.draw.line(screen, color, (x + 12, y - 25), (x + 30, y - 30), width + 1)
        pygame.draw.line(screen, color, (x + 30, y - 30), (x + 30, y + 7), width + 1)
        pygame.draw.ellipse(screen, color, (x - 1, y + 8, 17, 11))
        pygame.draw.ellipse(screen, color, (x + 17, y + 3, 17, 11))
    else:  # speech bubble
        bubble = pygame.Rect(x - 29, y - 20, 58, 40)
        pygame.draw.rect(screen, color, bubble, width, border_radius=10)
        pygame.draw.polygon(screen, color, [(x - 17, y + 19), (x - 24, y + 29), (x - 3, y + 19)], width)
        for dx in (-12, 0, 12):
            pygame.draw.circle(screen, color, (x + dx, y), 2)


def draw_wrapped_title(value, max_width, size):

    words = value.split()
    lines = []
    current = ""

    f = get_font(size, True)

    for word in words:

        test = (current + " " + word).strip()

        if f.size(shape_arabic(test))[0] <= max_width:
            current = test

        else:

            if current:
                lines.append(current)

            current = word

    if current:
        lines.append(current)

    if len(lines) > 2:
        size = max(14, size - 3)
        f = get_font(size, True)
        lines = []
        current = ""

        for word in words:
            test = (current + " " + word).strip()

            if f.size(shape_arabic(test))[0] <= max_width:
                current = test
            else:
                if current:
                    lines.append(current)
                current = word

        if current:
            lines.append(current)

    return lines[:2], size

def draw_card(index, node, now):

    rect = CARD_RECTS[index]
    active = selected_index == index

    draw_panel(
        rect,
        ACTIVE if active else CARD,
        GREEN if active else BORDER,
        3 if active else 1,
        19
    )

    # No pictures on the main page.
    icon = None

    if stack and active_root:

        icon_path = find_image(
            active_root,
            node.get("keys", [])
        )

        icon = load_icon(icon_path)

    if icon is not None:

        iw, ih = icon.get_size()
        icon_limit = max(42, min(82, int(rect.width * 0.30), int(rect.height * 0.67)))

        scale = min(
            icon_limit / max(iw, 1),
            icon_limit / max(ih, 1)
        )

        icon = pygame.transform.smoothscale(
            icon,
            (
                max(1, int(iw * scale)),
                max(1, int(ih * scale))
            )
        )

        screen.blit(
            icon,
            (
                rect.x + 10,
                rect.centery - icon.get_height() // 2
            )
        )

        text_x = rect.x + icon_limit + 22

    else:
        color = ACCENTS[index % len(ACCENTS)]
        if not stack:
            draw_category_icon(index, (rect.x + 48, rect.centery), color)
        else:
            pygame.draw.circle(screen, color, (rect.x + 49, rect.centery), 22)
            initial = node["title"][:1]
            draw_text(initial, 19, BG, rect.x + 49, rect.centery,
                      center=True, bold=True)
        text_x = rect.x + 88

    available = rect.right - text_x - 12

    title_lines, font_size = draw_wrapped_title(
        node["title"],
        available,
        19
    )

    line_height = font_size + 6
    total_height = len(title_lines) * line_height

    start_y = rect.centery - total_height // 2

    for i, line in enumerate(title_lines):

        draw_text(
            line,
            font_size,
            WHITE,
            text_x,
            start_y + i * line_height,
            bold=True
        )

    if "children" in node:

        draw_text(
            "فتح",
            10,
            GREEN if active else MUTED,
            text_x,
            rect.bottom - 20
        )

    elif node.get("action") == "next_page":

        draw_text(
            "المزيد",
            10,
            GREEN if active else MUTED,
            text_x,
            rect.bottom - 20
        )

    if active:

        pulse = (math.sin(now * 5) + 1) / 2

        pygame.draw.circle(
            screen,
            GREEN,
            (rect.right - 15, rect.y + 15),
            4 + int(pulse * 2)
        )

# ---------------- DRAW CAMERA ----------------

CAM_RECT = pygame.Rect(
    SIDE_X,
    CAM_Y,
    SIDE_W,
    CAM_H
)

def draw_camera():

    draw_panel(
        CAM_RECT,
        PANEL,
        BORDER,
        1,
        18
    )

    draw_text(
        "تتبع الوجه مباشرة",
        13,
        WHITE,
        SIDE_X + 13,
        CAM_Y + 10,
        bold=True
    )

    area = pygame.Rect(
        SIDE_X + 10,
        CAM_Y + 34,
        SIDE_W - 20,
        CAM_H - 44
    )

    pygame.draw.rect(
        screen,
        BG,
        area,
        border_radius=10
    )

    if face_preview is None:

        draw_text(
            "لم يتم اكتشاف الوجه",
            12,
            RED,
            area.centerx,
            area.centery,
            center=True
        )

        return

    rgb = cv2.cvtColor(
        face_preview,
        cv2.COLOR_BGR2RGB
    )

    ih, iw = rgb.shape[:2]

    scale = min(
        area.width / iw,
        area.height / ih
    )

    nw = max(1, int(iw * scale))
    nh = max(1, int(ih * scale))

    resized = cv2.resize(
        rgb,
        (nw, nh),
        interpolation=cv2.INTER_AREA
    )

    image = pygame.image.frombuffer(
        resized.tobytes(),
        (nw, nh),
        "RGB"
    )

    px = area.x + (area.width - nw) // 2
    py = area.y + (area.height - nh) // 2

    screen.blit(image, (px, py))

# ---------------- DRAW STATUS AND MODES ----------------

INFO_RECT = pygame.Rect(
    SIDE_X,
    INFO_Y,
    SIDE_W,
    INFO_H
)

def draw_status():
    draw_panel(INFO_RECT, PANEL, BORDER, 1, 18)
    draw_text("حالة النظام", 13, WHITE,
              SIDE_X + SIDE_W - 13, INFO_Y + 9,
              right=True, bold=True)

    face_state = "تم اكتشاف الوجه" if face_found else "في انتظار الوجه"
    draw_text(face_state, 11, GREEN if face_found else RED,
              SIDE_X + SIDE_W - 13, INFO_Y + 31, right=True)
    draw_text(sensor_status_text[:30], 10, sensor_status_color,
              SIDE_X + SIDE_W - 13, INFO_Y + 49, right=True)

    if selected_index == MODE_GAZE_INDEX:
        highlighted = "وضع النظر"
    elif selected_index == MODE_BLINK_INDEX:
        highlighted = "وضع الرمش"
    elif 0 <= selected_index < len(visible_nodes()):
        highlighted = visible_nodes()[selected_index]["title"]
    else:
        highlighted = "لا يوجد"

    draw_text("الاختيار: " + highlighted[:22], 10, WHITE,
              SIDE_X + SIDE_W - 13, INFO_Y + 68, right=True)

    look_index = hit_test(gaze_x, gaze_y) if face_found else -1
    if look_index == MODE_GAZE_INDEX:
        look_text = "انظر مرتين للتبديل إلى وضع النظر"
    elif look_index == MODE_BLINK_INDEX:
        look_text = "انظر مرتين للتبديل إلى وضع الرمش"
    elif mode == "gaze":
        look_text = "حرّك عينيك للاختيار؛ وانظر لزر الوضع للتبديل"
    else:
        look_text = "رمشة للتنقل؛ وانظر لزر الوضع للتبديل"
    draw_text(look_text, 9, GREEN if look_index in (MODE_GAZE_INDEX, MODE_BLINK_INDEX) else MUTED,
              SIDE_X + SIDE_W - 13, INFO_Y + 86, right=True)

    if open_baseline is None:
        status = "جاري ضبط الرمش"
        status_color = YELLOW
    else:
        status = blink_status
        status_color = GREEN
    draw_text(status[:32], 9, status_color,
              SIDE_X + SIDE_W - 13, INFO_Y + 103, right=True)

    draw_panel(
        GAZE_BUTTON,
        GREEN if (mode == "gaze" or selected_index == MODE_GAZE_INDEX) else CARD,
        GREEN if (mode == "gaze" or selected_index == MODE_GAZE_INDEX) else BORDER,
        3 if selected_index == MODE_GAZE_INDEX else (2 if mode == "gaze" else 1),
        8
    )
    draw_panel(
        BLINK_BUTTON,
        GREEN if (mode == "blink" or selected_index == MODE_BLINK_INDEX) else CARD,
        GREEN if (mode == "blink" or selected_index == MODE_BLINK_INDEX) else BORDER,
        3 if selected_index == MODE_BLINK_INDEX else (2 if mode == "blink" else 1),
        8
    )
    draw_text("وضع النظر", 9, BG if mode == "gaze" else WHITE,
              GAZE_BUTTON.centerx, GAZE_BUTTON.centery,
              center=True, bold=True)
    draw_text("وضع الرمش", 9, BG if mode == "blink" else WHITE,
              BLINK_BUTTON.centerx, BLINK_BUTTON.centery,
              center=True, bold=True)

# ---------------- MESSAGE PANEL ----------------

MESSAGE_PANEL = pygame.Rect(
    int(W * 0.025),
    int(H * 0.82),
    int(W * 0.95),
    int(H * 0.15)
)

def draw_message():
    draw_panel(MESSAGE_PANEL, PANEL, BORDER, 1, 18)
    draw_text("رسالتك", 13, MUTED,
              MESSAGE_PANEL.right - 18, MESSAGE_PANEL.y + 10,
              right=True, bold=True)

    words = message_text.split()
    lines = []
    current = ""
    font = get_font(18, True)
    max_width = MESSAGE_PANEL.width - 38
    for word in words:
        test = (current + " " + word).strip()
        if font.size(shape_arabic(test))[0] <= max_width:
            current = test
        else:
            if current:
                lines.append(current)
            current = word
    if current:
        lines.append(current)

    for i, line in enumerate(lines[-2:]):
        draw_text(line, 18, WHITE, MESSAGE_PANEL.right - 18,
                  MESSAGE_PANEL.y + 40 + i * 25,
                  right=True, bold=True)

    status = "جاري تجهيز الصوت العربي من Gemini..." if speaking else "اختار قسمًا لبدء التواصل"
    draw_text(status, 10, GREEN if speaking else MUTED,
              MESSAGE_PANEL.right - 18, MESSAGE_PANEL.bottom - 18,
              right=True)

# ---------------- INTERFACE ----------------

def draw_interface(now):
    screen.fill(BG)
    draw_text("NEXTRONIC", 22, WHITE, 20, 12, bold=True)

    mode_title = (
        "وضع النظر: انظر للاختيار ثم ارمش مرتين خلال ثانية للتأكيد"
        if mode == "gaze"
        else "وضع الرمش: رمشة للتنقل ورمشة ثانية خلال ثانية للتأكيد"
    )
    draw_text(mode_title, 12, GREEN, 20, 42, bold=True)
    draw_text(current_title, 17, WHITE, int(W * 0.70), 24,
              center=True, bold=True)
    pygame.draw.line(screen, BORDER, (20, 65), (int(W * 0.70), 65), 1)

    for index, node in enumerate(visible_nodes()):
        draw_card(index, node, now)

    draw_camera()
    draw_status()
    draw_message()
    pygame.display.flip()

# ---------------- SPEECH / AUTO RETURN ----------------

def process_speech_events(now):
    global speaking, return_deadline, message_text
    global sensor_status_text, sensor_status_color

    while True:
        try:
            event, kind, display, remaining, error = speech_events.get_nowait()
        except queue.Empty:
            break

        if event == "done":
            message_text = display or message_text
            if kind == "sensor":
                sensor_status_text = "تم نطق تنبيه الحركة"
                sensor_status_color = YELLOW
            if remaining == 0:
                speaking = False
                if kind in ("message", "urgent"):
                    return_deadline = now + AUTO_RETURN_DELAY
                else:
                    return_deadline = None
        else:
            print("Gemini Live voice error:", error)
            sensor_status_text = "تعذر تشغيل صوت Gemini"
            sensor_status_color = RED
            if remaining == 0:
                speaking = False
                return_deadline = None


def handle_speech_return(now):
    global return_deadline
    if return_deadline is not None and now >= return_deadline and not speaking:
        reset_home()
        print("تم الرجوع إلى القائمة الرئيسية.")


# ---------------- MPU6050 + OPTIONAL MAX30102 ----------------


class SensorMonitor:
    """MPU6050 position monitoring and optional MAX30102 pulse/SpO2 checks."""

    MPU_ADDRESSES = (0x68, 0x69)
    MAX_ADDRESS = 0x57
    SAMPLE_HZ = 50
    CALIBRATION_SAMPLES = 120

    # MPU6050: persistent displacement from startup orientation.
    TILT_THRESHOLD_DEG = 45.0
    TILT_HOLD_SECONDS = 2.0
    REARM_TILT_DEG = 12.0
    REARM_QUIET_SECONDS = 3.0

    # MAX30102: prototype thresholds, not medical diagnostic limits.
    MAX_SAMPLE_HZ = 100.0
    MAX_WINDOW_SECONDS = 10.0
    MAX_METRIC_INTERVAL = 1.0
    MAX_ABNORMAL_HOLD_SECONDS = 15.0
    MAX_ALERT_INTERVAL = 30.0 * 60.0
    MAX_FINGER_IR_MIN = 15000.0
    HR_LOW_BPM = 50.0
    HR_HIGH_BPM = 120.0
    SPO2_LOW_PERCENT = 92.0

    def __init__(self, on_alert):
        self.on_alert = on_alert
        self.stop_event = threading.Event()
        self.thread = None
        self.status_lock = threading.Lock()
        self.status = "في انتظار حساس الحركة"
        self.mpu_ready = False
        self.max_available = False
        self.max_status = "MAX غير مفحوص"
        self.bus = None
        self.mpu_address = None
        self.gyro_bias = np.zeros(3, dtype=np.float64)
        self.baseline_gravity = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        self.gravity_filtered = None
        self.max_samples = []
        self.max_last_sample_time = None
        self.max_last_metrics_time = 0.0
        self.max_last_metrics = {"bpm": None, "spo2": None}
        self.max_abnormal_since = None
        self.max_invalid_since = None
        self.max_last_alert_time = None

    def set_status(self, value):
        with self.status_lock:
            self.status = str(value)

    def get_status(self):
        with self.status_lock:
            return self.status

    @staticmethod
    def signed16(high, low):
        value = (high << 8) | low
        return value - 65536 if value >= 32768 else value

    def read_mpu(self):
        raw = self.bus.read_i2c_block_data(self.mpu_address, 0x3B, 14)
        vals = [self.signed16(raw[i], raw[i + 1]) for i in (0, 2, 4, 6, 8, 10, 12)]
        accel = np.asarray(vals[:3], dtype=np.float64) / 16384.0
        temp_c = vals[3] / 340.0 + 36.53
        gyro = np.asarray(vals[4:7], dtype=np.float64) / 131.0
        return accel, gyro, temp_c

    def initialize_mpu(self):
        if SMBus is None:
            raise RuntimeError("مكتبة smbus2 غير مثبتة")
        self.bus = SMBus(1)
        for address in self.MPU_ADDRESSES:
            try:
                who = self.bus.read_byte_data(address, 0x75)
                if who in (0x68, 0x70, 0x71, 0x73):
                    self.mpu_address = address
                    break
            except OSError:
                continue
        if self.mpu_address is None:
            raise RuntimeError("لم يتم العثور على MPU6050 على 0x68 أو 0x69")
        self.bus.write_byte_data(self.mpu_address, 0x6B, 0x00)
        self.bus.write_byte_data(self.mpu_address, 0x1B, 0x00)
        self.bus.write_byte_data(self.mpu_address, 0x1C, 0x00)
        time.sleep(0.15)

    def calibrate_mpu(self):
        self.set_status("ثبّت الجهاز تمامًا - جاري معايرة MPU")
        accepted = False
        for attempt in range(1, 4):
            accel_samples, gyro_samples = [], []
            for _ in range(self.CALIBRATION_SAMPLES):
                if self.stop_event.is_set():
                    return
                accel, gyro, _ = self.read_mpu()
                accel_samples.append(accel)
                gyro_samples.append(gyro)
                time.sleep(1.0 / self.SAMPLE_HZ)

            accel_array = np.asarray(accel_samples)
            gyro_array = np.asarray(gyro_samples)
            gyro_bias = np.mean(gyro_array, axis=0)
            accel_mean = np.mean(accel_array, axis=0)
            magnitude = float(np.linalg.norm(accel_mean))
            gyro_noise = float(np.sqrt(np.mean((gyro_array - gyro_bias) ** 2)))
            accel_noise = float(np.sqrt(np.mean(np.var(accel_array, axis=0))))

            if 0.5 <= magnitude <= 1.5 and gyro_noise <= 6.0 and accel_noise <= 0.08:
                self.gyro_bias = gyro_bias
                self.baseline_gravity = accel_mean / magnitude
                self.gravity_filtered = accel_mean.copy()
                accepted = True
                break

            self.set_status(f"الحساس يتحرك أثناء المعايرة - المحاولة {attempt}/3")
            print(
                f"MPU calibration retry {attempt}/3: "
                f"gyro noise={gyro_noise:.2f} dps, accel noise={accel_noise:.3f} g. "
                "Keep the device still."
            )
            time.sleep(0.4)

        if not accepted:
            raise RuntimeError(
                "لم تنجح معايرة MPU لأن الجهاز لم يكن ثابتًا. "
                "ثبّت الجهاز وأعد تشغيل البرنامج."
            )
        self.mpu_ready = True
        self.set_status("MPU جاهز - تمت المعايرة")
        print("MPU calibration complete at I2C", hex(self.mpu_address),
              "gyro bias:", self.gyro_bias.tolist(),
              "accel noise:", round(accel_noise, 4))

    def initialize_optional_max(self):
        self.max_available = False
        self.max_status = "MAX غير موجود - اختياري"
        if i2c_msg is None:
            self.max_status = "MAX غير متاح: i2c_msg غير متوفر"
            return
        try:
            part_id = self.bus.read_byte_data(self.MAX_ADDRESS, 0xFF)
            if part_id != 0x15:
                self.max_status = f"MAX ID غير متوقع: 0x{part_id:02X}"
                return
            self.bus.write_byte_data(self.MAX_ADDRESS, 0x09, 0x40)
            time.sleep(0.10)
            for reg in (0x04, 0x05, 0x06):
                self.bus.write_byte_data(self.MAX_ADDRESS, reg, 0x00)
            self.bus.write_byte_data(self.MAX_ADDRESS, 0x08, 0x10)
            self.bus.write_byte_data(self.MAX_ADDRESS, 0x0A, 0x27)
            self.bus.write_byte_data(self.MAX_ADDRESS, 0x0C, 0x24)
            self.bus.write_byte_data(self.MAX_ADDRESS, 0x0D, 0x24)
            self.bus.write_byte_data(self.MAX_ADDRESS, 0x09, 0x03)
            self.max_available = True
            self.max_status = "MAX30102 متصل"
            self.max_samples.clear()
            self.max_last_sample_time = None
            print("MAX30102 detected; pulse and estimated SpO2 monitoring enabled.")
        except OSError as exc:
            self.max_available = False
            self.max_status = "MAX غير موجود - سيعمل MPU بدونه"
            print("MAX30102 optional sensor not available:", exc)

    def read_max_raw(self):
        if not self.max_available or i2c_msg is None:
            return []
        try:
            write_pointer = self.bus.read_byte_data(self.MAX_ADDRESS, 0x04) & 0x1F
            read_pointer = self.bus.read_byte_data(self.MAX_ADDRESS, 0x06) & 0x1F
            available = (write_pointer - read_pointer) & 0x1F
            samples = []
            for _ in range(min(available, 16)):
                write_msg = i2c_msg.write(self.MAX_ADDRESS, [0x07])
                read_msg = i2c_msg.read(self.MAX_ADDRESS, 6)
                self.bus.i2c_rdwr(write_msg, read_msg)
                data = list(read_msg)
                red = ((data[0] & 0x03) << 16) | (data[1] << 8) | data[2]
                ir = ((data[3] & 0x03) << 16) | (data[4] << 8) | data[5]
                samples.append((red, ir))
            return samples
        except OSError as exc:
            self.max_status = f"MAX قراءة غير مستقرة: {exc}"
            self.max_available = False
            self.max_samples.clear()
            print("MAX30102 read stopped; continuing with MPU6050 only:", exc)
            return []

    def add_max_samples(self, samples, now):
        if not samples:
            return
        period = 1.0 / self.MAX_SAMPLE_HZ
        first_time = now - (len(samples) - 1) * period
        if self.max_last_sample_time is not None and first_time <= self.max_last_sample_time:
            first_time = self.max_last_sample_time + period
        for index, (red, ir) in enumerate(samples):
            sample_time = first_time + index * period
            self.max_samples.append((sample_time, float(red), float(ir)))
            self.max_last_sample_time = sample_time
        cutoff = now - (self.MAX_WINDOW_SECONDS + 2.0)
        while self.max_samples and self.max_samples[0][0] < cutoff:
            self.max_samples.pop(0)

    def calculate_max_metrics(self, now):
        cutoff = now - self.MAX_WINDOW_SECONDS
        window = [item for item in self.max_samples if item[0] >= cutoff]
        if len(window) < 200 or window[-1][0] - window[0][0] < 8.0:
            return {"bpm": None, "spo2": None}

        values = np.asarray(window, dtype=np.float64)
        times, red, ir = values[:, 0], values[:, 1], values[:, 2]
        red_dc, ir_dc = float(np.median(red)), float(np.median(ir))
        if not np.isfinite(ir_dc) or ir_dc < self.MAX_FINGER_IR_MIN or red_dc <= 0:
            return {"bpm": None, "spo2": None}

        metrics = {"bpm": None, "spo2": None}
        smooth_ir = np.convolve(ir, np.ones(5) / 5.0, mode="same")
        amplitude = float(np.percentile(smooth_ir, 95) - np.percentile(smooth_ir, 5))
        if amplitude > max(20.0, ir_dc * 0.0005):
            peak_level = float(np.median(smooth_ir)) + 0.20 * amplitude
            peaks = []
            for i in range(1, len(smooth_ir) - 1):
                if (smooth_ir[i] > smooth_ir[i - 1]
                        and smooth_ir[i] >= smooth_ir[i + 1]
                        and smooth_ir[i] > peak_level):
                    peak_time, peak_value = float(times[i]), float(smooth_ir[i])
                    if peaks and peak_time - peaks[-1][0] < 0.33:
                        if peak_value > peaks[-1][1]:
                            peaks[-1] = (peak_time, peak_value)
                    else:
                        peaks.append((peak_time, peak_value))
            if len(peaks) >= 3:
                intervals = np.diff([p[0] for p in peaks])
                intervals = intervals[(intervals >= 0.30) & (intervals <= 2.0)]
                if len(intervals) >= 2:
                    median_interval = float(np.median(intervals))
                    variability = float(np.std(intervals) / max(median_interval, 1e-6))
                    bpm = 60.0 / median_interval
                    if 30.0 <= bpm <= 220.0 and variability <= 0.35:
                        metrics["bpm"] = bpm

        red_ac = (float(np.percentile(red, 95)) - float(np.percentile(red, 5))) / 2.0
        ir_ac = (float(np.percentile(ir, 95)) - float(np.percentile(ir, 5))) / 2.0
        if (red_ac > max(2.0, red_dc * 0.0005)
                and ir_ac > max(2.0, ir_dc * 0.0005)):
            ratio = (red_ac / red_dc) / (ir_ac / ir_dc)
            if 0.20 <= ratio <= 1.40:
                spo2 = -45.060 * ratio * ratio + 30.354 * ratio + 94.845
                if 50.0 <= spo2 <= 100.0:
                    metrics["spo2"] = float(spo2)
        return metrics

    def check_max_alert(self, now, metrics):
        bpm, spo2 = metrics.get("bpm"), metrics.get("spo2")
        if bpm is None and spo2 is None:
            if self.max_invalid_since is None:
                self.max_invalid_since = now
            elif now - self.max_invalid_since >= 5.0:
                self.max_abnormal_since = None
            return
        self.max_invalid_since = None
        reasons = []
        if bpm is not None:
            if bpm >= self.HR_HIGH_BPM:
                reasons.append(f"معدل ضربات القلب مرتفع ({bpm:.0f} ضربة في الدقيقة)")
            elif bpm <= self.HR_LOW_BPM:
                reasons.append(f"معدل ضربات القلب منخفض ({bpm:.0f} ضربة في الدقيقة)")
        if spo2 is not None and spo2 < self.SPO2_LOW_PERCENT:
            reasons.append(f"تشبع الأكسجين منخفض ({spo2:.0f} بالمئة)")
        if not reasons:
            self.max_abnormal_since = None
            return
        if self.max_abnormal_since is None:
            self.max_abnormal_since = now
            return
        if now - self.max_abnormal_since < self.MAX_ABNORMAL_HOLD_SECONDS:
            return
        if (self.max_last_alert_time is not None
                and now - self.max_last_alert_time < self.MAX_ALERT_INTERVAL):
            return
        self.max_last_alert_time = now
        alert_text = (
            "تنبيه من جهاز NEXTRONIC: قراءات حساس النبض تحتاج إلى التحقق؛ "
            + "، و".join(reasons)
            + ". من فضلك تأكد من وضع الإصبع وثبات الحساس، واطمئن على الشخص وأعد القياس. "
            "هذه قراءة مساعدة وليست تشخيصًا طبيًا."
        )
        self.set_status("تنبيه MAX30102 - يلزم التحقق من القراءة")
        self.on_alert(alert_text)

    def _run(self):
        tilt_started = None
        alert_latched = False
        normal_started = None
        last_max_read = 0.0
        try:
            self.initialize_mpu()
            self.calibrate_mpu()
            if self.stop_event.is_set():
                return
            self.initialize_optional_max()
            if self.max_available:
                self.set_status("MPU جاهز | MAX30102 متصل")
                print("MAX30102 detected; BPM/SpO2 estimates will be monitored.")
            else:
                self.set_status("MPU جاهز | MAX اختياري وغير موجود")
                print("MAX30102 not detected; continuing with MPU6050 only.")

            while not self.stop_event.is_set():
                tick = time.monotonic()
                accel, _, _ = self.read_mpu()
                self.gravity_filtered = 0.965 * self.gravity_filtered + 0.035 * accel
                norm = float(np.linalg.norm(self.gravity_filtered))
                if norm > 0.2:
                    direction = self.gravity_filtered / norm
                    dot = float(np.clip(np.dot(direction, self.baseline_gravity), -1.0, 1.0))
                    angle = math.degrees(math.acos(dot))
                else:
                    angle = 0.0

                now = time.monotonic()
                if angle >= self.TILT_THRESHOLD_DEG:
                    if tilt_started is None:
                        tilt_started = now
                    normal_started = None
                else:
                    tilt_started = None

                if (not alert_latched and tilt_started is not None
                        and now - tilt_started >= self.TILT_HOLD_SECONDS):
                    alert_latched = True
                    normal_started = None
                    self.set_status("الجهاز خارج وضع المعايرة - تم إرسال التنبيه")
                    self.on_alert(
                        f"تنبيه من جهاز NEXTRONIC: تم رصد تحرك الجهاز عن وضع المعايرة الأساسي بزاوية ميل {angle:.0f} درجة، واستمر الميل أكثر من {self.TILT_HOLD_SECONDS:.0f} ثانية. من فضلك افحص تثبيت الجهاز وأعده إلى وضعه الصحيح والمريح."
                    )

                if alert_latched:
                    if angle <= self.REARM_TILT_DEG:
                        if normal_started is None:
                            normal_started = now
                        elif now - normal_started >= self.REARM_QUIET_SECONDS:
                            alert_latched = False
                            normal_started = None
                            tilt_started = None
                    else:
                        normal_started = None

                if self.max_available and now - last_max_read >= 0.05:
                    self.add_max_samples(self.read_max_raw(), now)
                    last_max_read = now
                    if now - self.max_last_metrics_time >= self.MAX_METRIC_INTERVAL:
                        metrics = self.calculate_max_metrics(now)
                        self.max_last_metrics = metrics
                        self.check_max_alert(now, metrics)
                        self.max_last_metrics_time = now

                if not alert_latched:
                    parts = [f"MPU نشط | ميل {angle:.0f}°"]
                    if self.max_available:
                        bpm = self.max_last_metrics.get("bpm")
                        spo2 = self.max_last_metrics.get("spo2")
                        if bpm is not None:
                            parts.append(f"نبض {bpm:.0f}")
                        if spo2 is not None:
                            parts.append(f"SpO2 {spo2:.0f}%")
                        if bpm is None and spo2 is None:
                            parts.append("ضع الإصبع على MAX")
                    else:
                        parts.append("MAX اختياري غير موجود")
                    self.set_status(" | ".join(parts))

                self.stop_event.wait(max(0.0, 1.0 / 25.0 - (time.monotonic() - tick)))

        except Exception as exc:
            self.mpu_ready = False
            self.set_status("تعذر تشغيل MPU - الكاميرا ستعمل بدون مراقبة الحركة")
            print("Sensor initialization/monitor error:", exc)
        finally:
            if self.bus is not None:
                try:
                    if self.max_available:
                        self.bus.write_byte_data(self.MAX_ADDRESS, 0x09, 0x80)
                except Exception:
                    pass
                try:
                    self.bus.close()
                except Exception:
                    pass
                self.bus = None

    def start(self):
        self.thread = threading.Thread(target=self._run, daemon=True, name="NEXTRONIC-Sensors")
        self.thread.start()

    def stop(self):
        self.stop_event.set()
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=3.0)


def on_sensor_alert(text):
    global speaking, message_text, return_deadline, first_blink_time
    print("SENSOR ALERT:", text)
    send_telegram_notification("تنبيه الحساسات", text, urgent=True)
    message_text = text
    return_deadline = None
    first_blink_time = None
    speaking = True
    if not voice_engine.submit(text, "sensor"):
        speaking = False


# ---------------- MAIN CONTROL ----------------

def toggle_mode_with_mouse(position):

    if GAZE_BUTTON.collidepoint(position):
        set_mode("gaze")
        return True

    if BLINK_BUTTON.collidepoint(position):
        set_mode("blink")
        return True

    return False

sensor_monitor = SensorMonitor(on_sensor_alert)
sensor_monitor.start()

print("\n================================")
print("NEXTRONIC READY")
print("الوضع الافتراضي: التنقل بالرمش")
print("F1 = وضع النظر | F2 = وضع الرمش | ESC = خروج")
print("Gemini Live Arabic voice is enabled when API/network are available.")
print("================================\n")

running = True

fps_counter = 0
fps_timer = time.monotonic()
fps = 0

try:

    while running:

        now = time.monotonic()

        # Read camera continuously.
        ok, frame = camera.read()

        if ok:

            points = analyze_frame(frame)

            if points is not None:

                face_found = True

                face_preview = draw_full_face(
                    frame,
                    points
                )

                allow_selection = (not speaking and return_deadline is None)
                features = get_gaze_features(points)

                if allow_selection and features is not None and not eye_closed:
                    predicted = predict_gaze(features)
                    if predicted is not None:
                        if gaze_filtered is None:
                            gaze_filtered = predicted.copy()
                        else:
                            alpha = 0.25
                            gaze_filtered = alpha * predicted + (1 - alpha) * gaze_filtered
                        gaze_x = float(gaze_filtered[0])
                        gaze_y = float(gaze_filtered[1])
                        update_gaze(gaze_x, gaze_y, now)

                if allow_selection:
                    detect_blink(points, now)

            else:

                face_found = False
                face_preview = None
                eye_closed = False

        elif not ok:

            face_found = False
            face_preview = None

        if (
            first_blink_time is not None
            and now - first_blink_time > DOUBLE_BLINK_WINDOW
        ):

            first_blink_time = None

            if mode == "gaze":
                blink_status = "جاهز للرمشتين"
            else:
                blink_status = "جاهز للرمشة التالية"

        process_speech_events(now)
        if sensor_monitor is not None:
            sensor_status_text = sensor_monitor.get_status()
            sensor_status_color = GREEN if sensor_monitor.mpu_ready else YELLOW
        handle_speech_return(now)

        for event in pygame.event.get():

            if event.type == pygame.QUIT:
                running = False

            elif event.type == pygame.KEYDOWN:

                if event.key == pygame.K_ESCAPE:
                    running = False

                elif event.key == pygame.K_F1:
                    set_mode("gaze")

                elif event.key == pygame.K_F2:
                    set_mode("blink")

                # Keyboard only for testing.
                elif event.key == pygame.K_RIGHT and not speaking:

                    nodes = visible_nodes()

                    selected_index = (
                        selected_index + 1
                    ) % len(nodes)

                elif event.key == pygame.K_LEFT and not speaking:

                    nodes = visible_nodes()

                    selected_index = (
                        selected_index - 1
                    ) % len(nodes)

                elif event.key in (
                    pygame.K_RETURN,
                    pygame.K_SPACE
                ) and not speaking:

                    confirm_selection()

                elif event.key == pygame.K_BACKSPACE and not speaking:

                    go_back()

                elif event.key == pygame.K_c:

                    message_text = "المعايرة مطلوبة. أعد التشغيل باستخدام --calibrate."

            elif (
                event.type == pygame.MOUSEBUTTONDOWN
                and not speaking
            ):

                position = event.pos

                if toggle_mode_with_mouse(position):
                    continue

                for index, rect in enumerate(CARD_RECTS):

                    if (
                        index < len(visible_nodes())
                        and rect.collidepoint(position)
                    ):

                        selected_index = index
                        confirm_selection()
                        break

        draw_interface(now)

        clock.tick(20)

finally:
    try:
        if sensor_monitor is not None:
            sensor_monitor.stop()
    except Exception:
        pass
    try:
        if voice_engine is not None:
            voice_engine.stop()
    except Exception:
        pass
    camera.release()
    pygame.quit()
    print("تم إغلاق NEXTRONIC.")
