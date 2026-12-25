"""Complete Bilingual (English + Arabic) AAC Communication Vocabulary for Cerebral Palsy Assistive System."""
from __future__ import annotations

from typing import Any


def leaf(
    title_en: str,
    title_ar: str,
    emoji: str,
    speech_en: str,
    speech_ar: str,
    urgent: bool = False,
) -> dict[str, Any]:
    return {
        "title_en": title_en,
        "title_ar": title_ar,
        "emoji": emoji,
        "speech_en": speech_en,
        "speech_ar": speech_ar,
        "urgent": urgent,
    }


def branch(
    ident: str,
    title_en: str,
    title_ar: str,
    subtitle_en: str,
    subtitle_ar: str,
    emoji: str,
    accent: str,
    children: list[dict[str, Any]],
    urgent: bool = False,
) -> dict[str, Any]:
    return {
        "id": ident,
        "title_en": title_en,
        "title_ar": title_ar,
        "subtitle_en": subtitle_en,
        "subtitle_ar": subtitle_ar,
        "emoji": emoji,
        "accent": accent,
        "urgent": urgent,
        "children": children,
    }


CATEGORIES: list[dict[str, Any]] = [
    branch(
        "food_drinks", "Food & Drinks", "الطعام والشراب", "Meals & Beverages", "أكلات ومشروبات", "🍽️", "#f59e0b",
        [
            branch(
                "food", "Food", "الطعام", "Meals", "الوجبات", "🍲", "#f59e0b",
                [
                    leaf("Rice", "أرز", "🍚", "I would like some rice.", "أريد بعض الأرز."),
                    branch(
                        "pasta", "Pasta", "مكرونة", "Pasta varieties", "أنواع المكرونة", "🍝", "#fb923c",
                        [
                            leaf("Macaroni", "مكرونة", "🍝", "I would like macaroni pasta.", "أريد مكرونة."),
                            leaf("Spaghetti", "إسباجتي", "🍜", "I would like spaghetti.", "أريد مكرونة إسباجتي."),
                            leaf("Penne", "مكرونة قلم", "🍝", "I would like penne pasta.", "أريد مكرونة قلم."),
                            leaf("Lasagna", "لازانيا", "🥘", "I would like lasagna.", "أريد لازانيا."),
                            leaf("Bechamel Pasta", "مكرونة بشاميل", "🍲", "I would like bechamel pasta.", "أريد مكرونة بالبشاميل."),
                            leaf("Tomato Pasta", "مكرونة بالصلصة", "🍅", "I would like tomato pasta.", "أريد مكرونة بالصلصة."),
                            leaf("Noodles", "نودلز", "🍜", "I would like noodles.", "أريد نودلز."),
                        ],
                    ),
                    leaf("Chicken", "دجاج", "🍗", "I would like chicken.", "أريد دجاج."),
                    leaf("Meat", "لحم", "🥩", "I would like meat.", "أريد لحماً."),
                    leaf("Fish", "سمك", "🐟", "I would like fish.", "أريد سمكاً."),
                    leaf("Eggs", "بيض", "🥚", "I would like eggs.", "أريد بيضاً."),
                    leaf("Foul / Beans", "فول", "🫘", "I would like beans.", "أريد فولاً."),
                    leaf("Vegetables", "خضار", "🥦", "I would like vegetables.", "أريد خضاراً."),
                    leaf("Fruit", "فاكهة", "🍎", "I would like fruit.", "أريد فاكهة."),
                    leaf("Bread", "خبز", "🍞", "I would like bread.", "أريد خبزاً."),
                    leaf("Sandwich", "ساندويتش", "🥪", "I would like a sandwich.", "أريد ساندويتش."),
                    leaf("Potatoes", "بطاطس", "🥔", "I would like potatoes.", "أريد بطاطس."),
                    leaf("Soup", "شوربة", "🥣", "I would like soup.", "أريد شوربة."),
                ],
            ),
            branch(
                "drinks", "Drinks", "المشروبات", "Water & Juice", "مياه وعصائر", "🥤", "#38bdf8",
                [
                    leaf("Water", "ماء", "💧", "I would like some water, please.", "أريد بعض الماء من فضلك."),
                    leaf("Juice", "عصير", "🧃", "I would like some juice.", "أريد عصيراً."),
                    leaf("Mango Juice", "عصير مانجو", "🥭", "I would like mango juice.", "أريد عصير مانجو."),
                    leaf("Orange Juice", "عصير برتقال", "🍊", "I would like orange juice.", "أريد عصير برتقال."),
                    leaf("Apple Juice", "عصير تفاح", "🍏", "I would like apple juice.", "أريد عصير تفاح."),
                    leaf("Milk", "حليب", "🥛", "I would like milk.", "أريد حليباً."),
                    leaf("Tea", "شاي", "🍵", "I would like tea.", "أريد شاياً."),
                    leaf("Coffee", "قهوة", "☕", "I would like coffee.", "أريد قهوة."),
                ],
            ),
        ],
    ),
    branch(
        "health_pain", "Health & Pain", "الصحة والألم", "How I feel now", "أشعر بألم أو تعب", "🩺", "#fb7185",
        [
            leaf("Head Pain", "صداع / ألم بالرأس", "🤕", "I have a headache.", "أشعر بألم في الرأس.", urgent=True),
            leaf("Stomach Pain", "ألم بالمعدة", "🤢", "I have stomach pain.", "أشعر بألم في المعدة.", urgent=True),
            leaf("Back Pain", "ألم بالظهر", "😣", "I have back pain.", "أشعر بألم في الظهر.", urgent=True),
            leaf("Chest Pain", "ألم بالصدر", "💔", "I have chest pain! Please check on me.", "أشعر بألم في الصدر! أرجو المساعدة.", urgent=True),
            leaf("Neck Pain", "ألم بالرقبة", "😖", "I have neck pain.", "أشعر بألم في الرقبة.", urgent=True),
            leaf("Dizziness", "دوخة", "😵‍💫", "I feel dizzy.", "أشعر بدوخة.", urgent=True),
            leaf("Tired", "تعب وإرهاق", "😫", "I feel very tired.", "أشعر بالتعب والإرهاق."),
            leaf("Nausea", "غثيان", "🤮", "I feel nauseous.", "أشعر بالغثيان.", urgent=True),
            leaf("Breathing Issue", "صعوبة بالتنفس", "🫁", "I am having difficulty breathing! Please help!", "أواجه صعوبة في التنفس! ساعدوني فوراً.", urgent=True),
        ],
        urgent=True,
    ),
    branch(
        "help_emergency", "Help & SOS", "المساعدة والطوارئ", "Urgent assistance", "نداء عاجل للمساعدة", "🚨", "#ef4444",
        [
            leaf("I Need Help", "أحتاج للمساعدة", "🆘", "I need help, please!", "أحتاج إلى المساعدة من فضلكم!", urgent=True),
            leaf("Call Mother", "اتصل بأمي", "👩", "Please call my mother.", "من فضلك اتصل بأمي.", urgent=True),
            leaf("Call Father", "اتصل بأبي", "👨", "Please call my father.", "من فضلك اتصل بأبي.", urgent=True),
            leaf("Call Doctor", "اتصل بالطبيب", "👨‍⚕️", "Please call my doctor.", "من فضلك اتصل بالطبيب.", urgent=True),
            leaf("Call Nurse", "اتصل بالممرض", "👩‍⚕️", "Please call my nurse.", "من فضلك اتصل بالممرض.", urgent=True),
            leaf("Not Okay", "لست بخير", "⚠️", "I am not okay. Please come check on me.", "أنا لست بخير، من فضلك تعال فوراً.", urgent=True),
            leaf("EMERGENCY", "طوارئ!", "🚨", "This is an emergency! Please help me immediately!", "حالة طوارئ! أرجو النجدة فوراً!", urgent=True),
            leaf("Come Here", "تعال هنا", "👋", "Please come here.", "من فضلك تعال إلى هنا.", urgent=True),
        ],
        urgent=True,
    ),
    branch(
        "comfort_position", "Comfort", "الراحة والوضعية", "Position & Sleep", "الجلوس والنوم والجو", "🛋️", "#10b981",
        [
            leaf("Change Position", "غيّر وضعيتي", "🔄", "Please change my position.", "من فضلك غيّر وضعيتي."),
            leaf("Pillow", "وسادة", "🛏️", "I need a pillow, please.", "أحتاج وسادة من فضلك."),
            leaf("Blanket", "غطاء", "🧣", "I need a blanket, please.", "أحتاج غطاءً من فضلك."),
            leaf("Sit Up", "أريد الجلوس", "🪑", "I want to sit up.", "أريد أن أجلس."),
            leaf("Lie Down", "أريد الاستلقاء", "🛌", "I want to lie down.", "أريد أن أستلقي."),
            leaf("Rest", "أريد الراحة", "😌", "I need to rest.", "أحتاج إلى الراحة."),
            leaf("Sleep", "أريد النوم", "😴", "I want to sleep.", "أريد أن أنام."),
            leaf("Too Hot", "الجو حار جداً", "🥵", "I feel too hot.", "أشعر بحر شديد."),
            leaf("Too Cold", "الجو بارد جداً", "🥶", "I feel too cold.", "أشعر ببرد شديد."),
        ],
    ),
    branch(
        "daily_care", "Daily Care", "العناية اليومية", "Hygiene & Care", "الحمام والعناية", "🚿", "#38bdf8",
        [
            leaf("Bathroom", "الحمام", "🚽", "I need to use the bathroom.", "أحتاج الذهاب إلى الحمام.", urgent=True),
            leaf("Wash Face", "غسل الوجه", "🧼", "I want to wash my face.", "أريد غسل وجهي."),
            leaf("Shower", "استحمام", "🚿", "I want to take a shower.", "أريد الاستحمام."),
            leaf("Brush Teeth", "تنظيف الأسنان", "🪥", "I need to brush my teeth.", "أريد تنظيف أسناني."),
            leaf("Wash Hands", "غسل اليدين", "🤲", "I want to wash my hands.", "أريد غسل يدي."),
            leaf("Change Clothes", "تغيير الملابس", "👕", "I need to change my clothes.", "أحتاج تغيير ملابسي."),
            leaf("Comb Hair", "تمشيط الشعر", "💇", "Please comb my hair.", "من فضلك مشّط شعري."),
            leaf("Personal Care", "عناية شخصية", "✨", "I need personal care assistance.", "أحتاج للمساعدة في العناية الشخصية."),
        ],
    ),
    branch(
        "family_people", "Family", "العائلة والأشخاص", "Who to talk to", "التواصل مع المقربين", "👨‍👩‍👧‍👦", "#a78bfa",
        [
            leaf("Mother", "أمي", "👩", "I want to talk to my mother.", "أريد التحدث مع أمي."),
            leaf("Father", "أبي", "👨", "I want to talk to my father.", "أريد التحدث مع أبي."),
            leaf("Brother", "أخي", "👦", "I want to talk to my brother.", "أريد التحدث مع أخي."),
            leaf("Sister", "أختي", "👧", "I want to talk to my sister.", "أريد التحدث مع أختي."),
            leaf("My Family", "عائلتي", "🏡", "I want to be with my family.", "أريد أن أكون مع عائلتي."),
            leaf("Caregiver", "مقدم الرعاية", "🤝", "I want to talk to my caregiver.", "أريد التحدث مع مقدم الرعاية."),
            leaf("Doctor", "الطبيب", "🩺", "I want to talk to the doctor.", "أريد التحدث مع الطبيب."),
            leaf("Nurse", "الممرض", "🏥", "I want to talk to the nurse.", "أريد التحدث مع الممرض."),
            leaf("Friend", "صديقي", "😊", "I want to talk to my friend.", "أريد التحدث مع صديقي."),
        ],
    ),
    branch(
        "feelings", "Feelings", "المشاعر", "Express emotions", "عبّر عن إحساسك", "💛", "#facc15",
        [
            leaf("Happy", "سعيد", "😄", "I feel happy!", "أشعر بالسعادة!"),
            leaf("Sad", "حزين", "😢", "I feel sad.", "أشعر بالحزن."),
            leaf("Afraid", "خائف", "😨", "I feel afraid.", "أشعر بالخوف.", urgent=True),
            leaf("Worried", "قلق", "😟", "I feel worried.", "أشعر بالقلق."),
            leaf("Angry", "غاضب", "😠", "I feel angry.", "أشعر بالغضب."),
            leaf("Lonely", "وحيد", "🥺", "I feel lonely. Please stay with me.", "أشعر بالوحدة، ابق معي من فضلك."),
            leaf("Bored", "ملل", "🥱", "I feel bored.", "أشعر بالملل."),
            leaf("Comfortable", "مرتاح", "😌", "I feel comfortable.", "أشعر بالراحة."),
            leaf("Uncomfortable", "غير مرتاح", "😖", "I feel uncomfortable.", "لا أشعر بالراحة."),
        ],
    ),
    branch(
        "entertainment", "Fun & Media", "الترفيه", "Music, TV & Books", "موسيقى وقصص وألعاب", "🎵", "#ec4899",
        [
            leaf("Music", "موسيقى", "🎵", "I want to listen to music.", "أريد سماع الموسيقى."),
            leaf("Quran / Audio", "قرآن / صوتيات", "🎧", "Please play soothing audio.", "من فضلك شغّل صوتيات مريحة."),
            leaf("Television", "تلفاز", "📺", "I want to watch television.", "أريد مشاهدة التلفاز."),
            leaf("Movies", "أفلام", "🎬", "I want to watch a movie.", "أريد مشاهدة فيلم."),
            leaf("Stories", "قصص", "📖", "I want to hear a story.", "أريد سماع قصة."),
            leaf("Games", "ألعاب", "🎮", "I want to play a game.", "أريد أن ألعب."),
            leaf("Sports", "رياضة", "⚽", "I want to watch sports.", "أريد مشاهدة الرياضة."),
            leaf("Books", "كتب", "📚", "I would like a book.", "أريد قراءة كتاب."),
            leaf("Drawing", "رسم", "🎨", "I want to look at art or drawing.", "أريد الرسم أو مشاهدة لوحات."),
        ],
    ),
    branch(
        "quick_communication", "Quick Words", "كلمات سريعة", "Yes, No, Thanks", "نعم، لا، شكراً، انتظر", "💬", "#2dd4bf",
        [
            leaf("Yes", "نعم", "✅", "Yes.", "نعم."),
            leaf("No", "لا", "❌", "No.", "لا."),
            leaf("Please", "من فضلك", "🙏", "Please.", "من فضلك."),
            leaf("Thank You", "شكراً لك", "💖", "Thank you very much!", "شكراً جزيلاً لك!"),
            leaf("Stop", "توقف", "🛑", "Please stop.", "توقف من فضلك."),
            leaf("Wait", "انتظر", "⏳", "Please wait a moment.", "انتظر لحظة من فضلك."),
            leaf("Again", "مرة أخرى", "🔁", "Please repeat that.", "كرر ذلك من فضلك."),
            leaf("Finished", "انتهيت", "🏁", "I am finished.", "لقد انتهيت."),
            leaf("Want To Talk", "أريد التحدث", "🗣️", "I want to talk with you.", "أريد التحدث معك."),
        ],
    ),
]


BACK_CARD = {
    "title_en": "BACK",
    "title_ar": "رجوع",
    "subtitle_en": "Previous menu",
    "subtitle_ar": "القائمة السابقة",
    "emoji": "⬅️",
    "accent": "#64748b",
    "action": "back",
}

NEXT_PAGE_CARD = {
    "title_en": "NEXT PAGE",
    "title_ar": "الصفحة التالية",
    "subtitle_en": "More options",
    "subtitle_ar": "خيارات إضافية",
    "emoji": "➡️",
    "accent": "#38bdf8",
    "action": "next_page",
}

PREV_PAGE_CARD = {
    "title_en": "PREV PAGE",
    "title_ar": "الصفحة السابقة",
    "subtitle_en": "Earlier options",
    "subtitle_ar": "الخيارات السابقة",
    "emoji": "◀️",
    "accent": "#38bdf8",
    "action": "previous_page",
}
