import os, time, requests
TOKEN = os.environ.get("TG_TOKEN")
CHAT_IDS = [7071589592]
COOLDOWN = 60
MESSAGES = {
    "help": "🚨 المريض بيطلب مساعدة دلوقتي!",
    "water": "💧 المريض عايز مياه",
    "food": "🍽️ المريض عايز ياكل",
    "toilet": "🚻 المريض محتاج الحمام",
    "phone": "📱 المريض عايز التليفون",
    "window": "🪟 المريض عايز الشباك",
}
_last = {}

def send_alert(key="help"):
    if not TOKEN:
        raise RuntimeError("TG_TOKEN not set")
    now = time.time()
    if now - _last.get(key, 0) < COOLDOWN:
        return False
    text = MESSAGES.get(key, MESSAGES["help"])
    sent = False
    for cid in CHAT_IDS:
        try:
            r = requests.post("https://api.telegram.org/bot" + TOKEN + "/sendMessage",
                              data={"chat_id": cid, "text": text}, timeout=10)
            sent = sent or r.ok
        except requests.RequestException as e:
            print("Telegram error:", e)
    if sent:
        _last[key] = now
    return sent

if __name__ == "__main__":
    print("sent" if send_alert("help") else "not sent")
