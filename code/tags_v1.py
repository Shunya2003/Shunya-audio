"""ShunyaVoice v1 - inline script tags, e.g.

  [male] [whisper] आँखें बंद करो। [female] [worried] क्यों? [sad] मुझे लगा सब खत्म... [happy] लेकिन हम जीत गए!

Mood, delivery and voice tags stay on until changed. [neutral] resets the mood, [normal] resets delivery.
A mood change inside a sentence is blended smoothly; a new sentence, line or voice gets a short gap.
"""
import re

# mood -> (emotion, strength, speed, pitch in semitones, gain in dB)
MOODS = {
    "neutral": ("NEU", 1.0, 1.0, 0.0, 0.0), "happy": ("HAP", 1.0, 1.0, 0.0, 0.0), "sad": ("SAD", 1.0, 1.0, 0.0, 0.0),
    "angry": ("ANG", 1.0, 1.0, 0.0, 0.0), "fearful": ("FEA", 1.0, 1.0, 0.0, 0.0), "disgusted": ("DIS", 1.0, 1.0, 0.0, 0.0),
    # Rough versions mixed from the emotions above, until there are recordings of the real thing
    "excited": ("HAP", 1.3, 1.08, 1.0, 1.5), "surprised": ("SUR", 1.0, 1.0, 0.0, 1.0), "scared": ("FEA", 1.3, 1.05, 0.5, 0.0),
    "worried": ("FEA", 0.7, 1.03, 0.5, -1.0), "nervous": ("FEA", 0.8, 1.08, 1.0, -2.0), "embarrassed": ("FEA", 0.4, 0.95, 0.5, -4.0),
    "thoughtful": ("NEU", 1.0, 0.82, -1.0, -2.0), "curious": ("HAP", 0.5, 1.0, 1.5, 0.0), "confident": ("NEU", 1.0, 0.95, -1.0, 2.0),
    "tearful": ("SAD", 1.6, 0.88, 1.0, -2.0), "tender": ("NEU", 1.0, 0.88, -0.5, -5.0),
}
DELIVERY = {"slow": ("speed", 0.8), "fast": ("speed", 1.25), "high": ("pitch", 2.0), "low": ("pitch", -2.0),
            "soft": ("gain_db", -7.0), "loud": ("gain_db", 4.0), "whisper": ("whisper", True)}
PAUSES = {"pause": 0.4, "long pause": 0.9}
STRENGTH = {"slightly": 0.5, "very": 1.6}  # [very happy], [slightly sad]
GAP, TURN_GAP = 0.22, 0.40                 # after a sentence / when the voice changes or a new line starts
NEEDS_RECORDINGS = {"laugh", "laughs", "laughing", "chuckle", "chuckles", "gasp", "gasps", "cry", "crying", "sob", "sigh",
                    "sighs", "panting", "cough", "yawn", "yawns", "sing", "shout"}
DELIVERY_DEFAULTS = {"speed": 1.0, "pitch": 0.0, "gain_db": 0.0, "whisper": False}
SUPPORTED = sorted([*MOODS, *DELIVERY, *PAUSES, "breath", "exhales", "stammering", "normal", "male", "female"])


def parse_script(script: str, voice: str = "female") -> list[dict]:
    """Returns [{"voice", "parts": [{"text", "emotion", "strength", "speed", "pitch", "gain_db", "whisper", "stammer"}]} | {"pause": s}]"""
    out, cur, lead = [], [], ""
    mood, power, dl, stammer = "neutral", 1.0, dict(DELIVERY_DEFAULTS), False

    def silence(sec, add=False):
        if out and "pause" in out[-1]:
            out[-1]["pause"] = out[-1]["pause"] + sec if add else max(out[-1]["pause"], sec)
        elif out or add:
            out.append({"pause": sec})

    def close(gap=GAP):
        nonlocal cur, lead
        if cur:
            cur[-1]["text"] += lead
            out.append({"voice": voice, "parts": cur}); silence(gap)
            cur, lead = [], ""

    def speak(text):
        nonlocal lead, stammer
        if not re.search(r"\w", text.replace("<breath>", "")):
            if "<breath>" in text or cur:
                lead += text
            return
        e, st, sp, pi, ga = MOODS[mood]
        cur.append({"text": lead + text, "emotion": e, "strength": st * power, "speed": sp * dl["speed"], "pitch": pi + dl["pitch"],
                    "gain_db": ga + dl["gain_db"], "whisper": dl["whisper"], "stammer": stammer})
        lead, stammer = "", False

    for part in re.split(r"(\[[^\]]*\]|\n+)", script.replace("…", "...")):
        if part.startswith("\n"):
            close(TURN_GAP)
        elif not part.startswith("["):
            # a sentence ends at . ! ? or danda; "..." only makes the voice linger
            for s in re.split(r"(?<=[!?।॥])\s+|(?<=[^.]\.)\s+", part):
                speak(s)
                if re.search(r"([!?।॥]|[^.]\.)\s*$", s):
                    close()
        else:
            tag = " ".join(part[1:-1].lower().split())
            first, _, rest = tag.partition(" ")
            boost = STRENGTH[first] if first in STRENGTH and rest in MOODS else 1.0
            tag = rest if boost != 1.0 else tag
            if tag in ("breath", "exhales"):
                lead += " <breath> "
            elif tag in PAUSES:
                close(0.0); silence(PAUSES[tag], add=True)
            elif tag in MOODS:
                mood, power = tag, boost
            elif tag == "stammering":
                stammer = True
            elif tag in DELIVERY:
                k, v = DELIVERY[tag]; dl[k] = v
            elif tag == "normal":
                dl = dict(DELIVERY_DEFAULTS)
            elif tag in ("male", "female"):
                if tag != voice:
                    close(TURN_GAP); silence(TURN_GAP); voice = tag
            elif tag in NEEDS_RECORDINGS:
                raise ValueError(f"[{tag}] is not available yet: the model needs recordings of it to learn from")
            else:
                raise ValueError(f"Unknown tag [{tag}]. Supported: {', '.join(SUPPORTED)}")
    close()
    while out and out[-1].get("pause", 1) <= TURN_GAP and "pause" in out[-1]:
        out.pop()
    return [x for x in out if x.get("pause", 1) > 0]
