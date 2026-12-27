"""ShunyaVoice v1 — Unified Multilingual G2P (English, Indian English, Hindi, Marathi, Hinglish).

Pure-Python, zero-heavy-dependency frontend shared identically across Kaggle training
and local CPU/ONNX inference.

Features:
  - Script-aware word router (Devanagari + Latin code-switching in the same sentence)
  - Rule-based Hindi & Marathi Devanagari G2P with schwa deletion, halant clusters,
    nukta consonants, homorganic anusvara assimilation, chandrabindu nasalized vowels,
    Marathi ळ (LL) & ज्ञ handling
  - Curated Hinglish & Indian English lexicon + Roman-Indic digraph rules + CMUdict/OOV
  - Devanagari & ASCII number normalization + Devanagari danda (।/॥) + `<breath>`
"""
import re
import numpy as np

import marathi_v1
from phonemes_v1 import PHONE_TO_ID_V1

PUNCT_MAP = {"": 0, ",": 1, ";": 1, ":": 1, ".": 2, "।": 2, "॥": 2, "!": 3, "?": 4}

# ---------------------------------------------------------------------------
# 1. Devanagari Phonetic Tables (Hindi + Marathi)
# ---------------------------------------------------------------------------
DEVA_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")

INDEP_VOWELS = {
    "अ": ["AH"], "आ": ["AA_L"], "इ": ["IH"], "ई": ["II_L"],
    "उ": ["UH"], "ऊ": ["UU_L"], "ऋ": ["RI_V"], "ॠ": ["RI_V"],
    "ए": ["EE"], "ऐ": ["AE_I"], "ओ": ["OO"], "औ": ["AU_I"],
    "ऑ": ["AO"], "ऍ": ["AE"], "ॲ": ["AE"],
}

MATRAS = {
    "ा": ["AA_L"], "ि": ["IH"], "ी": ["II_L"], "ु": ["UH"], "ू": ["UU_L"],
    "ृ": ["RI_V"], "े": ["EE"], "ै": ["AE_I"], "ो": ["OO"], "ौ": ["AU_I"],
    "ॉ": ["AO"], "ॅ": ["AE"], "ॆ": ["EE"], "ॊ": ["OO"],
}

CONSONANTS = {
    "क": "K", "ख": "KH", "ग": "G", "घ": "GH", "ङ": "NG",
    "च": "CH", "छ": "CHH", "ज": "JH", "झ": "JHH", "ञ": "N",
    "ट": "TT", "ठ": "TTH", "ड": "DD", "ढ": "DDH", "ण": "NN",
    "त": "TD", "थ": "TDH", "द": "DD_D", "ध": "DDH_D", "न": "N",
    "प": "P", "फ": "PH", "ब": "B", "भ": "BH", "म": "M",
    "य": "Y", "र": "R", "ऱ": "R", "ल": "L", "ळ": "LL", "व": "V",
    "श": "SH", "ष": "SHH", "स": "S", "ह": "HH",
}

NUKTA_MAP = {
    "क": "K", "ख": "KH_U", "ग": "GH_U", "ज": "Z",
    "ड": "RR", "ढ": "RRH", "फ": "F", "य": "Y",
}

NASAL_VOWEL_MAP = {
    "AH": "AH_N", "AA_L": "AA_N", "AA": "AA_N",
    "IH": "II_N", "II_L": "II_N", "IY": "II_N",
    "UH": "UU_N", "UU_L": "UU_N", "UW": "UU_N",
    "EE": "EE_N", "EY": "EE_N",
    "OO": "OO_N", "OW": "OO_N", "AO": "OO_N",
    "AE_I": "AE_N", "AE": "AE_N", "AU_I": "OO_N",
}

# Place-of-articulation homorganic nasal assimilation for anusvara (ं)
VELARS = {"K", "KH", "G", "GH", "NG", "KH_U", "GH_U"}
RETROFLEXES = {"TT", "TTH", "DD", "DDH", "NN", "RR", "RRH", "SHH"}
LABIALS = {"P", "PH", "B", "BH", "M", "F", "V"}

HALANT = "्"
NUKTA = "़"
ANUSVARA = "ं"
CHANDRABINDU = "ँ"
VISARGA = "ः"

VOWEL_SET = {
    "AA", "AE", "AH", "AO", "AW", "AY", "EH", "ER", "EY", "IH", "IY", "OW", "OY", "UH", "UW",
    "AA_L", "II_L", "UU_L", "EE", "OO", "AE_I", "AU_I", "RI_V",
    "AH_N", "AA_N", "II_N", "UU_N", "EE_N", "OO_N", "AE_N",
}


def devanagari_word_to_phones(word: str, lang: str = "hi") -> list[str]:
    """Converts a single Devanagari word into PHONES_V1 symbols with Hindi/Marathi schwa deletion."""
    # Pre-handle common ligatures: क्ष -> क् + ष, ज्ञ -> द्+न्+य (mr) or ग्+य (hi)
    # Tokenize into structured units: ('C', phone, has_halant, explicit_vowel, nasal_type, has_visarga) or ('V', phone, nasal_type, has_visarga)
    units = []
    i = 0
    n = len(word)
    while i < n:
        ch = word[i]
        # Special conjuncts
        if ch == "क" and i + 2 < n and word[i + 1] == HALANT and word[i + 2] == "ष":
            units.append(["C", "K", True, None, None, False])
            i += 2  # next iteration reads ष
            continue
        if ch == "ज" and i + 2 < n and word[i + 1] == HALANT and word[i + 2] == "ञ":
            if lang == "mr":
                units.append(["C", "DD_D", True, None, None, False])
                units.append(["C", "N", True, None, None, False])
                c_phone = "Y"
            else:
                units.append(["C", "G", True, None, None, False])
                c_phone = "Y"
            i += 3
            has_halant = False
            exp_v = None
            nasal = None
            visarga = False
            if i < n and word[i] == HALANT:
                has_halant = True; i += 1
            elif i < n and word[i] in MATRAS:
                exp_v = MATRAS[word[i]][0]; i += 1
            while i < n and word[i] in (ANUSVARA, CHANDRABINDU, VISARGA):
                if word[i] == ANUSVARA: nasal = "anusvara"
                elif word[i] == CHANDRABINDU: nasal = "chandrabindu"
                elif word[i] == VISARGA: visarga = True
                i += 1
            units.append(["C", c_phone, has_halant, exp_v, nasal, visarga])
            continue

        if ch in INDEP_VOWELS:
            v_phone = INDEP_VOWELS[ch][0]
            i += 1
            nasal = None
            visarga = False
            while i < n and word[i] in (ANUSVARA, CHANDRABINDU, VISARGA):
                if word[i] == ANUSVARA: nasal = "anusvara"
                elif word[i] == CHANDRABINDU: nasal = "chandrabindu"
                elif word[i] == VISARGA: visarga = True
                i += 1
            units.append(["V", v_phone, False, v_phone, nasal, visarga])
        elif ch in CONSONANTS:
            base = ch
            i += 1
            if i < n and word[i] == NUKTA:
                c_phone = NUKTA_MAP.get(base, CONSONANTS[base])
                i += 1
            else:
                c_phone = CONSONANTS[base]
            has_halant = False
            exp_v = None
            nasal = None
            visarga = False
            if i < n and word[i] == HALANT:
                has_halant = True
                i += 1
            elif i < n and word[i] in MATRAS:
                exp_v = MATRAS[word[i]][0]
                i += 1
            while i < n and word[i] in (ANUSVARA, CHANDRABINDU, VISARGA):
                if word[i] == ANUSVARA: nasal = "anusvara"
                elif word[i] == CHANDRABINDU: nasal = "chandrabindu"
                elif word[i] == VISARGA: visarga = True
                i += 1
            units.append(["C", c_phone, has_halant, exp_v, nasal, visarga])
        else:
            i += 1

    if not units:
        return ["AH"]

    # Determine which inherent schwas to keep (Hindi / Marathi schwa deletion rules)
    n_u = len(units)
    keep_schwa = [False] * n_u
    for idx, u in enumerate(units):
        kind, phone, has_halant, exp_v, nasal, visarga = u
        if kind != "C" or has_halant or exp_v is not None:
            continue
        # Inherent schwa candidate:
        # 1. Always keep if single-unit word (e.g. न, व) or followed by anusvara/chandrabindu/visarga
        if n_u == 1 or nasal is not None or visarga:
            keep_schwa[idx] = True
            continue
        # 2. Word-final consonant: delete schwa UNLESS preceded by a halant cluster (e.g. इन्द्र, कर्म)
        if idx == n_u - 1:
            prev_halant = (idx > 0 and units[idx - 1][0] == "C" and units[idx - 1][2])
            keep_schwa[idx] = prev_halant
            continue
        # 3. Word-initial consonant: always keep inherent schwa
        if idx == 0:
            keep_schwa[idx] = True
            continue
        # 4. Medial consonant: delete schwa in V C1 a C2 V if prev unit has a vowel (not halant)
        #    and next unit is a consonant with an explicit full vowel (or kept schwa at end)
        prev_has_vowel = (units[idx - 1][0] == "V") or (units[idx - 1][3] is not None) or keep_schwa[idx - 1]
        nxt = units[idx + 1]
        next_is_full_cv = (nxt[0] == "C" and not nxt[2] and nxt[3] is not None)
        if prev_has_vowel and next_is_full_cv:
            keep_schwa[idx] = False
        else:
            keep_schwa[idx] = True

    # Emit final phoneme sequence
    out = []
    for idx, u in enumerate(units):
        kind, phone, has_halant, exp_v, nasal, visarga = u
        if kind == "C":
            out.append(phone)
        v = exp_v if exp_v is not None else ("AH" if keep_schwa[idx] else None)
        if v is not None:
            if nasal == "chandrabindu":
                out.append(NASAL_VOWEL_MAP.get(v, v))
            elif nasal == "anusvara":
                # Homorganic nasal if followed by stop, else nasalized vowel
                nxt_c = units[idx + 1][1] if (idx + 1 < n_u and units[idx + 1][0] == "C") else None
                if nxt_c in VELARS:
                    out.extend([v, "NG"])
                elif nxt_c in RETROFLEXES:
                    out.extend([v, "NN"])
                elif nxt_c in LABIALS:
                    out.extend([v, "M"])
                elif nxt_c is not None and nxt_c not in ("S", "SH", "SHH", "HH", "Y", "R", "L", "LL", "V"):
                    out.extend([v, "N"])
                else:
                    out.append(NASAL_VOWEL_MAP.get(v, v))
            else:
                out.append(v)
        if visarga:
            out.append("HH")
    return out or ["AH"]


# ---------------------------------------------------------------------------
# 2. Hinglish & Indian English Lexicon + Fallback Rules
# ---------------------------------------------------------------------------
HINGLISH_LEXICON = {
    # Greetings & common Hindi
    "namaste": ["N", "AH", "M", "AH", "S", "TD", "EE"],
    "namaskar": ["N", "AH", "M", "AH", "S", "K", "AA_L", "R"],
    "dhanyavaad": ["DDH_D", "AH", "N", "Y", "AH", "V", "AA_L", "DD_D"],
    "dhanyawad": ["DDH_D", "AH", "N", "Y", "AH", "V", "AA_L", "DD_D"],
    "shukriya": ["SH", "UH", "K", "R", "IH", "Y", "AA_L"],
    "kya": ["K", "Y", "AA_L"], "kyon": ["K", "Y", "OO_N"], "kyun": ["K", "Y", "UU_N"],
    "kyunki": ["K", "Y", "UU_N", "K", "IH"],
    "hai": ["HH", "AE_I"], "hain": ["HH", "AE_N"], "ho": ["HH", "OO"], "hoon": ["HH", "UU_N"], "hun": ["HH", "UU_N"],
    "tha": ["TDH", "AA_L"], "thi": ["TDH", "II_L"], "the": ["TDH", "EE"],
    "nahi": ["N", "AH", "HH", "II_N"], "nahin": ["N", "AH", "HH", "II_N"], "na": ["N", "AA_L"],
    "haan": ["HH", "AA_N"], "han": ["HH", "AA_N"], "ji": ["JH", "II_L"],
    "bhai": ["BH", "AA_L", "II_L"], "yaar": ["Y", "AA_L", "R"], "dost": ["DD_D", "OO", "S", "TD"],
    "acha": ["AH", "CH", "CHH", "AA_L"], "achha": ["AH", "CH", "CHH", "AA_L"], "accha": ["AH", "CH", "CHH", "AA_L"],
    "theek": ["TTH", "II_L", "K"], "thik": ["TTH", "II_L", "K"],
    "bahut": ["B", "AH", "HH", "UH", "TD"], "bohot": ["B", "OO", "HH", "OO", "TD"],
    "zyada": ["Z", "Y", "AA_L", "DD_D", "AA_L"], "jyada": ["JH", "Y", "AA_L", "DD_D", "AA_L"],
    "thoda": ["TDH", "OO", "RR", "AA_L"], "thodi": ["TDH", "OO", "RR", "II_L"],
    "matlab": ["M", "AH", "TD", "L", "AH", "B"], "samajh": ["S", "AH", "M", "AH", "JHH"],
    "kaise": ["K", "AE_I", "S", "EE"], "kaisa": ["K", "AE_I", "S", "AA_L"], "kaisi": ["K", "AE_I", "S", "II_L"],
    "kab": ["K", "AH", "B"], "kahan": ["K", "AH", "HH", "AA_N"], "kaun": ["K", "AU_I", "N"],
    "aaj": ["AA_L", "JH"], "kal": ["K", "AH", "L"], "abhi": ["AH", "BH", "II_L"], "phir": ["PH", "IH", "R"],
    "fir": ["F", "IH", "R"], "lekin": ["L", "EE", "K", "IH", "N"], "magar": ["M", "AH", "G", "AH", "R"],
    "agar": ["AH", "G", "AH", "R"], "toh": ["TD", "OO"], "bhi": ["BH", "II_L"], "aur": ["AU_I", "R"],
    "mein": ["M", "EE_N"], "main": ["M", "AE_N"], "hum": ["HH", "AH", "M"], "tum": ["TD", "UH", "M"],
    "aap": ["AA_L", "P"], "aapka": ["AA_L", "P", "K", "AA_L"], "mera": ["M", "EE", "R", "AA_L"],
    "meri": ["M", "EE", "R", "II_L"], "tera": ["TD", "EE", "R", "AA_L"], "apna": ["AH", "P", "N", "AA_L"],
    "sab": ["S", "AH", "B"], "kuch": ["K", "UH", "CHH"], "kuchh": ["K", "UH", "CHH"],
    "kar": ["K", "AH", "R"], "karo": ["K", "AH", "R", "OO"], "karna": ["K", "AH", "R", "N", "AA_L"],
    "raha": ["R", "AH", "HH", "AA_L"], "rahi": ["R", "AH", "HH", "II_L"], "rahe": ["R", "AH", "HH", "EE"],
    "gaya": ["G", "AH", "Y", "AA_L"], "gayi": ["G", "AH", "Y", "II_L"], "chalo": ["CH", "AH", "L", "OO"],
    "dekho": ["DD_D", "EE", "KH", "OO"], "suno": ["S", "UH", "N", "OO"], "bolo": ["B", "OO", "L", "OO"],
    "chai": ["CH", "AA_L", "II_L"], "paani": ["P", "AA_L", "N", "II_L"], "pani": ["P", "AA_L", "N", "II_L"],
    "ghar": ["GH", "AH", "R"], "kaam": ["K", "AA_L", "M"], "samay": ["S", "AH", "M", "AH", "Y"],
    "duniya": ["DD_D", "UH", "N", "IH", "Y", "AA_L"], "zindagi": ["Z", "IH", "N", "DD_D", "AH", "G", "II_L"],
    "khushi": ["KH", "UH", "SH", "II_L"], "bhasha": ["BH", "AA_L", "SHH", "AA_L"],
    "bharat": ["BH", "AA_L", "R", "AH", "TD"], "hindi": ["HH", "IH", "N", "DD_D", "II_L"],
    "marathi": ["M", "AH", "R", "AA_L", "TTH", "II_L"], "hinglish": ["HH", "IH", "NG", "G", "L", "IH", "SH"],
    "mumbai": ["M", "UH", "M", "B", "AH", "II_L"], "pune": ["P", "UH", "NN", "EE"],
    "delhi": ["DD_D", "IH", "L", "L", "II_L"], "shunya": ["SH", "UU_L", "N", "Y", "AH"],
    "shunyavoice": ["SH", "UU_L", "N", "Y", "AH", "V", "OY", "S"],
    "paisa": ["P", "AE_I", "S", "AA_L"], "paise": ["P", "AE_I", "S", "EE"],
    "rupaye": ["R", "UH", "P", "AH", "Y", "EE"], "rupees": ["R", "UU_L", "P", "II_L", "Z"],
    # Common Marathi Romanized
    "aahe": ["AA_L", "HH", "EE"], "ahe": ["AA_L", "HH", "EE"], "ahet": ["AA_L", "HH", "EE", "TD"],
    "kasa": ["K", "AH", "S", "AA_L"], "kashi": ["K", "AH", "SH", "II_L"], "kase": ["K", "AH", "S", "EE"],
    "chhan": ["CHH", "AA_L", "N"], "mast": ["M", "AH", "S", "TD"], "bara": ["B", "AH", "R", "AH"],
    "kay": ["K", "AA_L", "Y"], "kuthe": ["K", "UH", "TTH", "EE"], "kadhi": ["K", "AH", "DDH_D", "II_L"],
    "mi": ["M", "II_L"], "tu": ["TD", "UU_L"], "tumhi": ["TD", "UH", "M", "HH", "II_L"],
    "aamhi": ["AA_L", "M", "HH", "II_L"], "mala": ["M", "AH", "L", "AA_L"], "tula": ["TD", "UH", "L", "AA_L"],
    "hota": ["HH", "OO", "TD", "AA_L"], "hoti": ["HH", "OO", "TD", "II_L"], "hote": ["HH", "OO", "TD", "EE"],
}

ROMAN_INDIC_RULES = [
    ("chh", ["CHH"]), ("tth", ["TTH"]), ("ddh", ["DDH"]),
    ("kh", ["KH"]), ("gh", ["GH"]), ("ch", ["CH"]), ("jh", ["JHH"]),
    ("th", ["TDH"]), ("dh", ["DDH_D"]), ("ph", ["PH"]), ("bh", ["BH"]),
    ("sh", ["SH"]), ("ng", ["NG"]), ("ny", ["N", "Y"]),
    ("aa", ["AA_L"]), ("ee", ["II_L"]), ("ii", ["II_L"]),
    ("oo", ["UU_L"]), ("uu", ["UU_L"]), ("ai", ["AE_I"]), ("au", ["AU_I"]),
    ("a", ["AH"]), ("e", ["EE"]), ("i", ["IH"]), ("o", ["OO"]), ("u", ["UH"]),
    ("k", ["K"]), ("g", ["G"]), ("j", ["JH"]), ("t", ["TD"]), ("d", ["DD_D"]),
    ("n", ["N"]), ("p", ["P"]), ("f", ["F"]), ("b", ["B"]), ("m", ["M"]),
    ("y", ["Y"]), ("r", ["R"]), ("l", ["L"]), ("v", ["V"]), ("w", ["V"]),
    ("s", ["S"]), ("h", ["HH"]), ("z", ["Z"]), ("q", ["K"]), ("c", ["K"]), ("x", ["K", "S"]),
]

OOV_DIGRAPHS = [
    ("tion", ["SH", "AH0", "N"]), ("ch", ["CH"]), ("sh", ["SH"]), ("th", ["TH"]),
    ("ph", ["F"]), ("ng", ["NG"]), ("qu", ["K", "W"]), ("ee", ["IY1"]), ("oo", ["UW1"]),
    ("ea", ["IY1"]), ("ai", ["EY1"]), ("ay", ["EY1"]), ("oa", ["OW1"]), ("ou", ["AW1"]),
]
OOV_MONO = {
    "a": ["AE1"], "b": ["B"], "c": ["K"], "d": ["D"], "e": ["EH1"], "f": ["F"],
    "g": ["G"], "h": ["HH"], "i": ["IH1"], "j": ["JH"], "k": ["K"], "l": ["L"],
    "m": ["M"], "n": ["N"], "o": ["AA1"], "p": ["P"], "q": ["K"], "r": ["R"],
    "s": ["S"], "t": ["T"], "u": ["AH1"], "v": ["V"], "w": ["W"], "x": ["K", "S"],
    "y": ["Y"], "z": ["Z"],
}

HI_DIGITS_WORDS = ["शून्य", "एक", "दो", "तीन", "चार", "पाँच", "छह", "सात", "आठ", "नौ"]
MR_DIGITS_WORDS = ["शून्य", "एक", "दोन", "तीन", "चार", "पाच", "सहा", "सात", "आठ", "नऊ"]
EN_DIGITS_WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]


def normalize_text_v1(text: str, lang: str = "en") -> str:
    """Normalizes currency, symbols, Devanagari digits, and numbers cleanly without external deps."""
    text = text.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    text = text.translate(DEVA_DIGITS)
    text = text.replace("₹", " rupees " if lang in ("en", "en_in", "hinglish") else (" रुपये " if lang == "hi" else " रुपये "))
    text = text.replace("%", " percent " if lang in ("en", "en_in", "hinglish") else " प्रतिशत ")
    text = re.sub(r"(?<=\d),(?=\d{2,3})", "", text)

    def _num_repl(m):
        s = m.group(0)
        if lang in ("en", "en_in", "hinglish"):
            try:
                from num2words import num2words
                return " " + num2words(float(s) if "." in s else int(s)) + " "
            except Exception:
                pass
            words = EN_DIGITS_WORDS
            pt = "point"
        elif lang == "mr":
            words = MR_DIGITS_WORDS
            pt = "दशांश"
        else:
            words = HI_DIGITS_WORDS
            pt = "दशमलव"
        out = []
        for ch in s:
            if ch == ".":
                out.append(pt)
            elif ch.isdigit():
                out.append(words[int(ch)])
        return " " + " ".join(out) + " "

    return re.sub(r"\d+(?:\.\d+)?", _num_repl, text)


def _roman_indic_g2p(word: str) -> list[str]:
    seq, i = [], 0
    while i < len(word):
        hit = False
        for pat, phs in ROMAN_INDIC_RULES:
            if word.startswith(pat, i):
                seq.extend(phs)
                i += len(pat)
                hit = True
                break
        if not hit:
            i += 1
    return seq or ["AH"]


_LETTER_PHONES = {
    "a": ["EY"], "b": ["B", "IY"], "c": ["S", "IY"], "d": ["D", "IY"], "e": ["IY"],
    "f": ["EH", "F"], "g": ["JH", "IY"], "h": ["EY", "CH"], "i": ["AY"], "j": ["JH", "EY"],
    "k": ["K", "EY"], "l": ["EH", "L"], "m": ["EH", "M"], "n": ["EH", "N"], "o": ["OW"],
    "p": ["P", "IY"], "q": ["K", "Y", "UW"], "r": ["AA", "R"], "s": ["EH", "S"], "t": ["T", "IY"],
    "u": ["Y", "UW"], "v": ["V", "IY"], "w": ["D", "AH", "B", "AH", "L", "Y", "UW"],
    "x": ["EH", "K", "S"], "y": ["W", "AY"], "z": ["Z", "IY"],
}
_SPECIAL_TECH = {
    "ai": ["EY2", "AY1"],
    "chatgpt": ["CH", "AE1", "T", "JH", "IY2", "P", "IY2", "T", "IY1"],
    "onnx": ["AA1", "N", "IH0", "K", "S"],
}


def _acronym_to_phones(word: str) -> list[str]:
    seq = []
    letters = word.lower()
    for idx, ch in enumerate(letters):
        phs = _LETTER_PHONES.get(ch, [])
        stress = "1" if idx == len(letters) - 1 else "2"
        for p in phs:
            seq.append(f"{p}{stress}" if p in VOWEL_SET else p)
    return seq or ["AH0"]


def _english_oov_g2p(word: str) -> list[str]:
    seq, i = [], 0
    while i < len(word):
        hit = False
        for dg, phs in OOV_DIGRAPHS:
            if word.startswith(dg, i):
                seq.extend(phs); i += len(dg); hit = True; break
        if not hit:
            seq.extend(OOV_MONO.get(word[i], [])); i += 1
    return seq or ["AH0"]


def _has_devanagari(s: str) -> bool:
    return any("\u0900" <= ch <= "\u097f" for ch in s)


def text_to_tokens_v1(text: str, lang: str = "en", cmu: dict | None = None, gru_predict=None) -> np.ndarray:
    """Tokenizes EN / EN-IN / HI / MR / Hinglish text into (N, 4) int64 [phone, stress, bound, punct]."""
    norm = normalize_text_v1(text, lang=lang)
    # Devanagari range excludes danda (U+0964/U+0965) so sentence ends become punctuation tokens
    parts = re.findall(r"<breath>|[\u0900-\u0963\u0966-\u097f]+|[a-zA-Z]+(?:'[a-zA-Z]+)*|[,;:.!?।॥]", norm)
    toks = [(0, 0, 0, 0)]

    for w in parts:
        if w.lower() == "<breath>":
            toks.append((PHONE_TO_ID_V1["BR"], 0, 0, 0))
            continue
        if w in PUNCT_MAP:
            p, st, bd, _ = toks[-1]
            toks[-1] = (p, st, bd, PUNCT_MAP[w])
            if p != 0:
                toks.append((0, 0, 0, PUNCT_MAP[w]))
            continue

        if _has_devanagari(w):
            seq = devanagari_word_to_phones(w, lang="mr" if lang == "mr" else "hi")
            if lang == "mr":
                seq = marathi_v1.apply(w, seq)
            is_indic = True
        else:
            wl = w.lower()
            is_indic = False
            if wl in _SPECIAL_TECH and (wl != "ai" or w == "AI"):
                seq = _SPECIAL_TECH[wl]
            elif lang in ("hi", "mr", "hinglish") and wl in HINGLISH_LEXICON:
                seq = HINGLISH_LEXICON[wl]
                is_indic = True
            elif lang == "en_in" and wl in HINGLISH_LEXICON and (cmu is None or wl not in cmu):
                seq = HINGLISH_LEXICON[wl]
                is_indic = True
            elif cmu is not None and wl in cmu:
                seq = cmu[wl][0]
            elif 2 <= len(w) <= 5 and w.isupper() and w.isalpha():
                seq = _acronym_to_phones(w)
            elif lang in ("hi", "mr", "hinglish"):
                seq = _roman_indic_g2p(wl)
                is_indic = True
            elif gru_predict is not None:
                seq = [s for s in gru_predict(wl) if isinstance(s, str)]
            else:
                seq = _english_oov_g2p(wl)

        for j, sym in enumerate(seq):
            if is_indic:
                pid = PHONE_TO_ID_V1.get(sym, 0)
                st = 1 if sym in VOWEL_SET else 0
            else:
                st_digit = int(sym[-1]) if sym[-1].isdigit() else None
                pid = PHONE_TO_ID_V1.get(sym.rstrip("012"), 0)
                st = 0 if st_digit is None else 1 + st_digit
            bd = int(j == 0) + 2 * int(j == len(seq) - 1)
            toks.append((pid, st, bd, 0))

    if toks[-1][0] != 0:
        toks.append((0, 0, 0, 2))
    return np.asarray(toks, dtype=np.int64)
