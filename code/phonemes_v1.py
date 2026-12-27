"""ShunyaVoice v1 — Expanded Phoneme Inventory (79 tokens) & Language/Source IDs.

Indices 0..40 are 100% identical to ShunyaVoice v0 (models_v5.py) so `p_emb.weight[:41]`
copies verbatim from `aco_last.pt` without disturbing English intelligibility.
Indices 41..78 add 38 Indic phonetic tokens (Hindi, Marathi, Indian English, Hinglish)
with acoustic-neighbor initialization mappings from v0 English phones.
"""

# Exact v0 phoneme list (indices 0..40) — DO NOT REORDER
PHONES_V0 = [
    "pau", "AA", "AE", "AH", "AO", "AW", "AY", "B", "CH", "D", "DH", "EH", "ER", "EY",
    "F", "G", "HH", "IH", "IY", "JH", "K", "L", "M", "N", "NG", "OW", "OY", "P", "R",
    "S", "SH", "T", "TH", "UH", "UW", "V", "W", "Y", "Z", "ZH", "BR",
]

# 38 Indic phonetic tokens appended at indices 41..78
INDIC_PHONES = [
    # Retroflex stops & flaps (7): ट, ठ, ड, ढ, ण, ड़, ढ़
    "TT", "TTH", "DD", "DDH", "NN", "RR", "RRH",
    # Dental stops (4): त, थ, द, ध
    "TD", "TDH", "DD_D", "DDH_D",
    # Aspirated velar/palatal/labial stops (6): ख, घ, छ, झ, फ, भ
    "KH", "GH", "CHH", "JHH", "PH", "BH",
    # Marathi & Indic consonants (6): ळ, alveolar च/ज, ष, ख़, ग़
    "LL", "TS", "DZ", "SHH", "KH_U", "GH_U",
    # Pure Indic vowels (8): आ, ई, ऊ, ए, ओ, ऐ, औ, ऋ
    "AA_L", "II_L", "UU_L", "EE", "OO", "AE_I", "AU_I", "RI_V",
    # Nasalized vowels (7): अँ, आँ, ईं, ऊँ, एँ, ओं, ऐं
    "AH_N", "AA_N", "II_N", "UU_N", "EE_N", "OO_N", "AE_N",
]

PHONES_V1 = PHONES_V0 + INDIC_PHONES
PHONE_TO_ID_V1 = {p: i for i, p in enumerate(PHONES_V1)}
N_PHONES_V0 = len(PHONES_V0)  # 41
N_PHONES_V1 = len(PHONES_V1)  # 79

# Acoustic-neighbor initialization weights from v0 ARPAbet phones -> new Indic phones.
# Prevents random-init MAS alignment drift at the start of Stage 1 fine-tuning.
INDIC_INIT_MAP = {
    # Retroflex stops & flaps
    "TT": [("T", 1.0)],
    "TTH": [("T", 0.7), ("HH", 0.3)],
    "DD": [("D", 1.0)],
    "DDH": [("D", 0.7), ("HH", 0.3)],
    "NN": [("N", 0.85), ("R", 0.15)],
    "RR": [("R", 0.7), ("D", 0.3)],
    "RRH": [("R", 0.55), ("D", 0.2), ("HH", 0.25)],
    # Dental stops
    "TD": [("T", 0.75), ("TH", 0.25)],
    "TDH": [("TH", 0.6), ("T", 0.2), ("HH", 0.2)],
    "DD_D": [("D", 0.75), ("DH", 0.25)],
    "DDH_D": [("DH", 0.55), ("D", 0.25), ("HH", 0.2)],
    # Aspirated stops
    "KH": [("K", 0.7), ("HH", 0.3)],
    "GH": [("G", 0.7), ("HH", 0.3)],
    "CHH": [("CH", 0.7), ("HH", 0.3)],
    "JHH": [("JH", 0.7), ("HH", 0.3)],
    "PH": [("P", 0.7), ("HH", 0.3)],
    "BH": [("B", 0.7), ("HH", 0.3)],
    # Marathi & Indic consonants
    "LL": [("L", 0.8), ("R", 0.2)],
    "TS": [("T", 0.5), ("S", 0.5)],
    "DZ": [("D", 0.5), ("Z", 0.5)],
    "SHH": [("SH", 0.85), ("R", 0.15)],
    "KH_U": [("K", 0.5), ("HH", 0.5)],
    "GH_U": [("G", 0.6), ("HH", 0.4)],
    # Pure Indic vowels
    "AA_L": [("AA", 1.0)],
    "II_L": [("IY", 1.0)],
    "UU_L": [("UW", 1.0)],
    "EE": [("EY", 0.75), ("EH", 0.25)],
    "OO": [("OW", 0.8), ("AO", 0.2)],
    "AE_I": [("AE", 0.7), ("EH", 0.3)],
    "AU_I": [("AO", 0.65), ("AW", 0.35)],
    "RI_V": [("R", 0.55), ("IH", 0.45)],
    # Nasalized vowels
    "AH_N": [("AH", 0.72), ("NG", 0.28)],
    "AA_N": [("AA", 0.72), ("NG", 0.28)],
    "II_N": [("IY", 0.72), ("NG", 0.28)],
    "UU_N": [("UW", 0.72), ("NG", 0.28)],
    "EE_N": [("EY", 0.72), ("NG", 0.28)],
    "OO_N": [("OW", 0.72), ("NG", 0.28)],
    "AE_N": [("AE", 0.72), ("NG", 0.28)],
}

# Language conditioning IDs (lang_emb is zero-initialized so en=0 matches v0 bit-for-bit at step 0)
LANG_MAP = {
    "en": 0,
    "en_us": 0,
    "en_in": 1,
    "hi": 2,
    "mr": 3,
    "hinglish": 4,
    "uncond": 5,
}
N_LANG = 8

# Corpus source IDs (0..4 identical to v0; 5..15 reserved for Indic & Hinglish corpora)
SRC_MAP_V1 = {
    "hifi_tts": 0,
    "libritts_r": 1,
    "vctk": 2,
    "cremad": 3,
    "uncond": 4,
    "rasa_hi": 5,
    "rasa_mr": 6,
    "rasa_en_in": 7,
    "syspin_hi": 8,
    "syspin_mr": 9,
    "indictts_hi": 10,
    "indictts_mr": 11,
    "hinglish": 12,
}
N_SRC_V0 = 5
N_SRC_V1 = 16
MAX_SPK_V0 = 1024
MAX_SPK_V1 = 2048
