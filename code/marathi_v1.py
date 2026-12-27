"""ShunyaVoice v1 - Marathi च / ज: "ts, dz" (चार, जर) or "ch, j" (चित्र, जीवन).

Spelling does not show the difference. marathi_ch_j_words.csv (word, sounds) is checked first, so a wrong
word is fixed by editing that file; other words follow the common beginnings and endings below.
Anything unknown keeps ch / j.
"""
import csv
import os
import re

HALANT = "\u094d"
CSV = os.path.join(os.path.dirname(os.path.abspath(__file__)), "marathi_ch_j_words.csv")
SOUNDS = {"ts": "TS", "dz": "DZ", "ch": "CH", "j": "JH"}
# Beginnings of everyday words that have ts / dz
STEMS = ("चार", "चाल", "चांग", "चौ", "चोवीस", "चोर", "चव", "चल", "चाळ", "चुक", "चूक", "चाव", "चाक", "चाख", "चाट", "चाप", "चढ", "चमच",
         "जर", "जरा", "जरी", "जा", "जो", "जोर", "जवळ", "जण", "जणू", "जुन", "जुळ", "जोड", "जग", "जड", "जबाबदार", "जबरदस्त",
         "जमी", "जमल", "जमत", "जपू", "जखम")
# ...except these, borrowed from Sanskrit, Persian or English
NOT_STEMS = ("चारित्र्य", "चार्ज", "चार्ट", "चालुक्य", "जागतिक", "जाती", "जाहिर", "जानेवारी", "जॉ", "जर्मन", "जर्सी", "जरूर",
             "जोधपूर", "जोसेफ", "जगन्नाथ", "जगदीश", "जपान", "जार्ज")
INSIDE = ("पाच", "उंच", "खर्च", "आज", "रोज", "अजून", "आवाज", "गरज", "मजा", "मजे", "समज", "नजर", "वजन", "बाज", "हजार", "गजर", "वाज", "राजा",
          "राजवा", "साजर", "कर्ज", "अर्ज", "दर्जा", "नाराज", "अडच", "बचत", "वाच", "नाच", "पोच", "पोहोच", "सुच", "मोज", "भाज", "माज")


def _letters(word):
    """Positions of च / ज that are real ch / j letters (not ज्ञ, not ज़)."""
    return [i for i, c in enumerate(word) if c in "चज" and word[i + 1:i + 3] != HALANT + "ञ" and word[i + 1:i + 2] != "\u093c"]


def _front(word, i):
    """True if the letter is followed by i, e, y or another front sound, where Marathi always says ch / j."""
    return word[i + 1:i + 2] in tuple("िीेैॅॲ") or word[i + 1:i + 3] == HALANT + "य"


def guess(word):
    pos, out = _letters(word), []
    for i in pos:
        c, soft = word[i], {"च": "ch", "ज": "j"}[word[i]]
        hard = {"च": "ts", "ज": "dz"}[c]
        rest = word[i + 1:]
        ok = False
        if not _front(word, i):
            ok = (i == 0 and word.startswith(STEMS) and not word.startswith(NOT_STEMS)) \
                or any(m.start() <= i < m.end() for s in INSIDE for m in re.finditer(s, word)) \
                or (c == "च" and i > 0 and rest in ("", "ा", "ं", "ंय"))   # -चा, -चं endings and "-च" (only)
        out.append(hard if ok else soft)
    return out


def load(path=CSV):
    table = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8-sig", newline="") as f:
            for row in csv.reader(f):
                if len(row) < 2 or not _letters(row[0]):
                    continue
                s = re.findall(r"[a-z]+", row[1].lower())
                if not s:
                    continue
                want = [("ts", "ch") if row[0][i] == "च" else ("dz", "j") for i in _letters(row[0])]
                if len(s) != len(want) or any(x not in w for x, w in zip(s, want)):
                    raise ValueError(f"{os.path.basename(path)}: '{row[0]}' needs {len(want)} sound(s), ts/ch for च and dz/j for ज, but has '{row[1]}'")
                table[row[0]] = s
    return table


_TABLE = None


def apply(word, phones):
    """Swaps CH/JH for TS/DZ in a word's phones where Marathi says ts/dz."""
    global _TABLE
    if "च" not in word and "ज" not in word:
        return phones
    if _TABLE is None:
        _TABLE = load()
    snd = _TABLE.get(word) or guess(word)
    at = [k for k, p in enumerate(phones) if p in ("CH", "JH")]
    if len(at) != len(snd):
        return phones
    out = list(phones)
    for k, s in zip(at, snd):
        out[k] = SOUNDS[s]
    return out
