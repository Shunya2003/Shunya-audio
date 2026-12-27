"""ShunyaVoice: type a sentence, get a sound file. Hindi, Marathi and English, male and female, no graphics card needed.

  python3 shunya.py "नमस्ते! आप कैसे हैं?" --lang hi --voice female --out hello.wav
  python3 shunya.py --file story.txt --lang mr --voice male --out story.wav

Moods work too: "[happy] We did it! [sad] But it is over now."
"""
import argparse
import json
import os
import re
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
if os.path.isdir(os.path.join(HERE, "code")):
    sys.path.insert(0, os.path.join(HERE, "code"))
import quick_test_v1 as Q  # noqa: E402

SR = 24000


def split(text, limit=140):
    """Sentences; very long ones are cut at commas or spaces, because the voice learned from clips of a few seconds."""
    out = []
    for s in re.findall(r"[^।॥!?.\n]+(?:[।॥!?.]+|\n|$)", re.sub(r"(?<=\d)\.(?=\d)", "\u0001", text)):
        s = s.replace("\u0001", ".").strip()
        while len(s) > limit:
            k = max(s.rfind(c, 30, limit) for c in ",;:—"); k = k if k > 0 else s.rfind(" ", 30, limit)
            if k <= 0:
                break
            out.append(s[:k + 1].strip()); s = s[k + 1:].strip()
        if re.search(r"\w", s):
            out.append(s)
    return out


def brighten(x, points, amount):
    if not amount or len(x) < 2:
        return x
    n = len(x) + 4096; f = np.fft.rfftfreq(n, 1 / SR); hz, db = points
    return np.fft.irfft(np.fft.rfft(x, n) * 10 ** (np.interp(f, hz, db) * amount / 20), n)[:len(x)].astype(np.float32)


class Shunya:
    def __init__(self, folder=HERE, english="wider", device="cpu", hf_repo="Shunya2003/ShunyaVoice-v1"):
        p = lambda n: os.path.join(folder, n)
        if hf_repo and not os.path.exists(p("voice.pt")):
            from huggingface_hub import hf_hub_download
            for fn in ("voice.pt", "vocoder.pt", "melody.pt"):
                if not os.path.exists(p(fn)):
                    hf_hub_download(repo_id=hf_repo, filename=fn, local_dir=folder)
        self.set = json.load(open(p("settings.json")))
        self.english = english
        best = {k: dict(v) for k, v in self.set["speak"].items()}
        en_cfg = self.set["english"].get(english, {})
        best["en"] = dict(en_cfg["female"] if "female" in en_cfg else en_cfg)
        mel = p("melody.pt") if os.path.exists(p("melody.pt")) else None
        if not mel:
            best = {k: {a: b for a, b in v.items() if a != "temp"} for k, v in best.items()}
        self.v = Q.Voice(p("voice.pt"), p("vocoder.pt"), json.load(open(p("anchors.json"))), dev=torch.device(device), prosody=mel, best=best)
        self._orig_voc = self.v.vocode
        self._smooth_lang = False
        def _maybe_smooth_voc(mel_in, f0, gender=0.0, depth=0.0):
            if self._smooth_lang:
                from scipy.ndimage import gaussian_filter1d
                f0 = np.asarray(f0, np.float32).copy()
                idx = np.where(f0 > 0)[0]
                if len(idx) > 5:
                    for seg in np.split(idx, np.where(np.diff(idx) > 1)[0] + 1):
                        if len(seg) >= 5:
                            f0[seg] = gaussian_filter1d(f0[seg], sigma=1.2)
            return self._orig_voc(mel_in, f0, gender, depth)
        self.v.vocode = _maybe_smooth_voc

    def say(self, text, lang="hi", voice="female", bright=1.0, fast=False):
        assert lang in ("hi", "mr", "en") and voice in ("female", "male"), "lang: hi, mr or en; voice: female or male"
        self.v.steps = 8 if fast else 12
        self._smooth_lang = lang in ("hi", "mr")
        if lang == "en":
            en_cfg = self.set["english"].get(self.english, {})
            if voice in en_cfg:
                self.v.best["en"] = dict(en_cfg[voice])
            else:
                self.v.best["en"] = dict(en_cfg)
        vt = self.set.get("voice_tune", {}).get(lang, {}).get(voice, {})
        spd, pit = vt.get("speed", 1.0), vt.get("pitch", 0.0)
        if "[" in text or "<" in text:
            w = self.v.script(text, lang, voice, voice_tune=self.set.get("voice_tune", {}).get(lang))
        else:
            parts, fade = [], np.linspace(0, 1, 240, dtype=np.float32); lines = split(text); assert lines, "There is nothing to say"
            for i, s in enumerate(lines):
                x = self.v.say(s, lang, voice, speed=spd, pitch=pit).astype(np.float32); x[:240] *= fade; x[-240:] *= fade[::-1]
                parts += [x] + ([np.zeros(int((0.22 if re.search(r"[।॥!?.]$", s) else 0.05) * SR), np.float32)] if i < len(lines) - 1 else [])
            w = np.concatenate(parts)
        w = brighten(np.asarray(w, np.float32), self.set["bright"][lang][voice], bright)
        on = np.abs(w) > 0.02
        if on.any():
            w = w * min(0.095 / np.sqrt((w[on] ** 2).mean()), 0.95 / np.abs(w).max())
        assert np.isfinite(w).all(), "Something went wrong with this sentence"
        return w


def save(path, w):
    from scipy.io import wavfile
    wavfile.write(path, SR, (np.clip(w, -1, 1) * 32767).astype(np.int16))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="ShunyaVoice")
    ap.add_argument("text", nargs="?"); ap.add_argument("--file"); ap.add_argument("--lang", default="hi", choices=["hi", "mr", "en"])
    ap.add_argument("--voice", default="female", choices=["female", "male"]); ap.add_argument("--out", default="shunya.wav")
    ap.add_argument("--bright", type=float, default=1.0, help="crispness: 0 = off, 1 = normal, 1.5 = more")
    ap.add_argument("--english", default="wider", choices=["old", "lively", "wider"], help="how much the English melody moves")
    ap.add_argument("--fast", action="store_true", help="about a third quicker, may sound a little rougher")
    a = ap.parse_args(); text = open(a.file, encoding="utf-8").read() if a.file else a.text
    if not text or not text.strip():
        ap.error('write a sentence, for example: python3 shunya.py "नमस्ते!" --lang hi')
    s = Shunya(english=a.english); t = time.time(); w = s.say(text, a.lang, a.voice, a.bright, a.fast)
    save(a.out, w); print(f"Saved {a.out} ({len(w) / SR:.1f} s of speech, made in {time.time() - t:.1f} s)")
