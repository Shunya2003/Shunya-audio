"""ShunyaVoice v1 - small real-voice test for Hindi + Marathi + English (run from the Colab test notebook).

  prepare : pick a small balanced set (emotional clips first) and unpack only those features
  train   : short fine-tune from v0, scoring held-out clips before/after
  polish  : stage 2 sharpening (less robotic, crisper sounds)
  samples : real speaker vs model, emotions, and script tags -> wavs + report.json
"""
import argparse
import csv
import json
import os
import random
import re
import tarfile
import time
from collections import Counter, defaultdict

import numpy as np
import torch
from scipy.fftpack import dct
from scipy.io import wavfile

import train_v1 as T
from g2p_v1 import text_to_tokens_v1
from models_v1 import SR, AcousticFlowV1, Vocos37V5, load_v0_into_v1, sway_dt_schedule
from phonemes_v1 import LANG_MAP, MAX_SPK_V0, PHONE_TO_ID_V1
from g2p_v1 import VOWEL_SET
from tags_v1 import parse_script

LANGS = ("hi", "mr", "en")
INDIC = ("hi", "mr")
VOWEL_IDS = {PHONE_TO_ID_V1[p] for p in VOWEL_SET if p in PHONE_TO_ID_V1}


def read_jsonl(p):
    with open(p) as f:
        return [json.loads(l) for l in f if l.strip()]


def unpack(tar, need, data):
    """One streaming pass over a tar, saving only the feature files in `need` (feats/<uid>.npz)."""
    got = set()
    with tarfile.open(tar, "r|") as tf:
        for m in tf:
            name = "feats/" + os.path.basename(m.name)
            if name in need and name not in got and m.isfile():
                dst = os.path.join(data, name)
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                with open(dst, "wb") as f:
                    f.write(tf.extractfile(m).read())
                got.add(name)
                if len(got) == len(need):
                    break
    return got


def pick_english(a, rng):
    """Main v0 English voices + acted emotional clips (CREMA-D), limited to clips that have v0 timings."""
    durs = {os.path.splitext(os.path.basename(str(k)))[0] for k in np.load(os.path.join(a.v0, "aco_durs.npz"))["key"]}
    rows = []
    for r in read_jsonl(os.path.join(a.v0, "merged_lists", "train.jsonl")):
        uid = os.path.splitext(os.path.basename(r["feat"]))[0]
        if uid in durs and r["n_frames"] <= 600:
            r.update(uid=uid, feat_rel=f"feats/{uid}.npz", lang="en", is_16k=1.0 if r.get("source") == "cremad" else 0.0)
            rows.append(r)
    rng.shuffle(rows)
    act = [r for r in rows if r.get("source") == "cremad"]
    groups = defaultdict(list)
    for r in act:
        groups[r["emotion"], r["gender"]].append(r)
    act = [r for g in groups.values() for r in g[:max(1, a.per_lang // 2 // len(groups))]]
    main = [r for r in rows if r.get("source") == "hifi_tts"] or [r for r in rows if r.get("source") != "cremad"]
    n_val = min(24, len(main) // 5)
    val, tr = main[:n_val], act + main[n_val:n_val + a.per_lang - len(act)]
    got = unpack(os.path.join(a.v0, "aco_ready.tar"), {r["feat_rel"] for r in tr + val}, a.data)
    tr, val = ([r for r in x if r["feat_rel"] in got] for x in (tr, val))
    assert tr and val, "No English clips with features and timings were found"
    if not any(r["emotion"] != "NEU" for r in tr):
        print("NOTE: no acted English clips found; English will borrow its emotions from Hindi and Marathi")
    return tr, val


def prepare(a):
    rng, rows = random.Random(42), read_jsonl(os.path.join(a.src, "train_v1.jsonl"))
    tr, va = [], []
    for lang in INDIC:
        x = [r for r in rows if r["lang"] == lang and str(r.get("source", "")).startswith("rasa") and r["n_frames"] <= 600]
        rng.shuffle(x)
        neu, emo = [r for r in x if r["emotion"] == "NEU"], [r for r in x if r["emotion"] != "NEU"]
        n_val = min(24, len(neu) // 5)
        val, neu = neu[:n_val], neu[n_val:]
        emo = emo[:a.per_lang // 2]
        va += val
        tr += emo + neu[:a.per_lang - len(emo)]
    need = {r["feat_rel"] for r in tr + va}
    assert need, "No Rasa Hindi/Marathi clips found in train_v1.jsonl"
    os.makedirs(a.data, exist_ok=True)
    got = unpack(os.path.join(a.src, "v1_feats_ready.tar"), need, a.data)
    assert len(got) == len(need), f"Only {len(got)} of {len(need)} feature files found in the tar"
    for n, x in (("train", tr), ("val", va)):  # these need the aligner; English already has timings
        with open(os.path.join(a.data, f"indic_{n}.jsonl"), "w") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in x)
    if a.v0:
        en_tr, en_va = pick_english(a, rng)
        tr += en_tr; va += en_va
    for n, x in (("train", tr), ("val", va)):
        with open(os.path.join(a.data, f"{n}_v1.jsonl"), "w") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in x)
        print(n, len(x), {l: dict(Counter(r["emotion"] for r in x if r["lang"] == l)) for l in LANGS})
    # Marathi words with च/ज, most common first, for the user to mark as ts/dz or ch/j
    c = Counter(w for r in rows if r["lang"] == "mr" for w in re.findall(r"[\u0900-\u0963\u0966-\u097f]+", r["text"]) if "च" in w or "ज" in w)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "marathi_ch_j_words.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f); w.writerow(["word", "count", "sound (write: ts, dz, ch or j)"])
        w.writerows([k, n, ""] for k, n in c.most_common(300))


class SoundScorer:
    """Share of intended sounds recognisable in a mel, using phoneme models fitted on real training clips."""

    def __init__(self, ds, lang):
        X, Y = [], []
        ok = [i for i in range(len(ds)) if ds.rows[i]["lang"] == lang and ds.rows[i].get("source") != "cremad"]
        for i in np.random.default_rng(0).permutation(ok)[:4000]:
            x = ds[i]; X.append(self.feat(x["mel"])); Y.append(np.repeat(x["toks"][:, 0], x["durs"]))
        X, Y = np.concatenate(X), np.concatenate(Y)
        self.ph = [p for p in np.unique(Y) if p != 0 and (Y == p).sum() >= 60]
        self.mu = np.stack([X[Y == p].mean(0) for p in self.ph])
        cov = np.cov(np.concatenate([X[Y == p] - X[Y == p].mean(0) for p in self.ph]).T)
        self.prec = np.linalg.inv(cov + 1e-3 * np.eye(len(cov)))

    @staticmethod
    def feat(mel):
        c = dct(mel, axis=0, norm="ortho")[1:20].T
        c = c - c.mean(0)
        return np.c_[c, 2 * np.gradient(c, axis=0)]

    def __call__(self, mels, items):
        hit = []
        for mel, x in zip(mels, items):
            f, e = self.feat(mel), np.cumsum(x["durs"])
            for p, s, t in zip(x["toks"][:, 0], e - x["durs"], e):
                if p in self.ph:
                    z = f[s:t].mean(0) - self.mu
                    hit.append(p in [self.ph[k] for k in np.argsort(np.einsum("ij,jk,ik->i", z, self.prec, z))[:3]])
        return float(np.mean(hit))


@torch.no_grad()
def render_known_timing(aco, items, dev):
    """Model output on held-out clips using the real clip's timing. Returns [(mel, f0), ...]."""
    aco.eval(); out = []
    for k in range(0, len(items), 8):
        ph, st, bd, pu, du, il, ol, pm, fm, _, _, _, g, d, emo, spk, src, lang, _ = [t.to(dev) for t in T.collate_v1(items[k:k + 8])]
        e, _, _, _, fc = aco.encode(ph, st, bd, pu, g, d, emo, spk, src, lang, pm)
        ee = e.new_zeros(e.shape[0], fm.shape[1], aco.dim)
        for b in range(e.shape[0]):
            r = torch.repeat_interleave(e[b, :il[b]], du[b, :il[b]], dim=0); ee[b, :len(r)] = r
        lf, v, en = aco.predict_prosody(ee, fc, g, d, fm)
        z = 0.68 * torch.randn(ee.shape[0], 80, ee.shape[1], generator=torch.Generator().manual_seed(1)).to(dev)
        mel = aco.sample_mel(ee, lf, en, fc, z, steps=4 if aco.use_shortcut else 12, cfg_scale=1.55, mask=fm)
        f0 = torch.pow(2.0, lf) * (v > 0)
        out += [(mel[b, :, :ol[b]].cpu().numpy(), f0[b, :ol[b]].cpu().numpy()) for b in range(e.shape[0])]
    aco.train()
    return out


def load_sets(a):
    dm, cmu = T.load_durs_maps([p for p in a.durs.split(",") if p]), T._load_cmu()
    tr = T.AcoV1DS(os.path.join(a.data, "train_v1.jsonl"), cmu, data_dir=a.data, emo_upsample=3, durs_map=dm)
    va = T.AcoV1DS(os.path.join(a.data, "val_v1.jsonl"), cmu, data_dir=a.data, durs_map=dm)
    T.require_data(tr, va, a.bs)
    return tr, va


EMOTIONS = ("HAP", "SAD", "ANG", "FEA", "DIS", "SUR")


@torch.no_grad()
def build_styles(aco, ds, dev, min_clips=5):
    """Learns what each emotion sounds like from the real clips, per voice.

    The trainer lets the model read expression from the real recording, so at speaking time (no recording)
    it falls back to an average, neutral style. This stores the missing part for each voice and emotion:
    style = shift of the real style away from neutral;
    pitch (semitones) and rate (length factor) = what real speakers do minus what the model already does;
    spread = how much more the real melody rises and falls than the model's on the same sentences (1 = same).
    """
    aco.eval(); acc, neutral, where = defaultdict(list), defaultdict(list), defaultdict(list)
    first = {}
    for i, r in enumerate(ds.rows):
        first.setdefault(r["uid"], i)
    idx = list(first.values())
    name = lambda r: f"{r.get('lang', 'en')}_{'male' if r['gender'] else 'female'}"
    for k in range(0, len(idx), 16):
        _, _, _, _, _, _, _, _, fm, mel, f0, en, *_ = [t.to(dev) for t in T.collate_v1([ds[i] for i in idx[k:k + 16]])]
        fn = torch.where(f0 > 0, (torch.log2(f0.clamp(min=40.0)) - 7.3) / 0.5, torch.zeros_like(f0))
        mu = aco.ref_style((mel + 5.5) / 2.5, fn, en, fm)[0].float().cpu().numpy()
        for b, i in enumerate(idx[k:k + 16]):
            r, v = ds.rows[i], f0[b][f0[b] > 0].cpu().numpy()
            if len(v) > 8:
                acc[name(r), r.get("source"), r["emotion"]].append((mu[b], float(np.median(np.log2(v))), r["_toks"][:, 0], r["_durs"]))
                where[name(r), r.get("source"), r["emotion"]].append(i)
                if r["emotion"] == "NEU":
                    neutral[name(r), r.get("source")].append(i)

    def tempo(clips, base):  # speaking time (without pauses) compared with the same sounds in neutral speech
        x = [[(d, base[p]) for p, d in zip(ph, du) if p in base] for _, _, ph, du in clips]
        return float(np.mean([np.log(np.sum(c, 0)[0] / np.sum(c, 0)[1]) for c in x if c] or [0.0]))

    out, real, clips = {}, {}, {}
    for (voice, source, e), x in acc.items():
        n = acc.get((voice, source, "NEU"), [])
        if e == "NEU" or min(len(x), len(n)) < min_clips or len(x) < real.get((voice, e), (0,))[0]:
            continue
        by = defaultdict(list)
        for _, _, ph, du in n:
            for p, d in zip(ph, du):
                if p not in (0, PHONE_TO_ID_V1["BR"]):
                    by[int(p)].append(d)
        base = {p: np.mean(d) for p, d in by.items()}
        out.setdefault(voice, {})[e] = {"clips": len(x), "style": (np.mean([c[0] for c in x], 0) - np.mean([c[0] for c in n], 0)).tolist()}
        clips[voice, e] = where[voice, source, e][:24]
        real[voice, e] = (len(x), 12 * (np.mean([c[1] for c in x]) - np.mean([c[1] for c in n])), tempo(x, base) - tempo(n, base))
    for who in ("female", "male"):  # fill gaps with the average of the other languages
        for e in EMOTIONS:
            src = [f"{l}_{who}" for l in LANGS if (f"{l}_{who}", e) in real]
            for v in (f"{l}_{who}" for l in LANGS):
                if src and v not in src:
                    out.setdefault(v, {})[e] = {"clips": 0, "style": np.mean([out[s][e]["style"] for s in src], 0).tolist()}
                    real[v, e] = (0, *np.mean([real[s, e][1:] for s in src], 0))
    # what the model does by itself, on neutral sentences of the same voice
    for voice, q in out.items():
        rows = max((x for (v, _), x in neutral.items() if v == voice), key=len, default=[])[:16]
        for e, x in q.items():
            _, pitch, longer = real[voice, e]
            if rows:
                ph, st, bd, pu, du, il, _, pm, fm, _, _, _, g, d, emo, spk, src, lang, _ = [t.to(dev) for t in T.collate_v1([ds[i] for i in rows])]
                got = []
                for vec, add in ((emo, 0.0), (torch.tensor([T.emo_to_vec(e)] * len(rows), device=dev), torch.tensor(x["style"], device=dev, dtype=torch.float32))):
                    enc, ld, _, sty, fc = aco.encode(ph, st, bd, pu, g, d, vec, spk, src, lang, pm)
                    if not got:
                        neu_sty = sty
                    fc = torch.cat([fc[:, :64], neu_sty + add], -1)
                    ee = enc.new_zeros(len(rows), fm.shape[1], aco.dim)
                    for b in range(len(rows)):
                        z = torch.repeat_interleave(enc[b, :il[b]], du[b, :il[b]], dim=0); ee[b, :len(z)] = z
                    lf, vv, _ = aco.predict_prosody(ee, fc, g, d, fm)
                    said = pm & (ph != 0) & (ph != PHONE_TO_ID_V1["BR"])
                    got.append((lf, (vv > 0) & fm, float(ld[said].exp().sum().log())))
                on = got[0][1] & got[1][1]
                if on.any():
                    pitch -= 12 * float((got[1][0][on] - got[0][0][on]).mean())
                longer -= got[1][2] - got[0][2]
            x["pitch"], x["rate"] = float(np.clip(pitch, -5, 5)), float(np.exp(np.clip(longer, -0.35, 0.35)))
    # melody range: real against model, on the very same emotional sentences and timings
    wide = lambda t: float(torch.quantile(t, 0.9) - torch.quantile(t, 0.1))
    for (voice, e), rows in clips.items():
        ph, st, bd, pu, du, il, _, pm, fm, _, f0, _, g, d, emo, spk, src, lang, _ = [t.to(dev) for t in T.collate_v1([ds[i] for i in rows])]
        enc, _, _, _, fc = aco.encode(ph, st, bd, pu, g, d, emo, spk, src, lang, pm)
        neu = aco.encode(ph, st, bd, pu, g, d, torch.tensor([T.emo_to_vec("NEU")] * len(rows), device=dev), spk, src, lang, pm)[3]
        fc = torch.cat([fc[:, :64], neu + torch.tensor(out[voice][e]["style"], device=dev, dtype=torch.float32)], -1)
        ee = enc.new_zeros(len(rows), fm.shape[1], aco.dim)
        for b in range(len(rows)):
            z = torch.repeat_interleave(enc[b, :il[b]], du[b, :il[b]], dim=0); ee[b, :len(z)] = z
        lf, _, _ = aco.predict_prosody(ee, fc, g, d, fm)
        pairs = [(wide(torch.log2(f0[b][on])), wide(lf[b][on].float())) for b in range(len(rows)) for on in [(f0[b] > 0) & fm[b]] if on.sum() > 20]
        if pairs:
            m = np.median(pairs, 0)
            out[voice][e]["spread"] = float(np.clip(m[0] / max(m[1], 1e-3), 1.0, 1.6))
    for voice, q in out.items():
        for e, x in q.items():
            near = [out[v][e]["spread"] for v, k in clips if k == e and v.split("_")[1] == voice.split("_")[1] and "spread" in out[v][e]]
            x.setdefault("spread", float(np.mean(near)) if near else 1.0)
    aco.train()
    return out


def train(a):
    torch.manual_seed(0)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); amp = dev.type == "cuda"
    tr, va = load_sets(a)
    val = {l: [va[i] for i in range(len(va)) if va.rows[i]["lang"] == l] for l in LANGS}
    val = {l: x for l, x in val.items() if x}
    scorer = {l: SoundScorer(tr, l) for l in val}
    aco = AcousticFlowV1().to(dev); load_v0_into_v1(aco, a.v0_ckpt, device=dev)
    score = lambda: {l: round(scorer[l]([m for m, _ in render_known_timing(aco, x, dev)], x), 3) for l, x in val.items()}
    rep = {"real_speech": {l: round(scorer[l]([y["mel"] for y in x], x), 3) for l, x in val.items()}, "steps": {0: score()}}
    print("sounds recognised | real speech:", rep["real_speech"], "| before:", rep["steps"][0], flush=True)
    opt = T.make_diff_optimizer(aco, lr_new=3e-4, lr_base=1e-4)
    sc = torch.amp.GradScaler("cuda", enabled=amp)
    mask = torch.zeros(80, device=dev); mask[:68] = 1.0
    dl = torch.utils.data.DataLoader(tr, batch_sampler=T.BucketSampler(len(tr), a.bs), collate_fn=T.collate_v1, num_workers=a.workers)
    step, t0 = 0, time.time()
    while step < a.steps:
        for batch in dl:
            step += 1
            T.set_group_lrs(opt, step, a.steps, warmup=min(200, a.steps // 5 + 1))
            opt.zero_grad(set_to_none=True)
            loss, info = T._acoustic_step_core(aco, batch, dev, mask, amp, style_pred_p=0.5)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Loss is not a number at step {step}")
            sc.scale(loss).backward(); sc.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(aco.parameters(), 2.0)
            sc.step(opt); sc.update()
            if step % 100 == 0:
                print(f"step {step}/{a.steps} loss={loss.item():.3f} dur={info['dur'].item():.3f} ({time.time()-t0:.0f}s)", flush=True)
            if step % 500 == 0 or step == a.steps:
                rep["steps"][step] = score(); print("  sounds recognised:", rep["steps"][step], flush=True)
            if step >= a.steps:
                break
    styles = build_styles(aco, tr, dev)
    print("emotion clips used per voice (0 = borrowed):", {v: {e: x["clips"] for e, x in q.items()} for v, q in styles.items()})
    json.dump(styles, open(os.path.splitext(a.ckpt)[0] + "_styles.json", "w"))
    T.save_ck({"m": aco.state_dict(), "step": step, "use_shortcut": False}, a.ckpt)
    os.makedirs(a.out, exist_ok=True)
    json.dump(rep, open(os.path.join(a.out, "report.json"), "w"), indent=1)


# Clearest settings found with clarity_v1.py --tune (26 Dec: letters heard wrong 22% -> 16%). English was already clear, so it keeps the old ones.
BEST = {k: dict(temp=0.3, noise=0.4, guide=2.2) for k in ("hi", "mr")}


class Voice:
    def __init__(self, aco_ckpt, voc_ckpt, anchors, dev=None, styles=None, prosody=None, best=None):
        """prosody: a trained prosody_flow.pt gives livelier melody and timing.
        best: settings per language, such as BEST; languages not listed speak exactly as without prosody."""
        self.dev = dev or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ck = torch.load(aco_ckpt, map_location="cpu", weights_only=False)
        self.aco = AcousticFlowV1(use_shortcut=bool(ck.get("use_shortcut", False))).eval().to(self.dev)
        self.aco.load_state_dict(ck["m"])
        self.voc = Vocos37V5(max_spk=MAX_SPK_V0).eval().to(self.dev)
        self.voc.load_state_dict(torch.load(voc_ckpt, map_location="cpu", weights_only=False)["g"])
        self.anchors, self.cmu, self.styles = anchors, T._load_cmu(), styles
        if styles is None:
            p = os.path.splitext(aco_ckpt)[0] + "_styles.json"
            self.styles = json.load(open(p)) if os.path.exists(p) else {}
        self.noise, self.guide, self.steps, self.force = 0.68, 1.55, 12, None   # force: real timing / melody, for tests only
        self.pf = None
        if prosody:
            from prosody_flow_v1 import load_prosody
            self.pf = load_prosody(prosody, self.dev)
        self.best, self.trained, self.widen = best, self.pf, 1.0   # widen: stretches the melody around its middle

    def use_best(self, lang):
        b = self.best.get(lang)
        self.noise, self.guide = (b["noise"], b["guide"]) if b else (0.68, 1.55)
        self.widen = b.get("widen", 1.0) if b else 1.0
        self.pf = self.trained if b and b.get("temp") else None   # no temp: keep the first melody
        if self.pf:
            self.pf.temp.update(melody=b["temp"], timing=b["temp"])

    @torch.no_grad()
    def vocode(self, mel, f0, gender=0.0, depth=0.0):
        t = lambda x: torch.as_tensor(np.asarray(x, np.float32), device=self.dev)
        f = t(f0)[None]
        return self.voc(t(mel)[None], f, (f > 0).float(), t([[gender]]), t([[depth]]), t([[1, 0, 0, 0, 0, 0]]),
                        torch.zeros(1, dtype=torch.long, device=self.dev))[0].cpu().numpy()

    def say(self, text, lang, voice, emotion="NEU", speed=1.0, pitch=0.0, gain_db=0.0, strength=1.0, whisper=False, stammer=False, seed=42):
        return self.say_parts([dict(text=text, emotion=emotion, speed=speed, pitch=pitch, gain_db=gain_db, strength=strength,
                                    whisper=whisper, stammer=stammer)], lang, voice, seed)

    def tokens(self, parts, lang):
        """One token sequence for the whole sentence + which part each token belongs to + extra stammer pauses."""
        toks, own, stam = [], [], []
        for k, p in enumerate(parts):
            t = text_to_tokens_v1(p["text"], lang=lang, cmu=self.cmu)
            if k and t[0, 0] == 0:
                t = t[1:]
            if k < len(parts) - 1 and t[-1, 0] == 0 and t[-1, 3] == 0:
                t = t[:-1]
            brk = np.zeros(len(t), bool)
            if p.get("stammer"):  # "W-will": say the start of the first word up to its vowel, stop, then say it properly
                i0 = next(i for i, x in enumerate(t[:, 0]) if x not in (0, PHONE_TO_ID_V1["BR"]))
                i1 = next((i for i in range(i0, len(t)) if int(t[i, 0]) in VOWEL_IDS), i0) + 1
                stop = np.array([[0, 0, 0, 0]], t.dtype)
                bit = t[i0:i1].copy()
                t = np.concatenate([t[:i0], bit, stop, bit, stop, t[i0:]])
                brk = np.zeros(len(t), bool); brk[[i1, i1 + len(bit) + 1]] = True
            toks.append(t); own += [k] * len(t); stam.append(brk)
        return np.concatenate(toks), np.array(own), np.concatenate(stam)

    @torch.no_grad()
    def say_parts(self, parts, lang, voice, seed=42):
        """Speaks one sentence in one pass. Moods that change inside it are blended frame by frame."""
        if self.best is not None:
            self.use_best(lang)
        key = voice if "_" in voice else f"{lang}_{voice}"   # e.g. "mr_female" = that Marathi voice, in any language
        an = self.anchors.get(key) or self.anchors[voice.split("_")[-1]]
        tk, own, brk = self.tokens(parts, lang)
        f = lambda x: torch.tensor(np.asarray(x), dtype=torch.float32, device=self.dev)
        i = lambda x: torch.tensor(np.asarray(x), dtype=torch.long, device=self.dev)
        K = len(parts)
        cols = [i(np.repeat(tk[None, :, c], K, 0)) for c in range(4)]
        g, d = f([[float(an["gender"])]] * K), f([[float(an["depth"])]] * K)
        ids = [i([an["spk_id"]] * K), i([an.get("src_id", 0)] * K), i([LANG_MAP[lang]] * K)]
        enc, ld, _, _, fc = self.aco.encode(*cols, g, d, f([T.emo_to_vec(p["emotion"]) for p in parts]), *ids)
        neu = self.aco.encode(*cols, g, d, f([T.emo_to_vec("NEU")] * K), *ids)[3]
        speed, pitch = np.array([p["speed"] for p in parts], float), np.array([p["pitch"] for p in parts], float)
        spread = np.ones(K)
        for k, p in enumerate(parts):
            have, power = self.styles.get(key, {}), p["strength"]
            sty = have.get(p["emotion"])
            if p["emotion"] == "SUR" and not sty:  # no surprise recordings: a brighter, higher happy
                sty, power = have.get("HAP"), 1.2 * power
                pitch[k] += 2.5
            if sty:
                add = power - 1.0 if self.pf else power  # the trained melody already has the emotion: only add "very" / "slightly"
                speed[k] /= sty["rate"] ** add
                pitch[k] += sty.get("pitch", 0.0) * add
                spread[k] = float(np.clip(1.0 + (sty.get("spread", 1.0) - 1.0) * add, 0.6, 1.7))
                fc[k, 64:] = neu[k] + power * f(sty["style"])
        if self.pf:
            ld = self.pf.sample_log_dur(enc, fc, seed)
        N = np.arange(len(tk))
        raw = np.rint(np.exp(ld.float().cpu().numpy()[own, N]) / speed[own]).astype(np.int64)
        lo = np.where(tk[:, 0] == PHONE_TO_ID_V1["BR"], 8, np.where(tk[:, 0] == 0, 1, 2))
        lo = np.where((tk[:, 0] == 0) & (N > 0), np.where(tk[:, 3] == 1, 8, np.where(tk[:, 3] > 1, 11, lo)), lo)  # room to breathe: comma 85 ms, ! ? . 117 ms
        dur = np.clip(raw, lo, 70); dur[brk] = 9
        if self.force:
            assert len(self.force["dur"]) == len(tk), "the real timing belongs to another sentence"
            dur = np.asarray(self.force["dur"], np.int64)
        fo = np.repeat(own, dur); F = len(fo)
        ee = torch.repeat_interleave(enc[i(own), i(N)], i(dur), dim=0)[None].expand(K, -1, -1)
        # frame weights per part, cross-faded over ~0.2 s
        w = np.eye(K)[fo].T
        if K > 1:
            win = np.hanning(21)[1:-1]; pad = np.pad(w, ((0, 0), (9, 9)), mode="edge")
            w = np.stack([np.convolve(r, win / win.sum(), "valid") for r in pad])
        W = f(w)
        mix = lambda x: (x * W).sum(0, keepdim=True)
        lf, v, en = self.aco.predict_prosody(ee, fc, g, d)
        if self.pf:
            lf, en = (q.expand(K, -1) for q in self.pf.sample_melody(ee, fc, self.aco.base_log_f0(g, d), seed, mix=W, voice=key))
        own_v = [(v[k] > 0) & torch.as_tensor(fo == k, device=self.dev) for k in range(K)]  # centre on voiced sound only, or silence shifts the pitch
        mid = torch.stack([lf[k][o].mean() if o.any() else lf[k].mean() for k, o in enumerate(own_v)])[:, None]
        lf = mid + (lf - mid) * f(spread[:, None] * self.widen)
        lf = mix(lf) + mix(f(pitch[:, None] / 12.0).expand(-1, F))
        v, en = mix(v), mix(en)
        if self.force and "f0" in self.force:
            rf = f(self.force["f0"])[None]; lf = torch.where(rf > 0, torch.log2(rf.clamp(min=40.0)), lf); v = (rf > 0).to(v.dtype); en = f(self.force["en"])[None]
        x = f(self.noise * np.random.default_rng(seed).standard_normal((1, 80, F)))
        LF, EN, un = lf.expand(K, -1), en.expand(K, -1), self.aco.uncond_flow.expand(1, -1)
        fast = self.aco.use_shortcut  # stage 3 model: 4 steps, no second pass
        for t_mid, dt in sway_dt_schedule(4 if fast else self.steps, -1.0):
            vc = self.aco.flow_velocity(x.expand(K, -1, -1), f([[t_mid]] * K), ee, LF, EN, fc, dt_scalar=f([[dt]] * K) if fast else None)
            vc = (vc * W[:, None]).sum(0, keepdim=True)
            if fast:
                x = x + dt * vc; continue
            vu = self.aco.flow_velocity(x, f([[t_mid]]), ee[:1], lf, en, un)
            x = x + dt * (vu + self.guide * (vc - vu))
        mel = (x * 2.5 - 5.5)[0].cpu().numpy()
        f0 = (torch.pow(2.0, lf.clamp(5.2, 9.0)) * (v > 0))[0].cpu().numpy()
        self.last = {"pitch_hz": round(float(np.median(f0[f0 > 0])), 1) if (f0 > 0).any() else 0.0, "seconds": round(F * 256 / SR, 2)}
        wh = np.array([bool(p.get("whisper")) for p in parts])[fo]
        if wh.any():  # rough whisper: no pitch, no buzz between harmonics, little low end
            sm = np.stack([np.convolve(c, np.ones(7) / 7, "valid") for c in np.pad(mel, ((3, 3), (0, 0)), mode="edge").T], 1)
            tilt = -2.2 * np.clip(1 - np.arange(80) / 22.0, 0, 1)[:, None]
            mel = np.where(wh, sm + tilt, mel); f0 = np.where(wh, 0.0, f0)
        y = self.vocode(mel, f0, float(an["gender"]), float(an["depth"]))
        db = np.array([p["gain_db"] + (5.0 if p.get("whisper") else 0.0) for p in parts]) @ w
        return y * 10 ** (np.interp(np.arange(len(y)) / 256, np.arange(F) + 0.5, db) / 20)

    def script(self, script, lang, voice, voice_tune=None):
        """voice: "female" / "male", or a fixed voice such as "mr_female" that can speak every language."""
        base, _, who = voice.rpartition("_")
        out, fade = [], np.linspace(0, 1, 240, dtype=np.float32)
        for s in parse_script(script, who):
            if "pause" in s:
                out.append(np.zeros(int(s["pause"] * SR), np.float32)); continue
            sv = s["voice"]
            vt = (voice_tune or {}).get(sv, {})
            parts = [dict(p, speed=p["speed"] * vt.get("speed", 1.0), pitch=p["pitch"] + vt.get("pitch", 0.0)) for p in s["parts"]]
            w = self.say_parts(parts, lang, f"{base}_{sv}" if base else sv).astype(np.float32)
            w[:240] *= fade; w[-240:] *= fade[::-1]
            out.append(w)
        w = np.concatenate(out)
        return w * min(1.0, 0.95 / max(1e-5, float(np.abs(w).max())))


NEW_TEXT = {"hi": "नमस्ते! आज मौसम बहुत अच्छा है, चलो बाहर घूमने चलते हैं।",
            "mr": "नमस्कार! आज हवामान खूप छान आहे, चला बाहेर फिरायला जाऊया.",
            "en": "Hello! The weather is lovely today, let us go out for a walk."}
EMO_TEXT = {"hi": "मुझे अभी यह खबर मिली है।", "mr": "मला आत्ताच ही बातमी मिळाली आहे.", "en": "I just heard the news about it."}
MIDLINE = {
    "hi": "[sad] मुझे लगा सब खत्म हो गया... [breath] [very happy] लेकिन हमने कर दिखाया!",
    "mr": "[sad] मला वाटलं सगळं संपलं... [breath] [very happy] पण आपण करून दाखवलं!",
    "en": "[sad] I thought it was all over... [breath] [very happy] but we did it!",
}
MOOD_LINES = {
    "hi": "[worried] तुम कहाँ थे? [pause] [thoughtful] शायद तुम सही हो। [pause] [curious] यह क्या है? [pause] [confident] मैं कर लूँगा। [pause] [neutral] [whisper] किसी को मत बताना।",
    "mr": "[worried] तू कुठे होतास? [pause] [thoughtful] कदाचित तुझं बरोबर आहे. [pause] [curious] हे काय आहे? [pause] [confident] मी करेन. [pause] [neutral] [whisper] कोणाला सांगू नकोस.",
    "en": "[worried] Where were you? [pause] [thoughtful] Maybe you are right. [pause] [curious] What is this? [pause] [confident] I can do it. [pause] [neutral] [whisper] Do not tell anyone.",
}
# The proposal scene from the Seed TTS 3.0 video idea, in our own words. Laughs and gasps are left out: they need recordings.
SCENE = {
    "hi": """[male] [whisper] सुनो, ज़रा आँखें बंद करो।
[female] [normal] [worried] क्यों? क्या हुआ? [surprised] तुम आज अजीब लग रहे हो!
[male] [tender] याद है, हम पहली बार कब मिले थे? [pause] मुझे उसी दिन पता चल गया था।
[female] [embarrassed] सच में? जब मैंने तुम पर चाय गिरा दी थी?
[male] [thoughtful] हाँ, तभी। [breath] अब मैं तुम्हारे बिना एक दिन भी नहीं सोच सकता।
[female] [surprised] हे भगवान! क्या तुम...?
[male] [nervous] [stammering] मुझसे शादी करोगी?
[female] [tearful] हे भगवान... [very happy] हाँ! हाँ, हाँ, हाँ!
[male] [breath] [surprised] सच में?
[female] [happy] हाँ, पागल! [excited] इधर आओ!""",
    "mr": """[male] [whisper] ऐक ना, जरा डोळे मिट.
[female] [normal] [worried] का? काय झालं? [surprised] तू आज विचित्र वागतोयस!
[male] [tender] आठवतं, आपण पहिल्यांदा कधी भेटलो? [pause] मला त्याच दिवशी कळलं होतं.
[female] [embarrassed] खरंच? मी तुझ्यावर चहा सांडला तेव्हा?
[male] [thoughtful] हो, तेव्हाच. [breath] आता तुझ्याशिवाय एक दिवसही जाणार नाही.
[female] [surprised] अरे देवा! तू खरंच...?
[male] [nervous] [stammering] माझ्याशी लग्न करशील?
[female] [tearful] अरे देवा... [very happy] हो! हो, हो, हो!
[male] [breath] [surprised] खरंच?
[female] [happy] हो रे, वेड्या! [excited] इकडे ये!""",
    "en": """[male] [whisper] Listen, close your eyes for me.
[female] [normal] [worried] Why? What happened? [surprised] You are being so strange today!
[male] [tender] Do you remember the day we met? [pause] I knew it on that very day.
[female] [embarrassed] Really? When I dropped my tea on you?
[male] [thoughtful] Yes, even then. [breath] Now I cannot think of a day without you.
[female] [surprised] Oh my goodness! Are you...?
[male] [nervous] [stammering] Marry me, please?
[female] [tearful] Oh my goodness... [very happy] Yes! Yes, yes, yes!
[male] [breath] [surprised] Truly?
[female] [happy] Yes, silly! [excited] Come here!""",
}


def polish(a):
    """Stage 2 (sharpening) on the quick-test model, then relearns the emotion styles for the new weights."""
    work = os.path.join(a.data, "stage2_ckpt"); os.makedirs(work, exist_ok=True)
    for n in ("last", "best"):  # always start from the current quick-test model
        p = os.path.join(work, f"aco_v1_stage2_{n}.pt")
        if os.path.exists(p):
            os.remove(p)
    T.stage_2_gan(a.data, work, "", init_ckpt=a.ckpt, durs_paths=[p for p in a.durs.split(",") if p], steps=a.steps, bs=a.bs)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(os.path.join(work, "aco_v1_stage2_last.pt"), map_location="cpu", weights_only=False)["m"]
    aco = AcousticFlowV1().to(dev); aco.load_state_dict(ck)
    styles = build_styles(aco, load_sets(a)[0], dev)
    out = os.path.splitext(a.ckpt)[0] + "_sharp"
    json.dump(styles, open(out + "_styles.json", "w"))
    T.save_ck({"m": aco.state_dict(), "step": a.steps, "use_shortcut": False}, out + ".pt")
    print("Saved", out + ".pt")


def samples(a):
    anchors = json.load(open(a.anchors))
    sharp_ck = os.path.splitext(a.ckpt)[0] + "_sharp.pt"
    plain = Voice(a.ckpt, a.voc_ckpt, anchors)
    v = Voice(sharp_ck, a.voc_ckpt, anchors) if os.path.exists(sharp_ck) else plain
    print("Voice used for sections 2 to 7:", "SHARP (stage 2)" if v is not plain else "stage 1")
    va = T.AcoV1DS(os.path.join(a.data, "val_v1.jsonl"), T._load_cmu(), data_dir=a.data, durs_map=T.load_durs_maps([p for p in a.durs.split(",") if p]))
    os.makedirs(a.out, exist_ok=True)
    made, stats = [], {}

    def put(name, w, text):
        w = np.clip(np.asarray(w, np.float32), -1, 1); assert np.isfinite(w).all(), name
        wavfile.write(os.path.join(a.out, name + ".wav"), SR, (w * 32767).astype(np.int16)); made.append([name, text])

    for l in LANGS:
        seen = defaultdict(int)
        for k in range(len(va)):  # one held-out clip per gender: real speaker, stage 1, stage 2, all with the same timing
            r = va.rows[k]
            if r["lang"] != l or seen[r["gender"]] or r["n_frames"] < 200:
                continue
            seen[r["gender"]] = 1; x = va[k]; who = "male" if r["gender"] else "female"
            put(f"{l}_1_{who}_a_REAL", v.vocode(x["mel"], x["f0"], x["g"], x["d"]), r["text"])
            for tag, vo in (("b_MODEL", plain), ("c_SHARP", v)):
                if tag == "b_MODEL" or v is not plain:
                    put(f"{l}_1_{who}_{tag}", vo.vocode(*render_known_timing(vo.aco, [x], vo.dev)[0], x["g"], x["d"]), r["text"])
                vo.aco.eval()
        for who in ("female", "male"):
            put(f"{l}_2_{who}_new_text", v.script(NEW_TEXT[l], l, who), NEW_TEXT[l])
            for tag in ("neutral", "happy", "sad", "angry", "fearful", "disgusted", "surprised"):
                put(f"{l}_3_emotion_{tag}_{who}", v.script(f"[{tag}] {EMO_TEXT[l]}", l, who), f"[{tag}] {EMO_TEXT[l]}")
                stats[f"{l}_{who}_{tag}"] = v.last
        put(f"{l}_4_emotion_changes_mid_line", v.script(MIDLINE[l], l, "female"), MIDLINE[l])
        put(f"{l}_5_moods_and_whisper", v.script(MOOD_LINES[l], l, "female"), MOOD_LINES[l])
        put(f"{l}_6_proposal_scene", v.script(SCENE[l], l, "male"), SCENE[l])
    for one in ("mr_female", "hi_male"):  # one voice in all three languages
        for l in LANGS:
            put(f"one_voice_7_{one}_speaks_{l}", v.script(NEW_TEXT[l], l, one), NEW_TEXT[l])
    json.dump(made, open(os.path.join(a.out, "samples.json"), "w"), ensure_ascii=False, indent=1)
    json.dump(stats, open(os.path.join(a.out, "emotion_report.json"), "w"), indent=1)
    for l in LANGS:
        for who in ("female", "male"):
            print(l, who, {t: "{pitch_hz:.0f}Hz {seconds:.1f}s".format(**stats[f"{l}_{who}_{t}"]) for t in ("neutral", "happy", "sad", "angry", "fearful", "disgusted", "surprised")})
    print(f"Made {len(made)} samples in {a.out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["prepare", "train", "polish", "samples"])
    ap.add_argument("--src", default="", help="Drive folder with train_v1.jsonl and v1_feats_ready.tar")
    ap.add_argument("--v0", default="", help="Drive folder shunya37_v5: adds English with acted emotions")
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--durs", default="")
    ap.add_argument("--v0_ckpt", default="")
    ap.add_argument("--voc_ckpt", default="")
    ap.add_argument("--anchors", default="")
    ap.add_argument("--ckpt", default="quick_test.pt")
    ap.add_argument("--per_lang", type=int, default=1500)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    {"prepare": prepare, "train": train, "polish": polish, "samples": samples}[args.stage](args)
