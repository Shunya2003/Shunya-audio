"""ShunyaVoice v1 — Single-GPU Kaggle/Colab 3-Stage Multilingual Trainer.

Stages:
  1. --stage data   : Prepare expressive Hindi/Marathi/Indian-English (Rasa, SYSPIN/IndicTTS,
                      or custom JSONL) + 15-20% English replay from v0 `train.jsonl`.
  2. --stage stage1 : Fine-tune `AcousticFlowV1` from `aco_last.pt` (differential LR, frozen Vocos).
  3. --stage stage2 : 2D Multi-Scale Mel PatchGAN polish (~2.1M disc, zero vocoder backprop).
  4. --stage stage3 : Shortcut / MeanFlow distillation (12-step CFG -> 2-4 step CFG-free).
  5. --stage export : Export FP32 & INT8 ONNX + `anchors_v1.json`.
"""
import argparse
import copy
import ctypes
import io
import json
import math
import os
import random
import shutil
import subprocess
import time
import wave
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Sampler

from g2p_v1 import text_to_tokens_v1
from models_v1 import (
    AcousticFlowV1,
    HOP,
    MelPatchDiscV1,
    N_FFT,
    SR,
    _make_mel_fb,
    load_v0_into_v1,
)
from phonemes_v1 import LANG_MAP, MAX_SPK_V0, MAX_SPK_V1, SRC_MAP_V1

EMO_MAP = {"NEU": 0, "HAP": 1, "SAD": 2, "ANG": 3, "FEA": 4, "DIS": 5, "SUR": 1}  # SUR shares the HAP input but keeps its own style
MAX_FRAMES = 1200  # 12.8 s
EMO_ALIASES = {
    "neutral": "NEU", "neu": "NEU", "narration": "NEU", "news": "NEU", "book": "NEU", "conversational": "NEU",
    "happy": "HAP", "hap": "HAP", "joy": "HAP", "excited": "HAP", "cheerful": "HAP",
    "sad": "SAD", "sorrow": "SAD", "melancholy": "SAD",
    "anger": "ANG", "angry": "ANG", "ang": "ANG",
    "fear": "FEA", "fearful": "FEA", "fea": "FEA", "surprise": "SUR", "surprised": "SUR", "sur": "SUR",
    "disgust": "DIS", "dis": "DIS",
}


# ---------------------------------------------------------------------------
# Helpers: Fast C MAS Solver, CTC Forward-Sum, LR Schedule, Checkpointing
# ---------------------------------------------------------------------------
def build_mas_solver(workdir: str):
    try:
        os.makedirs(workdir, exist_ok=True)
        c_p = os.path.join(workdir, "mas_v2.c")
        so_p = os.path.join(workdir, "mas_v2.so")
        if not os.path.exists(so_p):
            open(c_p, "w").write(r"""
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

/* Exact Duration-Bounded Monotonic Alignment Search (Viterbi with prefix sums).
 * Bounds every token duration to [1, max_d] where max_d = max(18, min(35, ceil(2.2 * T / L))).
 * Mathematically prevents single-token collapse (e.g. 121 frames on one pause token).
 */
void mas_batch(const float *lp, const int64_t *il, const int64_t *ol, int64_t *durs, int B, int L, int T) {
    double *Q = (double *)malloc((size_t)L * (size_t)T * sizeof(double));
    int *BT = (int *)malloc((size_t)L * (size_t)T * sizeof(int));
    double *PS = (double *)malloc((size_t)(T + 1) * sizeof(double));
    if (!Q || !BT || !PS) { free(Q); free(BT); free(PS); return; }

    for (int b = 0; b < B; b++) {
        int l_i = (int)il[b], t_i = (int)ol[b];
        const float *mat = lp + (size_t)b * L * T;
        int64_t *db = durs + (size_t)b * L;
        for (int i = 0; i < l_i; i++) db[i] = 0;
        if (l_i <= 0 || t_i <= 0) continue;

        int max_d = (int)ceil(2.2 * (double)t_i / (double)l_i);
        if (max_d < 18) max_d = 18;
        if (max_d > 36) max_d = 36;
        /* Guarantee feasibility: l_i * max_d >= t_i */
        int min_feas = (t_i + l_i - 1) / l_i;
        if (max_d < min_feas) max_d = min_feas;

        for (int idx = 0; idx < l_i * t_i; idx++) { Q[idx] = -1e18; BT[idx] = 1; }

        /* Token 0: can cover frames 0..t for t < max_d */
        double acc = 0.0;
        for (int t = 0; t < t_i && t < max_d; t++) {
            acc += (double)mat[t];
            Q[t] = acc;
            BT[t] = t + 1;
        }

        for (int i = 1; i < l_i; i++) {
            const float *mi = mat + (size_t)i * T;
            PS[0] = 0.0;
            for (int t = 0; t < t_i; t++) PS[t + 1] = PS[t] + (double)mi[t];

            double *qi = Q + (size_t)i * t_i;
            double *qip = Q + (size_t)(i - 1) * t_i;
            int *bti = BT + (size_t)i * t_i;

            int t_min = i;
            int t_max = (i + 1) * max_d - 1;
            if (t_max >= t_i) t_max = t_i - 1;
            for (int t = t_min; t <= t_max; t++) {
                double best_v = -1e18;
                int best_d = 1;
                int d_lim = max_d;
                if (t - d_lim < i - 1) d_lim = t - (i - 1);
                for (int d = 1; d <= d_lim; d++) {
                    double prev = qip[t - d];
                    if (prev <= -1e17) continue;
                    double cand = prev + (PS[t + 1] - PS[t + 1 - d]);
                    if (cand > best_v) { best_v = cand; best_d = d; }
                }
                qi[t] = best_v;
                bti[t] = best_d;
            }
        }

        int i = l_i - 1, t = t_i - 1;
        while (i >= 0 && t >= 0) {
            int d = BT[(size_t)i * t_i + t];
            db[i] = d;
            t -= d;
            i--;
        }
    }
    free(Q); free(BT); free(PS);
}
""")
            subprocess.check_call(["gcc", "-O3", "-shared", "-fPIC", c_p, "-o", so_p])
        lib = ctypes.CDLL(so_p)
        lib.mas_batch.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 3
        return lib
    except Exception as e:
        print("MAS C fallback:", e)
        return None


def forward_sum_ctc(attn_lp, in_lens, out_lens):
    attn_lp = attn_lp.float()
    B, L, T = attn_lp.shape
    blank = attn_lp.new_full((B, 1, T), -30.0)
    lp = torch.cat([blank, attn_lp], dim=1).permute(2, 0, 1).contiguous()
    targets = torch.arange(1, L + 1, device=attn_lp.device).unsqueeze(0).expand(B, L)
    return (F.ctc_loss(lp, targets, out_lens, in_lens, blank=0, reduction="none", zero_infinity=True) / out_lens.float()).mean()


@torch.no_grad()
def extract_mas_durs(attn_lp, in_lens, out_lens, mas_lib):
    B, L, T = attn_lp.shape
    if mas_lib is not None:
        lp_np = np.ascontiguousarray(attn_lp.detach().float().cpu().numpy(), dtype=np.float32)
        il_np = np.ascontiguousarray(in_lens.detach().cpu().numpy(), dtype=np.int64)
        ol_np = np.ascontiguousarray(out_lens.detach().cpu().numpy(), dtype=np.int64)
        d_np = np.zeros((B, L), dtype=np.int64)
        mas_lib.mas_batch(lp_np.ctypes.data, il_np.ctypes.data, ol_np.ctypes.data, d_np.ctypes.data, B, L, T)
        return torch.from_numpy(d_np).to(attn_lp.device)
    durs = torch.zeros((B, L), dtype=torch.long, device=attn_lp.device)
    lp_np = attn_lp.detach().float().cpu().numpy()
    for b in range(B):
        l_i, t_i = int(in_lens[b]), int(out_lens[b])
        mat = lp_np[b, :l_i, :t_i]
        Q = np.full((l_i, t_i), -1e9, dtype=np.float64)
        Q[0, 0] = mat[0, 0]
        for t in range(1, t_i): Q[0, t] = Q[0, t - 1] + mat[0, t]
        for i in range(1, l_i):
            for t in range(i, t_i): Q[i, t] = max(Q[i, t - 1], Q[i - 1, t - 1]) + mat[i, t]
        path = np.zeros(t_i, dtype=np.int64); i = l_i - 1
        for t in range(t_i - 1, -1, -1):
            path[t] = i
            if i > 0 and t > 0 and Q[i - 1, t - 1] > Q[i, t - 1]: i -= 1
        durs[b, :l_i] = torch.from_numpy(np.bincount(path, minlength=l_i)).to(attn_lp.device)
    return durs


def save_ck(obj, path, drive=True):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(obj, path + ".tmp")
    os.replace(path + ".tmp", path)
    dd = os.environ.get("DRIVE_CKPT")
    if dd and drive:
        try:
            os.makedirs(dd, exist_ok=True)
            dst = os.path.join(dd, os.path.basename(path))
            shutil.copyfile(path, dst + ".tmp")
            os.replace(dst + ".tmp", dst)
        except Exception as e:
            print("WARNING: Drive backup failed:", e)


def set_group_lrs(opt, step, total, warmup=1000):
    for grp in opt.param_groups:
        base, low = grp["base_lr"], grp["min_lr"]
        if step < warmup:
            lr = base * max(0.05, step / max(1, warmup))
        else:
            prog = min(1.0, (step - warmup) / max(1, total - warmup))
            lr = low + 0.5 * (base - low) * (1.0 + math.cos(math.pi * prog))
        grp["lr"] = lr


def make_diff_optimizer(aco: AcousticFlowV1, lr_new=1.5e-4, lr_base=5e-5, min_new=2e-5, min_base=1e-5):
    new_names = ("p_emb", "lang_emb", "src_emb", "spk_emb", "dt_mlp")
    p_new, p_base = [], []
    for name, p in aco.named_parameters():
        if not p.requires_grad:
            continue
        if any(name.startswith(k) for k in new_names):
            p_new.append(p)
        else:
            p_base.append(p)
    return torch.optim.AdamW([
        {"params": p_new, "lr": lr_new, "base_lr": lr_new, "min_lr": min_new},
        {"params": p_base, "lr": lr_base, "base_lr": lr_base, "min_lr": min_base},
    ], weight_decay=1e-4)


def emo_to_vec(emo_str: str) -> list[float]:
    key = EMO_ALIASES.get(str(emo_str or "NEU").strip().lower(), "NEU")
    vec = [0.0] * 6
    vec[EMO_MAP[key]] = 1.0
    return vec


# ---------------------------------------------------------------------------
# Stage 0: Multilingual Data Prep (Rasa + Custom JSONL + v0 English Replay)
# ---------------------------------------------------------------------------
def stage_data(
    data_dir: str,
    v0_train_jsonl: str | None = None,
    v0_anchors: str | None = None,
    custom_jsonl: str | None = None,
    max_per_lang: int = 25000,
    replay_ratio: float = 0.18,
    rasa_langs: tuple[str, ...] = ("Hindi", "Marathi", "English"),
):
    """Extracts 24kHz features matching v0 exactly + builds `train_v1.jsonl` / `val_v1.jsonl` / `anchors_v1.json`.

    - Supports HuggingFace `ai4bharat/Rasa` (expressive Hindi, Marathi, Indian English)
    - Supports `--custom_jsonl` for SYSPIN / IndicTTS / Hinglish datasets, where each line has:
      {"wav": "/path/to.wav", "text": "...", "lang": "hi|mr|en_in|hinglish", "speaker": "...", "source": "syspin_hi", "emotion": "NEU"}
    - Mixes `replay_ratio` (default 18%) of v0 English records from `--v0_train_jsonl` so v0 English never regresses.
    """
    import pyworld as pw
    import soundfile as sf
    from scipy.signal import resample_poly

    wav_dir = os.path.join(data_dir, "wav24k")
    feat_dir = os.path.join(data_dir, "feats")
    os.makedirs(wav_dir, exist_ok=True)
    os.makedirs(feat_dir, exist_ok=True)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fb = _make_mel_fb().to(dev)
    win = torch.hann_window(N_FFT, periodic=True).to(dev)
    frame_ms = 1000.0 * HOP / SR

    def save_item(uid, arr, sr, text, speaker, source, lang, emotion="NEU", sex_hint=None):
        x = np.asarray(arr, dtype=np.float32)
        if x.ndim > 1:
            x = x.mean(axis=-1)
        orig_sr = int(sr)
        if orig_sr != SR:
            g = math.gcd(orig_sr, SR)
            x = resample_poly(x, SR // g, orig_sr // g).astype(np.float32)
        pk = max(1e-5, float(np.abs(x).max()))
        if pk > 0.96 or pk < 0.25:
            x = x * (0.82 / pk)
        nf = len(x) // HOP
        if nf < 24 or nf > 750:
            return None
        x = x[:nf * HOP]
        wp = os.path.join(wav_dir, f"{uid}.wav")
        fp = os.path.join(feat_dir, f"{uid}.npz")
        if not os.path.exists(fp):
            with wave.open(wp, "wb") as wf:
                wf.setparams((1, 2, SR, 0, "NONE", "NONE"))
                wf.writeframes(np.clip(np.rint(x * 32767.0), -32768, 32767).astype("<i2").tobytes())
            _f0, t = pw.dio(x.astype(np.float64), SR, f0_floor=55.0, f0_ceil=480.0, frame_period=frame_ms)
            f0 = pw.stonemask(x.astype(np.float64), _f0, t, SR)[:nf].astype(np.float32)
            if len(f0) < nf:
                f0 = np.pad(f0, (0, nf - len(f0)))
            xt = F.pad(torch.from_numpy(x).to(dev).unsqueeze(0), ((N_FFT - HOP) // 2, (N_FFT - HOP) // 2), mode="reflect")
            stft = torch.stft(xt, N_FFT, HOP, N_FFT, win, center=False, return_complex=True)
            mel = torch.log(torch.clamp(torch.matmul(fb, torch.sqrt(stft.real**2 + stft.imag**2 + 1e-7)), min=1e-5)).squeeze(0).cpu().numpy().astype(np.float32)[:, :nf]
            en = np.log(np.sqrt(np.mean(x.reshape(nf, HOP)**2, axis=1) + 1e-8)).astype(np.float32)
            np.savez(fp, mel=mel, f0=f0, energy=en)
        else:
            z = np.load(fp)
            f0, mel = z["f0"], z["mel"]
        voiced = f0[f0 > 0]
        if len(voiced) < 8:
            return None
        ml = np.exp(mel)
        warmth = float(np.log((ml[:14].mean() + 1e-5) / (ml[14:48].mean() + 1e-5)))
        return {
            "uid": uid, "wav": wp, "feat": fp, "source": source, "lang": lang,
            "speaker": speaker, "emotion": emotion, "emo_vec": emo_to_vec(emotion),
            "text": text, "n_frames": int(nf), "is_16k": 1.0 if orig_sr <= 17000 else 0.0,
            "f0_med": round(float(np.median(voiced)), 2), "warmth": round(warmth, 4), "sex_hint": sex_hint,
        }

    items = []

    # 1. Stream AI4Bharat Rasa (expressive Hindi, Marathi, Indian English)
    try:
        from datasets import Audio, load_dataset
        lang_cfg_map = {"Hindi": ("hi", "rasa_hi"), "Marathi": ("mr", "rasa_mr"), "English": ("en_in", "rasa_en_in")}
        for cfg in rasa_langs:
            if cfg not in lang_cfg_map:
                continue
            lcode, src_name = lang_cfg_map[cfg]
            print(f"Streaming ai4bharat/Rasa ({cfg}, max {max_per_lang})...")
            try:
                ds = load_dataset("ai4bharat/Rasa", cfg, split="train", streaming=True).cast_column("audio", Audio(decode=False))
                cnt = 0
                for idx, row in enumerate(ds):
                    if cnt >= max_per_lang:
                        break
                    txt = (row.get("text") or row.get("transcript") or "").strip()
                    if not txt:
                        continue
                    arr, sr = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")
                    spk = f"{src_name}_{row.get('speaker_id', row.get('gender', '0'))}"
                    emo = row.get("style") or row.get("emotion") or "NEU"
                    sex = 1 if str(row.get("gender", "")).lower().startswith("m") else (0 if str(row.get("gender", "")).lower().startswith("f") else None)
                    rec = save_item(f"{src_name}_{idx:06d}", arr, sr, txt, spk, src_name, lcode, emo, sex)
                    if rec:
                        items.append(rec)
                        cnt += 1
                print(f"  -> {src_name}: {cnt} items")
            except Exception as e:
                print(f"  WARNING: Could not stream Rasa/{cfg}: {e}")
    except Exception as e:
        print("datasets not available for Rasa streaming:", e)

    # 2. Optional custom local JSONL (SYSPIN, IndicTTS, Hinglish, etc.)
    if custom_jsonl and os.path.exists(custom_jsonl):
        print(f"Loading custom JSONL: {custom_jsonl}")
        for idx, line in enumerate(open(custom_jsonl)):
            row = json.loads(line)
            arr, sr = sf.read(row["wav"], dtype="float32")
            lang = row.get("lang", "hi")
            src_name = row.get("source", f"syspin_{lang}")
            rec = save_item(
                row.get("uid", f"cust_{idx:06d}"), arr, sr, row["text"],
                row.get("speaker", f"{src_name}_0"), src_name, lang,
                row.get("emotion", "NEU"), row.get("sex_hint"),
            )
            if rec:
                items.append(rec)

    # Compute speaker stats & assign spk_id starting at MAX_SPK_V0 (1024..2047) so v0 IDs never collide
    stats = {}
    for it in items:
        st = stats.setdefault(it["speaker"], {"f0s": [], "warms": [], "cnt": 0, "lang": it["lang"], "sex": it["sex_hint"]})
        st["cnt"] += 1; st["f0s"].append(it["f0_med"]); st["warms"].append(it["warmth"])
    pools = {0: [], 1: []}
    for spk, st in stats.items():
        mf, mw = float(np.median(st["f0s"])), float(np.median(st["warms"]))
        g = st["sex"] if st["sex"] is not None else (1 if mf < 155.0 else 0)
        st["gender"], st["med_f0"], st["med_warm"] = g, mf, mw
        pools[g].append((spk, mf, mw))
    for g, pool in pools.items():
        if not pool:
            continue
        f0s = np.array([x[1] for x in pool]); ws = np.array([x[2] for x in pool])
        fm, fs = np.median(f0s), max(1e-3, float(np.std(f0s)))
        wm, ws_ = np.median(ws), max(1e-3, float(np.std(ws)))
        for spk, mf, mw in pool:
            stats[spk]["depth"] = float(np.tanh(0.8 * (-0.75 * ((mf - fm) / fs) + 0.25 * ((mw - wm) / ws_))))

    all_spks = sorted(stats.keys())
    spk_to_id = {s: (MAX_SPK_V0 + i) if (MAX_SPK_V0 + i) < MAX_SPK_V1 else 0 for i, s in enumerate(all_spks)}

    # Hold out 3% of utterances per speaker for validation (works even for single-speaker studio corpora like Rasa)
    rng = random.Random(42)
    rng.shuffle(items)
    n_val = max(32, int(0.03 * len(items)))
    val_items, tr_items = items[:n_val], items[n_val:]

    for it in items:
        st = stats[it["speaker"]]
        it["gender"] = st["gender"]
        it["depth"] = round(st["depth"], 4)
        it["src_id"] = SRC_MAP_V1.get(it["source"], 5)
        it["spk_id"] = spk_to_id[it["speaker"]]

    # 3. Mix 15-20% English replay from v0 train.jsonl (prevents catastrophic forgetting)
    if v0_train_jsonl and os.path.exists(v0_train_jsonl) and tr_items:
        v0_rows = [json.loads(l) for l in open(v0_train_jsonl)]
        n_replay = min(len(v0_rows), int(len(tr_items) * replay_ratio / max(1e-3, 1.0 - replay_ratio)))
        rng.shuffle(v0_rows)
        for r in v0_rows[:n_replay]:
            r["lang"] = "en"
            r["is_16k"] = 1.0 if r.get("source") == "cremad" else 0.0
            tr_items.append(r)
        print(f"Added {n_replay} v0 English replay items ({replay_ratio*100:.0f}% target mix)")

    # Build anchors_v1.json preserving v0 female/male anchors + adding Indic anchors
    anchors = json.load(open(v0_anchors)) if (v0_anchors and os.path.exists(v0_anchors)) else {}
    for lcode in ("hi", "mr", "en_in"):
        for g, gname in ((0, "female"), (1, "male")):
            cands = [s for s in all_spks if stats[s]["lang"] == lcode and stats[s]["gender"] == g]
            if cands:
                cands.sort(key=lambda s: -stats[s]["cnt"])
                s0 = cands[0]
                anchors[f"{lcode}_{gname}"] = {
                    "speaker": s0, "gender": g, "spk_id": spk_to_id[s0],
                    "src_id": SRC_MAP_V1.get(f"rasa_{lcode}", 5), "lang": lcode,
                    "med_f0": round(stats[s0]["med_f0"], 1), "depth": round(stats[s0]["depth"], 4),
                }
    json.dump(anchors, open(os.path.join(data_dir, "anchors_v1.json"), "w"), indent=2)

    with open(os.path.join(data_dir, "train_v1.jsonl"), "w") as f:
        for it in tr_items: f.write(json.dumps(it, ensure_ascii=False) + "\n")
    with open(os.path.join(data_dir, "val_v1.jsonl"), "w") as f:
        for it in val_items: f.write(json.dumps(it, ensure_ascii=False) + "\n")
    print(f"Prepared v1 data: train={len(tr_items)} | val={len(val_items)} | anchors={list(anchors.keys())}")


# ---------------------------------------------------------------------------
# Dataset, Bucket Sampler & Collate
# ---------------------------------------------------------------------------
class AcoV1DS(Dataset):
    def __init__(self, jsonl_p, cmu=None, max_frames=650, data_dir=None, emo_upsample=1, durs_map=None):
        self.cmu = cmu
        self.data_dir = data_dir or os.path.dirname(jsonl_p)
        self.rows = []
        skipped_no_dur = 0
        skipped_no_feat = 0
        for line in open(jsonl_p):
            r = json.loads(line)
            if r["n_frames"] > max_frames:
                continue
            lang = r.get("lang", "en")
            toks = text_to_tokens_v1(r["text"], lang=lang, cmu=cmu)
            ratio = r["n_frames"] / max(1.0, float(len(toks)))
            if r["n_frames"] <= len(toks) + 2 or ratio < 1.8 or ratio > 22.0:
                continue
            # Resolve unpacked tar path (`feat_rel`) if absolute `feat` path is from another machine
            fp = r["feat"]
            if not os.path.exists(fp) and r.get("feat_rel"):
                cand = os.path.join(self.data_dir, r["feat_rel"])
                if os.path.exists(cand):
                    r["feat"] = cand
            if not os.path.exists(r["feat"]):
                skipped_no_feat += 1
                continue
            # Ground-truth forced durations (ZERO MAS collapse!)
            durs = r.get("durs")
            if durs is None and durs_map is not None:
                uid = r.get("uid") or os.path.splitext(os.path.basename(r["feat"]))[0]
                durs = durs_map.get(uid)
                if isinstance(durs, tuple):  # v0 entry: use the exact tokens these durations were made for
                    toks, durs = durs
            if durs is None or len(durs) != len(toks):
                skipped_no_dur += 1
                continue
            durs = np.asarray(durs, dtype=np.int64).copy()
            durs = np.maximum(durs, 1)
            diff = int(r["n_frames"]) - int(durs.sum())
            if abs(diff) > 12:
                skipped_no_dur += 1
                continue
            if diff != 0:
                durs[-1] = max(1, durs[-1] + diff)
            r["_toks"] = toks
            r["_durs"] = durs
            self.rows.append(r)
        is_emo = lambda r: str(r.get("emotion", "NEU")).upper() != "NEU"
        if emo_upsample == "auto":  # emotional clips become about a third of each language, repeated at most 6 times
            n = {}
            for r in self.rows:
                c = n.setdefault(r.get("lang", "en"), [0, 0]); c[is_emo(r)] += 1
            reps = {l: int(np.clip(round(0.5 * c[0] / max(1, c[1])), 1, 6)) for l, c in n.items()}
            print("emotional clips repeated:", reps)
        else:
            reps = {r.get("lang", "en"): emo_upsample for r in self.rows}
        self.rows += [r for r in self.rows if is_emo(r) for _ in range(reps[r.get("lang", "en")] - 1)]
        self.rows.sort(key=lambda r: r["n_frames"])
        print(f"AcoV1DS({os.path.basename(jsonl_p)}): loaded={len(self.rows)} | skipped_no_dur={skipped_no_dur} | skipped_no_feat={skipped_no_feat}")

    def __len__(self): return len(self.rows)

    def __getitem__(self, idx):
        it = self.rows[idx]
        z = np.load(it["feat"])
        return {
            "toks": it["_toks"],
            "durs": it["_durs"],
            "mel": z["mel"].astype(np.float32), "f0": z["f0"],
            "en": ((z["energy"] + 3.5) / 1.5).astype(np.float32),
            "g": float(it["gender"]), "d": float(it["depth"]),
            "emo": np.asarray(it["emo_vec"], np.float32),
            "spk": int(it["spk_id"]), "src": int(it["src_id"]),
            "lang": int(LANG_MAP.get(it.get("lang", "en"), 0)),
            "is_16k": float(it.get("is_16k", 1.0 if it.get("source") == "cremad" else 0.0)),
        }


class BucketSampler(Sampler):
    def __init__(self, n, bs=24): self.n = n; self.bs = bs; self.rng = np.random.default_rng(42)
    def __iter__(self):
        idxs = list(range(self.n)); out = []
        for i in range(0, self.n, self.bs * 4):
            b = idxs[i:i + self.bs * 4]; self.rng.shuffle(b)
            for j in range(0, len(b) - self.bs + 1, self.bs): out.append(b[j:j + self.bs])
        self.rng.shuffle(out); return iter(out)
    def __len__(self): return self.n // self.bs


class FrameSampler(Sampler):
    """Similar lengths together, with a limit on total frames so long clips fit in memory. The first batch is
    the longest one: if memory is too small, it fails right away instead of hours later."""

    def __init__(self, lens, bs, seed=0):
        self.lens, self.bs, self.max_total, self.rng, self.first = lens, bs, bs * 500, np.random.default_rng(42 + seed), True

    def _batches(self):
        idx = np.argsort(np.asarray(self.lens) * self.rng.uniform(0.93, 1.07, len(self.lens)))
        out, cur, top = [], [], 0
        for i in idx.tolist():
            t = max(top, self.lens[i])
            if cur and (len(cur) == self.bs or t * (len(cur) + 1) > self.max_total):
                out.append(cur); cur, t = [], self.lens[i]
            cur.append(i); top = t
        return out + [cur] * (len(cur) > 1)

    def __iter__(self):
        out = self._batches()
        big = max(range(len(out)), key=lambda k: len(out[k]) * max(self.lens[i] for i in out[k]))
        self.rng.shuffle(out) if not self.first else out.insert(0, out.pop(big))
        if self.first:
            rest = out[1:]; self.rng.shuffle(rest); out = out[:1] + rest; self.first = False
        return iter(out)

    def __len__(self):
        return max(1, len(self.lens) // self.bs)


def make_loaders(data_dir, cmu, dmap, bs, step=0):
    tr = AcoV1DS(os.path.join(data_dir, "train_v1.jsonl"), cmu, max_frames=MAX_FRAMES, data_dir=data_dir, emo_upsample="auto", durs_map=dmap)
    va = AcoV1DS(os.path.join(data_dir, "val_v1.jsonl"), cmu, data_dir=data_dir, durs_map=dmap)
    require_data(tr, va, bs)
    nw = min(4, os.cpu_count() or 2)
    sampler = FrameSampler([r["n_frames"] for r in tr.rows], bs, seed=step)  # a new order after every resume
    return (DataLoader(tr, batch_sampler=sampler, collate_fn=collate_v1, num_workers=nw, pin_memory=True),
            DataLoader(va, batch_size=16, shuffle=False, collate_fn=collate_v1, num_workers=min(2, nw)))


def eta(t0, first, step, steps):
    m = (time.time() - t0) / max(1, step - first) * (steps - step) / 60
    return f"{step/steps:.0%}, about {m/60:.1f} h left" if m > 90 else f"{step/steps:.0%}, about {m:.0f} min left"


def collate_v1(batch):
    B = len(batch)
    Lm = max(x["toks"].shape[0] for x in batch)
    Tm = max(x["mel"].shape[1] for x in batch)
    ph = torch.zeros((B, Lm), dtype=torch.long); st = torch.zeros((B, Lm), dtype=torch.long)
    bd = torch.zeros((B, Lm), dtype=torch.long); pu = torch.zeros((B, Lm), dtype=torch.long)
    du = torch.zeros((B, Lm), dtype=torch.long)
    il = torch.zeros(B, dtype=torch.long); ol = torch.zeros(B, dtype=torch.long)
    pm = torch.zeros((B, Lm), dtype=torch.bool); fm = torch.zeros((B, Tm), dtype=torch.bool)
    mel = torch.zeros((B, 80, Tm)); f0 = torch.zeros((B, Tm)); en = torch.zeros((B, Tm))
    g = torch.zeros((B, 1)); d = torch.zeros((B, 1)); emo = torch.zeros((B, 6))
    spk = torch.zeros(B, dtype=torch.long); src = torch.zeros(B, dtype=torch.long)
    lang = torch.zeros(B, dtype=torch.long); is16 = torch.zeros((B, 1))
    for i, x in enumerate(batch):
        L, T = x["toks"].shape[0], x["mel"].shape[1]; ta = torch.from_numpy(x["toks"])
        ph[i, :L], st[i, :L], bd[i, :L], pu[i, :L] = ta[:, 0], ta[:, 1], ta[:, 2], ta[:, 3]
        du[i, :L] = torch.from_numpy(x["durs"])
        il[i] = L; ol[i] = T; pm[i, :L] = True; fm[i, :T] = True
        mel[i, :, :T] = torch.from_numpy(x["mel"]); f0[i, :T] = torch.from_numpy(x["f0"]); en[i, :T] = torch.from_numpy(x["en"])
        g[i, 0], d[i, 0], is16[i, 0] = x["g"], x["d"], x["is_16k"]
        spk[i], src[i], lang[i] = x["spk"], x["src"], x["lang"]
        emo[i] = torch.from_numpy(x["emo"])
    return ph, st, bd, pu, du, il, ol, pm, fm, mel, f0, en, g, d, emo, spk, src, lang, is16


def load_durs_maps(paths):
    dmap = {}
    for p in (paths or []):
        if p and os.path.exists(p):
            z = np.load(p, allow_pickle=True)
            if {"key", "n", "tok", "dur", "score"} <= set(z.files):
                # Packed v0 format (aco_durs.npz): keyed by feature path, carries its own tokens
                cut = np.r_[0, np.cumsum(z["n"])]
                tok, dur, score = z["tok"].astype(np.int64), z["dur"].astype(np.int64), z["score"]
                low = np.percentile(score, 1)  # same filter as v0: worst 1% are usually text/audio mismatches
                cnt = 0
                for k, a, b, s in zip(z["key"].tolist(), cut[:-1], cut[1:], score):
                    if s >= low:
                        dmap[os.path.splitext(os.path.basename(k))[0]] = (tok[a:b], dur[a:b])
                        cnt += 1
                print(f"Loaded {cnt} forced durations (packed v0 format) from {os.path.basename(p)}")
                continue
            for k in z.files:
                dmap[k] = z[k]
            print(f"Loaded {len(z.files)} forced durations from {os.path.basename(p)}")
    return dmap


def require_data(ds_tr, ds_va, bs):
    """Fail early: an empty loader would make the training loop spin forever."""
    if len(ds_tr) < bs or len(ds_va) == 0:
        raise RuntimeError(
            f"Not enough usable data: train={len(ds_tr)} (need >= bs={bs}), val={len(ds_va)} (need >= 1). "
            "See the skipped_no_dur / skipped_no_feat counts above. If skipped_no_dur is high, build durations with "
            "build_forced_durs_mms_fa.py and pass them via --durs_npz; if skipped_no_feat is high, unpack the feature tar into the data dir."
        )


def _load_cmu():
    try:
        import cmudict
        return cmudict.dict()
    except Exception:
        return None


def make_diag_prior(il, ol, L, T, device, strength=20.0, sigma=0.20):
    i_idx = torch.arange(L, device=device, dtype=torch.float32)[None, :, None]
    t_idx = torch.arange(T, device=device, dtype=torch.float32)[None, None, :]
    diff = i_idx / il.float().clamp(min=1.0)[:, None, None] - t_idx / ol.float().clamp(min=1.0)[:, None, None]
    return -strength * (diff ** 2), 1.0 - torch.exp(-(diff ** 2) / (2.0 * sigma * sigma))


def mas_scores_with_prior(alp, il, ol, pm, fm, strength=20.0):
    """Centers log-probs per phoneme across time (kills single-token bias) + adds diagonal prior."""
    B, L, T = alp.shape
    fmf = fm.float().unsqueeze(1)
    mean_t = (alp * fmf).sum(dim=2, keepdim=True) / fmf.sum(dim=2, keepdim=True).clamp(min=1.0)
    centered = alp - mean_t
    prior, guide_w = make_diag_prior(il, ol, L, T, alp.device, strength=strength, sigma=0.20)
    return centered + prior, guide_w


def _acoustic_step_core(aco, batch, dev, mel_mask_16k, use_amp, style_pred_p=0.20):
    ph, st, bd, pu, durs, il, ol, pm, fm, mel, f0, en, g, d, emo, spk, src, lang, is16 = [t.to(dev, non_blocking=True) for t in batch]
    mn = (mel + 5.5) / 2.5
    B, Tm = ph.shape[0], mel.shape[2]
    spk_in = torch.where(torch.rand_like(spk.float()) < 0.20, torch.zeros_like(spk), spk)
    is_hi_enin = (lang == LANG_MAP["hi"]) | (lang == LANG_MAP["en_in"])
    lang_in = torch.where(is_hi_enin & (torch.rand_like(lang.float()) < 0.12), torch.full_like(lang, LANG_MAP["hinglish"]), lang)
    lang_in = torch.where(torch.rand_like(lang.float()) < 0.10, torch.full_like(lang, LANG_MAP["uncond"]), lang_in)

    with torch.amp.autocast("cuda", enabled=use_amp):
        enc, ld_p, base_cond, pred_style, _ = aco.encode(ph, st, bd, pu, g, d, emo, spk_in, src, lang_in, pm)
        f0_norm = torch.where(f0 > 0, (torch.log2(f0.clamp(min=40.0)) - 7.3) / 0.5, torch.zeros_like(f0))
        mu_s, lv_s = aco.ref_style(mn, f0_norm, en, fm)
        s_ref = mu_s + torch.randn_like(mu_s) * torch.exp(0.5 * lv_s)
        style_kl = -0.5 * (1.0 + lv_s - mu_s.pow(2) - lv_s.exp()).mean()
        style_pred_loss = F.smooth_l1_loss(pred_style, s_ref.detach())
        use_pred = (torch.rand((B, 1), device=dev) < style_pred_p)
        style_in = torch.where(use_pred, pred_style.detach(), s_ref)
        full_cond = torch.cat([base_cond, style_in], dim=-1)

        # Pure Ground-Truth Forced Durations (ZERO MAS / ZERO alignment collapse!)
        valid_durs = durs[pm].float()
        d_med = float(valid_durs.median().item()) if valid_durs.numel() else 0.0
        d_max = float(valid_durs.max().item()) if valid_durs.numel() else 0.0
        enc_exp = enc.new_zeros((B, Tm, aco.dim))
        for b in range(B):
            rep = torch.repeat_interleave(enc[b, :il[b]], durs[b, :il[b]], dim=0)
            enc_exp[b, :min(Tm, rep.shape[0])] = rep[:Tm]

        lf_p, vuv_l, en_p = aco.predict_prosody(enc_exp, full_cond, g, d, fm)
        dur_l = (F.smooth_l1_loss(ld_p.float(), torch.log(durs.float().clamp(min=1.0)), reduction="none") * pm.float()).sum() / pm.float().sum().clamp(min=1.0)
        vuv_l_ = (F.binary_cross_entropy_with_logits(vuv_l.float(), (f0 > 0).float(), reduction="none") * fm.float()).sum() / fm.float().sum().clamp(min=1.0)
        en_l = (F.smooth_l1_loss(en_p.float(), en, reduction="none") * fm.float()).sum() / fm.float().sum().clamp(min=1.0)
        vm = (f0 > 0) & fm
        f0_l = F.smooth_l1_loss(lf_p.float(), torch.log2(f0.clamp(min=40.0)), reduction="none")[vm].mean() if vm.any() else dur_l.new_zeros(())

        cfg_drop = (torch.rand((B, 1), device=dev) < 0.12)
        flow_cond = torch.where(cfg_drop, aco.uncond_flow.expand(B, -1), full_cond)
        t_s = torch.rand((B, 1), device=dev)
        z = torch.randn_like(mn)
        x_t = (1.0 - t_s.unsqueeze(-1)) * z + t_s.unsqueeze(-1) * mn
        lf_in = torch.where(f0 > 0, torch.log2(f0.clamp(min=40.0)), lf_p.detach())
        en_in = 0.5 * en + 0.5 * en_p.detach()
        vp = aco.flow_velocity(x_t, t_s, enc_exp, lf_in, en_in, flow_cond, fm)

        bm = torch.where(is16 > 0.5, mel_mask_16k[None, :], torch.ones_like(mel_mask_16k)[None, :]).unsqueeze(-1)
        mm = fm.unsqueeze(1).float() * bm
        cfm_l = ((vp.float() - (mn - z).float()) ** 2 * mm).sum() / mm.sum().clamp(min=1.0)
        base_loss = cfm_l + 1.0 * dur_l + 1.5 * f0_l + 0.8 * en_l + 0.5 * vuv_l_ + 0.5 * style_pred_loss + 0.02 * style_kl
        x1_hat = x_t + (1.0 - t_s.unsqueeze(-1)) * vp
    return base_loss, {
        "cfm": cfm_l, "dur": dur_l, "f0": f0_l, "st": style_pred_loss,
        "d_med": d_med, "d_max": d_max,
        "mn": mn, "x1_hat": x1_hat, "t_s": t_s, "mm": mm, "fm": fm,
        "enc_exp": enc_exp, "lf_in": lf_in, "en_in": en_in, "full_cond": full_cond,
    }


@torch.no_grad()
def eval_val_mel(aco, va_dl, dev, steps=12):
    aco.eval()
    vcs = []
    for vb in va_dl:
        ph_, st_, bd_, pu_, du_, il_, ol_, pm_, fm_, mel_, f0_, _, g_, d_, em_, sp_, sr_, lg_, _ = [t.to(dev) for t in vb]
        mn_ = (mel_ + 5.5) / 2.5
        en_, _, _, _, fc_ = aco.encode(ph_, st_, bd_, pu_, g_, d_, em_, sp_, sr_, lg_, pm_)
        ee_ = en_.new_zeros((mn_.shape[0], mn_.shape[2], aco.dim))
        for b in range(mn_.shape[0]):
            rp = torch.repeat_interleave(en_[b, :il_[b]], du_[b, :il_[b]], dim=0)
            ee_[b, :min(mn_.shape[2], rp.shape[0])] = rp[:mn_.shape[2]]
        lf_, _, ep_ = aco.predict_prosody(ee_, fc_, g_, d_, fm_)
        mg = aco.sample_mel(ee_, lf_, ep_, fc_, 0.68 * torch.randn_like(mn_), steps=steps, cfg_scale=1.55, sway_s=-1.0, mask=fm_)
        vcs.append(float(((mg - mel_).abs() * fm_.unsqueeze(1).float()).sum() / (fm_.float().sum() * 80).clamp(min=1.0)))
    aco.train()
    return float(np.mean(vcs)) if vcs else 999.0


# ---------------------------------------------------------------------------
# Stage 1: Multilingual + Expressive Fine-Tuning from v0 `aco_last.pt`
# ---------------------------------------------------------------------------
def stage_1(data_dir: str, ckpt_dir: str, workdir: str, v0_ckpt: str, durs_paths=None, steps: int = 30000, bs: int = 24):
    os.makedirs(ckpt_dir, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = torch.cuda.is_available()
    cmu = _load_cmu()
    dmap = load_durs_maps(durs_paths)

    aco = AcousticFlowV1(use_shortcut=False).to(dev)
    opt = make_diff_optimizer(aco, lr_new=1.5e-4, lr_base=5e-5, min_new=2e-5, min_base=1e-5)
    sc = torch.amp.GradScaler("cuda", enabled=use_amp)
    mel_mask_16k = torch.zeros(80, device=dev); mel_mask_16k[:68] = 1.0

    step, best, t0 = 0, 1e9, time.time()
    rp = os.path.join(ckpt_dir, "aco_v1_stage1_last.pt")
    if os.path.exists(rp):
        ck = torch.load(rp, map_location=dev, weights_only=False)
        aco.load_state_dict(ck["m"]); opt.load_state_dict(ck["opt"]); sc.load_state_dict(ck["sc"])
        step, best = int(ck["step"]), float(ck["best"])
        print(f"RESUMED V1 STAGE 1 at step {step} (best={best:.4f})")
    else:
        info = load_v0_into_v1(aco, v0_ckpt, device=dev)
        print(f"INITIALIZED V1 STAGE 1 (FORCED-DUR, NO-MAS) from {v0_ckpt}: {info}")

    tr_dl, va_dl = make_loaders(data_dir, cmu, dmap, bs, step)
    first = step

    while step < steps:
        for batch in tr_dl:
            if step >= steps: break
            step += 1
            set_group_lrs(opt, step, steps, warmup=1000)
            opt.zero_grad(set_to_none=True)
            loss, info = _acoustic_step_core(aco, batch, dev, mel_mask_16k, use_amp, style_pred_p=0.5)
            sc.scale(loss).backward(); sc.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(aco.parameters(), 2.0)
            sc.step(opt); sc.update()

            if step % 500 == 0:
                print(f"[V1-S1 {step:6d}/{steps}] cfm={info['cfm'].item():.3f} dur={info['dur'].item():.3f} f0={info['f0'].item():.3f} d_med={info['d_med']:.1f} d_max={info['d_max']:.0f} | {eta(t0, first, step, steps)}")
            if step % 5000 == 0 or step == steps:
                vm = eval_val_mel(aco, va_dl, dev, steps=12)
                print(f"  -> V1-S1 val_mel_L1={vm:.4f}")
                if vm < best:
                    best = vm
                    save_ck({"m": aco.state_dict(), "val": vm, "step": step, "use_shortcut": False}, os.path.join(ckpt_dir, "aco_v1_stage1_best.pt"))
            if step % 2000 == 0 or step == steps:
                save_ck({"m": aco.state_dict(), "step": step, "best": best, "use_shortcut": False,
                         "opt": opt.state_dict(), "sc": sc.state_dict()}, rp)


# ---------------------------------------------------------------------------
# Stage 2: 2D Multi-Scale Mel PatchGAN Polish (Kills Over-Smoothed Texture)
# ---------------------------------------------------------------------------
def stage_2_gan(data_dir: str, ckpt_dir: str, workdir: str, init_ckpt: str | None = None, durs_paths=None, steps: int = 12000, bs: int = 20):
    os.makedirs(ckpt_dir, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = torch.cuda.is_available()
    cmu = _load_cmu()
    dmap = load_durs_maps(durs_paths)

    aco = AcousticFlowV1(use_shortcut=False).to(dev)
    disc = MelPatchDiscV1(base_ch=48).to(dev)
    opt_g = make_diff_optimizer(aco, lr_new=4e-5, lr_base=2e-5, min_new=5e-6, min_base=5e-6)
    opt_d = torch.optim.AdamW([{"params": disc.parameters(), "lr": 1e-4, "base_lr": 1e-4, "min_lr": 1e-5}], betas=(0.8, 0.99))
    sc_g = torch.amp.GradScaler("cuda", enabled=use_amp)
    sc_d = torch.amp.GradScaler("cuda", enabled=use_amp)
    mel_mask_16k = torch.zeros(80, device=dev); mel_mask_16k[:68] = 1.0

    step, best, t0 = 0, 1e9, time.time()
    rp = os.path.join(ckpt_dir, "aco_v1_stage2_last.pt")
    if os.path.exists(rp):
        ck = torch.load(rp, map_location=dev, weights_only=False)
        aco.load_state_dict(ck["m"]); disc.load_state_dict(ck["d"])
        opt_g.load_state_dict(ck["opt_g"]); opt_d.load_state_dict(ck["opt_d"])
        sc_g.load_state_dict(ck["sc_g"]); sc_d.load_state_dict(ck["sc_d"])
        step, best = int(ck["step"]), float(ck["best"])
        print(f"RESUMED V1 STAGE 2 (Mel PatchGAN) at step {step}")
    else:
        src_ck = init_ckpt or os.path.join(ckpt_dir, "aco_v1_stage1_best.pt")
        if not os.path.exists(src_ck):
            src_ck = os.path.join(ckpt_dir, "aco_v1_stage1_last.pt")
        ck = torch.load(src_ck, map_location=dev, weights_only=False)
        aco.load_state_dict(ck["m"])
        print(f"INITIALIZED V1 STAGE 2 (Mel PatchGAN) from {src_ck}")

    tr_dl, va_dl = make_loaders(data_dir, cmu, dmap, bs, step)
    first = step

    while step < steps:
        for batch in tr_dl:
            if step >= steps: break
            step += 1
            set_group_lrs(opt_g, step, steps, warmup=500)
            set_group_lrs(opt_d, step, steps, warmup=500)

            opt_g.zero_grad(set_to_none=True)
            base_loss, info = _acoustic_step_core(aco, batch, dev, mel_mask_16k, use_amp, style_pred_p=0.5)
            # Gate Mel PatchGAN to t >= 0.35 where 1-step x1_hat has coherent formants
            clean_idx = (info["t_s"].squeeze(-1) >= 0.35)
            gan_adv_v, gan_fm_v, ld_v = 0.0, 0.0, 0.0

            if clean_idx.any() and step >= 500:
                mr_c = (info["mn"][clean_idx] * info["mm"][clean_idx]).float()
                mf_c = (info["x1_hat"][clean_idx] * info["mm"][clean_idx]).float()

                # 1. Discriminator update
                opt_d.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    ro, fo, _, _ = disc(mr_c, mf_c.detach())
                    ld = sum(F.mse_loss(r.float(), torch.ones_like(r).float()) + F.mse_loss(f.float(), torch.zeros_like(f).float()) for r, f in zip(ro, fo)) / len(ro)
                sc_d.scale(ld).backward(); sc_d.unscale_(opt_d)
                torch.nn.utils.clip_grad_norm_(disc.parameters(), 1.0)
                sc_d.step(opt_d); sc_d.update()
                ld_v = float(ld.item())

                # 2. Generator adversarial + feature-matching loss (starts after disc warmup)
                if step >= 1000:
                    with torch.amp.autocast("cuda", enabled=use_amp):
                        _, fo, rf, ff = disc(mr_c, mf_c)
                        adv = sum(F.mse_loss(f.float(), torch.ones_like(f).float()) for f in fo) / len(fo)
                        fm_l = sum(F.l1_loss(a.float(), b.float().detach()) for rl, fl in zip(rf, ff) for a, b in zip(fl, rl)) / (len(rf) * len(rf[0]))
                    base_loss = base_loss + 0.15 * adv + 0.50 * fm_l
                    gan_adv_v, gan_fm_v = float(adv.item()), float(fm_l.item())

            sc_g.scale(base_loss).backward(); sc_g.unscale_(opt_g)
            torch.nn.utils.clip_grad_norm_(aco.parameters(), 2.0)
            sc_g.step(opt_g); sc_g.update()

            if step % 500 == 0:
                print(f"[V1-S2-GAN {step:5d}/{steps}] cfm={info['cfm'].item():.3f} d={ld_v:.3f} adv={gan_adv_v:.3f} fm={gan_fm_v:.3f} | {eta(t0, first, step, steps)}")
            if step % 3000 == 0 or step == steps:
                save_ck({"m": aco.state_dict(), "step": step, "use_shortcut": False}, os.path.join(ckpt_dir, f"aco_v1_stage2_at{step}.pt"))
                vm = eval_val_mel(aco, va_dl, dev, steps=12)
                print(f"  -> V1-S2 val_mel_L1={vm:.4f}")
                if vm < best:
                    best = vm
                    save_ck({"m": aco.state_dict(), "val": vm, "step": step, "use_shortcut": False}, os.path.join(ckpt_dir, "aco_v1_stage2_best.pt"))
            if step % 2000 == 0 or step == steps:
                save_ck({"m": aco.state_dict(), "d": disc.state_dict(), "step": step, "best": best, "use_shortcut": False,
                         "opt_g": opt_g.state_dict(), "opt_d": opt_d.state_dict(), "sc_g": sc_g.state_dict(), "sc_d": sc_d.state_dict()}, rp)


# ---------------------------------------------------------------------------
# Stage 3: Shortcut / MeanFlow Distillation (12-Step CFG -> 2-4 Step CFG-Free)
# ---------------------------------------------------------------------------
def stage_3_distill(data_dir: str, ckpt_dir: str, workdir: str, teacher_ckpt: str | None = None, durs_paths=None, steps: int = 12000, bs: int = 20, cfg_scale: float = 1.55):
    """Distills CFG-guided velocity + Shortcut self-consistency so CPU/WASM runs in 2-4 steps."""
    os.makedirs(ckpt_dir, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = torch.cuda.is_available()
    cmu = _load_cmu()
    dmap = load_durs_maps(durs_paths)

    src_ck = teacher_ckpt or os.path.join(ckpt_dir, "aco_v1_stage2_best.pt")
    if not os.path.exists(src_ck):
        src_ck = os.path.join(ckpt_dir, "aco_v1_stage1_best.pt")
    ck = torch.load(src_ck, map_location=dev, weights_only=False)

    teacher = AcousticFlowV1(use_shortcut=False).to(dev).eval()
    teacher.load_state_dict(ck["m"])
    for p in teacher.parameters():
        p.requires_grad_(False)

    student = AcousticFlowV1(use_shortcut=True).to(dev)
    student.load_state_dict(ck["m"])
    # Only train flow decoder + dt_mlp (keep encoder, aligner, duration, prosody frozen!)
    for name, p in student.named_parameters():
        keep = name.startswith(("t_mlp", "dt_mlp", "flow_in", "flow_blks", "flow_out"))
        p.requires_grad_(keep)

    opt = torch.optim.AdamW([{"params": [p for p in student.parameters() if p.requires_grad], "lr": 1e-4, "base_lr": 1e-4, "min_lr": 1e-5}], weight_decay=1e-4)
    sc = torch.amp.GradScaler("cuda", enabled=use_amp)


    step, best, t0 = 0, 1e9, time.time()
    rp = os.path.join(ckpt_dir, "aco_v1_stage3_last.pt")
    if os.path.exists(rp):
        ck_r = torch.load(rp, map_location=dev, weights_only=False)
        student.load_state_dict(ck_r["m"]); opt.load_state_dict(ck_r["opt"]); sc.load_state_dict(ck_r["sc"])
        step, best = int(ck_r["step"]), float(ck_r["best"])
        print(f"RESUMED V1 STAGE 3 (Shortcut Distill) at step {step}")
    else:
        print(f"INITIALIZED V1 STAGE 3 (Shortcut Distill) from teacher {src_ck}")

    tr_dl, va_dl = make_loaders(data_dir, cmu, dmap, bs, step)
    first = step
    dt_choices = torch.tensor([1.0 / 16.0, 1.0 / 8.0, 1.0 / 4.0], device=dev)

    while step < steps:
        for batch in tr_dl:
            if step >= steps: break
            step += 1
            set_group_lrs(opt, step, steps, warmup=500)
            ph, st, bd, pu, durs, il, ol, pm, fm, mel, f0, en, g, d, emo, spk, src, lang, _ = [t.to(dev, non_blocking=True) for t in batch]
            mn = (mel + 5.5) / 2.5
            B, Tm = mel.shape[0], mel.shape[2]
            mm = fm.unsqueeze(1).float()

            with torch.no_grad(), torch.amp.autocast("cuda", enabled=use_amp):
                enc, _, base_cond, pred_style, _ = teacher.encode(ph, st, bd, pu, g, d, emo, spk, src, lang, pm)
                f0_norm = torch.where(f0 > 0, (torch.log2(f0.clamp(min=40.0)) - 7.3) / 0.5, torch.zeros_like(f0))
                real_style = teacher.ref_style(mn, f0_norm, en, fm)[0]  # half the time, so emotions survive the speed-up
                style = torch.where(torch.rand((B, 1), device=dev) < 0.5, pred_style, real_style)
                full_cond = torch.cat([base_cond, style], dim=-1)
                uncond = teacher.uncond_flow.expand(B, -1)
                enc_exp = enc.new_zeros((B, Tm, teacher.dim))
                for b in range(B):
                    rep = torch.repeat_interleave(enc[b, :il[b]], durs[b, :il[b]], dim=0)
                    enc_exp[b, :min(Tm, rep.shape[0])] = rep[:Tm]
                lf_p, _, en_p = teacher.predict_prosody(enc_exp, full_cond, g, d, fm)
                lf_in = torch.where(f0 > 0, torch.log2(f0.clamp(min=40.0)), lf_p)
                en_in = 0.5 * en + 0.5 * en_p

                z = torch.randn_like(mn)
                # 1. Teacher CFG velocity target at random t (dt -> 0)
                t_fm = torch.rand((B, 1), device=dev)
                x_fm = (1.0 - t_fm.unsqueeze(-1)) * z + t_fm.unsqueeze(-1) * mn
                vc = teacher.flow_velocity(x_fm, t_fm, enc_exp, lf_in, en_in, full_cond, fm)
                vu = teacher.flow_velocity(x_fm, t_fm, enc_exp, lf_in, en_in, uncond, fm)
                v_cfg_target = vu.float() + cfg_scale * (vc.float() - vu.float())

                # 2. Shortcut self-consistency target: 2 steps of size dt == 1 step of size 2*dt
                dt = dt_choices[torch.randint(0, len(dt_choices), (B, 1), device=dev)]
                t_sc = torch.rand((B, 1), device=dev) * (1.0 - 2.0 * dt).clamp(min=0.05)
                x_sc = (1.0 - t_sc.unsqueeze(-1)) * z + t_sc.unsqueeze(-1) * mn
                v1 = student.flow_velocity(x_sc, t_sc, enc_exp, lf_in, en_in, full_cond, fm, dt_scalar=dt)
                x_mid = x_sc + dt.unsqueeze(-1) * v1
                v2 = student.flow_velocity(x_mid, t_sc + dt, enc_exp, lf_in, en_in, full_cond, fm, dt_scalar=dt)
                v_sc_target = 0.5 * (v1.float() + v2.float())

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                v_pred_fm = student.flow_velocity(x_fm, t_fm, enc_exp, lf_in, en_in, full_cond, fm, dt_scalar=torch.zeros_like(t_fm))
                v_pred_sc = student.flow_velocity(x_sc, t_sc, enc_exp, lf_in, en_in, full_cond, fm, dt_scalar=2.0 * dt)
                l_fm = ((v_pred_fm.float() - v_cfg_target.float()) ** 2 * mm).sum() / mm.sum().clamp(min=1.0)
                l_sc = ((v_pred_sc.float() - v_sc_target.float()) ** 2 * mm).sum() / mm.sum().clamp(min=1.0)
                loss = l_fm + 0.5 * l_sc

            sc.scale(loss).backward(); sc.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(student.parameters(), 2.0)
            sc.step(opt); sc.update()

            if step % 500 == 0:
                print(f"[V1-S3-Distill {step:5d}/{steps}] l_cfg={l_fm.item():.4f} l_shortcut={l_sc.item():.4f} | {eta(t0, first, step, steps)}")
            if step % 3000 == 0 or step == steps:
                vm = eval_val_mel(student, va_dl, dev, steps=4)
                print(f"  -> V1-S3 4-step CFG-free val_mel_L1={vm:.4f}")
                if vm < best:
                    best = vm
                    save_ck({"m": student.state_dict(), "val": vm, "step": step, "use_shortcut": True}, os.path.join(ckpt_dir, "aco_v1_stage3_best.pt"))
            if step % 2000 == 0 or step == steps:
                save_ck({"m": student.state_dict(), "step": step, "best": best, "use_shortcut": True,
                         "opt": opt.state_dict(), "sc": sc.state_dict()}, rp)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["data", "stage1", "stage2", "stage3", "export"], required=True)
    ap.add_argument("--workdir", default="./shunya_v1_run")
    ap.add_argument("--v0_ckpt", default="./aco_last.pt")
    ap.add_argument("--voc_ckpt", default="./shunya_v0_export/voc_best.pt")
    ap.add_argument("--v0_train_jsonl", default=None)
    ap.add_argument("--v0_anchors", default="./shunya_v0_export/anchors.json")
    ap.add_argument("--custom_jsonl", default=None)
    ap.add_argument("--init_ckpt", default=None)
    ap.add_argument("--durs_npz", default="", help="Comma-separated forced duration .npz files (e.g. v1_durs.npz,aco_durs.npz)")
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--bs", type=int, default=0)
    ap.add_argument("--max_per_lang", type=int, default=25000)
    args = ap.parse_args()

    data_d = os.path.join(args.workdir, "data")
    ckpt_d = os.path.join(args.workdir, "checkpoints")
    exp_d = os.path.join(args.workdir, "export")
    durs_paths = [p.strip() for p in args.durs_npz.split(",") if p.strip()]

    if args.stage == "data":
        stage_data(data_d, args.v0_train_jsonl, args.v0_anchors, args.custom_jsonl, args.max_per_lang)
    elif args.stage == "stage1":
        stage_1(data_d, ckpt_d, args.workdir, args.v0_ckpt, durs_paths=durs_paths, steps=args.steps or 30000, bs=args.bs or 24)
    elif args.stage == "stage2":
        stage_2_gan(data_d, ckpt_d, args.workdir, args.init_ckpt, durs_paths=durs_paths, steps=args.steps or 12000, bs=args.bs or 20)
    elif args.stage == "stage3":
        stage_3_distill(data_d, ckpt_d, args.workdir, args.init_ckpt, durs_paths=durs_paths, steps=args.steps or 12000, bs=args.bs or 20)
    elif args.stage == "export":
        from export_infer_v1 import export_onnx_v1
        aco_ck = args.init_ckpt or next((p for p in [
            os.path.join(ckpt_d, "aco_v1_stage3_best.pt"),
            os.path.join(ckpt_d, "aco_v1_stage2_best.pt"),
            os.path.join(ckpt_d, "aco_v1_stage1_best.pt"),
        ] if os.path.exists(p)), None)
        assert aco_ck, "No v1 checkpoint found to export"
        export_onnx_v1(aco_ck, args.voc_ckpt, data_d, exp_d)
