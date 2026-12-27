"""Livelier melody and timing for a finished voice (~2M params). The voice itself is never changed.

The voice's own melody / loudness / timing predictors learn the *average* way to say a sentence. These two small
flow-matching heads learn the whole range of ways real speakers say it, and pick one of them:
  F0EnergyFlowV1 : pitch and loudness, frame by frame
  DurFlowV1      : the length of every sound

  prep  : (no GPU needed) collect pitch, loudness and timing of all clips in one small file
  train : (GPU) train the two heads; saves as it goes, safe to stop and run again
"""
import argparse
import json
import math
import os
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import train_v1 as T
from models_v1 import AcousticFlowV1, SinusoidalPos, sway_dt_schedule

LD_MEAN, LD_STD = 1.8, 0.7   # log of a sound's length in frames
F0_STD = 0.5                 # octaves


# ---------------------------------------------------------------------------
# model
# ---------------------------------------------------------------------------
class CondNorm(nn.Module):
    """The voice and emotion set the scale and offset of every layer."""

    def __init__(self, dim, cond_dim):
        super().__init__()
        self.norm, self.proj = nn.LayerNorm(dim, eps=1e-5, elementwise_affine=False), nn.Linear(cond_dim, dim * 2)
        nn.init.zeros_(self.proj.weight); nn.init.zeros_(self.proj.bias)   # a calm start

    def forward(self, x, cond):
        g, b = self.proj(cond).unsqueeze(1).chunk(2, -1)
        return self.norm(x) * (1 + g) + b


class Block(nn.Module):
    """ConvNeXt block. Normalised per frame, so padding in a batch cannot change the result."""

    def __init__(self, dim, k, cond_dim, gap=1):
        super().__init__()
        self.dw = nn.Conv1d(dim, dim, k, padding=k // 2 * gap, dilation=gap, groups=dim)  # gap: how far apart it looks
        self.norm = CondNorm(dim, cond_dim)
        self.pw = nn.Sequential(nn.Linear(dim, dim * 2), nn.GELU(), nn.Linear(dim * 2, dim))

    def forward(self, x, cond, m):
        return (x + self.pw(self.norm(self.dw(x).transpose(1, 2), cond)).transpose(1, 2)) * m


class Attn(nn.Module):
    """Looks at the whole sentence, so the melody has one overall shape."""

    def __init__(self, dim, cond_dim, heads=4):
        super().__init__()
        self.heads, self.norm = heads, CondNorm(dim, cond_dim)
        self.qkv, self.proj = nn.Linear(dim, dim * 3), nn.Linear(dim, dim)

    def forward(self, x, cond, m):
        b, d, t = x.shape
        q, k, v = self.qkv(self.norm(x.transpose(1, 2), cond)).view(b, t, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        h = F.scaled_dot_product_attention(q, k, v, attn_mask=(m > 0)[:, :, None, :])
        return (x + self.proj(h.transpose(1, 2).reshape(b, t, d)).transpose(1, 2)) * m


class FlowHead(nn.Module):
    def __init__(self, ch, enc_dim, dim, cond_dim, n_blocks, k, attn_after=(), gaps=None):
        super().__init__()
        self.ch = ch
        self.t_mlp = nn.Sequential(nn.Linear(1, 64), nn.SiLU(), nn.Linear(64, 64))
        self.inp = nn.Conv1d(ch + enc_dim + 64, dim, 5, padding=2)
        self.pos = SinusoidalPos(dim)
        self.c_in = nn.Sequential(nn.Linear(cond_dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.blocks = nn.ModuleList([Block(dim, k, cond_dim, gap) for gap in (gaps or [1] * n_blocks)])
        self.attn = nn.ModuleDict({str(i): Attn(dim, cond_dim) for i in attn_after})
        self.out = nn.Conv1d(dim, ch, 3, padding=1)
        self.uncond = nn.Parameter(torch.zeros(1, cond_dim))

    def forward(self, x, t, enc, cond, mask=None):
        m = torch.ones_like(x[:, :1]) if mask is None else mask[:, None].to(x.dtype)
        te = self.t_mlp(t).unsqueeze(-1).expand(-1, -1, x.shape[2])
        h = self.inp(torch.cat([x, enc.transpose(1, 2), te], 1) * m)
        h = (h + self.pos(x.shape[2], x.device).transpose(1, 2) + self.c_in(cond)[..., None]) * m
        for i, b in enumerate(self.blocks):
            h = b(h, cond, m)
            if str(i) in self.attn:
                h = self.attn[str(i)](h, cond, m)
        return self.out(h) * m

    def loss(self, y, enc, cond, mask, w):
        t, z = torch.rand((len(y), 1), device=y.device), torch.randn_like(y)
        x = (1 - t[..., None]) * z + t[..., None] * y
        drop = torch.rand((len(y), 1), device=y.device) < 0.12
        v = self(x, t, enc, torch.where(drop, self.uncond.expand(len(y), -1), cond), mask)
        return ((v.float() - (y - z)) ** 2 * w).sum() / w.sum().clamp(min=1.0)

    @torch.no_grad()
    def sample(self, enc, cond, steps, cfg, temp, seed=42, mask=None, mix=None):
        """mix (K, T): weights that blend K moods of one sentence into a single result."""
        K, L = enc.shape[:2]
        n = 1 if mix is not None else K
        x = temp * torch.tensor(np.random.default_rng(seed).standard_normal((n, self.ch, L)), dtype=torch.float32, device=enc.device)
        for t_mid, dt in sway_dt_schedule(steps, -1.0):
            t, X = torch.full((K, 1), t_mid, device=enc.device), x.expand(K, -1, -1)
            v, u = self(X, t, enc, cond, mask), self(X, t, enc, self.uncond.expand(K, -1), mask)
            v = u + cfg * (v - u)
            x = x + dt * (v if mix is None else (v * mix[:, None]).sum(0, keepdim=True))
        return x


class ProsodyFlowV1(nn.Module):
    def __init__(self, enc_dim=320, cond_dim=128):
        super().__init__()
        self.f0_en = FlowHead(2, enc_dim, 192, cond_dim, 4, 7, attn_after=(1, 3), gaps=(1, 2, 4, 8))
        self.dur = FlowHead(1, enc_dim, 128, cond_dim, 3, 5)
        self.limits = {}   # lowest and highest natural pitch (log2 Hz) of each voice, from its real recordings
        self.temp = {"melody": 0.75, "timing": 0.65, "smooth": 5}   # how freely it varies; chosen on unseen clips after training

    def loss(self, enc, enc_exp, cond, lf_target, voiced, en, durs, pm, fm):
        fw = fm.float()
        l_fe = self.f0_en.loss(torch.stack([lf_target, en.clamp(-3.5, 3.5)], 1), enc_exp, cond, fm,
                               torch.stack([torch.where(voiced, 2.0, 0.4) * fw, fw], 1))
        l_du = self.dur.loss(((torch.log(durs.float().clamp(min=1.0)) - LD_MEAN) / LD_STD)[:, None], enc, cond, pm, pm[:, None].float())
        return l_fe + 0.6 * l_du, l_fe, l_du

    def sample_log_dur(self, enc, cond, seed=42, mask=None):
        """(K, L) log lengths."""
        return self.dur.sample(enc, cond, 6, 1.4, self.temp["timing"], seed, mask)[:, 0] * LD_STD + LD_MEAN

    def sample_melody(self, enc_exp, cond, base_log_f0, seed=42, mask=None, mix=None, voice=None):
        """log2 pitch and loudness, both (K, T), or (1, T) with mix."""
        x = self.f0_en.sample(enc_exp, cond, 8, 1.5, self.temp["melody"], seed, mask, mix)
        k = int(self.temp["smooth"])
        if k > 1:   # takes out frame-to-frame shaking, keeps the rises and falls
            w = torch.hann_window(k + 2, periodic=False, device=x.device)[1:-1]
            m = torch.ones_like(x[:, :1]) if mask is None or mix is not None else mask[:, None].to(x.dtype)
            B = len(x); f = lambda q: F.conv1d(q.reshape(-1, 1, q.shape[-1]), w[None, None], padding=k // 2).view(B, -1, q.shape[-1])
            x = f(x * m) / f(m).clamp(min=1e-3)
        base = base_log_f0 if mix is None else base_log_f0[:1]
        lo, hi = self.limits.get(voice, (5.2, 9.0))
        return (base + F0_STD * x[:, 0].clamp(-2.5, 2.5)).clamp(lo, hi), x[:, 1].clamp(-3.5, 3.5)


def load_prosody(path, dev):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    pf = ProsodyFlowV1(); pf.load_state_dict(ck["pf"]); pf.temp.update(ck.get("temp", {})); pf.limits.update(ck.get("limits", {}))
    return pf.eval().to(dev)


@torch.no_grad()
def speaking_cond(aco, cols, g, d, emo, ids, shift, mask=None):
    """The exact conditioning used when the voice speaks: neutral style + the stored shift of the emotion."""
    enc, ld, _, _, fc = aco.encode(*cols, g, d, emo, *ids, mask)
    neu = torch.zeros_like(emo); neu[:] = torch.tensor(T.emo_to_vec("NEU"), device=emo.device)
    sty = aco.encode(*cols, g, d, neu, *ids, mask)[3]
    return enc, ld, torch.cat([fc[:, :64], sty + shift], -1)


# ---------------------------------------------------------------------------
# prep
# ---------------------------------------------------------------------------
def prep(a):
    cmu, dm = T._load_cmu(), T.load_durs_maps([p for p in a.durs.split(",") if p])
    rows = []
    for name, val in (("train", 0), ("val", 1)):
        ds = T.AcoV1DS(os.path.join(a.data, f"{name}_v1.jsonl"), cmu, max_frames=T.MAX_FRAMES, data_dir=a.data, durs_map=dm)
        rows += [(r, val) for r in ds.rows]
    assert rows, "No clips found: run the data step first"

    def read(q):
        with np.load(q[0]["feat"]) as z:
            return z["f0"].astype(np.float16), ((z["energy"] + 3.5) / 1.5).astype(np.float16)
    t0, feats = time.time(), []
    with ThreadPoolExecutor(8) as ex:
        for k, x in enumerate(ex.map(read, rows), 1):
            feats.append(x)
            if k % 10000 == 0:
                print(f"  {k}/{len(rows)} clips ({time.time() - t0:.0f}s)", flush=True)
    keep = [i for i, (x, (r, _)) in enumerate(zip(feats, rows)) if len(x[0]) == len(x[1]) == int(r["_durs"].sum()) and (x[0] > 0).sum() > 8]
    R, X = [rows[i] for i in keep], [feats[i] for i in keep]
    meta = [dict(uid=str(r.get("uid", "")), lang=r.get("lang", "en"), g=float(r["gender"]), d=float(r["depth"]), e=str(r["emotion"]).upper(),
                 spk=int(r["spk_id"]), src=int(r["src_id"]), val=v) for r, v in R]
    os.makedirs(os.path.dirname(a.cache), exist_ok=True)
    with open(a.cache + ".tmp", "wb") as f:
        np.savez(f, meta=np.array(json.dumps(meta)), nt=np.array([len(r["_toks"]) for r, _ in R]), nf=np.array([len(x[0]) for x in X]),
                 toks=np.concatenate([r["_toks"] for r, _ in R]).astype(np.int16), durs=np.concatenate([r["_durs"] for r, _ in R]).astype(np.int16),
                 f0=np.concatenate([x[0] for x in X]), en=np.concatenate([x[1] for x in X]))
    os.replace(a.cache + ".tmp", a.cache)
    print(f"MELODY DATA READY: {len(R)} clips ({len(rows) - len(R)} left out), {os.path.getsize(a.cache) / 1e6:.0f} MB, {a.cache}")


class Cache:
    def __init__(self, path):
        z = np.load(path)
        self.meta = json.loads(str(z["meta"]))
        ct, cf = np.r_[0, np.cumsum(z["nt"])], np.r_[0, np.cumsum(z["nf"])]
        toks, durs, f0, en = (z[k] for k in ("toks", "durs", "f0", "en"))
        self.toks = [toks[a:b].astype(np.int64) for a, b in zip(ct, ct[1:])]
        self.durs = [durs[a:b].astype(np.int64) for a, b in zip(ct, ct[1:])]
        self.f0 = [f0[a:b].astype(np.float32) for a, b in zip(cf, cf[1:])]
        self.en = [en[a:b].astype(np.float32) for a, b in zip(cf, cf[1:])]
        self.lf = []   # pitch drawn as one unbroken line across the gaps where the voice is silent
        for f in self.f0:
            v = np.flatnonzero(f > 0)
            self.lf.append(np.interp(np.arange(len(f)), v, np.log2(np.clip(f[v], 40.0, 700.0))).astype(np.float32))

    def key(self, i):
        m = self.meta[i]
        return f"{m['lang']}_{'male' if m['g'] else 'female'}"

    def batch(self, idx, styles, dev, jitter=0.0):
        B, L, N = len(idx), max(len(self.toks[i]) for i in idx), max(len(self.f0[i]) for i in idx)
        tk, du, at = np.zeros((B, L, 4), np.int64), np.zeros((B, L), np.int64), np.zeros((B, N), np.int64)
        pm, fm = np.zeros((B, L), bool), np.zeros((B, N), bool)
        f0, lf, en = (np.zeros((B, N), np.float32) for _ in range(3))
        sh = np.zeros((B, 64), np.float32)
        for b, i in enumerate(idx):
            l, n = len(self.toks[i]), len(self.f0[i])
            tk[b, :l], du[b, :l], pm[b, :l], fm[b, :n] = self.toks[i], self.durs[i], True, True
            at[b, :n] = np.repeat(np.arange(l), self.durs[i])
            f0[b, :n], lf[b, :n], en[b, :n] = self.f0[i], self.lf[i], self.en[i]
            s = styles.get(self.key(i), {}).get(self.meta[i]["e"])
            if s:
                sh[b] = np.asarray(s["style"], np.float32) * (1 + jitter * np.random.uniform(-1, 1))
        t = lambda x: torch.from_numpy(x).to(dev, non_blocking=True)
        M = [self.meta[i] for i in idx]
        col = lambda k: torch.tensor([m[k] for m in M], device=dev)
        return dict(cols=[t(tk[..., c]) for c in range(4)], du=t(du), at=t(at), pm=t(pm), fm=t(fm), f0=t(f0), lf=t(lf), en=t(en), shift=t(sh),
                    g=col("g").float()[:, None], d=col("d").float()[:, None], emo=torch.tensor(np.array([T.emo_to_vec(m["e"]) for m in M]), dtype=torch.float32, device=dev),
                    ids=[col("spk"), col("src"), torch.tensor([T.LANG_MAP[m["lang"]] for m in M], device=dev)])


def spread_out(enc, at, fm):
    return torch.gather(enc, 1, at[..., None].expand(-1, -1, enc.shape[2])) * fm[..., None]


# ---------------------------------------------------------------------------
# train
# ---------------------------------------------------------------------------
def train(a):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); amp = dev.type == "cuda"
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    aco = AcousticFlowV1(use_shortcut=bool(ck.get("use_shortcut", False))).to(dev).eval()
    aco.load_state_dict(ck["m"]); aco.requires_grad_(False)
    styles = json.load(open(os.path.splitext(a.ckpt)[0] + "_styles.json"))
    C = Cache(a.cache)
    tr = [i for i, m in enumerate(C.meta) if not m["val"]]; va = [i for i, m in enumerate(C.meta) if m["val"]]
    n = defaultdict(lambda: [0, 0])
    for i in tr:
        n[C.meta[i]["lang"]][C.meta[i]["e"] != "NEU"] += 1
    reps = {l: int(np.clip(round(0.5 * c[0] / max(1, c[1])), 1, 6)) for l, c in n.items()}
    tr = [i for i in tr for _ in range(reps[C.meta[i]["lang"]] if C.meta[i]["e"] != "NEU" else 1)]
    torch.manual_seed(0)
    pf = ProsodyFlowV1(aco.dim).to(dev); ema = ProsodyFlowV1(aco.dim).to(dev); ema.load_state_dict(pf.state_dict()); ema.requires_grad_(False)
    opt = torch.optim.AdamW(pf.parameters(), lr=3e-4, weight_decay=1e-4)
    print(f"clips {len(tr)} (emotional repeated {reps}), check clips {len(va)} | {sum(p.numel() for p in pf.parameters()) / 1e6:.2f}M parameters | the voice stays frozen", flush=True)
    last, step = os.path.splitext(a.save)[0] + "_last.pt", 0
    if os.path.exists(last):
        s = torch.load(last, map_location=dev, weights_only=False)
        pf.load_state_dict(s["pf"]); ema.load_state_dict(s["ema"]); opt.load_state_dict(s["opt"]); step = s["step"]
        print("continuing from step", step, flush=True)
    fast = amp and torch.cuda.get_device_capability()[0] >= 8   # older GPUs (T4) only imitate this number format, slowly
    lens, first, t0, seen = [len(C.f0[i]) for i in tr], step, time.time(), []

    def losses(net, b):
        enc, _, fc = speaking_cond(aco, b["cols"], b["g"], b["d"], b["emo"], b["ids"], b["shift"], b["pm"])
        y = ((b["lf"] - aco.base_log_f0(b["g"], b["d"])) / F0_STD).clamp(-2.5, 2.5) * b["fm"]
        return net.loss(enc, spread_out(enc, b["at"], b["fm"]), fc, y, b["f0"] > 0, b["en"], b["du"], b["pm"], b["fm"])

    @torch.no_grad()
    def check_loss():
        with torch.random.fork_rng(devices=[dev] if amp else []):
            torch.manual_seed(1)   # same noise every time, so the numbers can be compared
            x = [[float(q) for q in losses(ema, C.batch(va[k:k + 16], styles, dev))[1:]] for _ in range(3) for k in range(0, len(va), 16)]
        return np.mean(x, 0)

    def save():
        T.save_ck({"pf": pf.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(), "step": step}, last, drive=False)

    while step < a.steps:
        for idx in T.FrameSampler(lens, a.bs, seed=step):
            step += 1
            lr = 2e-5 + 0.5 * (3e-4 - 2e-5) * (1 + math.cos(math.pi * step / a.steps))
            for q in opt.param_groups:
                q["lr"] = lr * min(1.0, step / 300)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=fast):
                loss, l_fe, l_du = losses(pf, C.batch([tr[i] for i in idx], styles, dev, jitter=0.3))
            if not torch.isfinite(loss):
                raise RuntimeError(f"Loss is not a number at step {step}")
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(pf.parameters(), 1.0); opt.step()
            with torch.no_grad():
                k = min(0.999, (1 + step) / (10 + step))
                torch._foreach_lerp_(list(ema.parameters()), list(pf.parameters()), 1 - k)
            seen.append(torch.stack([l_fe.detach(), l_du.detach()]))
            if step % 250 == 0 or step == a.steps:
                m = torch.stack(seen).float().mean(0).tolist(); seen = []
                print(f"step {step}/{a.steps} melody={m[0]:.3f} timing={m[1]:.3f} | {T.eta(t0, first, step, a.steps)}", flush=True)
            if step % 2500 == 0 or step == a.steps:
                q = check_loss(); print(f"  unseen clips: melody={q[0]:.3f} timing={q[1]:.3f}", flush=True)
            if step % 1000 == 0 or step == a.steps:
                save()
            if step >= a.steps:
                break
    ema.eval(); ema.limits = pitch_limits(C)
    print("natural pitch of each voice (Hz):", {k: f"{2 ** v[0]:.0f}-{2 ** v[1]:.0f}" for k, v in ema.limits.items()}, flush=True)
    tune(aco, ema, C, va, styles, dev)
    T.save_ck({"pf": ema.state_dict(), "step": step, "temp": ema.temp, "limits": ema.limits}, a.save, drive=False)
    compare(aco, ema, C, va, styles, dev)
    print("MELODY TRAINING DONE:", a.save)


def pitch_limits(C):
    """Per voice: from the lowest to the highest emotion, leaving out the most extreme 1% (often measuring errors)."""
    by = defaultdict(list)
    for i, m in enumerate(C.meta):
        by[C.key(i), m["e"]].append(np.log2(C.f0[i][C.f0[i] > 0]))
    out = {}
    for (k, _), x in by.items():
        if len(x) >= 5:
            lo, hi = np.quantile(np.concatenate(x), [0.01, 0.99]); a, b = out.get(k, (99.0, 0.0))
            out[k] = (float(min(a, lo)), float(max(b, hi)))
    return out


@torch.no_grad()
def tune(aco, pf, C, va, styles, dev):
    """Chooses how freely melody and timing vary, so that unseen clips come out as lively as the real ones."""
    wide = lambda q: float(np.quantile(q, 0.9) - np.quantile(q, 0.1))
    res = {"melody": {}, "timing": {}}; move = lambda q, on: float(np.abs(np.diff(q))[on[1:] & on[:-1]].mean())

    def melody():
        for k in range(0, len(va), 16):
            idx = va[k:k + 16]; b = C.batch(idx, styles, dev)
            enc, _, fc = speaking_cond(aco, b["cols"], b["g"], b["d"], b["emo"], b["ids"], b["shift"], b["pm"])
            lf = pf.sample_melody(spread_out(enc, b["at"], b["fm"]), fc, aco.base_log_f0(b["g"], b["d"]), mask=b["fm"])[0].cpu().numpy()
            for j, i in enumerate(idx):
                on = C.f0[i] > 0; q = lf[j][:len(on)]
                if (on[1:] & on[:-1]).any():
                    yield wide(C.lf[i][on]), wide(q[on]), move(C.lf[i], on), move(q, on)
    for temp in (0.55, 0.65, 0.75, 0.85, 0.95, 1.05):
        pf.temp = {"melody": temp, "timing": temp, "smooth": 5}; tim = []; mel = [x[:2] for x in melody()]
        for k in range(0, len(va), 16):
            idx = va[k:k + 16]; b = C.batch(idx, styles, dev)
            enc, _, fc = speaking_cond(aco, b["cols"], b["g"], b["d"], b["emo"], b["ids"], b["shift"], b["pm"])
            ld = pf.sample_log_dur(enc, fc, mask=b["pm"]).cpu().numpy()
            for j, i in enumerate(idx):
                snd = np.flatnonzero(C.toks[i][:, 0] > 0)
                tim.append((np.log(C.durs[i][snd]).std(), np.log(np.clip(np.exp(ld[j][snd]), 1, 70)).std()))
        for name, x in (("melody", mel), ("timing", tim)):
            m = np.median(x, 0); res[name][temp] = float(m[1] / max(m[0], 1e-6))
    pf.temp = {n: min(q, key=lambda t: abs(q[t] - 1)) for n, q in res.items()}
    shake = {}
    for k in (1, 3, 5, 7, 9, 11):
        pf.temp["smooth"] = k; m = np.median([x[2:] for x in melody()], 0); shake[k] = float(m[1] / max(m[0], 1e-6))
    pf.temp["smooth"] = min(shake, key=lambda k: abs(shake[k] - 1))
    res["smooth"] = shake
    for n, q in res.items():
        print(f"{n} liveliness by setting:", {t: f"{v:.0%}" for t, v in q.items()}, "-> chosen", pf.temp[n], flush=True)


@torch.no_grad()
def compare(aco, pf, C, va, styles, dev):
    """Unseen clips: how lively are the old and new melody and timing next to the real speaker?"""
    pf.eval(); got = defaultdict(list)
    wide = lambda q: float(np.quantile(q, 0.9) - np.quantile(q, 0.1)) * 12
    for i in va:
        b = C.batch([i], styles, dev); m = C.meta[i]
        s = styles.get(C.key(i), {}).get(m["e"]) or {}
        enc, ld, fc = speaking_cond(aco, b["cols"], b["g"], b["d"], b["emo"], b["ids"], b["shift"])
        ee = spread_out(enc, b["at"], b["fm"])
        lf, v, en = aco.predict_prosody(ee, fc, b["g"], b["d"])
        on = (v[0] > 0).cpu().numpy() & (C.f0[i] > 0)
        if on.sum() < 20:
            continue
        old = lf[0].float().cpu().numpy(); mid = old[on].mean(); old = mid + (old - mid) * s.get("spread", 1.0) + s.get("pitch", 0.0) / 12
        nlf, nen = pf.sample_melody(ee, fc, aco.base_log_f0(b["g"], b["d"]))
        snd = C.toks[i][:, 0] > 0
        dur = [C.durs[i][snd].astype(float), np.exp(ld[0].float().cpu().numpy()[snd]) * s.get("rate", 1.0), np.exp(pf.sample_log_dur(enc, fc)[0].cpu().numpy()[snd])]
        row = []
        for p, e, u in zip((C.lf[i], old, nlf[0].cpu().numpy()), (C.en[i], en[0].float().cpu().numpy(), nen[0].cpu().numpy()), dur):
            step = np.abs(np.diff(p))[on[1:] & on[:-1]]
            row.append((float(np.median(p[on])) * 12, wide(p[on]), float(step.mean()) * 1200, wide(e[on]) / 12, u.sum(), float(np.log(np.maximum(u, 1)).std())))
        for k in ("all", "emotional" if m["e"] != "NEU" else "neutral", "female" if not m["g"] else "male", m["lang"]):
            got[k].append(row)
    print("UNSEEN CLIPS, compared with the real speaker (100% = as lively as real):")
    for k, x in got.items():
        x = np.array(x)
        for j, name in ((1, "old"), (2, "NEW")):
            r = np.median(x[:, j, 1:], 0) / np.maximum(np.median(x[:, 0, 1:], 0), 1e-6)
            print(f"  {k:9s} {name} | pitch {np.median(x[:, j, 0] - x[:, 0, 0]):+.1f} semitones | melody range {r[0]:.0%} | melody movement {r[1]:.0%} | loudness {r[2]:.0%} | speaking time {r[3]:.0%} | rhythm variety {r[4]:.0%}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["prep", "train"])
    ap.add_argument("--cache", required=True)
    ap.add_argument("--data", default="")
    ap.add_argument("--durs", default="")
    ap.add_argument("--ckpt", default="", help="finished voice; only read, never changed")
    ap.add_argument("--save", default="")
    ap.add_argument("--steps", type=int, default=15000)
    ap.add_argument("--bs", type=int, default=48)
    args = ap.parse_args()
    {"prep": prep, "train": train}[args.stage](args)
