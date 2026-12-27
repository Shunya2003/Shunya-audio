"""ShunyaVoice v1 — Weight-Preserving Multilingual Flow Matching Architecture + Mel PatchGAN.

Upgrades over v0 (`models_v5.py`):
  1. Expanded `p_emb` (41 -> 79) with acoustic-neighbor initialization for Indic phonemes.
  2. Zero-initialized residual `lang_emb` (8 x 64) added to `base_cond` so v0 English
     behavior is bit-for-bit identical at step 0.
  3. Expanded `src_emb` (5 -> 16) and `spk_emb` (1024 -> 2048) preserving all v0 rows.
  4. Optional zero-initialized `dt_mlp` (Shortcut / MeanFlow step-size conditioning) for
     Stage 3 distillation from 12 CFG steps (24 passes) down to 2-4 CFG-free steps.
  5. `MelPatchDiscV1`: Lightweight (~1.5M) 2D Multi-Scale Mel PatchGAN discriminator for
     Stage 2 texture sharpening without backpropagating through the vocoder.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import weight_norm

from phonemes_v1 import (
    INDIC_INIT_MAP,
    INDIC_PHONES,
    MAX_SPK_V0,
    MAX_SPK_V1,
    N_LANG,
    N_PHONES_V0,
    N_PHONES_V1,
    N_SRC_V0,
    N_SRC_V1,
    PHONE_TO_ID_V1,
)

SR = 24000
HOP = 256
N_FFT = 1024
N_MELS = 80


def sway_dt_schedule(steps: int, s: float = -1.0):
    """F5-TTS Sway Sampling (t_mid, dt) schedule summing cleanly to 1.0."""
    edges = []
    for i in range(steps + 1):
        u = i / steps
        edges.append(u + s * (math.cos(0.5 * math.pi * u) - 1.0 + u))
    edges[0], edges[-1] = 0.0, 1.0
    return [(0.5 * (edges[i] + edges[i + 1]), edges[i + 1] - edges[i]) for i in range(steps)]


def _make_mel_fb(sr=SR, n_fft=N_FFT, n_mels=N_MELS, fmin=40.0, fmax=11500.0):
    import numpy as np
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = math.log(6.4) / 27.0
    h2m = lambda h: np.where(h >= min_log_hz, min_log_mel + np.log(np.maximum(h, 1e-8) / min_log_hz) / logstep, h / f_sp)
    m2h = lambda m: np.where(m >= min_log_mel, min_log_hz * np.exp(logstep * (m - min_log_mel)), m * f_sp)
    fft_freqs = np.linspace(0.0, sr / 2.0, n_fft // 2 + 1)
    hz_pts = m2h(np.linspace(h2m(fmin), h2m(fmax), n_mels + 2))
    ramps = hz_pts[:, None] - fft_freqs[None, :]
    fdiff = np.diff(hz_pts)
    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for i in range(n_mels):
        lower = -ramps[i] / max(1e-8, fdiff[i])
        upper = ramps[i + 2] / max(1e-8, fdiff[i + 1])
        fb[i] = np.maximum(0.0, np.minimum(lower, upper)) * (2.0 / max(1e-8, hz_pts[i + 2] - hz_pts[i]))
    return torch.from_numpy(fb)


# ---------------------------------------------------------------------------
# 1. Shared Building Blocks (100% Weight-Compatible with v0 `models_v5.py`)
# ---------------------------------------------------------------------------
class OnnxISTFT1024(nn.Module):
    def __init__(self, n_fft=1024, hop=256):
        super().__init__()
        self.n_fft = n_fft
        self.hop = hop
        self.n_bins = n_fft // 2 + 1
        win = torch.hann_window(n_fft, periodic=True) / 2.0
        n = torch.arange(n_fft, dtype=torch.float32)
        k = torch.arange(self.n_bins, dtype=torch.float32)
        scale = torch.full((self.n_bins,), 2.0 / n_fft)
        scale[0] = 1.0 / n_fft
        scale[-1] = 1.0 / n_fft
        ang = (2.0 * math.pi / n_fft) * (k[:, None] * n[None, :])
        ker = torch.cat([
            torch.cos(ang) * scale[:, None] * win[None, :],
            -torch.sin(ang) * scale[:, None] * win[None, :],
        ], dim=0).unsqueeze(1)
        self.register_buffer("ker", ker)

    def forward(self, re, im):
        return F.conv_transpose1d(
            torch.cat([re, im], dim=1), self.ker, stride=self.hop, padding=self.n_fft // 2
        ).squeeze(1)


class ConvNeXtBlock(nn.Module):
    def __init__(self, dim=384, mid_dim=1152, k=7, cond_dim=64):
        super().__init__()
        self.dw = nn.Conv1d(dim, dim, k, padding=k // 2, groups=dim)
        self.norm = nn.GroupNorm(1, dim, eps=1e-6)
        self.pw1 = nn.Conv1d(dim, mid_dim, 1)
        self.pw2 = nn.Conv1d(mid_dim, dim, 1)
        self.film = nn.Linear(cond_dim, dim * 2)

    def forward(self, x, cond):
        h = self.norm(self.dw(x))
        g, b = self.film(cond).unsqueeze(-1).chunk(2, dim=1)
        h = h * (1.0 + 0.25 * torch.tanh(g)) + 0.25 * b
        return x + self.pw2(F.gelu(self.pw1(h)))


class Vocos37V5(nn.Module):
    """Frozen 24 kHz linear iSTFT vocoder (~11.3M params, loads `voc_best.pt` directly)."""
    def __init__(self, in_mels=80, dim=384, mid_dim=1152, n_blocks=10, max_spk=MAX_SPK_V0):
        super().__init__()
        self.n_bins = N_FFT // 2 + 1
        self.spk_emb = nn.Embedding(max_spk, 32)
        self.cond_net = nn.Sequential(nn.Linear(8 + 32, 128), nn.SiLU(), nn.Linear(128, 64))
        self.in_conv = nn.Conv1d(in_mels + 2, dim, 7, padding=3)
        self.blocks = nn.ModuleList([ConvNeXtBlock(dim, mid_dim, 7, 64) for _ in range(n_blocks)])
        self.post = nn.GroupNorm(1, dim, eps=1e-6)
        self.head = nn.Conv1d(dim, self.n_bins * 3, 1)
        self.istft = OnnxISTFT1024(N_FFT, HOP)

    def forward(self, mel, f0, vuv, gender, depth, emo, spk_id):
        mel_n = (mel + 5.5) / 2.5
        f0_n = (torch.log2(f0.clamp(min=50.0)) - 7.2) * vuv
        cond = self.cond_net(torch.cat([gender, depth, emo, self.spk_emb(spk_id)], dim=-1))
        x = self.in_conv(torch.cat([mel_n, f0_n.unsqueeze(1), vuv.unsqueeze(1)], dim=1))
        for blk in self.blocks:
            x = blk(x, cond)
        out = self.head(self.post(x)).float()
        log_mag, p_re, p_im = out.split(self.n_bins, dim=1)
        mag = torch.exp(log_mag.clamp(-11.0, 5.5))
        p_norm = torch.sqrt(p_re ** 2 + p_im ** 2 + 1e-6)
        return self.istft(mag * (p_re / p_norm), mag * (p_im / p_norm))


class FiLMLayerNorm(nn.Module):
    def __init__(self, dim, cond_dim=128):
        super().__init__()
        self.norm = nn.LayerNorm(dim, eps=1e-5)
        self.proj = nn.Linear(cond_dim, dim * 2)

    def forward(self, x, cond):
        h = self.norm(x)
        g, b = self.proj(cond).unsqueeze(1).chunk(2, dim=-1)
        return h * (1.0 + 0.25 * torch.tanh(g)) + 0.25 * b


class ConformerBlock(nn.Module):
    def __init__(self, dim=320, heads=8, ff=896, cond_dim=128, k=5):
        super().__init__()
        self.heads = heads
        self.hd = dim // heads
        self.n1 = FiLMLayerNorm(dim, cond_dim)
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.n2 = FiLMLayerNorm(dim, cond_dim)
        self.dw = nn.Conv1d(dim, dim, k, padding=k // 2, groups=dim)
        self.ff1 = nn.Linear(dim, ff)
        self.ff2 = nn.Linear(ff, dim)

    def forward(self, x, cond, mask=None):
        b, t, d = x.shape
        h = self.n1(x, cond)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(b, t, self.heads, self.hd).transpose(1, 2)
        k = k.view(b, t, self.heads, self.hd).transpose(1, 2)
        v = v.view(b, t, self.heads, self.hd).transpose(1, 2)
        att = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.hd)
        if mask is not None:
            att = att.masked_fill(~mask[:, None, None, :], -1e4)
        ctx = torch.matmul(F.softmax(att, dim=-1), v).transpose(1, 2).contiguous().view(b, t, d)
        x = x + self.proj(ctx)
        h2 = self.n2(x, cond)
        h2 = h2 + self.dw(h2.transpose(1, 2)).transpose(1, 2)
        return x + self.ff2(F.gelu(self.ff1(h2)))


class FlowStageBlockV5(nn.Module):
    def __init__(self, dim=384, mid_dim=1024, heads=6, k=7, cond_dim=128):
        super().__init__()
        self.cn1 = ConvNeXtBlock(dim, mid_dim, k, cond_dim)
        self.att = ConformerBlock(dim, heads, dim * 2, cond_dim, k=5)
        self.cn2 = ConvNeXtBlock(dim, mid_dim, k, cond_dim)

    def forward(self, x_bct, cond, pos_bt, mask=None):
        h = self.cn1(x_bct, cond)
        ht = h.transpose(1, 2) + 0.1 * pos_bt
        ht = self.att(ht, cond, mask)
        return self.cn2(ht.transpose(1, 2), cond)


class SinusoidalPos(nn.Module):
    def __init__(self, dim):
        super().__init__()
        half = dim // 2
        self.register_buffer(
            "inv", torch.exp(-math.log(10000.0) * torch.arange(half, dtype=torch.float32) / max(1, half - 1))
        )

    def forward(self, n, dev):
        pos = torch.arange(n, device=dev, dtype=torch.float32)[:, None] * self.inv[None, :]
        return torch.cat([torch.sin(pos), torch.cos(pos)], dim=-1).unsqueeze(0)


class RefStyleEncoderV5(nn.Module):
    def __init__(self, in_ch=82, style_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, 192, 5, padding=2), nn.GroupNorm(8, 192), nn.SiLU(),
            nn.Conv1d(192, 192, 5, stride=2, padding=2), nn.GroupNorm(8, 192), nn.SiLU(),
            nn.Conv1d(192, 256, 5, stride=2, padding=2), nn.GroupNorm(8, 256), nn.SiLU(),
        )
        self.attn = nn.Conv1d(256, 1, 1)
        self.mu = nn.Linear(256, style_dim)
        self.logvar = nn.Linear(256, style_dim)

    def forward(self, mel_norm, log_f0_norm, en_norm, frame_mask=None):
        x = torch.cat([mel_norm, log_f0_norm.unsqueeze(1), en_norm.unsqueeze(1)], dim=1)
        h = self.net(x)
        w = self.attn(h)
        if frame_mask is not None:
            m = F.avg_pool1d(frame_mask.float().unsqueeze(1), 4, 4, ceil_mode=True)[:, :, :h.shape[2]] > 0.5
            w = w.masked_fill(~m, -1e4)
        pooled = (h * F.softmax(w, dim=-1)).sum(dim=-1)
        return self.mu(pooled), self.logvar(pooled).clamp(-6.0, 2.0)


# ---------------------------------------------------------------------------
# 2. AcousticFlowV1 (~29.6M params): Multilingual + Shortcut-Ready OT-CFM
# ---------------------------------------------------------------------------
class AcousticFlowV1(nn.Module):
    def __init__(
        self,
        dim=320,
        flow_dim=384,
        style_dim=64,
        enc_layers=6,
        flow_layers=6,
        n_phones=N_PHONES_V1,
        n_src=N_SRC_V1,
        n_lang=N_LANG,
        max_spk=MAX_SPK_V1,
        use_shortcut=False,
    ):
        super().__init__()
        self.dim = dim
        self.flow_dim = flow_dim
        self.style_dim = style_dim
        self.use_shortcut = use_shortcut

        self.p_emb = nn.Embedding(n_phones, dim)
        self.s_emb = nn.Embedding(4, dim)
        self.b_emb = nn.Embedding(4, dim)
        self.pu_emb = nn.Embedding(5, dim)
        self.pos = SinusoidalPos(dim)
        self.pos_flow = SinusoidalPos(flow_dim)

        self.spk_emb = nn.Embedding(max_spk, 48)
        self.src_emb = nn.Embedding(n_src, 16)
        self.base_cond_mlp = nn.Sequential(nn.Linear(8 + 48 + 16, 128), nn.SiLU(), nn.Linear(128, 64))

        # Zero-initialized residual language embedding (exact v0 parity at step 0)
        self.lang_emb = nn.Embedding(n_lang, 64)
        nn.init.zeros_(self.lang_emb.weight)

        self.ref_style = RefStyleEncoderV5(82, style_dim)
        self.text_style_pred = nn.Sequential(nn.Linear(dim + 64, 160), nn.SiLU(), nn.Linear(160, style_dim))
        self.uncond_flow = nn.Parameter(torch.zeros(1, 128))

        self.enc_blks = nn.ModuleList([ConformerBlock(dim, 8, 896, 64, 5) for _ in range(enc_layers)])
        self.dur_head = nn.Sequential(nn.Conv1d(dim, dim, 3, padding=1), nn.SiLU(), nn.Conv1d(dim, 1, 1))

        self.al_text = nn.Conv1d(dim, 80, 3, padding=1)
        self.al_mel = nn.Conv1d(80, 80, 3, padding=1)

        self.pro_blks = nn.ModuleList([ConformerBlock(dim, 8, 640, 128, 7) for _ in range(2)])
        self.f0_head = nn.Linear(dim, 1)
        self.vuv_head = nn.Linear(dim, 1)
        self.en_head = nn.Linear(dim, 1)

        self.t_mlp = nn.Sequential(nn.Linear(1, 64), nn.SiLU(), nn.Linear(64, 64))
        # Optional zero-init step-size embedding for Stage 3 Shortcut/MeanFlow distillation
        self.dt_mlp = nn.Sequential(nn.Linear(1, 64), nn.SiLU(), nn.Linear(64, 64))
        nn.init.zeros_(self.dt_mlp[-1].weight)
        nn.init.zeros_(self.dt_mlp[-1].bias)

        self.flow_in = nn.Conv1d(80 + dim + 2 + 64, flow_dim, 5, padding=2)
        self.flow_blks = nn.ModuleList([FlowStageBlockV5(flow_dim, 1024, 6, 7, 128) for _ in range(flow_layers)])
        self.flow_out = nn.Conv1d(flow_dim, 80, 3, padding=1)

    def base_log_f0(self, gender, depth):
        return 7.714 - 0.807 * gender - 0.28 * depth

    def build_base_cond(self, gender, depth, emo, spk_id, src_id, lang_id=None):
        bc = self.base_cond_mlp(torch.cat([gender, depth, emo, self.spk_emb(spk_id), self.src_emb(src_id)], dim=-1))
        if lang_id is not None:
            bc = bc + self.lang_emb(lang_id)
        return bc

    def encode(self, phones, stress, bound, punct, gender, depth, emo, spk_id, src_id, lang_id=None, mask=None):
        base_cond = self.build_base_cond(gender, depth, emo, spk_id, src_id, lang_id)
        x = (self.p_emb(phones) + self.s_emb(stress) + self.b_emb(bound) + self.pu_emb(punct)
             + self.pos(phones.shape[1], phones.device))
        for blk in self.enc_blks:
            x = blk(x, base_cond, mask)
        log_dur = self.dur_head(x.transpose(1, 2)).squeeze(1)
        if mask is not None:
            m = mask.float().unsqueeze(-1)
            pooled_x = (x * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
        else:
            pooled_x = x.mean(dim=1)
        pred_style = self.text_style_pred(torch.cat([pooled_x, base_cond], dim=-1))
        full_cond = torch.cat([base_cond, pred_style], dim=-1)
        return x, log_dur, base_cond, pred_style, full_cond

    def align_scores(self, enc, mel_norm, phone_mask=None):
        te = F.normalize(self.al_text(enc.transpose(1, 2).float()), dim=1)
        me = F.normalize(self.al_mel(mel_norm.float()), dim=1)
        scores = 8.0 * torch.bmm(te.transpose(1, 2), me)
        if phone_mask is not None:
            scores = scores.masked_fill(~phone_mask.unsqueeze(-1), -1e4)
        return F.log_softmax(scores, dim=1)

    def predict_prosody(self, enc_exp, full_cond, gender, depth, mask=None):
        h = enc_exp + self.pos(enc_exp.shape[1], enc_exp.device)
        for blk in self.pro_blks:
            h = blk(h, full_cond, mask)
        log_f0 = self.base_log_f0(gender, depth) + 0.70 * torch.tanh(self.f0_head(h).squeeze(-1))
        return log_f0, self.vuv_head(h).squeeze(-1), self.en_head(h).squeeze(-1)

    def flow_velocity(self, x_t, t_scalar, enc_exp, log_f0, en_norm, flow_cond, mask=None, dt_scalar=None):
        te = self.t_mlp(t_scalar)
        if self.use_shortcut and dt_scalar is not None:
            te = te + self.dt_mlp(dt_scalar)
        te = te.unsqueeze(-1).expand(-1, -1, x_t.shape[2])
        inp = torch.cat([x_t, enc_exp.transpose(1, 2), (log_f0 - 7.3).unsqueeze(1), en_norm.unsqueeze(1), te], dim=1)
        h = self.flow_in(inp)
        pos_f = self.pos_flow(x_t.shape[2], x_t.device)
        for blk in self.flow_blks:
            h = blk(h, flow_cond, pos_f, mask)
        return self.flow_out(h)

    @torch.no_grad()
    def sample_mel(self, enc_exp, log_f0, en_norm, full_cond, z_init, steps=12, cfg_scale=1.8, sway_s=-1.0, mask=None):
        x = z_init.float()
        b = x.shape[0]
        if self.use_shortcut:
            # Fast 2-4 step CFG-free Shortcut/MeanFlow sampling
            for t_mid, dt in sway_dt_schedule(steps, sway_s):
                t_val = torch.full((b, 1), t_mid, device=x.device, dtype=x.dtype)
                dt_val = torch.full((b, 1), dt, device=x.device, dtype=x.dtype)
                v = self.flow_velocity(x, t_val, enc_exp, log_f0, en_norm, full_cond, mask, dt_scalar=dt_val)
                x = x + dt * v
            return x * 2.5 - 5.5
        uncond = self.uncond_flow.expand(b, -1)
        for t_mid, dt in sway_dt_schedule(steps, sway_s):
            t_val = torch.full((b, 1), t_mid, device=x.device, dtype=x.dtype)
            vc = self.flow_velocity(x, t_val, enc_exp, log_f0, en_norm, full_cond, mask)
            vu = self.flow_velocity(x, t_val, enc_exp, log_f0, en_norm, uncond, mask)
            x = x + dt * (vu + cfg_scale * (vc - vu))
        return x * 2.5 - 5.5


# ---------------------------------------------------------------------------
# 3. Stage 2: Lightweight 2D Multi-Scale Mel PatchGAN Discriminator (~1.5M)
# ---------------------------------------------------------------------------
class MelPatchBlock(nn.Module):
    def __init__(self, c=48):
        super().__init__()
        self.convs = nn.ModuleList([
            weight_norm(nn.Conv2d(1, c, (3, 7), stride=(1, 2), padding=(1, 3))),
            weight_norm(nn.Conv2d(c, c * 2, (3, 7), stride=(2, 2), padding=(1, 3))),
            weight_norm(nn.Conv2d(c * 2, c * 4, (3, 5), stride=(2, 2), padding=(1, 2))),
            weight_norm(nn.Conv2d(c * 4, c * 4, (3, 3), stride=(2, 1), padding=(1, 1))),
        ])
        self.post = weight_norm(nn.Conv2d(c * 4, 1, (3, 3), stride=1, padding=(1, 1)))

    def forward(self, x):
        feats = []
        for cv in self.convs:
            x = F.leaky_relu(cv(x), 0.1)
            feats.append(x)
        out = self.post(x)
        feats.append(out)
        return out.flatten(1), feats


class MelPatchDiscV1(nn.Module):
    """3-scale 2D PatchGAN over normalized 80-bin mel spectrograms.
    Sharpens formants & consonants without backprop through Vocos37V5.
    """
    def __init__(self, base_ch=48):
        super().__init__()
        self.scales = nn.ModuleList([MelPatchBlock(base_ch) for _ in range(3)])

    def forward(self, mel_real, mel_fake):
        # Input: (B, 80, T) -> (B, 1, 80, T)
        xr, xf = mel_real.unsqueeze(1), mel_fake.unsqueeze(1)
        ro, fo, rf, ff = [], [], [], []
        for idx, blk in enumerate(self.scales):
            if idx > 0:
                xr = F.avg_pool2d(xr, kernel_size=(2, 2), stride=(2, 2), ceil_mode=True)
                xf = F.avg_pool2d(xf, kernel_size=(2, 2), stride=(2, 2), ceil_mode=True)
            a, b = blk(xr)
            c, e = blk(xf)
            ro.append(a); rf.append(b); fo.append(c); ff.append(e)
        return ro, fo, rf, ff


# ---------------------------------------------------------------------------
# 4. Checkpoint Surgery: Load v0 `aco_last.pt` -> `AcousticFlowV1`
# ---------------------------------------------------------------------------
def load_v0_into_v1(
    model_v1: AcousticFlowV1,
    v0_ckpt_path: str,
    device="cpu",
    init_noise: float = 0.02,
    seed: int = 42,
):
    """Transfers 100% of v0 `aco_last.pt` weights into `AcousticFlowV1`.

    - Copies all backbone weights verbatim (raises if any non-expanded key is missing).
    - Copies `p_emb[:41]`, `src_emb[:5]`, `spk_emb[:1024]` verbatim.
    - Initializes `p_emb[41:79]` from acoustic-neighbor v0 phones + tiny Gaussian jitter.
    - Keeps `lang_emb` and `dt_mlp` output at strict 0.0 for exact v0 step-0 parity.
    """
    ck = torch.load(v0_ckpt_path, map_location=device, weights_only=False)
    v0_sd = ck["m"] if "m" in ck else ck
    v1_sd = model_v1.state_dict()

    gen = torch.Generator(device=device).manual_seed(seed)
    expanded_keys = {"p_emb.weight", "src_emb.weight", "spk_emb.weight"}
    new_v1_keys = {"lang_emb.weight", "dt_mlp.0.weight", "dt_mlp.0.bias", "dt_mlp.2.weight", "dt_mlp.2.bias"}

    copied = 0
    for k, v in v0_sd.items():
        if k in expanded_keys:
            continue
        if k not in v1_sd:
            raise KeyError(f"Unexpected v0 key missing in v1: {k}")
        if v1_sd[k].shape != v.shape:
            raise ValueError(f"Shape mismatch for {k}: v0={tuple(v.shape)} vs v1={tuple(v1_sd[k].shape)}")
        v1_sd[k].copy_(v)
        copied += 1

    # Verify no uninitialized backbone keys were missed
    expected_v0 = set(v1_sd.keys()) - expanded_keys - new_v1_keys
    missing = expected_v0 - set(v0_sd.keys())
    if missing:
        raise KeyError(f"Missing v0 keys for v1 backbone: {sorted(missing)}")

    # 1. Phone embeddings: exact copy 0..40 + acoustic-neighbor init 41..78
    v0_p = v0_sd["p_emb.weight"].to(device)
    v1_p = v1_sd["p_emb.weight"]
    v1_p[:N_PHONES_V0].copy_(v0_p)
    for ph in INDIC_PHONES:
        pid = PHONE_TO_ID_V1[ph]
        vec = torch.zeros_like(v0_p[0])
        for anchor_ph, w in INDIC_INIT_MAP[ph]:
            vec = vec + w * v0_p[PHONE_TO_ID_V1[anchor_ph]]
        if init_noise > 0:
            vec = vec + init_noise * torch.randn(vec.shape, generator=gen, device=device, dtype=vec.dtype)
        v1_p[pid].copy_(vec)

    # 2. Source embeddings: exact copy 0..4 + mean init 5..15
    v0_src = v0_sd["src_emb.weight"].to(device)
    v1_src = v1_sd["src_emb.weight"]
    v1_src[:N_SRC_V0].copy_(v0_src)
    src_mean = v0_src[:4].mean(dim=0, keepdim=True)
    v1_src[N_SRC_V0:].copy_(src_mean + 0.01 * torch.randn(v1_src[N_SRC_V0:].shape, generator=gen, device=device))

    # 3. Speaker embeddings: exact copy 0..1023 + mean init 1024..2047
    v0_spk = v0_sd["spk_emb.weight"].to(device)
    v1_spk = v1_sd["spk_emb.weight"]
    v1_spk[:MAX_SPK_V0].copy_(v0_spk)
    if v1_spk.shape[0] > MAX_SPK_V0:
        spk_mean = v0_spk[1:MAX_SPK_V0].mean(dim=0, keepdim=True)
        v1_spk[MAX_SPK_V0:].copy_(spk_mean + 0.02 * torch.randn(v1_spk[MAX_SPK_V0:].shape, generator=gen, device=device))

    # 4. Strict zero-init on lang_emb & dt_mlp output
    v1_sd["lang_emb.weight"].zero_()
    v1_sd["dt_mlp.2.weight"].zero_()
    v1_sd["dt_mlp.2.bias"].zero_()

    model_v1.load_state_dict(v1_sd)
    return {"v0_step": ck.get("step", -1), "copied_tensors": copied, "n_phones": v1_p.shape[0]}
