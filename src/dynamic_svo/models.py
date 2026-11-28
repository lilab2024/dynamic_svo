# Controller architectures (D060). Each maps (B, HISTORY_STEPS, N_FEATURES) to (B,) accelerations in m/s2.
import torch
from torch import nn

from . import constants as C


class LSTMPolicy(nn.Module):
    def __init__(self, hidden=64, layers=2):
        super().__init__()
        self.lstm = nn.LSTM(C.N_FEATURES, hidden, num_layers=layers, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def forward(self, hist):
        out, _ = self.lstm(hist)
        return C.FEATURE_SCALE['accel'] * self.head(out[:, -1]).squeeze(-1)


class _CausalBlock(nn.Module):
    def __init__(self, ch, dilation, k=3):
        super().__init__()
        self.pad = (k - 1) * dilation
        self.conv = nn.Conv1d(ch, ch, k, dilation=dilation)
        self.act = nn.ReLU()

    def forward(self, x):
        y = self.conv(nn.functional.pad(x, (self.pad, 0)))
        return x + self.act(y)


class TCNPolicy(nn.Module):
    def __init__(self, ch=64, dilations=(1, 2, 4, 8)):
        super().__init__()
        self.inp = nn.Conv1d(C.N_FEATURES, ch, 1)
        self.blocks = nn.Sequential(*[_CausalBlock(ch, d) for d in dilations])
        self.head = nn.Linear(ch, 1)

    def forward(self, hist):
        y = self.blocks(self.inp(hist.transpose(1, 2)))
        return C.FEATURE_SCALE['accel'] * self.head(y[:, :, -1]).squeeze(-1)


class _MambaLayer(nn.Module):
    # Selective state-space layer in plain PyTorch (sequential scan over the 30-step history).
    def __init__(self, d=64, n_state=16, k_conv=4):
        super().__init__()
        self.in_proj = nn.Linear(d, 2 * d)
        self.conv = nn.Conv1d(d, d, k_conv, groups=d)
        self.k = k_conv
        self.dt = nn.Linear(d, d)
        self.bc = nn.Linear(d, 2 * n_state)
        self.A_log = nn.Parameter(torch.log(torch.arange(1, n_state + 1, dtype=torch.float32)).repeat(d, 1))
        self.D = nn.Parameter(torch.ones(d))
        self.out = nn.Linear(d, d)
        self.norm = nn.LayerNorm(d)
        self.n = n_state

    def forward(self, x):
        u, z = self.in_proj(x).chunk(2, dim=-1)
        u = self.conv(nn.functional.pad(u.transpose(1, 2), (self.k - 1, 0))).transpose(1, 2)
        u = nn.functional.silu(u)
        dt = nn.functional.softplus(self.dt(u))
        Bm, Cm = self.bc(u).split(self.n, dim=-1)
        A = -torch.exp(self.A_log.to(x.dtype))
        h = torch.zeros(x.shape[0], x.shape[2], self.n, dtype=x.dtype, device=x.device)
        ys = []
        for t in range(x.shape[1]):
            h = torch.exp(dt[:, t, :, None] * A) * h + dt[:, t, :, None] * Bm[:, t, None, :] * u[:, t, :, None]
            ys.append((h * Cm[:, t, None, :]).sum(-1) + self.D * u[:, t])
        y = torch.stack(ys, dim=1) * nn.functional.silu(z)
        return self.norm(x + self.out(y))


class MambaPolicy(nn.Module):
    def __init__(self, d=64, layers=2):
        super().__init__()
        self.inp = nn.Linear(C.N_FEATURES, d)
        self.layers = nn.ModuleList([_MambaLayer(d) for _ in range(layers)])
        self.head = nn.Linear(d, 1)

    def forward(self, hist):
        x = self.inp(hist)
        for layer in self.layers:
            x = layer(x)
        return C.FEATURE_SCALE['accel'] * self.head(x[:, -1]).squeeze(-1)


class _Encoder(nn.Module):
    def __init__(self, d=64, heads=4, layers=2, ff=128, attn_res=False):
        super().__init__()
        self.inp = nn.Linear(C.N_FEATURES, d)
        self.pos = nn.Parameter(torch.zeros(1, C.HISTORY_STEPS, d))
        self.layers = nn.ModuleList([nn.TransformerEncoderLayer(d, heads, ff, dropout=0.0, batch_first=True) for _ in range(layers)])
        self.attn_res = attn_res
        if attn_res:
            self.depth_logits = nn.ParameterList([nn.Parameter(torch.zeros(i + 1)) for i in range(layers + 1)])

    def forward(self, hist):
        x = self.inp(hist) + self.pos[:, -hist.shape[1]:]
        if not self.attn_res:
            for layer in self.layers:
                x = layer(x)
            return x
        outs = [x]
        for i, layer in enumerate(self.layers):
            w = torch.softmax(self.depth_logits[i], dim=0)
            outs.append(layer(sum(w[j] * outs[j] for j in range(len(outs)))))
        w = torch.softmax(self.depth_logits[-1], dim=0)
        return sum(w[j] * outs[j + 1] for j in range(len(outs) - 1))


class TransformerPolicy(nn.Module):
    def __init__(self, attn_res=False):
        super().__init__()
        self.enc = _Encoder(attn_res=attn_res)
        self.head = nn.Linear(64, 1)

    def forward(self, hist):
        return C.FEATURE_SCALE['accel'] * self.head(self.enc(hist)[:, -1]).squeeze(-1)


class TransformerAttnResPolicy(TransformerPolicy):
    def __init__(self):
        super().__init__(attn_res=True)


class DiffusionPolicy(nn.Module):
    # Transformer encoder, prior head (the action, D067) and a denoiser trained with a DDPM noise loss (auxiliary).
    def __init__(self, d=64):
        super().__init__()
        self.enc = _Encoder()
        self.prior = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, 1))
        self.denoise = nn.Sequential(nn.Linear(d + 2, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 1))
        betas = torch.linspace(C.DIFFUSION_BETA[0], C.DIFFUSION_BETA[1], C.DIFFUSION_STEPS)
        self.register_buffer('alpha_bar', torch.cumprod(1.0 - betas, dim=0))

    def forward(self, hist):
        return C.FEATURE_SCALE['accel'] * self.prior(self.enc(hist)[:, -1]).squeeze(-1)

    def aux_loss(self, hist, target):
        c = self.enc(hist)[:, -1]
        x0 = (target / C.FEATURE_SCALE['accel'])[:, None].to(c.dtype)
        t = torch.randint(0, C.DIFFUSION_STEPS, (c.shape[0],), device=c.device)
        noise = torch.randn_like(x0)
        ab = self.alpha_bar.to(c.dtype)[t][:, None]
        xt = torch.sqrt(ab) * x0 + torch.sqrt(1.0 - ab) * noise
        tt = (t.to(c.dtype) / C.DIFFUSION_STEPS)[:, None]
        pred = self.denoise(torch.cat([c, xt, tt], dim=1))
        return ((pred - noise) ** 2).mean()


class VADv2Policy(nn.Module):
    # Transformer encoder and a distribution over a fixed vocabulary of accelerations (D066); the action is the
    # probability-weighted mean; auxiliary loss is cross-entropy to the vocabulary entry nearest to the target.
    def __init__(self, d=64):
        super().__init__()
        self.enc = _Encoder()
        self.head = nn.Linear(d, C.VADV2_VOCAB)
        self.register_buffer('vocab', torch.linspace(C.A_MIN, C.A_MAX, C.VADV2_VOCAB))
        self.register_buffer('vocab_ready', torch.zeros((), dtype=torch.bool))

    def prepare(self, samples):
        q = torch.tensor([(i + 0.5) / C.VADV2_VOCAB for i in range(C.VADV2_VOCAB)], dtype=torch.float64)
        v = torch.quantile(samples['target'].to(torch.float64), q)
        self.vocab.copy_(v.to(self.vocab.dtype))
        self.vocab_ready.fill_(True)

    def logits(self, hist):
        return self.head(self.enc(hist)[:, -1])

    def forward(self, hist):
        return (torch.softmax(self.logits(hist), dim=-1) * self.vocab.to(hist.dtype)).sum(-1)

    def aux_loss(self, hist, target):
        idx = (target[:, None].to(self.vocab.dtype) - self.vocab[None, :]).abs().argmin(dim=1)
        return nn.functional.cross_entropy(self.logits(hist), idx)


ARCHITECTURES = {'lstm': LSTMPolicy, 'tcn': TCNPolicy, 'mamba': MambaPolicy, 'transformer': TransformerPolicy,
                 'transformer_attnres': TransformerAttnResPolicy, 'diffusion': DiffusionPolicy, 'vadv2': VADv2Policy}


def build(arch):
    if arch not in ARCHITECTURES:
        raise ValueError('architecture not implemented yet: ' + str(arch))
    return ARCHITECTURES[arch]()


def n_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
