"""DEmP2026 core: an engression network (Shen & Meinshausen 2023, arXiv:2307.00835) for p(log(1 + z) | photometry).

A stochastic MLP: every hidden layer receives its input concatenated with noise_dim standard-normal values, so that repeated forward passes
of one object draw from its conditional distribution; trained with the energy score.  Architecture and training follow the engression
package 1.1.0 (StoNet, add_bn, noise in every layer; Adam, two draws per object, best validation epoch kept); DEmP2026 adds a cosine
learning-rate schedule (lr_schedule), more draws per object in the loss (loss_draws), noise augmentation (train(aug=...): every batch, each
input gets an extra Gaussian perturbation from the object's own measurement errors) and band hiding (train(mask=...): every batch, randomly
chosen objects get bands hidden, network.mask_bands).

Inference noise is NOT torch's random generator (whose CPU and GPU streams differ): every normal value is a hash of (network seed,
global object index, draw, layer, unit), computed with exact integer arithmetic on either device and mapped through the inverse normal
CDF.  The draws of an object are therefore the same on CPU and GPU (up to float rounding) and do not depend on batching or chunking."""
import copy
import math
import os

import torch
import torch.nn as nn

M32 = 0xFFFFFFFF


def _fmix(x):
    """murmur3 32-bit finalizer on int64 tensors holding 32-bit values.  The products x * c (x, c < 2^32) wrap around in int64 on every
    torch backend (two's complement), and their low 32 bits - all that is kept - are exact"""
    x = x ^ (x >> 16); x = (x * 0x85EBCA6B) & M32
    x = x ^ (x >> 13); x = (x * 0xC2B2AE35) & M32
    return x ^ (x >> 16)


def hash_normal(seed, obj, n_draw, layer, dim, device):
    """(len(obj) * n_draw, dim) float32 standard normals; row r = draw r // len(obj) of object obj[r % len(obj)] (the row order of the
    package's x.repeat(sample_size, 1)); obj = int64 tensor of global object indices (< 2^32)."""
    o = obj.to(device=device, dtype=torch.int64)
    a = _fmix((o & M32) ^ (_fmix(torch.tensor((seed * 7919 + layer * 104729) & M32, device=device, dtype=torch.int64)) & M32))
    a = a.repeat(n_draw)[:, None]
    d = torch.arange(n_draw, device=device, dtype=torch.int64).repeat_interleave(len(obj))[:, None]
    u = torch.arange(dim, device=device, dtype=torch.int64)[None, :]
    assert n_draw < 2 ** 20 and dim <= 256
    return _iid_core(torch.device(device), a, d, u, torch.tensor(layer, device=device, dtype=torch.int64),
                     torch.tensor(seed & M32, device=device, dtype=torch.int64))


def _core(a, d, u, lay, sd):
    """the per-element part of hash_normal: a = per-object hash (rows), d = draw (rows), u = unit (columns)"""
    h = _fmix(a ^ (d * 4096 + (lay * 256 + u)))                     # < 2^32 for n_draw < 2^20: no mask needed
    h = _fmix(h ^ sd)
    return torch.special.ndtri((h.to(torch.float64) + 0.5) / 4294967296.0).to(torch.float32)


_COMPILED = {}


def _iid_core(device, *args):
    """_core on the CPU as plain torch; on GPUs fused into one kernel by torch.compile (faster; the integers are
    exact either way and the noise equals the CPU's bit for bit).  Without a working compiler (e.g. no triton) or with the environment
    variable DEMP_NO_COMPILE set, the plain kernels are used."""
    if device.type != 'cuda' or _COMPILED.get('off') or os.environ.get('DEMP_NO_COMPILE'):
        return _core(*args)
    if 'core' not in _COMPILED:
        _COMPILED['core'] = torch.compile(_core, dynamic=True)
    try:
        return _COMPILED['core'](*args)
    except Exception as e:                                           # noqa: BLE001 - any compiler failure: fall back, same numbers
        import warnings
        warnings.warn(f'demp.stonet: torch.compile failed ({type(e).__name__}); noise from the plain GPU kernels (same values, slower)')
        _COMPILED['off'] = True
        return _core(*args)


class StoNet(nn.Module):
    """Stochastic MLP: layers Linear(in + noise, hidden) - BatchNorm - ReLU (n_layers - 1 of them), then Linear(hidden, 1).
    forward(x, noise) takes one noise tensor per hidden layer; noise None = torch.randn (training)."""

    def __init__(self, in_dim, n_layers=8, hidden=1024, noise_dim=100):
        super().__init__()
        self.noise_dim = noise_dim
        dims = [in_dim] + [hidden] * (n_layers - 1)
        self.hidden = nn.ModuleList([nn.Sequential(nn.Linear(dims[i] + noise_dim, hidden), nn.BatchNorm1d(hidden), nn.ReLU())
                                     for i in range(n_layers - 1)])
        self.out = nn.Linear(hidden, 1)

    def forward(self, x, noise=None):
        for i, layer in enumerate(self.hidden):
            eps = noise[i] if noise is not None else torch.randn(len(x), self.noise_dim, device=x.device)
            x = layer(torch.cat([x, eps], 1))
        return self.out(x)


def energy_loss(y, draws):
    """energy score of draws (m, B, 1) against y (B, 1): mean |draw - y| - 1/2 mean over pairs i != j |draw_i - draw_j|
    (for m = 2: the package's energy_loss_two_sample)"""
    m = len(draws)
    s1 = (draws - y[None]).abs().mean()
    s2 = (draws[:, None] - draws[None, :]).abs().sum((0, 1)).mean() / (m * (m - 1))
    return s1 - s2 / 2


def _net(in_dim, c):
    return StoNet(in_dim, c['layers'], c['hidden'], c.get('noise_dim', 100))


def train(x, y, x_val, y_val, net_cfg, seed, device='cpu', threads=None, log=print, aug=None, mask=None):
    """Train one network on standardized inputs x (N, D) float32 and responses y (N,) (standardized log(1 + z)).
    net_cfg: layers, hidden, noise_dim, lr, lr_schedule ('constant' / 'cosine'), epochs, batch, loss_draws.
    The parameters of the epoch with the lowest validation energy loss (two draws, evaluated every epoch) are kept.
    aug: (S (N, n_src) per-object sigma of each noise source, M (n_src, D) loading of a unit source on the standardized inputs,
    K (N, D) 0/1 keep mask (0 = missing input, not perturbed)): x_batch + (randn * S) @ M * K, new noise every batch.
    mask (band hiding): (p, [(positions, values) per band]): every batch, a fraction p of the objects gets one random band hidden - the
    listed input positions set to the listed values (the standardized median fill and missing indicator = 1), as for a real missing band.
    mask (donor patterns): (p, dict(P (n_patterns, D) 0/1 hidden positions,
    V (D,) values, I (n_donors,) pattern of each donor[, W (n_donors,) cumulative draw probabilities])): a hidden object gets the pattern
    of a random donor (uniform, or drawn with W).
    -> (state_dict on the CPU, best epoch, list of (epoch, validation loss))"""
    if threads:
        torch.set_num_threads(int(threads))
    torch.manual_seed(seed)
    dev = torch.device(device)
    net = _net(x.shape[1], net_cfg).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=net_cfg['lr'])
    E, B, m = int(net_cfg['epochs']), int(net_cfg['batch']), int(net_cfg.get('loss_draws', 2))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=E) if net_cfg.get('lr_schedule', 'constant') == 'cosine' else None
    X, Y = torch.as_tensor(x, device=dev), torch.as_tensor(y, device=dev).reshape(-1, 1)
    Xv, Yv = torch.as_tensor(x_val, device=dev), torch.as_tensor(y_val, device=dev).reshape(-1, 1)
    if aug is not None:
        AS, AM, AK = (torch.as_tensor(a, device=dev, dtype=torch.float32) for a in aug)
    if mask is not None and isinstance(mask[1], dict):            # donor patterns (dense, one row per distinct pattern)
        mp = float(mask[0]); MD = (torch.as_tensor(mask[1]['P'], device=dev).bool(), torch.as_tensor(mask[1]['V'], device=dev, dtype=torch.float32),
                                   torch.as_tensor(mask[1]['I'], device=dev, dtype=torch.long))
        MW = torch.as_tensor(mask[1]['W'], device=dev, dtype=torch.float64) if 'W' in mask[1] else None     # weighted draws
    elif mask is not None:
        mp = float(mask[0]); MB = [(torch.as_tensor(p_, device=dev, dtype=torch.long), torch.as_tensor(v_, device=dev, dtype=torch.float32))
                                   for p_, v_ in mask[1]]
    gen = torch.Generator(device='cpu').manual_seed(seed + 1)
    best, best_state, best_ep, hist = math.inf, None, 0, []
    for ep in range(E):
        net.train()
        perm = torch.randperm(len(X), generator=gen).to(dev)
        nb = len(X) // B + (len(X) % B > 1)                             # a last batch of one object is dropped (BatchNorm)
        for b in range(nb):
            i = perm[b * B:(b + 1) * B]; xb = X[i]
            if aug is not None:
                xb = xb + (torch.randn(len(i), AS.shape[1], device=dev) * AS[i]) @ AM * AK[i]
            if mask is not None and isinstance(mask[1], dict):
                hide = torch.rand(len(i), device=dev) < mp
                don = (torch.randint(0, len(MD[2]), (len(i),), device=dev) if MW is None else
                       torch.searchsorted(MW, torch.rand(len(i), device=dev, dtype=torch.float64)).clamp_max(len(MD[2]) - 1))
                xb = torch.where(MD[0][MD[2][don]] & hide[:, None], MD[1][None, :], xb)
            elif mask is not None:
                hide = torch.rand(len(i), device=dev) < mp; band = torch.randint(0, len(MB), (len(i),), device=dev)
                xb = xb.clone()
                for k, (p_, v_) in enumerate(MB):
                    r = torch.nonzero(hide & (band == k)).squeeze(1)
                    if len(r):
                        xb[r[:, None], p_[None, :]] = v_[None, :]
            draws = torch.stack([net(xb) for _ in range(m)])            # separate passes (BatchNorm statistics per pass, as the package)
            loss = energy_loss(Y[i], draws)
            opt.zero_grad(); loss.backward(); opt.step()
        if sched:
            sched.step()
        net.eval()
        with torch.no_grad():
            vl = float(energy_loss(Yv, net(Xv.repeat(2, 1)).reshape(2, len(Xv), 1)))
        hist.append((ep + 1, vl))
        if vl < best:
            best, best_ep, best_state = vl, ep + 1, copy.deepcopy({k: v.detach().cpu() for k, v in net.state_dict().items()})
        if ep == 0 or (ep + 1) % 25 == 0:
            log(f'[DEmP2026] seed {seed}: epoch {ep + 1}/{E} validation energy loss {vl:.5f} (best {best:.5f}, epoch {best_ep})')
    return best_state, best_ep, hist


def build(in_dim, net_cfg, state, device='cpu'):
    """network for estimation from a saved state: eval mode, every BatchNorm folded into its Linear layer (faster forward pass; the folded
    weights are computed in float64 on the CPU, so CPU and GPU get the same network, and the outputs equal the unfolded network's to float
    rounding)"""
    net = _net(in_dim, net_cfg)
    net.load_state_dict(state); net.eval()
    for i, layer in enumerate(net.hidden):
        lin, bn = layer[0], layer[1]
        sc = bn.weight.double() / torch.sqrt(bn.running_var.double() + bn.eps)
        fl = nn.Linear(lin.in_features, lin.out_features)
        fl.weight.data = (lin.weight.double() * sc[:, None]).float()
        fl.bias.data = ((lin.bias.double() - bn.running_mean.double()) * sc + bn.bias.double()).float()
        net.hidden[i] = nn.Sequential(fl, nn.ReLU())
    return net.to(torch.device(device)).eval()


@torch.no_grad()
def sample(net, x, obj, n_draw, seed, device='cpu'):
    """(len(x), n_draw) float64 draws (standardized scale) for standardized inputs x of the objects with global indices obj; the noise
    of every hidden layer from hash_normal"""
    dev = torch.device(device)
    xr = torch.as_tensor(x, device=dev).repeat(n_draw, 1)
    oi = torch.as_tensor(obj, dtype=torch.int64)
    noise = [hash_normal(seed, oi, n_draw, l, net.noise_dim, dev) for l in range(len(net.hidden))]
    out = net(xr, noise).reshape(n_draw, len(x)).T
    return out.to(torch.float64)
