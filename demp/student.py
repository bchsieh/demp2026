"""DEmP2026 students: deterministic networks that output the 30 quantiles (Q30) of an object's PDz directly, in one pass.
They learn the calibrated out-of-fold PDz of the engression ensemble (the teacher, demp.stonet): every batch, the pinball loss of
the 30 quantiles against 64 teacher draws (the PDz at the probability levels (j + 0.5) / 64), every object weighted by 1 / n(z) of the
teacher's median redshift (capped); labeled training objects and unlabeled objects of the same fields (with the teacher PDz of the
student's fold) are used alike.  The epoch whose quantiles are closest to the teacher's on the validation objects (mean |dq| in
log(1 + z)) is kept.

The quantiles live on the standardized log(1 + z) scale of the teacher (model y_mean, y_std); the 30 outputs are the lowest quantile and
29 positive steps (softplus), so they are increasing by construction."""
import time

import numpy as np
import torch
import torch.nn as nn

from demp import quantiles as dq

N_DRAWS = 64
DRAW_LEVELS = (np.arange(N_DRAWS) + 0.5) / N_DRAWS


class Student(nn.Module):
    """MLP (Linear - BatchNorm - ReLU) x (layers - 1), then the 30 quantiles (first value + cumulative softplus steps)"""

    def __init__(self, in_dim, layers, hidden, nq=dq.NQ):
        super().__init__()
        dims = [in_dim] + [hidden] * (layers - 1)
        self.body = nn.Sequential(*[nn.Sequential(nn.Linear(dims[i], hidden), nn.BatchNorm1d(hidden), nn.ReLU()) for i in range(layers - 1)])
        self.head = nn.Linear(hidden, nq)

    def forward(self, x):
        o = self.head(self.body(x))
        return torch.cat([o[:, :1], o[:, :1] + torch.cumsum(nn.functional.softplus(o[:, 1:]), 1)], 1)


def build(in_dim, scfg, state, device='cpu'):
    """student for estimation: eval mode, BatchNorm folded into the Linear layers (float64 on the CPU, as stonet.build)"""
    net = Student(in_dim, int(scfg['layers']), int(scfg['hidden'])); net.load_state_dict(state); net.eval()
    for i, layer in enumerate(net.body):
        lin, bn = layer[0], layer[1]
        sc = bn.weight.double() / torch.sqrt(bn.running_var.double() + bn.eps)
        fl = nn.Linear(lin.in_features, lin.out_features)
        fl.weight.data = (lin.weight.double() * sc[:, None]).float()
        fl.bias.data = ((lin.bias.double() - bn.running_mean.double()) * sc + bn.bias.double()).float()
        net.body[i] = nn.Sequential(fl, nn.ReLU())
    return net.to(torch.device(device)).eval()


def nz_weights(lz, cap):
    """1 / n(z) weights from the teacher's median log(1 + z) (bins of 0.1), capped at cap x the median weight, mean 1"""
    b = np.floor(np.asarray(lz, np.float64) / 0.1).astype(np.int64); b -= b.min()
    n = np.bincount(b); w = np.minimum(np.median(n[b]) / n[b], float(cap))
    return (w / w.mean()).astype(np.float32)


def train(x, d, w, xv, qv, scfg, seed, device='cpu', threads=None, log=print):
    """one student: inputs x (N, D) float32, teacher draws d (N, 64) and weights w (N,) of its training objects; validation inputs xv
    and teacher quantiles qv (Nv, 30); all on the standardized log(1 + z) scale -> (state of the best epoch, best epoch, history)"""
    dev = torch.device(device)
    if threads:
        torch.set_num_threads(int(threads))
    torch.manual_seed(int(seed))
    xt, dt, wt = (torch.as_tensor(a, device=dev) for a in (x, d, w))
    xv, qv = torch.as_tensor(xv, device=dev), torch.as_tensor(qv, device=dev)
    net = Student(x.shape[1], int(scfg['layers']), int(scfg['hidden'])).to(dev)
    E, B = int(scfg['epochs']), int(scfg['batch']); nb = len(x) // B + (len(x) % B > 1)      # a last batch of one object is dropped
    opt = torch.optim.Adam(net.parameters(), lr=float(scfg['lr']))
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, E * nb)
    tau = torch.as_tensor(dq.LEVELS, device=dev, dtype=torch.float32)[None, :, None]
    best, state, bep, hist, t0 = np.inf, None, -1, [], time.time()
    for ep in range(E):
        net.train(); perm = torch.randperm(len(x), device=dev)
        for b in range(nb):
            i = perm[b * B:(b + 1) * B]
            r = dt[i][:, None, :] - net(xt[i])[:, :, None]
            loss = (wt[i] * torch.maximum(tau * r, (tau - 1) * r).mean((1, 2))).mean()
            opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        net.eval()
        with torch.no_grad():
            lv = float(torch.cat([(net(xv[s:s + 65536]) - qv[s:s + 65536]).abs().mean(1) for s in range(0, len(xv), 65536)]).mean())
        hist.append(lv)
        if lv < best:
            best, bep, state = lv, ep, {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        if ep % 10 == 0 or ep == E - 1:
            log(f'[DEmP2026] epoch {ep}: validation |dq| {lv:.5f} (best {best:.5f} at {bep}) {time.time() - t0:.0f} s')
    return state, bep, hist


@torch.no_grad()
def quantiles(nets, x, device='cpu', batch=65536):
    """(N, 30) float64 quantiles on the standardized log(1 + z) scale, averaged over the students nets"""
    out = np.zeros((len(x), dq.NQ))
    for net in nets:
        for s in range(0, len(x), batch):
            out[s:s + batch] += net(torch.as_tensor(x[s:s + batch], device=device)).double().cpu().numpy()
    return out / max(len(nets), 1)
