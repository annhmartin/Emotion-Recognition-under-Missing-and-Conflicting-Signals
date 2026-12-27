"""Evidential opinions, the two fusion rules of B6, and the B6 model, shared by the notebooks.

Notation as in the proposal: a network gives evidence e >= 0 for each of K classes;
alpha = e + 1, S = sum(alpha), belief b = e / S, uncertainty u = K / S and projected
probability p = alpha / S. UA-CMT can reuse opinion, conflict and edl_loss from here.

Fusion rules, written for evidence (a missing modality has zero evidence, the vacuous opinion):
* "ds", the reduced Dempster's rule of trusted multi-view classification (Han et al.; proposal
  Eq. ds). For two opinions it equals e = e1 + e2 + e1 * e2 / K, so for any number of
  modalities 1 + e / K = prod_m (1 + e_m / K). The rule is symmetric and associative, and a
  missing modality leaves the result unchanged. The fused u is never above the smallest u_m.
* "avg", averaging belief fusion as in ECML (Xu et al.): e = mean of e_m over the modalities
  that are present. For two opinions this is their Definition 1 (their Proposition 1); for
  more it is the symmetric N-source form. The fused u = K / mean(S_m) lies between the
  smallest and the largest u_m.
Neither rule raises u because two opinions disagree: disagreement only splits the belief,
which lowers the top probability."""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from meld_models import MODALITIES, StreamEncoder, inputs, masked_mean

RULES = ("ds", "avg")
PAIRS = ((0, 1), (0, 2), (1, 2))          # text-audio, text-video, audio-video


def opinion(evidence):
    """evidence [..., K] -> belief [..., K], uncertainty [...], projected probability [..., K]."""
    K = evidence.shape[-1]
    S = evidence.sum(-1) + K
    return evidence / S[..., None], K / S, (evidence + 1) / S[..., None]


def fuse(evidence, available, rule):
    """Fused evidence [B, K] from unimodal evidence [B, M, K] and availability [B, M] (bool)."""
    evidence = evidence * available[..., None].to(evidence.dtype)
    K = evidence.shape[-1]
    if rule == "ds":
        return K * torch.expm1(torch.log1p(evidence / K).sum(dim=1))
    if rule == "avg":
        return evidence.sum(dim=1) / available.sum(dim=1, keepdim=True).clamp(min=1).to(evidence.dtype)
    raise ValueError("rule must be 'ds' or 'avg'")


def conflict(evidence, available):
    """Degree of conflict (proposal Eq. conflict) for the pairs t-a, t-v, a-v: [B, 3],
    zero where a modality of the pair is missing."""
    _, u, p = opinion(evidence)
    out = []
    for m, n in PAIRS:
        c = 0.5 * (p[:, m] - p[:, n]).abs().sum(-1) * (1 - u[:, m]) * (1 - u[:, n])
        out.append(c * (available[:, m] & available[:, n]).to(c.dtype))
    return torch.stack(out, dim=1)


def edl_loss(alpha, y, beta):
    """Evidential loss of Sensoy et al. (proposal Eq. edl) per row: expected cross-entropy under
    Dir(alpha) plus beta times the KL divergence of the misleading evidence from Dir(1)."""
    K = alpha.shape[-1]
    onehot = F.one_hot(y, K).to(alpha.dtype)
    S = alpha.sum(-1)
    fit = (onehot * (torch.digamma(S)[:, None] - torch.digamma(alpha))).sum(-1)
    a = onehot + (1 - onehot) * alpha
    Sa = a.sum(-1)
    kl = (torch.lgamma(Sa) - math.lgamma(K) - torch.lgamma(a).sum(-1)
          + ((a - 1) * (torch.digamma(a) - torch.digamma(Sa)[:, None])).sum(-1))
    return fit + beta * kl


def consistency_loss(evidence, available):
    """ECML's consistency loss per row: sum over ordered pairs of present modalities of their
    conflict, divided by (number present - 1); zero with fewer than two present."""
    n = available.sum(dim=1).to(evidence.dtype)
    return 2 * conflict(evidence, available).sum(dim=1) / (n - 1).clamp(min=1)


class EvidentialLateFusion(nn.Module):
    """B6: per modality the stream encoder of B4, averaged over its real time steps, and an
    evidential head (layer norm, dropout, linear, softplus). The opinions are fused by a fixed
    rule; there is no cross-modal attention."""

    def __init__(self, widths, s, n_classes=7):
        super().__init__()
        d = s["d_model"]
        self.rule = s["rule"]
        self.streams = nn.ModuleList(StreamEncoder(w, s) for w in widths)
        self.heads = nn.ModuleList(nn.Sequential(nn.LayerNorm(d), nn.Dropout(s["dropout"]), nn.Linear(d, n_classes))
                                   for _ in widths)

    def unimodal_evidence(self, xs, lengths):
        """[B, 3, K], zero for missing modalities."""
        out = []
        for j, (x, enc, head) in enumerate(zip(xs, self.streams, self.heads)):
            pad = torch.arange(x.shape[1], device=x.device)[None, :] >= lengths[:, j:j + 1]
            h = masked_mean(enc(x, pad), lengths[:, j])
            out.append(F.softplus(head(h)) * (lengths[:, j:j + 1] > 0).to(h.dtype))
        return torch.stack(out, dim=1)

    def forward(self, xs, lengths):
        """(fused evidence [B, K], unimodal evidence [B, 3, K])."""
        ev = self.unimodal_evidence(xs, lengths)
        return fuse(ev, lengths > 0, self.rule), ev


def predict_b6(model, d, prior, batch=512):
    """For every utterance of a padded split: probabilities [n, K] (alpha / S of the fused
    opinion; the class shares `prior` where no modality is present), fused uncertainty u [n],
    unimodal u [n, 3] and conflicts [n, 3] (NaN where a modality is missing)."""
    model.eval()
    device = d["lengths"].device
    probs, u, u_m, conf = [], [], [], []
    with torch.no_grad():
        for i in range(0, len(d["uid"]), batch):
            idx = torch.arange(i, min(i + batch, len(d["uid"])), device=device)
            x, lengths = inputs(d, idx)
            fused, ev = model(x, lengths)
            avail = lengths > 0
            _, uf, pf = opinion(fused)
            _, um, _ = opinion(ev)
            c = conflict(ev, avail)
            pair_ok = torch.stack([avail[:, m] & avail[:, n] for m, n in PAIRS], dim=1)
            probs.append(pf.cpu().numpy())
            u.append(uf.cpu().numpy())
            u_m.append(torch.where(avail, um, torch.full_like(um, float("nan"))).cpu().numpy())
            conf.append(torch.where(pair_ok, c, torch.full_like(c, float("nan"))).cpu().numpy())
    out = {"probs": np.concatenate(probs).astype(np.float64), "u": np.concatenate(u).astype(np.float64),
           "u_m": np.concatenate(u_m), "conflict": np.concatenate(conf)}
    none = (d["lengths"] == 0).all(dim=1).cpu().numpy()
    out["probs"][none] = prior
    return out


def save_b6(path, model, widths, s, **extra):
    torch.save(dict(state=model.state_dict(), kind="B6_" + s["rule"], widths=widths, settings=s, **extra), path)


def load_b6(path, device):
    """(model, checkpoint) from save_b6."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = EvidentialLateFusion(ckpt["widths"], ckpt["settings"]).to(device)
    model.load_state_dict(ckpt["state"])
    return model.eval(), ckpt


def aurc_by(y, probs, confidence):
    """AURC of the predictions argmax(probs) when the lowest `confidence` is rejected first
    (ties averaged, as in meld_metrics.aurc, which ranks by the top probability)."""
    order = np.argsort(-confidence, kind="stable")
    conf, err = confidence[order], (probs.argmax(axis=1) != y)[order].astype(float)
    n = len(y)
    starts = np.flatnonzero(np.r_[True, conf[1:] != conf[:-1]])
    sizes = np.diff(np.r_[starts, n])
    group = np.repeat(np.arange(len(starts)), sizes)
    errors_in_group = np.add.reduceat(err, starts)
    errors_before = np.r_[0.0, np.cumsum(errors_in_group)[:-1]]
    position = np.arange(n) - starts[group] + 1
    expected = errors_before[group] + position / sizes[group] * errors_in_group[group]
    return float((expected / np.arange(1, n + 1)).mean())


def auroc(negatives, positives):
    """Probability that a positive scores above a negative (ties count half)."""
    neg = np.sort(np.asarray(negatives, dtype=float))
    pos = np.asarray(positives, dtype=float)
    below = np.searchsorted(neg, pos, side="left")
    ties = np.searchsorted(neg, pos, side="right") - below
    return float((below + 0.5 * ties).sum() / (len(pos) * len(neg)))


def check_rules(seed=0, n=2000, K=7):
    """Compares the evidence forms with the belief formulas of the proposal (Eq. ds) and of
    ECML (Definition 1) on random opinions; raises AssertionError on any mismatch."""
    g = torch.Generator().manual_seed(seed)
    e = torch.rand(n, 3, K, generator=g, dtype=torch.float64) * torch.rand(n, 3, 1, generator=g, dtype=torch.float64) * 50
    (b1, u1, _), (b2, u2, _), (b3, u3, _) = (opinion(e[:, j]) for j in range(3))

    def ds_beliefs(b1, u1, b2, u2):
        one_minus_c = (b1 * b2).sum(-1) + u1 + u2 - u1 * u2
        return (b1 * b2 + b1 * u2[:, None] + b2 * u1[:, None]) / one_minus_c[:, None], u1 * u2 / one_minus_c

    b12, u12 = ds_beliefs(b1, u1, b2, u2)
    b, u = ds_beliefs(b12, u12, b3, u3)
    bf, uf, _ = opinion(fuse(e, torch.ones(n, 3, dtype=torch.bool), "ds"))
    assert torch.allclose(bf, b, atol=1e-10) and torch.allclose(uf, u, atol=1e-10), "ds rule"
    assert (uf <= torch.minimum(torch.minimum(u1, u2), u3) + 1e-12).all(), "ds: u above the smallest u_m"
    two = torch.tensor([True, True, False]).expand(n, 3)
    bf, uf, _ = opinion(fuse(e, two, "avg"))
    assert torch.allclose(bf, (b1 * u2[:, None] + b2 * u1[:, None]) / (u1 + u2)[:, None], atol=1e-10), "avg belief"
    assert torch.allclose(uf, 2 * u1 * u2 / (u1 + u2), atol=1e-10), "avg uncertainty"
    one = torch.tensor([True, False, False]).expand(n, 3)
    for rule in RULES:
        assert torch.allclose(fuse(e, one, rule), e[:, 0], atol=1e-10), rule + ": one modality"
    return True
