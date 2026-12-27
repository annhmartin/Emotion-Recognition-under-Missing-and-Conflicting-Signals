"""UA-CMT, the uncertainty-aware cross-modal Transformer of the proposal, shared by the notebooks.

UA-CMT is B4 (meld_models.CrossModalTransformer: stream encoders, modality embeddings, a
classification token, fusion layers over all tokens) with the unimodal evidential heads of
B6 (meld_evidential) and the three additions of the proposal:
* reliability gates g_m = o_m * sigmoid(MLP_m([h_m; u_m; cbar_m])) (Eq. gate), from the
  modality summary h_m, its uncertainty u_m and its mean conflict cbar_m with the other
  available modalities;
* gated attention: every attention logit towards a token of modality m is shifted by
  log(g_m + eps) (Eq. attn); the tokens of a missing modality are masked, as in B4;
* the conflict discount alpha = 1 + (1 - c*)^gamma * e_f (Eqs. cstar and discount), where c*
  is the gate-weighted mean of the pairwise conflicts and gamma >= 0 is learned.

Choices the proposal leaves open, made here:
* h_m is the mean of the stream's tokens over its real time steps, exactly as in B6 (the
  proposal says attention-pooled), so UA-CMT and B6 have the same unimodal heads.
* Each modality has its own gate network: layer norm of h_m, then [h_m; u_m; cbar_m] -> 64 -> 1.
* The fused loss reaches the unimodal heads through the gates and the discount as well
  (end to end). detach_opinions=True stops that, so the heads learn only from their own loss.

Settings for the ablations of the proposal: gates="availability" (A1: g_m = o_m),
conflict_to_gates=False (A2), discount=False (A3: gamma = 0), lambda_u=0 (A4, a training setting),
head="softmax" (A5). With head="softmax" the fused head is a softmax trained with cross-entropy
in place of the evidential head; the unimodal evidential heads, the gates and the conflict stay,
and the discount multiplies the logits by (1 - c*)^gamma, which flattens the prediction as
discounting the evidence does. Its uncertainty comes from Monte Carlo dropout: predict_uacmt
with mc_samples > 0. Without a "head" setting the model is the evidential one, as before.
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from meld_evidential import PAIRS, conflict, edl_loss, opinion
from meld_models import StreamEncoder, inputs, masked_mean

# MEMBER[m, p] = 1 if modality m belongs to pair p of PAIRS (t-a, t-v, a-v)
MEMBER = torch.tensor([[float(m in pair) for pair in PAIRS] for m in range(3)])


class GatedFusionLayer(nn.Module):
    """One fusion layer of B4 (nn.TransformerEncoderLayer with norm_first=True and GELU),
    written out so that a bias per key, which the gates learn through, can be added to the
    attention logits."""

    def __init__(self, d, heads, ff, dropout):
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.out = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(ff, d))
        self.drop_attn, self.drop1, self.drop2 = nn.Dropout(dropout), nn.Dropout(dropout), nn.Dropout(dropout)

    def forward(self, x, key_bias):
        """x [B, L, d]; key_bias [B, L] is added to every attention logit towards that key
        (-inf removes the key)."""
        B, L, d = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(B, L, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        logits = q @ k.transpose(-1, -2) / math.sqrt(d // self.heads) + key_bias[:, None, None, :]
        h = (self.drop_attn(logits.softmax(dim=-1)) @ v).transpose(1, 2).reshape(B, L, d)
        x = x + self.drop1(self.out(h))
        return x + self.drop2(self.ff(self.norm2(x)))


class UACMT(nn.Module):
    """UA-CMT; see the module docstring. Called as model(xs, lengths) like every other system."""

    def __init__(self, widths, s, n_classes=7):
        super().__init__()
        d = s["d_model"]
        self.s = dict(s)
        assert s["gates"] in ("learned", "availability"), "gates must be 'learned' or 'availability'"
        self.streams = nn.ModuleList(StreamEncoder(w, s) for w in widths)
        self.modality = nn.Parameter(0.02 * torch.randn(len(widths), d))
        self.cls = nn.Parameter(0.02 * torch.randn(1, 1, d))
        self.fusion = nn.ModuleList(GatedFusionLayer(d, s["heads"], s["ff"], s["dropout"])
                                    for _ in range(s["fusion_layers"]))
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Dropout(s["dropout"]), nn.Linear(d, n_classes))
        self.unimodal_heads = nn.ModuleList(nn.Sequential(nn.LayerNorm(d), nn.Dropout(s["dropout"]), nn.Linear(d, n_classes))
                                            for _ in widths)
        self.gate_norms = nn.ModuleList(nn.LayerNorm(d) for _ in widths)
        self.gate_nets = nn.ModuleList(nn.Sequential(nn.Linear(d + 2, s["gate_hidden"]), nn.GELU(), nn.Linear(s["gate_hidden"], 1))
                                       for _ in widths)
        self.gamma_raw = nn.Parameter(torch.tensor(math.log(math.expm1(s["gamma_init"]))))   # gamma = softplus(gamma_raw)

    def gamma(self):
        """The exponent of the conflict discount (0 when the discount is switched off)."""
        return F.softplus(self.gamma_raw) if self.s["discount"] else self.gamma_raw.new_zeros(())

    def forward(self, xs, lengths):
        """A dict: alpha [B, K] (fused, after the discount; logits [B, K] with head="softmax"), evidence [B, 3, K] (unimodal, zero
        for a missing modality), gates [B, 3], conflict [B, 3] (pairs t-a, t-v, a-v, zero where
        a modality of the pair is missing), c_star [B] and discount [B] = (1 - c*)^gamma."""
        s = self.s
        batch, avail = lengths.shape[0], lengths > 0
        tokens, pads, summaries, evidence = [], [], [], []
        for j, (x, enc, head) in enumerate(zip(xs, self.streams, self.unimodal_heads)):
            pad = torch.arange(x.shape[1], device=x.device)[None, :] >= lengths[:, j:j + 1]
            t = enc(x, pad)
            h = masked_mean(t, lengths[:, j])
            tokens.append(t + self.modality[j])
            pads.append(pad)
            summaries.append(h)
            evidence.append(F.softplus(head(h)) * avail[:, j:j + 1].to(h.dtype))
        ev = torch.stack(evidence, dim=1)
        ev_gate = ev.detach() if s.get("detach_opinions") else ev
        _, u_m, _ = opinion(ev_gate)
        c = conflict(ev_gate, avail)
        others = (avail.sum(dim=1, keepdim=True) - avail.long()).clamp(min=1).to(c.dtype)
        cbar = (c @ MEMBER.to(c).T) / others                    # mean conflict with the other available modalities
        o = avail.to(c.dtype)
        if s["gates"] == "learned":
            cin = cbar if s["conflict_to_gates"] else torch.zeros_like(cbar)
            g = torch.cat([torch.sigmoid(net(torch.cat([norm(h), u_m[:, j:j + 1], cin[:, j:j + 1]], dim=1)))
                           for j, (h, norm, net) in enumerate(zip(summaries, self.gate_norms, self.gate_nets))], dim=1) * o
        else:
            g = o
        bias = [torch.zeros(batch, 1, dtype=c.dtype, device=c.device)]       # the classification token
        for j, pad in enumerate(pads):
            bias.append(torch.log(g[:, j:j + 1] + s["eps"]).expand(-1, pad.shape[1]).masked_fill(pad, float("-inf")))
        key_bias = torch.cat(bias, dim=1)
        z = torch.cat([self.cls.expand(batch, -1, -1)] + tokens, dim=1)
        for layer in self.fusion:
            z = layer(z, key_bias)
        out_f = self.head(z[:, 0])
        w = torch.stack([g[:, m] * g[:, n] for m, n in PAIRS], dim=1)       # zero where a modality is missing
        total = w.sum(dim=1)
        c_star = torch.where(total > 0, (w * c).sum(dim=1) / total.clamp(min=1e-12), torch.zeros_like(total))
        discount = torch.exp(self.gamma() * torch.log1p(-c_star.clamp(max=1 - 1e-6)))
        common = {"evidence": ev, "gates": g, "conflict": c, "c_star": c_star, "discount": discount}
        if s.get("head", "evidential") == "softmax":                    # A5: logits, flattened by the discount
            return {"logits": out_f * discount[:, None], **common}
        return {"alpha": 1 + discount[:, None] * F.softplus(out_f), **common}


def uacmt_loss(out, labels, donor, available, beta, lambda_u):
    """Proposal Eq. loss per row: the evidential loss on the fused opinion plus lambda_u times
    the evidential loss on the opinion of every present modality, whose target is the donor's
    label when the modality was swapped in from another utterance (donor >= 0). With
    head="softmax" (A5) the fused term is the cross-entropy of the logits."""
    targets = torch.where(donor >= 0, donor, labels[:, None])
    unimodal = sum(edl_loss(out["evidence"][:, j] + 1, targets[:, j], beta) * available[:, j].to(out["evidence"].dtype)
                   for j in range(3))
    if "logits" in out:
        return F.cross_entropy(out["logits"], labels, reduction="none") + lambda_u * unimodal
    return edl_loss(out["alpha"], labels, beta) + lambda_u * unimodal


def predict_uacmt(model, d, prior, batch=512, mc_samples=0, seed=0):
    """For every utterance of a padded split: probabilities [n, K] (alpha / S; the class shares
    `prior` where no modality is present), fused uncertainty u [n], unimodal u [n, 3],
    conflicts [n, 3], gates [n, 3] (NaN where a modality or pair is missing), c_star [n] and
    discount [n]. With head="softmax" (A5) the probabilities are the softmax, u is NaN, and
    mc_samples > 0 averages that many passes with dropout on (Monte Carlo dropout, seeded as
    meld_models.predict does); everything else comes from one pass with dropout off."""
    softmax_head = model.s.get("head", "evidential") == "softmax"
    assert mc_samples == 0 or softmax_head, "mc_samples is for head='softmax' (A5)"
    model.eval()
    device = d["lengths"].device
    keys = ("probs", "u", "u_m", "conflict", "gates", "c_star", "discount")
    parts = {k: [] for k in keys}
    nan = float("nan")
    with torch.no_grad():
        for i in range(0, len(d["uid"]), batch):
            idx = torch.arange(i, min(i + batch, len(d["uid"])), device=device)
            x, lengths = inputs(d, idx)
            out = model(x, lengths)
            avail = lengths > 0
            pair_ok = torch.stack([avail[:, m] & avail[:, n] for m, n in PAIRS], dim=1)
            if softmax_head:
                probs = F.softmax(out["logits"], dim=1)
                u = torch.full_like(out["c_star"], nan)
            else:
                S = out["alpha"].sum(dim=1)
                probs, u = out["alpha"] / S[:, None], out["alpha"].shape[1] / S
            _, um, _ = opinion(out["evidence"])
            values = {"probs": probs, "u": u,
                      "u_m": torch.where(avail, um, torch.full_like(um, nan)),
                      "conflict": torch.where(pair_ok, out["conflict"], torch.full_like(out["conflict"], nan)),
                      "gates": torch.where(avail, out["gates"], torch.full_like(out["gates"], nan)),
                      "c_star": out["c_star"], "discount": out["discount"]}
            for k in keys:
                parts[k].append(values[k].cpu().numpy())
    res = {k: np.concatenate(v).astype(np.float64) for k, v in parts.items()}
    if mc_samples:
        model.train()
        torch.manual_seed(seed)
        mc = []
        with torch.no_grad():
            for i in range(0, len(d["uid"]), batch):
                idx = torch.arange(i, min(i + batch, len(d["uid"])), device=device)
                x, lengths = inputs(d, idx)
                mc.append((sum(F.softmax(model(x, lengths)["logits"], dim=1) for _ in range(mc_samples)) / mc_samples).cpu().numpy())
        model.eval()
        res["probs"] = np.concatenate(mc).astype(np.float64)
    res["probs"][(d["lengths"] == 0).all(dim=1).cpu().numpy()] = prior
    return res


def save_uacmt(path, model, widths, s, **extra):
    torch.save(dict(state=model.state_dict(), kind="UA-CMT", widths=widths, settings=s, **extra), path)


def load_uacmt(path, device):
    """(model, checkpoint) from save_uacmt."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = UACMT(ckpt["widths"], ckpt["settings"]).to(device)
    model.load_state_dict(ckpt["state"])
    return model.eval(), ckpt


def check_uacmt(seed=0):
    """Checks on a small random model; raises AssertionError on any failure.
    1. With no gate bias the written-out fusion layer equals nn.TransformerEncoderLayer (B4's).
    2. A missing modality has gate 0, and its input values change nothing.
    3. c* lies between the smallest and largest conflict of the available pairs; with fewer
       than two modalities it is 0 and nothing is discounted.
    4. The loss reaches the gate networks and gamma.
    5. With head="softmax" (A5) the same holds for the cross-entropy, and Monte Carlo dropout
       gives proper probabilities that repeat exactly with the same seed."""
    torch.manual_seed(seed)
    s = dict(d_model=16, heads=2, ff=32, stream_layers=1, fusion_layers=2, max_tokens=6, dropout=0.0,
             gate_hidden=8, eps=1e-6, gamma_init=1.0, gates="learned", conflict_to_gates=True, discount=True)
    ref = nn.TransformerEncoderLayer(16, 2, 32, 0.0, activation="gelu", batch_first=True, norm_first=True).eval()
    ours = GatedFusionLayer(16, 2, 32, 0.0).eval()
    with torch.no_grad():
        ours.qkv.weight.copy_(ref.self_attn.in_proj_weight); ours.qkv.bias.copy_(ref.self_attn.in_proj_bias)
        ours.out.weight.copy_(ref.self_attn.out_proj.weight); ours.out.bias.copy_(ref.self_attn.out_proj.bias)
        ours.ff[0].load_state_dict(ref.linear1.state_dict()); ours.ff[3].load_state_dict(ref.linear2.state_dict())
        ours.norm1.load_state_dict(ref.norm1.state_dict()); ours.norm2.load_state_dict(ref.norm2.state_dict())
        x = torch.randn(3, 7, 16)
        pad = torch.zeros(3, 7, dtype=torch.bool)
        pad[1, 4:] = True
        a = ref(x, src_key_padding_mask=pad)
        b = ours(x, torch.zeros(3, 7).masked_fill(pad, float("-inf")))
        assert torch.allclose(a[~pad], b[~pad], atol=1e-5), "fusion layer differs from nn.TransformerEncoderLayer"

    widths = [5, 4, 3]
    model = UACMT(widths, s).eval()
    xs = [torch.randn(4, 6, w) for w in widths]
    lengths = torch.tensor([[6, 3, 2], [4, 0, 5], [2, 0, 0], [3, 5, 6]])
    with torch.no_grad():
        out = model(xs, lengths)
        xs2 = [x.clone() for x in xs]
        xs2[1][1:3] = 100 * torch.randn_like(xs2[1][1:3])                   # audio of rows 1 and 2 is missing
        xs2[2][0, 2:] = 100.0                                               # beyond row 0's video length
        out2 = model(xs2, lengths)
    assert (out["gates"][lengths == 0] == 0).all(), "missing modality with a gate above 0"
    for k in out:
        assert torch.allclose(out[k], out2[k], atol=1e-5), "missing or padded input changed " + k
    c, cs = out["conflict"], out["c_star"]
    ok = torch.stack([(lengths[:, m] > 0) & (lengths[:, n] > 0) for m, n in PAIRS], dim=1)
    for i in range(4):
        if ok[i].sum() >= 1:
            assert c[i][ok[i]].min() - 1e-6 <= cs[i] <= c[i][ok[i]].max() + 1e-6, "c* outside the pairwise conflicts"
    assert cs[2] == 0 and out["discount"][2] == 1, "one modality: c* must be 0, no discount"
    assert ((out["alpha"] >= 1).all() and (out["discount"] <= 1).all() and (out["discount"] > 0).all())

    model.train()
    out = model(xs, lengths)
    loss = uacmt_loss(out, torch.tensor([0, 1, 2, 3]), torch.full((4, 3), -1), lengths > 0, 1.0, 1.0).mean()
    loss.backward()
    assert model.gamma_raw.grad is not None and model.gamma_raw.grad.abs() > 0, "no gradient for gamma"
    for net in model.gate_nets:
        assert net[0].weight.grad.abs().sum() > 0, "no gradient for a gate network"

    torch.manual_seed(seed)
    soft = UACMT(widths, dict(s, head="softmax", dropout=0.3)).train()
    out = soft(xs, lengths)
    assert "logits" in out and "alpha" not in out, "softmax head"
    uacmt_loss(out, torch.tensor([0, 1, 2, 3]), torch.full((4, 3), -1), lengths > 0, 1.0, 1.0).mean().backward()
    assert soft.gamma_raw.grad.abs() > 0 and all(net[0].weight.grad.abs().sum() > 0 for net in soft.gate_nets), "A5 gradients"
    d = {"text": xs[0], "audio": xs[1], "video": xs[2], "lengths": lengths, "uid": ["a", "b", "c", "d"]}
    prior = np.full(7, 1 / 7)
    one, mc1, mc2 = (predict_uacmt(soft, d, prior, mc_samples=k, seed=3) for k in (0, 5, 5))
    assert np.allclose(mc1["probs"].sum(axis=1), 1) and np.array_equal(mc1["probs"], mc2["probs"]), "A5 Monte Carlo dropout"
    assert not np.allclose(one["probs"], mc1["probs"]) and np.isnan(one["u"]).all(), "A5 single pass vs Monte Carlo"
    return True
