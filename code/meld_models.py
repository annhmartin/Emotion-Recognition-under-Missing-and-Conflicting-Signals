"""Model classes shared by the notebooks.

CrossModalTransformer is B4 exactly as trained in notebook 05, so its checkpoints
load here; UA-CMT builds on it. PooledUnimodal (B1) and PooledEarly (B2) are the
networks of notebooks 03 and 04, rewritten to read the padded format. Every model
is called as model(xs, lengths) with xs = [text, audio, video] tensors [B, T, w]
and lengths [B, 3]."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

MODALITIES = ("text", "audio", "video")


class StreamEncoder(nn.Module):
    """One modality: projection to d_model, position embedding, Transformer layers."""

    def __init__(self, width, s):
        super().__init__()
        d = s["d_model"]
        self.proj = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, d))
        self.pos = nn.Parameter(0.02 * torch.randn(s["max_tokens"], d))
        layer = nn.TransformerEncoderLayer(d, s["heads"], s["ff"], s["dropout"], activation="gelu",
                                           batch_first=True, norm_first=True)
        self.layers = nn.TransformerEncoder(layer, s["stream_layers"], enable_nested_tensor=False)

    def forward(self, x, pad):
        """x [B, T, width]; pad [B, T] True at padding. A missing modality keeps one dummy
        position open here (attention needs at least one key); it is masked in the fusion."""
        pad = pad.clone()
        pad[pad.all(dim=1), 0] = False
        return self.layers(self.proj(x) + self.pos[:x.shape[1]], src_key_padding_mask=pad)


class CrossModalTransformer(nn.Module):
    """B4: stream encoders, then fusion layers over all tokens and a classification token."""

    def __init__(self, widths, s, n_classes):
        super().__init__()
        d = s["d_model"]
        self.streams = nn.ModuleList(StreamEncoder(w, s) for w in widths)
        self.modality = nn.Parameter(0.02 * torch.randn(len(widths), d))
        self.cls = nn.Parameter(0.02 * torch.randn(1, 1, d))
        layer = nn.TransformerEncoderLayer(d, s["heads"], s["ff"], s["dropout"], activation="gelu",
                                           batch_first=True, norm_first=True)
        self.fusion = nn.TransformerEncoder(layer, s["fusion_layers"], enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Dropout(s["dropout"]), nn.Linear(d, n_classes))

    def encode_streams(self, xs, lengths):
        """Token sequences per modality and their padding masks (True = ignore)."""
        tokens, masks = [], []
        for j, (x, enc) in enumerate(zip(xs, self.streams)):
            pad = torch.arange(x.shape[1], device=x.device)[None, :] >= lengths[:, j:j + 1]
            tokens.append(enc(x, pad) + self.modality[j])
            masks.append(pad)
        return tokens, masks

    def forward(self, xs, lengths):
        tokens, masks = self.encode_streams(xs, lengths)
        batch = lengths.shape[0]
        h = torch.cat([self.cls.expand(batch, -1, -1)] + tokens, dim=1)
        mask = torch.cat([torch.zeros(batch, 1, dtype=torch.bool, device=h.device)] + masks, dim=1)
        return self.head(self.fusion(h, src_key_padding_mask=mask)[:, 0])


def inputs(d, idx):
    """Float inputs and lengths of the utterances `idx` of a padded split."""
    return [d[m][idx].float() for m in MODALITIES], d["lengths"][idx]


def masked_mean(x, lengths):
    """Average over the real time steps: x [B, T, w], lengths [B] -> [B, w] (zeros when length is 0)."""
    valid = (torch.arange(x.shape[1], device=x.device)[None, :] < lengths[:, None]).float()
    return (x * valid[..., None]).sum(dim=1) / lengths.clamp(min=1)[:, None].float()


def predict(model, d, mc_samples=0, seed=0, batch=512):
    """Class probabilities [n, 7] for all utterances of a padded split. mc_samples > 0:
    dropout stays on and that many passes are averaged (Monte Carlo dropout)."""
    model.train(mc_samples > 0)
    if mc_samples:
        torch.manual_seed(seed)
    device = d["lengths"].device
    out = []
    with torch.no_grad():
        for i in range(0, len(d["uid"]), batch):
            idx = torch.arange(i, min(i + batch, len(d["uid"])), device=device)
            x, lengths = inputs(d, idx)
            passes = max(1, mc_samples)
            out.append(sum(F.softmax(model(x, lengths), dim=1) for _ in range(passes)).cpu().numpy() / passes)
    return np.concatenate(out).astype(np.float64)


def _mlp(width, s, n_classes):
    return nn.Sequential(nn.Dropout(s["dropout"]), nn.Linear(width, s["hidden"]), nn.GELU(),
                         nn.Dropout(s["dropout"]), nn.Linear(s["hidden"], n_classes))


class PooledUnimodal(nn.Module):
    """B1: one modality averaged over time, then layer norm and a small network."""

    def __init__(self, modality, width, s, n_classes=7):
        super().__init__()
        self.j = MODALITIES.index(modality)
        self.net = nn.Sequential(nn.LayerNorm(width), _mlp(width, s, n_classes))

    def forward(self, xs, lengths):
        return self.net(masked_mean(xs[self.j], lengths[:, self.j]))


class PooledEarly(nn.Module):
    """B2: each modality averaged and normalised (zero when missing), joined with the
    three availability flags, then a small network."""

    def __init__(self, widths, s, n_classes=7):
        super().__init__()
        self.norms = nn.ModuleList(nn.LayerNorm(w) for w in widths)
        self.net = _mlp(sum(widths) + len(widths), s, n_classes)

    def forward(self, xs, lengths):
        avail = (lengths > 0).float()
        parts = [norm(masked_mean(x, lengths[:, j])) * avail[:, j:j + 1]
                 for j, (x, norm) in enumerate(zip(xs, self.norms))]
        return self.net(torch.cat(parts + [avail], dim=1))


def build_model(kind, widths, s, n_classes=7):
    """kind: B1_text, B1_audio, B1_video, B2_early or B4."""
    if kind == "B4":
        return CrossModalTransformer(widths, s, n_classes)
    if kind == "B2_early":
        return PooledEarly(widths, s, n_classes)
    modality = kind.split("_")[1]
    return PooledUnimodal(modality, widths[MODALITIES.index(modality)], s, n_classes)


def save_model(path, model, kind, widths, s, **extra):
    torch.save(dict(state=model.state_dict(), kind=kind, widths=widths, settings=s, **extra), path)


def load_model(path, device):
    """(model, checkpoint) from save_model or from a notebook-05 checkpoint (always B4)."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = build_model(ckpt.get("kind", "B4"), ckpt["widths"], ckpt["settings"]).to(device)
    model.load_state_dict(ckpt["state"])
    return model.eval(), ckpt


def load_b4(path, device):
    """A B4 model from a notebook-05 checkpoint."""
    return load_model(path, device)[0]
