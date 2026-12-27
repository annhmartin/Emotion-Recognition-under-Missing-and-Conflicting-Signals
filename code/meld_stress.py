"""Stress conditions (S1 to S3) and training augmentation for the MELD experiments.

Everything here works on the padded representation: per modality at most 32
tokens (text longer than that is averaged down in equal parts), stored as
half-precision tensors with a length per utterance and modality. A length of 0
means the modality is missing. Every system, pooled or not, reads this format,
so a stress condition changes the same numbers for all of them.

Conditions are generated once (build_specs) and stored as a table with one row
per condition and utterance; apply_condition turns a clean split into the
stressed version of one condition, deterministically.
"""
import zlib

import numpy as np
import pandas as pd
import torch

MODALITIES = ("text", "audio", "video")
MAX_TOKENS = 32

# S1: which modalities stay (t = text, a = audio, v = video), and the removal probabilities.
S1_SUBSETS = {"t": (1, 0, 0), "a": (0, 1, 0), "v": (0, 0, 1), "ta": (1, 1, 0), "tv": (1, 0, 1), "av": (0, 1, 1)}
S1_DROP_P = (0.1, 0.3, 0.5, 0.7)

# S2: corruption -> (also used in training?, severities for levels 1, 2, 3)
CORRUPTIONS = {
    "noise": (True, (0.5, 1.0, 2.0)),        # Gaussian noise, in units of the feature's training std
    "mask": (True, (0.25, 0.5, 0.75)),       # share of time steps set to zero
    "shuffle": (False, (0.25, 0.5, 1.0)),    # share of time steps permuted among themselves (held out)
    "chandrop": (False, (0.25, 0.5, 0.75)),  # share of feature dimensions set to zero (held out; not in the proposal)
}


def _seed(*parts):
    return zlib.crc32("|".join(str(p) for p in parts).encode()) & 0x7FFFFFFF


# ---------------------------------------------------------------- data

def load_padded(feature_dir, split, device, max_tokens=MAX_TOKENS):
    """One split as padded half-precision tensors on `device`:
    {modality: [n, max_tokens, width]}, lengths [n, 3], label [n], uid (list)."""
    import meld_loader
    data = meld_loader.MeldFeatures(feature_dir, split)
    n = len(data)
    out, lengths = {}, np.zeros((n, len(MODALITIES)), dtype=np.int64)
    for j, m in enumerate(MODALITIES):
        values, offsets = data.arrays[m]
        arr = np.zeros((n, max_tokens, values.shape[1]), dtype=np.float16)
        for i in range(n):
            seq = values[offsets[i]:offsets[i + 1]]
            if len(seq) > max_tokens:
                seq = np.stack([part.astype(np.float32).mean(axis=0) for part in np.array_split(seq, max_tokens)])
            arr[i, :len(seq)] = seq
            lengths[i, j] = len(seq)
        out[m] = torch.from_numpy(arr).to(device)
    out.update(lengths=torch.from_numpy(lengths).to(device), uid=data.rows["uid"].tolist(),
               label=torch.from_numpy(data.rows["label"].to_numpy().astype(np.int64)).to(device))
    return out


def feature_std(padded, chunk=2048):
    """Per-dimension standard deviation of each modality over the real (unpadded) time steps."""
    out = {}
    for j, m in enumerate(MODALITIES):
        x_all, lengths = padded[m], padded["lengths"][:, j]
        total, total_sq, count = 0.0, 0.0, 0
        for i in range(0, len(lengths), chunk):
            x = x_all[i:i + chunk].float()
            valid = (torch.arange(x.shape[1], device=x.device)[None, :] < lengths[i:i + chunk, None]).float()[..., None]
            total = total + (x * valid).sum(dim=(0, 1))
            total_sq = total_sq + (x * x * valid).sum(dim=(0, 1))
            count += int(valid.sum())
        mean = total / count
        out[m] = (total_sq / count - mean ** 2).clamp(min=0).sqrt().cpu().numpy().astype(np.float32)
    return out


# ---------------------------------------------------------------- conditions

def list_conditions():
    """All stress conditions with their family, modality, corruption, level and severity."""
    rows = [{"condition": "S1_keep-" + k, "family": "S1", "kind": "subset", "keep": k} for k in S1_SUBSETS]
    rows += [{"condition": "S1_drop-%.1f" % p, "family": "S1", "kind": "random", "severity": p} for p in S1_DROP_P]
    for m in MODALITIES:
        for c, (in_training, levels) in CORRUPTIONS.items():
            for level, sev in enumerate(levels, start=1):
                rows.append({"condition": "S2_%s_%s_%d" % (m, c, level), "family": "S2", "kind": c, "modality": m,
                             "level": level, "severity": sev, "held_out": not in_training})
    rows += [{"condition": "S3_swap_" + m, "family": "S3", "kind": "swap", "modality": m} for m in MODALITIES]
    return pd.DataFrame(rows)


def build_specs(labels, available, seed):
    """One row per condition and utterance.
    labels: DataFrame uid, label, dialogue (manifest order); available: bool array [n, 3].
    Columns: condition, uid, keep_text, keep_audio, keep_video, rng_seed, donor_uid."""
    uids, y, dia = labels["uid"].to_numpy(), labels["label"].to_numpy(), labels["dialogue"].to_numpy()
    available = np.asarray(available, dtype=bool)
    n, parts = len(uids), []
    for cond in list_conditions().itertuples():
        keep = available.copy()
        rng_seed = np.zeros(n, dtype=np.int64)
        donor = np.array([""] * n, dtype=object)
        if cond.kind == "subset":
            keep &= np.array(S1_SUBSETS[cond.keep], dtype=bool)[None, :]
        elif cond.kind == "random":
            rng = np.random.default_rng(_seed(cond.condition, seed))
            drop = rng.random((n, 3)) < cond.severity
            keep = available & ~drop
            for i in np.flatnonzero(~keep.any(axis=1)):           # never remove everything
                keep[i, rng.choice(np.flatnonzero(available[i]))] = True
        elif cond.family == "S2":
            rng_seed = np.array([_seed(cond.condition, u, seed) for u in uids], dtype=np.int64)
        elif cond.kind == "swap":
            j = MODALITIES.index(cond.modality)
            rng = np.random.default_rng(_seed(cond.condition, seed))
            for i in np.flatnonzero(available[:, j]):
                pool = np.flatnonzero((y != y[i]) & (dia != dia[i]) & available[:, j])
                donor[i] = uids[rng.choice(pool)]
        parts.append(pd.DataFrame({"condition": cond.condition, "uid": uids, "keep_text": keep[:, 0],
                                   "keep_audio": keep[:, 1], "keep_video": keep[:, 2],
                                   "rng_seed": rng_seed, "donor_uid": donor}))
    return pd.concat(parts, ignore_index=True)


def apply_condition(padded, spec, condition, std):
    """The stressed copy of a clean padded split. `spec` is the table from build_specs
    (any row order), `std` the per-dimension training std of each modality."""
    if condition == "clean":
        return padded
    info = list_conditions().set_index("condition").loc[condition]
    rows = spec[spec["condition"] == condition].set_index("uid").loc[padded["uid"]]
    out = dict(padded)
    lengths = padded["lengths"].clone()
    keep = torch.from_numpy(rows[["keep_text", "keep_audio", "keep_video"]].to_numpy(bool)).to(lengths.device)
    lengths[~keep] = 0
    if info["family"] == "S2":
        j = MODALITIES.index(info["modality"])
        x = padded[info["modality"]].float().cpu().numpy()
        sev, kind, s = float(info["severity"]), info["kind"], std[info["modality"]]
        for i, (L, rs) in enumerate(zip(lengths[:, j].tolist(), rows["rng_seed"].to_numpy())):
            if L == 0:
                continue
            rng = np.random.default_rng(int(rs))
            seq = x[i, :L]
            if kind == "noise":
                seq += sev * s[None, :] * rng.standard_normal(seq.shape).astype(np.float32)
            elif kind == "mask":
                seq[rng.choice(L, max(1, int(round(sev * L))), replace=False)] = 0.0
            elif kind == "shuffle":
                k = int(round(sev * L))
                if k >= 2:
                    idx = rng.choice(L, k, replace=False)
                    seq[idx] = seq[idx[rng.permutation(k)]]
            elif kind == "chandrop":
                seq[:, rng.choice(seq.shape[1], int(round(sev * seq.shape[1])), replace=False)] = 0.0
        out[info["modality"]] = torch.from_numpy(x).to(padded[info["modality"]].device).half()
    elif info["family"] == "S3":
        m = info["modality"]
        j = MODALITIES.index(m)
        position = {u: i for i, u in enumerate(padded["uid"])}
        swapped = [(i, position[d]) for i, d in enumerate(rows["donor_uid"].to_numpy()) if d]
        if swapped:
            target, source = (torch.tensor(v, device=lengths.device) for v in zip(*swapped))
            x = padded[m].clone()
            x[target] = padded[m][source]
            lengths[target, j] = padded["lengths"][source, j]
            out[m] = x
    out["lengths"] = lengths
    return out


# ---------------------------------------------------------------- training augmentation

class Augment:
    """Random training augmentation on a padded batch, applied on the GPU:
    cross-sample swaps, modality dropout and feature corruption (noise, masking).
    Each utterance gets each augmentation with its own probability. Uses torch's
    global random state, so torch.manual_seed makes it reproducible."""

    def __init__(self, std, p_swap=0.1, p_drop=0.15, p_corrupt=0.15, device="cpu"):
        self.std = {m: torch.as_tensor(std[m], device=device) for m in MODALITIES}
        self.p_swap, self.p_drop, self.p_corrupt = p_swap, p_drop, p_corrupt
        self.noise_levels = torch.tensor(CORRUPTIONS["noise"][1], device=device)
        self.mask_levels = torch.tensor(CORRUPTIONS["mask"][1], device=device)

    def __call__(self, xs, lengths, labels):
        """xs: list of float tensors [B, T, w] (text, audio, video); lengths [B, 3]; labels [B].
        Returns new xs, new lengths and donor_labels [B, 3] (-1 where nothing was swapped in)."""
        xs, lengths = [x.clone() for x in xs], lengths.clone()
        batch, dev = lengths.shape[0], lengths.device
        donor_labels = torch.full((batch, 3), -1, dtype=torch.long, device=dev)

        # 1. swaps: one modality comes from another utterance of the batch with a different label
        for i in torch.nonzero(torch.rand(batch, device=dev) < self.p_swap).flatten().tolist():
            j = int(torch.randint(3, (1,)))
            ok = torch.nonzero((labels != labels[i]) & (lengths[:, j] > 0)).flatten()
            if lengths[i, j] > 0 and len(ok):
                k = int(ok[torch.randint(len(ok), (1,))])
                xs[j][i], lengths[i, j], donor_labels[i, j] = xs[j][k], lengths[k, j], labels[k]

        # 2. modality dropout: each present modality goes with probability 1/2, at least one stays
        avail = lengths > 0
        chosen = (torch.rand(batch, device=dev) < self.p_drop)[:, None]
        drop = chosen & avail & (torch.rand(batch, 3, device=dev) < 0.5)
        none_left = ~(avail & ~drop).any(dim=1)
        if none_left.any():
            rescue = (torch.rand(batch, 3, device=dev) * avail).argmax(dim=1)
            drop[none_left, rescue[none_left]] = False
        lengths = torch.where(drop, torch.zeros_like(lengths), lengths)
        donor_labels[drop] = -1

        # 3. corruption of one present modality: noise or masking at a training severity
        corrupt = torch.rand(batch, device=dev) < self.p_corrupt
        which = torch.randint(3, (batch,), device=dev)
        use_noise = torch.rand(batch, device=dev) < 0.5
        level = torch.randint(3, (batch,), device=dev)
        for j, m in enumerate(MODALITIES):
            rows = corrupt & (which == j) & (lengths[:, j] > 0)
            if not rows.any():
                continue
            x = xs[j]
            valid = (torch.arange(x.shape[1], device=dev)[None, :] < lengths[:, j:j + 1])
            noisy = rows & use_noise
            if noisy.any():
                sev = self.noise_levels[level[noisy]][:, None, None]
                x[noisy] = x[noisy] + sev * self.std[m] * torch.randn_like(x[noisy]) * valid[noisy][..., None]
            masked = rows & ~use_noise
            if masked.any():
                sev = self.mask_levels[level[masked]][:, None]
                zero = (torch.rand(int(masked.sum()), x.shape[1], device=dev) < sev) & valid[masked]
                x[masked] = x[masked] * (~zero)[..., None]
        return xs, lengths, donor_labels
