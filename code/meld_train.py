"""One training loop for every trained system, shared by the notebooks from 10 on.

train() trains B1_text, B1_audio, B1_video, B2_early, B4, B6_ds, B6_avg or UA-CMT exactly
as notebooks 07 (B1, B2, B4), 08 (B6) and 09 (UA-CMT) do: the same use of random numbers,
the same losses, the same augmentation and the same evaluation after every epoch, so a
run with their settings and seed gives their model. The one addition is early stopping:
settings["patience"] = p stops after p epochs without a better clean dev weighted-F1
(the proposal's rule: at most 40 epochs, patience 5). Without "patience" (or None) all
settings["epochs"] epochs run, as in notebooks 07 to 09. The best epoch is kept either way.

B3 (a weighted average of the B1 probabilities) and B5 (temperature scaling, Monte Carlo
dropout and the ensemble, all built on B4) are not trained here; they follow from the
trained B1 and B4 models."""
import copy
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import meld_evidential as mev
import meld_metrics as mm
import meld_models as mmod
import meld_stress as ms
import meld_uacmt as mua

SYSTEMS = ("B1_text", "B1_audio", "B1_video", "B2_early", "B4", "B6_ds", "B6_avg", "UA-CMT")
EVIDENTIAL = ("B6_ds", "B6_avg", "UA-CMT")


def build(system, widths, s):
    """A fresh model of `system` with settings `s`."""
    if system in ("B6_ds", "B6_avg"):
        return mev.EvidentialLateFusion(widths, s)
    if system == "UA-CMT":
        return mua.UACMT(widths, s)
    assert system in SYSTEMS, "unknown system %r" % system
    return mmod.build_model(system, widths, s)


def modality_of(system):
    """Index of a B1's modality, None for the fusion systems."""
    return ms.MODALITIES.index(system.split("_")[1]) if system.startswith("B1_") else None


def predict(system, model, d, prior):
    """Class probabilities [n, 7] for a padded split, as the notebooks score each system:
    a B1 gives the class shares `prior` where its modality is missing, the evidential
    systems where every modality is missing."""
    if system in ("B6_ds", "B6_avg"):
        return mev.predict_b6(model, d, prior)["probs"]
    if system == "UA-CMT":
        return mua.predict_uacmt(model, d, prior)["probs"]
    probs = mmod.predict(model, d)
    j = modality_of(system)
    if j is not None:
        probs[(d["lengths"][:, j] == 0).cpu().numpy()] = prior
    return probs


def _loss(system, model, xs, lengths, labels, donor, s, beta, j):
    """(mean loss of the batch, number of rows it covers), or (None, 0) when a B1 has no row
    with its modality. Computed in the order of notebooks 07 to 09 (the forward pass first)."""
    if system in ("B6_ds", "B6_avg"):
        fused, evidence = model(xs, lengths)
        available = lengths > 0
        targets = torch.where(donor >= 0, donor, labels[:, None])          # a swapped-in modality: the donor's label
        unimodal = sum(mev.edl_loss(evidence[:, m] + 1, targets[:, m], beta) * available[:, m].float() for m in range(3))
        loss = mev.edl_loss(fused + 1, labels, beta) + s["lambda_u"] * unimodal
        if s["gamma_con"] > 0:                                               # ECML, on rows without a swap
            loss = loss + s["gamma_con"] * mev.consistency_loss(evidence, available) * (donor < 0).all(dim=1).float()
        return loss.mean(), len(labels)
    if system == "UA-CMT":
        return mua.uacmt_loss(model(xs, lengths), labels, donor, lengths > 0, beta, s["lambda_u"]).mean(), len(labels)
    logits, target = model(xs, lengths), labels
    if j is not None:
        keep = lengths[:, j] > 0
        if not keep.any():
            return None, 0
        target = torch.where(donor[:, j] >= 0, donor[:, j], labels)[keep]
        logits = logits[keep]
    return F.cross_entropy(logits, target), len(target)


def train(system, s, aug, seed, data, dev, y_dev, std, prior, device):
    """Train `system` with settings `s` and augmentation `aug` (meld_stress.Augment's
    probabilities) on the padded split `data`; after every epoch score the clean dev split
    `dev` (labels y_dev). Returns (model with the best epoch's weights, in eval mode,
    best = {"dev_weighted_f1", "epoch", "epochs_run"}, history)."""
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    model = build(system, [data[m].shape[2] for m in ms.MODALITIES], s).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=s["lr"], weight_decay=s["weight_decay"])
    augment = ms.Augment(std, device=device, **aug)
    j = modality_of(system)
    rows = torch.arange(len(data["uid"]), device=device)
    if j is not None:
        rows = rows[data["lengths"][:, j] > 0]                               # a B1 trains on rows with its modality
    generator = torch.Generator().manual_seed(seed)
    patience = s.get("patience")
    best, history, waited = {"dev_weighted_f1": -1.0}, [], 0
    for epoch in range(1, s["epochs"] + 1):
        beta = min(1.0, (epoch - 1) / s["anneal_epochs"]) if system in EVIDENTIAL else None
        model.train()
        order = rows[torch.randperm(len(rows), generator=generator).to(device)]
        total, count = 0.0, 0
        for i in range(0, len(order), s["batch_size"]):
            idx = order[i:i + s["batch_size"]]
            xs, lengths = mmod.inputs(data, idx)
            labels = data["label"][idx]
            xs, lengths, donor = augment(xs, lengths, labels)
            loss, n = _loss(system, model, xs, lengths, labels, donor, s, beta, j)
            if loss is None:
                continue
            optimizer.zero_grad()
            loss.backward()
            if s.get("clip"):
                nn.utils.clip_grad_norm_(model.parameters(), s["clip"])
            optimizer.step()
            total, count = total + loss.item() * n, count + n
        f1 = mm.weighted_f1(y_dev, predict(system, model, dev, prior))
        history.append({"epoch": epoch, "train_loss": total / max(count, 1), "dev_weighted_f1": f1,
                        **({"kl_weight": beta} if beta is not None else {})})
        if f1 > best["dev_weighted_f1"]:
            best, waited = {"dev_weighted_f1": f1, "epoch": epoch, "state": copy.deepcopy(model.state_dict())}, 0
        else:
            waited += 1
            if patience is not None and waited >= patience:
                break
    model.load_state_dict(best.pop("state"))
    best["epochs_run"] = len(history)
    return model.eval(), best, history
